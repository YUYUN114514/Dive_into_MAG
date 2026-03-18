import numpy as np
import h5py
import os
import matplotlib.pyplot as plt

# ====================== 1. 全局参数配置（核心：中国大陆地磁参数 + 随机磁矩角度） ======================
class MagConfig:
    # 批量生成设置
    n_data = 2000                  # 生成数据组数
    h5_save_path = '3_15_test_16dim.h5' # 输出H5文件路径（16维标签）
    
    # 核心：固定3个磁源（决定标签维度）
    FIXED_SOURCES = 3  # 标签维度 = 1 + 3×5 = 16 维（个数+X0Y0Z0RM）
    
    # 观测网格设置（和Matlab完全一致：±5km，步长200m → 51×51）
    x_start = -5000
    x_end = 5000
    x_step = 200
    y_start = -5000
    y_end = 5000
    y_step = 200
    Z_obs = 200  # 观测高度(m)
    
    # 磁源核心参数范围（标签包含：X0,Y0,Z0,R,M）
    param_range = {
        "X0": [-5000, 5000],   # X坐标范围(m)
        "Y0": [-5000, 5000],   # Y坐标范围(m)
        "Z0": [-2000, -500],   # 埋深范围(m)（负号表示地下）
        "R": [100, 200],       # 半径范围(m) → 放入标签
        "M": [100, 200],       # 磁化强度范围(A/m) → 放入标签
        "A_m": [0, np.pi/2],   # 磁矩方位角范围(rad) → 每个磁源随机，不放入标签
        "I_m": [0, np.pi/2]    # 磁矩倾角范围(rad) → 每个磁源随机，不放入标签
    }
    
    # ========== 中国大陆常见地磁观测角度（固定，不放入标签） ==========
    FIXED_A_OBS = 2 * np.pi / 180    # 固定观测磁偏角：2°
    FIXED_I_OBS = 50 * np.pi / 180   # 固定观测磁倾角：50°
    
    # 噪声设置 → 和Matlab一致
    noise_level = 5  # 噪声强度(nT)
    random_seed = 666 # 固定随机种子，保证复现性
    
    # 物理常数
    mu0 = 4 * np.pi * 1e-7  # 真空磁导率

# ====================== 2. 核心物理计算函数（和Matlab完全一致） ======================
def calc_magnetic_dipole_delta_T(config, X, Y, X0, Y0, Z0, R, M, A_m, I_m):
    """
    计算单个磁偶极子的总磁场异常ΔT → 和Matlab公式完全一致
    返回 float32 类型，避免类型不匹配
    """
    # 1. 磁矩计算（每个磁源角度随机）
    m_mag = (4/3) * np.pi * (R ** 3) * M  # 磁矩大小 A·m²
    m_x = m_mag * np.cos(I_m) * np.cos(A_m)
    m_y = m_mag * np.cos(I_m) * np.sin(A_m)
    m_z = m_mag * np.sin(I_m)
    
    # 2. 相对位置计算
    r_x = X - X0
    r_y = Y - Y0
    r_z = config.Z_obs - Z0
    r = np.sqrt(r_x ** 2 + r_y ** 2 + r_z ** 2) + 1e-6  # 避免除以0
    r3 = r ** 3
    r5 = r ** 5
    
    # 3. 磁偶极子磁场三分量（T）
    m_dot_r = m_x * r_x + m_y * r_y + m_z * r_z
    B_x = (config.mu0 / (4 * np.pi)) * (3 * m_dot_r * r_x / r5 - m_x / r3)
    B_y = (config.mu0 / (4 * np.pi)) * (3 * m_dot_r * r_y / r5 - m_y / r3)
    B_z = (config.mu0 / (4 * np.pi)) * (3 * m_dot_r * r_z / r5 - m_z / r3)
    
    # 4. 磁场投影 + 单位转换 + 强制转为float32
    T00_x = np.cos(config.FIXED_I_OBS) * np.cos(config.FIXED_A_OBS)
    T00_y = np.cos(config.FIXED_I_OBS) * np.sin(config.FIXED_A_OBS)
    T00_z = np.sin(config.FIXED_I_OBS)
    Delta_T_single = (B_x * T00_x + B_y * T00_y + B_z * T00_z) * 1e9
    return Delta_T_single.astype(np.float32)  # 强制指定类型

def generate_single_sample(config, X, Y):
    """
    生成单个样本：ΔT磁场图 + 固定101维标签
    修复类型不匹配问题
    """
    # 1. 固定磁源个数为3个
    n_sources = 3
    
    # 2. 初始化磁场为float32类型（核心修复点！）
    Delta_T_true = np.zeros_like(X, dtype=np.float32)  # 强制指定float32
    source_params = []  # 存储标签参数：[X0,Y0,Z0,R,M]
    
    for _ in range(n_sources):
        # 随机生成单个磁源的所有参数
        X0 = np.random.uniform(*config.param_range["X0"])
        Y0 = np.random.uniform(*config.param_range["Y0"])
        Z0 = np.random.uniform(*config.param_range["Z0"])
        R = np.random.uniform(*config.param_range["R"])
        M = np.random.uniform(*config.param_range["M"])
        A_m = np.random.uniform(*config.param_range["A_m"])
        I_m = np.random.uniform(*config.param_range["I_m"])
        
        # 计算单个磁源磁场并累加（类型一致）
        Delta_T_single = calc_magnetic_dipole_delta_T(
            config, X, Y, X0, Y0, Z0, R, M, A_m, I_m
        )
        Delta_T_true += Delta_T_single  # 现在都是float32，可正常相加

        # 保存磁源参数到标签列表
        source_params.append([X0, Y0, Z0, R, M])

    # 3. 添加高斯噪声（噪声也转为float32）
    noise = config.noise_level * np.random.randn(*Delta_T_true.shape).astype(np.float32)
    Delta_T_obs = Delta_T_true + noise
    
    # 4. 构造固定16维标签
    label_params = np.zeros(config.FIXED_SOURCES * 5, dtype=np.float32)
    for i in range(n_sources):
        start_idx = i * 5
        label_params[start_idx:start_idx+5] = source_params[i]
    full_label = np.hstack([np.array([n_sources], dtype=np.float32), label_params])
    
    return Delta_T_obs, full_label, n_sources, np.array(source_params)

# ====================== 3. 批量生成数据集 ======================
def generate_batch_dataset(config):
    # 固定随机种子
    np.random.seed(config.random_seed)
    
    # 生成观测网格（和Matlab一致的51×51）
    x_range = np.arange(config.x_start, config.x_end + config.x_step, config.x_step)
    y_range = np.arange(config.y_start, config.y_end + config.y_step, config.y_step)
    X, Y = np.meshgrid(x_range, y_range)
    grid_size = len(x_range)
    assert grid_size == 51, f"网格尺寸错误，应为51×51，当前为{grid_size}×{grid_size}"
    print(f"观测网格尺寸：{grid_size} × {grid_size}")
    print(f"中国大陆地磁观测角度：偏角{config.FIXED_A_OBS*180/np.pi:.1f}°，倾角{config.FIXED_I_OBS*180/np.pi:.1f}°")
    
    # 初始化数据矩阵（全部为float32）
    input_all = np.zeros((config.n_data, grid_size, grid_size), dtype=np.float32)
    label_dim = 1 + config.FIXED_SOURCES * 5  # 16维
    label_all = np.zeros((config.n_data, label_dim), dtype=np.float32)
    
    # 批量生成样本
    for data_idx in range(config.n_data):
        if (data_idx + 1) % 100 == 0:
            print(f"正在生成第 {data_idx+1}/{config.n_data} 组数据...")
        
        Delta_T_obs, full_label, n_sources, source_params = generate_single_sample(config, X, Y)
        input_all[data_idx] = Delta_T_obs
        label_all[data_idx] = full_label
        
        # 可视化第一组数据
        if data_idx == 0:
            plot_first_sample(config, X, Y, Delta_T_obs, source_params, n_sources)
    
    # 保存H5文件
    if os.path.exists(config.h5_save_path):
        os.remove(config.h5_save_path)
    with h5py.File(config.h5_save_path, "w") as f:
        f.create_dataset("input", data=input_all, dtype=np.float32, compression="gzip")
        f.create_dataset("label", data=label_all, dtype=np.float32, compression="gzip")
    
    print("\n[OK] 批量数据生成完成！")
    print(f"   H5文件路径：{config.h5_save_path}")
    print(f"   输入维度 input: {input_all.shape} → (样本数, 51, 51)")
    print(f"   标签维度 label: {label_all.shape} → (样本数, {label_dim})")

# ====================== 4. 可视化函数 ======================
def plot_first_sample(config, X, Y, Delta_T_obs, source_params, n_sources):
    """可视化第一组数据的带噪磁场 + 磁源位置"""
    plt.figure(figsize=(8, 6), facecolor="w")
    contour = plt.contourf(X, Y, Delta_T_obs, 50, cmap="jet", linestyles="None")
    plt.colorbar(contour, label="ΔT (nT)")
    plt.xlabel("X (m)", fontsize=12)
    plt.ylabel("Y (m)", fontsize=12)
    plt.title(f"第1组数据：{n_sources}个磁源的带噪磁场异常", fontsize=12)
    
    # 标记磁源位置（颜色区分半径大小）
    if len(source_params) > 0:
        X0_list = source_params[:, 0]
        Y0_list = source_params[:, 1]
        R_list = source_params[:, 3]
        scatter = plt.scatter(X0_list, Y0_list, s=R_list*2, c=R_list, cmap="Reds", 
                              marker="*", edgecolors="k", linewidth=2)
        plt.colorbar(scatter, label="磁源半径 (m)")
    plt.axis("equal")
    plt.xlim([config.x_start, config.x_end])
    plt.ylim([config.y_start, config.y_end])
    plt.tight_layout()
    plt.show()

# ====================== 5. 主函数 ======================
if __name__ == "__main__":
    config = MagConfig()
    generate_batch_dataset(config)