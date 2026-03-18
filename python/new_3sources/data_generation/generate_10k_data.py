import numpy as np
import h5py
import os
import matplotlib.pyplot as plt

# ====================== 1. 全局参数配置 ======================
class MagConfig:
    # 批量生成设置
    n_data = 10000                 # 增加到10000组
    h5_save_path = '3_15_test_16dim_10k.h5' # 输出H5文件路径

    # 核心：固定3个磁源
    FIXED_SOURCES = 3  # 标签维度 = 1 + 3×5 = 16 维

    # 观测网格设置
    x_start = -5000
    x_end = 5000
    x_step = 200
    y_start = -5000
    y_end = 5000
    y_step = 200
    Z_obs = 200  # 观测高度(m)

    # 磁源核心参数范围
    param_range = {
        "X0": [-5000, 5000],
        "Y0": [-5000, 5000],
        "Z0": [-2000, -500],
        "R": [100, 200],
        "M": [100, 200],
        "A_m": [0, np.pi/2],
        "I_m": [0, np.pi/2]
    }

    # 中国大陆地磁观测角度
    FIXED_A_OBS = 2 * np.pi / 180
    FIXED_I_OBS = 50 * np.pi / 180

    # 噪声设置
    noise_level = 5
    random_seed = 666

    # 物理常数
    mu0 = 4 * np.pi * 1e-7

# ====================== 2. 核心物理计算函数 ======================
def calc_magnetic_dipole_delta_T(config, X, Y, X0, Y0, Z0, R, M, A_m, I_m):
    """计算单个磁偶极子的总磁场异常ΔT"""
    m_mag = (4/3) * np.pi * (R ** 3) * M
    m_x = m_mag * np.cos(I_m) * np.cos(A_m)
    m_y = m_mag * np.cos(I_m) * np.sin(A_m)
    m_z = m_mag * np.sin(I_m)

    r_x = X - X0
    r_y = Y - Y0
    r_z = config.Z_obs - Z0
    r = np.sqrt(r_x ** 2 + r_y ** 2 + r_z ** 2) + 1e-6
    r3 = r ** 3
    r5 = r ** 5

    m_dot_r = m_x * r_x + m_y * r_y + m_z * r_z
    B_x = (config.mu0 / (4 * np.pi)) * (3 * m_dot_r * r_x / r5 - m_x / r3)
    B_y = (config.mu0 / (4 * np.pi)) * (3 * m_dot_r * r_y / r5 - m_y / r3)
    B_z = (config.mu0 / (4 * np.pi)) * (3 * m_dot_r * r_z / r5 - m_z / r3)

    T00_x = np.cos(config.FIXED_I_OBS) * np.cos(config.FIXED_A_OBS)
    T00_y = np.cos(config.FIXED_I_OBS) * np.sin(config.FIXED_A_OBS)
    T00_z = np.sin(config.FIXED_I_OBS)
    Delta_T_single = (B_x * T00_x + B_y * T00_y + B_z * T00_z) * 1e9
    return Delta_T_single.astype(np.float32)

def generate_single_sample(config, X, Y):
    """生成单个样本"""
    n_sources = 3

    Delta_T_true = np.zeros_like(X, dtype=np.float32)
    source_params = []

    for _ in range(n_sources):
        X0 = np.random.uniform(*config.param_range["X0"])
        Y0 = np.random.uniform(*config.param_range["Y0"])
        Z0 = np.random.uniform(*config.param_range["Z0"])
        R = np.random.uniform(*config.param_range["R"])
        M = np.random.uniform(*config.param_range["M"])
        A_m = np.random.uniform(*config.param_range["A_m"])
        I_m = np.random.uniform(*config.param_range["I_m"])

        Delta_T_single = calc_magnetic_dipole_delta_T(
            config, X, Y, X0, Y0, Z0, R, M, A_m, I_m
        )
        Delta_T_true += Delta_T_single

        source_params.append([X0, Y0, Z0, R, M])

    # 添加高斯噪声
    noise = config.noise_level * np.random.randn(*Delta_T_true.shape).astype(np.float32)
    Delta_T_obs = Delta_T_true + noise

    # 构造16维标签
    label_params = np.zeros(config.FIXED_SOURCES * 5, dtype=np.float32)
    for i in range(n_sources):
        start_idx = i * 5
        label_params[start_idx:start_idx+5] = source_params[i]
    full_label = np.hstack([np.array([n_sources], dtype=np.float32), label_params])

    return Delta_T_obs, full_label, n_sources, np.array(source_params)

# ====================== 3. 批量生成数据集 ======================
def generate_batch_dataset(config):
    np.random.seed(config.random_seed)

    x_range = np.arange(config.x_start, config.x_end + config.x_step, config.x_step)
    y_range = np.arange(config.y_start, config.y_end + config.y_step, config.y_step)
    X, Y = np.meshgrid(x_range, y_range)
    grid_size = len(x_range)

    input_all = np.zeros((config.n_data, grid_size, grid_size), dtype=np.float32)
    label_dim = 1 + config.FIXED_SOURCES * 5  # 16维
    label_all = np.zeros((config.n_data, label_dim), dtype=np.float32)

    for data_idx in range(config.n_data):
        if (data_idx + 1) % 1000 == 0:
            print(f"正在生成第 {data_idx+1}/{config.n_data} 组数据...")

        Delta_T_obs, full_label, n_sources, source_params = generate_single_sample(config, X, Y)
        input_all[data_idx] = Delta_T_obs
        label_all[data_idx] = full_label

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

# ====================== 主函数 ======================
if __name__ == "__main__":
    config = MagConfig()
    generate_batch_dataset(config)
