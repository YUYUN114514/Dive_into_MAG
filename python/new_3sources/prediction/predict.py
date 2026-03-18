import torch
import numpy as np
import h5py
import os
import matplotlib.pyplot as plt

# 获取当前文件所在目录
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

# ====================== 1. 配置 ======================
class PredictConfig:
    model_path = os.path.join(CURRENT_DIR, "trained_models", "mag_3sources_xy_optimized_fast.pth")
    data_path = os.path.join(CURRENT_DIR, "3_15_test_16dim_10k.h5")

    fixed_source_num = 3
    train_param_dim = 2
    sort_by = 'x_ascend'

    # 可视化设置
    x_min, x_max = -5000, 5000
    y_min, y_max = -5000, 5000

config = PredictConfig()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] 使用设备: {device}")

# ====================== 2. 加载模型 ======================
print("\n" + "="*80)
print("加载模型")
print("="*80)

import sys
sys.path.insert(0, CURRENT_DIR)
from train_3sources_xy_optimized_fast import OptimizedMagSourceNet, sort_coords

model = OptimizedMagSourceNet(config.fixed_source_num, config.train_param_dim).to(device)
model.load_state_dict(torch.load(config.model_path, map_location=device))
model.eval()

print(f"[OK] 模型加载完成: {config.model_path}")

# ====================== 3. 排序函数 ======================
def sort_coords_np(coords, sort_by='x_ascend'):
    """
    NumPy版本的排序函数
    coords: [N, 2] 磁源坐标
    """
    if sort_by == 'x_ascend':
        indices = np.argsort(coords[:, 0])
    elif sort_by == 'x_descend':
        indices = np.argsort(coords[:, 0])[::-1]
    elif sort_by == 'y_ascend':
        indices = np.argsort(coords[:, 1])
    elif sort_by == 'y_descend':
        indices = np.argsort(coords[:, 1])[::-1]
    else:
        raise ValueError(f"Unknown sort_by: {sort_by}")

    return coords[indices]

# ====================== 4. 预测函数 ======================
def predict_single_sample(model, obs_data, config):
    """
    对单个样本进行预测
    obs_data: [51, 51] 磁异常数据
    返回: 预测的磁源坐标 [3, 2]
    """
    # 转换为tensor并添加batch和channel维度
    obs_tensor = torch.tensor(obs_data, dtype=torch.float32).to(device)
    obs_tensor = obs_tensor.unsqueeze(0).unsqueeze(0)  # [1, 1, 51, 51]

    # 预测
    with torch.no_grad():
        pred = model(obs_tensor)

    # 转换为numpy并reshape
    pred_coords = pred.cpu().numpy().reshape(config.fixed_source_num, 2)

    # 排序
    pred_sorted = sort_coords_np(pred_coords, config.sort_by)

    return pred_sorted

# ====================== 5. 可视化函数 ======================
def visualize_prediction(obs_data, pred_coords, true_coords, save_path=None):
    """
    可视化预测结果
    obs_data: [51, 51] 磁异常数据
    pred_coords: [3, 2] 预测坐标
    true_coords: [3, 2] 真实坐标（可选）
    """
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))

    # 1. 原始磁异常
    x_range = np.linspace(config.x_min, config.x_max, 51)
    y_range = np.linspace(config.y_min, config.y_max, 51)
    im1 = ax1.imshow(obs_data, extent=[config.x_min, config.x_max, config.y_min, config.y_max],
                     origin="lower", cmap="jet", aspect='auto')
    ax1.set_title("原始磁异常数据", fontsize=14, fontweight='bold')
    ax1.set_xlabel("X (m)", fontsize=12)
    ax1.set_ylabel("Y (m)", fontsize=12)
    plt.colorbar(im1, ax=ax1, label="ΔT (nT)")

    # 2. 预测坐标
    im2 = ax2.imshow(obs_data, extent=[config.x_min, config.x_max, config.y_min, config.y_max],
                     origin="lower", cmap="jet", alpha=0.7, aspect='auto')
    ax2.scatter(pred_coords[:, 0], pred_coords[:, 1], c="red", s=200, marker="o",
               edgecolors="white", linewidth=3, label="预测坐标", zorder=10)

    # 标注磁源编号
    for i, (x, y) in enumerate(pred_coords):
        ax2.text(x+200, y+200, f"Pred{i+1}", c="white", fontsize=12,
                 bbox=dict(boxstyle="round", facecolor="red", alpha=0.8),
                 fontweight='bold')

    ax2.set_title("预测磁源位置", fontsize=14, fontweight='bold')
    ax2.set_xlabel("X (m)", fontsize=12)
    ax2.set_ylabel("Y (m)", fontsize=12)
    ax2.legend(loc='upper right', fontsize=11)
    plt.colorbar(im2, ax=ax2, label="ΔT (nT)")

    # 3. 对比图（如果有真实坐标）
    if true_coords is not None:
        im3 = ax3.imshow(obs_data, extent=[config.x_min, config.x_max, config.y_min, config.y_max],
                         origin="lower", cmap="jet", alpha=0.7, aspect='auto')

        # 绘制真实坐标
        ax3.scatter(true_coords[:, 0], true_coords[:, 1], c="green", s=200,
                   marker="s", edgecolors="white", linewidth=3,
                   label="真实坐标", zorder=10)

        # 绘制预测坐标
        ax3.scatter(pred_coords[:, 0], pred_coords[:, 1], c="red", s=200,
                   marker="o", edgecolors="white", linewidth=3,
                   label="预测坐标", zorder=10)

        # 绘制连接线
        for i, (pred, true) in enumerate(zip(pred_coords, true_coords)):
            ax3.plot([pred[0], true[0]], [pred[1], true[1]], "k--",
                     linewidth=2, alpha=0.7)
            # 计算误差
            error = np.sqrt(np.sum((pred - true)**2))
            mid_x = (pred[0] + true[0]) / 2
            mid_y = (pred[1] + true[1]) / 2
            ax3.text(mid_x, mid_y, f"{error:.0f}m", c="white",
                     bbox=dict(boxstyle="round", facecolor="black", alpha=0.7),
                     fontsize=10, ha='center')

        ax3.set_title("预测 vs 真实对比", fontsize=14, fontweight='bold')
        ax3.set_xlabel("X (m)", fontsize=12)
        ax3.set_ylabel("Y (m)", fontsize=12)
        ax3.legend(loc='upper right', fontsize=11)
        plt.colorbar(im3, ax=ax3, label="ΔT (nT)")

        # 4. 误差分析
        errors = np.sqrt(np.sum((pred_coords - true_coords)**2, axis=1))
        avg_error = np.mean(errors)

        x_pos = np.arange(1, 4)
        ax4.bar(x_pos - 0.2, errors, 0.4, color="red", label="各磁源误差")
        ax4.axhline(y=avg_error, color="blue", linestyle="--", linewidth=2, label=f"平均误差: {avg_error:.2f}m")
        ax4.set_title("磁源坐标误差", fontsize=14, fontweight='bold')
        ax4.set_xlabel("磁源编号", fontsize=12)
        ax4.set_ylabel("误差 (m)", fontsize=12)
        ax4.set_xticks(x_pos)
        ax4.set_xticklabels([f"磁源{i}" for i in range(1, 4)])
        ax4.legend(fontsize=11)
        ax4.grid(alpha=0.3, axis='y')

        # 在柱子上标注数值
        for i, (x, error) in enumerate(zip(x_pos, errors)):
            ax4.text(x, error + 20, f"{error:.0f}m", ha='center', va='bottom', fontsize=10)

    else:
        # 如果没有真实坐标，显示其他信息
        ax3.axis('off')
        ax3.text(0.5, 0.5, "无真实坐标数据\n无法进行对比分析",
                ha='center', va='center', fontsize=16, style='italic')

        # 显示预测坐标详情
        ax4.axis('off')
        ax4.text(0.5, 0.8, "预测磁源坐标", ha='center', fontsize=16, fontweight='bold')
        y_pos = 0.6
        for i, (x, y) in enumerate(pred_coords):
            ax4.text(0.3, y_pos, f"磁源{i+1}: X = {x:.2f}m, Y = {y:.2f}m",
                    ha='center', va='center', fontsize=12)
            y_pos -= 0.1

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches='tight')
        print(f"[OK] 可视化图已保存: {save_path}")

    plt.show()

# ====================== 6. 批量预测 ======================
def batch_predict(model, obs_data_list, config):
    """
    批量预测
    obs_data_list: list of [51, 51]
    返回: list of [3, 2]
    """
    pred_list = []

    for i, obs_data in enumerate(obs_data_list):
        print(f"\n预测样本 {i+1}/{len(obs_data_list)}...")
        pred_coords = predict_single_sample(model, obs_data, config)
        pred_list.append(pred_coords)

    return pred_list

# ====================== 7. 主预测函数 ======================
def main():
    print("\n" + "="*80)
    print("磁源坐标预测")
    print("="*80)

    # 从数据集加载测试样本
    print(f"\n[INFO] 从数据集加载测试数据: {config.data_path}")
    with h5py.File(config.data_path, "r") as f:
        total_samples = f["input"].shape[0]

        # 随机选择样本进行测试（而不是只取最后10个）
        np.random.seed(123)  # 固定随机种子保证可复现
        test_indices = np.random.choice(total_samples, size=10, replace=False)
        test_indices = np.sort(test_indices)  # 排序便于查看

        print(f"[INFO] 数据集总样本数: {total_samples}")
        print(f"[INFO] 随机选择的测试样本索引: {test_indices}")

        test_input = f["input"][test_indices]
        test_label = f["label"][test_indices]

    print(f"[INFO] 加载了 {len(test_input)} 个测试样本")

    # 批量预测
    print("\n" + "="*80)
    print("开始批量预测")
    print("="*80)

    pred_list = batch_predict(model, test_input, config)

    # 分析结果
    print("\n" + "="*80)
    print("预测结果汇总")
    print("="*80)

    total_errors = []

    for i in range(min(5, len(test_input))):  # 只显示前5个
        obs_data = test_input[i]
        pred_coords = pred_list[i]
        true_coords = test_label[i, 1:].reshape(3, 5)[:, :2]  # 提取真实坐标

        print(f"\n样本 {i+1} (数据集索引{test_indices[i]}):")
        print(f"  预测坐标 (X, Y):")
        for j, (x, y) in enumerate(pred_coords):
            print(f"    磁源{j+1}: ({x:8.2f}, {y:8.2f}) m")

        print(f"  真实坐标 (X, Y):")
        for j, (x, y) in enumerate(true_coords):
            print(f"    磁源{j+1}: ({x:8.2f}, {y:8.2f}) m")

        # 计算误差（都按X排序后）
        true_sorted = sort_coords_np(true_coords, config.sort_by)

        errors = np.sqrt(np.sum((pred_coords - true_sorted)**2, axis=1))
        avg_error = np.mean(errors)
        total_errors.extend(errors)

        print(f"  各磁源误差: {errors}")
        print(f"  平均误差: {avg_error:.2f} m")

        # 可视化前3个样本
        if i < 3:
            save_path = os.path.join(CURRENT_DIR, f"prediction_sample_idx{test_indices[i]}.png")
            visualize_prediction(obs_data, pred_coords, true_sorted, save_path)

    # 总体统计
    print("\n" + "="*80)
    print("总体统计")
    print("="*80)
    print(f"总样本数: {len(test_input)}")
    print(f"平均误差: {np.mean(total_errors):.2f} m")
    print(f"误差范围: [{np.min(total_errors):.2f}, {np.max(total_errors):.2f}] m")
    print(f"误差标准差: {np.std(total_errors):.2f} m")

    # 保存预测结果
    output_path = os.path.join(CURRENT_DIR, "prediction_results.npz")
    np.savez(output_path,
             test_indices=test_indices,
             pred_coords=np.array(pred_list),
             test_input=test_input,
             test_label=test_label)
    print(f"\n[OK] 预测结果已保存: {output_path}")

    print("\n" + "="*80)
    print("[INFO] 预测完成！")
    print("="*80)

# ====================== 8. 单样本预测接口（供外部调用） ======================
def predict_single(input_data):
    """
    对单个磁异常数据进行预测的接口函数

    参数:
        input_data: numpy array [51, 51] - 磁异常数据

    返回:
        pred_coords: numpy array [3, 2] - 预测的3个磁源坐标 (X, Y)
    """
    pred_coords = predict_single_sample(model, input_data, config)
    return pred_coords

if __name__ == "__main__":
    main()
