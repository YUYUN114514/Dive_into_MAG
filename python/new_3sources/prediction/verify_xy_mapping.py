"""
验证网格和标签的XY对应关系是否正确
"""
import numpy as np
import h5py
import os
import matplotlib.pyplot as plt

# 获取当前文件所在目录
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

# 加载数据
data_path = os.path.join(CURRENT_DIR, "3_15_test_16dim_10k.h5")
with h5py.File(data_path, "r") as f:
    test_input = f["input"][7]   # 取索引7的样本（之前误差大的那个）
    test_label = f["label"][7]

# 网格参数（和生成代码一致）
x_range = np.arange(-5000, 5000 + 200, 200)  # 51个点
y_range = np.arange(-5000, 5000 + 200, 200)  # 51个点
print(f"X范围: [{x_range[0]}, {x_range[-1]}], 共{len(x_range)}点")
print(f"Y范围: [{y_range[0]}, {y_range[-1]}], 共{len(y_range)}点")

# 提取真实磁源位置
true_params = test_label[1:].reshape(3, 5)  # [3, 5] - X0,Y0,Z0,R,M
true_xy = true_params[:, :2]  # [3, 2] - X0, Y0

print("\n真实磁源位置（从标签提取）:")
for i in range(3):
    print(f"  磁源{i+1}: X0={true_xy[i,0]:.2f}m, Y0={true_xy[i,1]:.2f}m")

# 分析磁场数据
print(f"\n磁场数据维度: {test_input.shape}")

# 找到磁场极值位置
max_val = np.max(test_input)
min_val = np.min(test_input)
max_idx = np.unravel_index(np.argmax(test_input), test_input.shape)
min_idx = np.unravel_index(np.argmin(test_input), test_input.shape)

print(f"磁场最大值: {max_val:.2f} nT, 位置索引: {max_idx}")
print(f"磁场最小值: {min_val:.2f} nT, 位置索引: {min_idx}")

# 关键问题：imshow的坐标映射
# imshow默认：array[i,j] 显示在 (j, i) 位置
# extent=[x_min, x_max, y_min, y_max]：水平轴是x，垂直轴是y
# 所以array的第一个维度对应y，第二个维度对应x

# 检查网格坐标对应关系
print("\n=== 关键验证：网格索引到物理坐标的映射 ===")
print(f"磁场最大值位置索引: i={max_idx[0]}, j={max_idx[1]}")
print(f"  如果 obs_data[i,j] 对应 Y=y_range[i], X=x_range[j]:")
print(f"    物理坐标: X={x_range[max_idx[1]]:.2f}m, Y={y_range[max_idx[0]]:.2f}m")
print(f"  如果 obs_data[i,j] 对应 X=x_range[i], Y=y_range[j]:")
print(f"    物理坐标: X={x_range[max_idx[0]]:.2f}m, Y={y_range[max_idx[1]]:.2f}m")

# 可视化对比
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# 方案1：原始数据 + extent
im1 = axes[0].imshow(test_input, extent=[-5000, 5000, -5000, 5000], 
                      origin='lower', cmap='jet')
axes[0].scatter(true_xy[:, 0], true_xy[:, 1], c='red', s=200, marker='*', 
                edgecolors='white', linewidth=2, label='真实磁源位置')
axes[0].set_title("方案1: obs_data (无转置)\nextent=[x_min,x_max,y_min,y_max]", fontsize=12)
axes[0].set_xlabel("X (m)")
axes[0].set_ylabel("Y (m)")
axes[0].legend()
plt.colorbar(im1, ax=axes[0], label='ΔT (nT)')

# 方案2：转置数据 + extent（predict.py当前使用的方式）
im2 = axes[1].imshow(test_input.T, extent=[-5000, 5000, -5000, 5000], 
                      origin='lower', cmap='jet')
axes[1].scatter(true_xy[:, 0], true_xy[:, 1], c='red', s=200, marker='*', 
                edgecolors='white', linewidth=2, label='真实磁源位置')
axes[1].set_title("方案2: obs_data.T (转置)\nextent=[x_min,x_max,y_min,y_max]\n[当前predict.py方式]", fontsize=12)
axes[1].set_xlabel("X (m)")
axes[1].set_ylabel("Y (m)")
axes[1].legend()
plt.colorbar(im2, ax=axes[1], label='ΔT (nT)')

# 方案3：原始数据，交换extent
im3 = axes[2].imshow(test_input, extent=[-5000, 5000, -5000, 5000], 
                      origin='lower', cmap='jet', aspect='auto')
# 交换XY坐标画磁源位置
axes[2].scatter(true_xy[:, 1], true_xy[:, 0], c='lime', s=200, marker='s', 
                edgecolors='white', linewidth=2, label='交换XY后的磁源位置')
axes[2].set_title("方案3: obs_data (无转置)\n但磁源位置交换XY", fontsize=12)
axes[2].set_xlabel("X (m)")
axes[2].set_ylabel("Y (m)")
axes[2].legend()
plt.colorbar(im3, ax=axes[2], label='ΔT (nT)')

plt.tight_layout()
save_path = os.path.join(CURRENT_DIR, "verify_xy_mapping.png")
plt.savefig(save_path, dpi=150, bbox_inches='tight')
print(f"\n[OK] 对比图已保存: {save_path}")

# 分析哪个方案正确
print("\n=== 分析结果 ===")
print("观察磁场峰值位置与磁源位置的关系:")
print("- 如果方案1中磁源位置与磁场峰值对齐：说明XY对应正确")
print("- 如果方案2中磁源位置与磁场峰值对齐：说明需要转置数据")
print("- 如果方案3中交换后的位置与磁场峰值对齐：说明XY标签反了")

plt.show()
