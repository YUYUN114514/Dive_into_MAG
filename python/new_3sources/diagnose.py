import torch
import numpy as np
import h5py
import os

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(CURRENT_DIR, "trained_models", "mag_3sources_xy_sorted.pth")
data_path = os.path.join(CURRENT_DIR, "3_15_test_16dim.h5")

# 加载训练好的模型
import sys
sys.path.insert(0, CURRENT_DIR)
from train_3sources_xy_sorted import AttentionMagSourceNet, Config, sort_coords

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 创建模型并加载权重
model = AttentionMagSourceNet(3, 2).to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

# 加载测试数据
with h5py.File(data_path, "r") as f:
    test_data = f["input"][-10:]
    test_label = f["label"][-10:]

test_data = torch.tensor(test_data, dtype=torch.float32)
test_label = torch.tensor(test_label, dtype=torch.float32)

# 预测
with torch.no_grad():
    test_input = test_data.to(device).unsqueeze(1)
    pred = model(test_input).cpu().numpy()

# 分析预测结果
print("="*80)
print("模型预测结果分析")
print("="*80)

for i in range(5):  # 只看前5个样本
    print(f"\n样本 {i+1}:")
    print(f"预测坐标: {pred[i].reshape(3, 2)}")

    # 提取真实坐标（跳过第一个"个数"）
    label_params = test_label[i, 1:].reshape(3, 5).numpy()
    true_xy = label_params[:, :2]
    print(f"真实坐标: {true_xy}")

    # 对预测和真实都排序
    pred_sorted = sort_coords(torch.tensor(pred[i]).reshape(1, 3, 2), 'x_ascend')[0].numpy()
    true_sorted = sort_coords(torch.tensor(true_xy).reshape(1, 3, 2), 'x_ascend')[0].numpy()

    print(f"预测(排序): {pred_sorted}")
    print(f"真实(排序): {true_sorted}")

    # 计算误差
    error = np.sqrt(np.sum((pred_sorted - true_sorted)**2, axis=1))
    print(f"坐标误差: {error}")
    print(f"平均误差: {np.mean(error):.2f}m")

print("\n" + "="*80)
