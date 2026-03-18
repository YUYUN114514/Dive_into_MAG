import numpy as np
import sys
sys.path.insert(0, "d:/project/python_dive_into_mag/mag_deep_learning/new_3sources")

from predict import predict_single

# 加载你的磁异常数据
input_data = np.random.randn(51, 51)  # 替换为你的真实数据

# 预测
pred_coords = predict_single(input_data)

# 输出结果
print("预测的磁源坐标:")
for i, (x, y) in enumerate(pred_coords):
    print(f"  磁源{i+1}: X = {x:.2f} m, Y = {y:.2f} m")
