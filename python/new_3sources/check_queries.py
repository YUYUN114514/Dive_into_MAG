import torch
import numpy as np
import os

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(CURRENT_DIR, "trained_models", "mag_3sources_xy_sorted.pth")

import sys
sys.path.insert(0, CURRENT_DIR)
from train_3sources_xy_sorted import AttentionMagSourceNet

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 创建模型并加载权重
model = AttentionMagSourceNet(3, 2).to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

# 检查查询向量
print("="*80)
print("查询向量分析")
print("="*80)
print(f"\n查询向量 shape: {model.source_queries.shape}")
print(f"查询向量值:\n{model.source_queries}")

# 计算查询向量之间的相似度
queries = model.source_queries[0]  # [3, 128]
similarity = torch.nn.functional.cosine_similarity(
    queries.unsqueeze(1), queries.unsqueeze(0), dim=-1
)

print(f"\n查询向量相似度矩阵:")
print(similarity)

print(f"\n问题分析:")
for i in range(3):
    for j in range(i+1, 3):
        if similarity[i, j] > 0.99:
            print(f"  查询{i}和查询{j}几乎完全相同！")
        elif similarity[i, j] > 0.9:
            print(f"  查询{i}和查询{j}非常相似！")

# 测试注意力输出
test_input = torch.randn(1, 1, 51, 51).to(device)
with torch.no_grad():
    features = model.encoder(test_input)
    features = features.flatten(1).unsqueeze(1).repeat(1, 3, 1)

    queries_batch = model.source_queries.repeat(1, 1, 1)

    attn_output, attn_weights = model.cross_attention(
        query=queries_batch,
        key=features,
        value=features
    )

print(f"\n注意力输出 shape: {attn_output.shape}")
print(f"注意力输出差异:")
for i in range(3):
    diff = torch.norm(attn_output[0, i] - attn_output[0, 0])
    print(f"  查询{i}与查询0的差异: {diff.item():.6f}")

print("\n" + "="*80)
