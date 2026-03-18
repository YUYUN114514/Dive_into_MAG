import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
import numpy as np
import h5py
import os
from sklearn.model_selection import train_test_split
from scipy.optimize import linear_sum_assignment
import warnings
warnings.filterwarnings("ignore")

# ====================== 1. 配置类 ======================
class Config:
    h5_path = "3_15_test_16dim.h5"
    save_dir = "trained_models"
    model_name = "mag_3sources_xy_attention.pth"

    # 训练参数
    epochs = 100
    batch_size = 64
    lr = 3e-4
    weight_decay = 5e-4
    grad_clip_norm = 0.5

    fixed_source_num = 3
    train_param_dim = 2
    source_param_dim = 5
    output_dim = fixed_source_num * train_param_dim  # 3×2=6维
    label_total_dim = 1 + fixed_source_num * source_param_dim  # 1+3×5=16维

    use_amp = True

    # 学习率调度
    warmup_epochs = 5
    lr_decay_start = 30
    lr_decay_step = 20
    lr_decay_gamma = 0.7

    # x、y物理范围
    PARAM_MIN = np.array([-5000.0, -5000.0])
    PARAM_MAX = np.array([5000.0, 5000.0])

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"[INFO] 设备: {device} | 混合精度: {Config.use_amp}")
config = Config()
os.makedirs(config.save_dir, exist_ok=True)
scaler = GradScaler() if config.use_amp and device.type == "cuda" else None

# ====================== 2. 匈牙利匹配 ======================
def match_unordered_sources(pred_params, true_params):
    """
    使用匈牙利算法匹配预测和真实的磁源
    pred_params: [B, 3, 2] 预测的x、y
    true_params: [B, 3, 2] 真实的x、y
    """
    B, N, _ = pred_params.shape
    matched_pred = torch.zeros_like(pred_params)
    for i in range(B):
        pred_i = pred_params[i]
        true_i = true_params[i]
        distance_matrix = torch.norm(pred_i[:, None, :] - true_i[None, :, :], dim=-1)
        row_ind, col_ind = linear_sum_assignment(distance_matrix.detach().cpu().numpy())
        matched_pred[i] = pred_i[row_ind]
    return matched_pred

# ====================== 3. 损失函数 ======================
def compute_loss(pred_xy, label):
    """
    只计算x、y坐标的MSE损失
    pred_xy: [B, 6] 预测的x、y坐标（已经成对）
    label: [B, 16] 完整标签
    """
    B = pred_xy.shape[0]

    # 从16维标签中提取真实的x、y坐标
    label_xy = label.reshape(B, config.fixed_source_num, config.source_param_dim)
    label_xy = label_xy[:, :, :2]  # [B, 3, 2]

    # 将预测reshape为[B, 3, 2]
    pred_xy_reshaped = pred_xy.reshape(B, config.fixed_source_num, 2)

    # 匹配预测和真实的磁源顺序
    pred_matched = match_unordered_sources(pred_xy_reshaped, label_xy)

    # 计算MSE损失
    loss = nn.MSELoss()(pred_matched, label_xy)

    # 计算平均坐标误差
    coord_error = torch.sqrt(torch.mean(torch.sum((pred_matched - label_xy)**2, dim=-1)))

    return loss, coord_error

# ====================== 4. 注意力机制磁源反演网络（方案1） ======================
class AttentionMagSourceNet(nn.Module):
    """
    使用注意力机制让x和y在模型内部配对
    """
    def __init__(self, fixed_source_num, train_param_dim):
        super().__init__()

        # CNN特征提取
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.1),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.1),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1)  # → (128, 1, 1)
        )

        # 磁源查询嵌入（为每个磁源生成查询向量）
        self.source_queries = nn.Parameter(torch.randn(1, fixed_source_num, 128))

        # 跨注意力层：让每个磁源查询与特征图交互
        self.cross_attention = nn.MultiheadAttention(embed_dim=128, num_heads=4, batch_first=True)

        # 坐标预测头
        self.coord_predictor = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, train_param_dim)  # 输出x、y
        )

    def forward(self, x):
        B = x.shape[0]

        # CNN特征提取
        features = self.encoder(x)  # [B, 128, 1, 1]
        features = features.flatten(1)  # [B, 128]
        features = features.unsqueeze(1).repeat(1, config.fixed_source_num, 1)  # [B, 3, 128]

        # 磁源查询（广播到batch）
        queries = self.source_queries.repeat(B, 1, 1)  # [B, 3, 128]

        # 跨注意力：查询关注特征
        attn_output, attn_weights = self.cross_attention(
            query=queries,  # [B, 3, 128]
            key=features,   # [B, 3, 128]
            value=features   # [B, 3, 128]
        )  # attn_output: [B, 3, 128]

        # 预测每个磁源的x、y坐标
        coords = self.coord_predictor(attn_output)  # [B, 3, 2]

        return coords.reshape(B, -1)  # [B, 6]

# ====================== 5. 学习率调度器 ======================
def get_lr_scheduler(optimizer, config):
    def lr_lambda(epoch):
        if epoch < config.warmup_epochs:
            return (epoch + 1) / config.warmup_epochs
        elif epoch < config.lr_decay_start:
            return 1.0
        else:
            decay_times = (epoch - config.lr_decay_start) // config.lr_decay_step
            return config.lr_decay_gamma ** decay_times
    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

# ====================== 6. 数据加载 ======================
def load_data(config):
    print(f"[INFO] 加载数据: {config.h5_path}")
    with h5py.File(config.h5_path, "r") as f:
        input_data = f["input"][:]
        label_data = f["label"][:]

    input_data = torch.tensor(input_data, dtype=torch.float32)
    label_data = torch.tensor(label_data, dtype=torch.float32)

    train_input, val_input, train_label, val_label = train_test_split(
        input_data, label_data, test_size=0.2, random_state=42
    )

    print(f"[INFO] 训练集: {train_input.shape}, 验证集: {val_input.shape}")

    return train_input, val_input, train_label, val_label

# ====================== 7. 训练循环 ======================
def train_one_epoch(model, train_loader, optimizer, scaler, config):
    model.train()
    total_loss = 0.0
    total_coord_error = 0.0

    for batch_idx, (x_batch, y_batch) in enumerate(train_loader):
        x_batch = x_batch.to(device).unsqueeze(1)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()

        if config.use_amp and scaler is not None:
            with autocast():
                pred = model(x_batch)
                loss, coord_error = compute_loss(pred, y_batch)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            pred = model(x_batch)
            loss, coord_error = compute_loss(pred, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)
            optimizer.step()

        total_loss += loss.item()
        total_coord_error += coord_error.item()

        if (batch_idx + 1) % 10 == 0:
            print(f"  Batch {batch_idx+1}/{len(train_loader)}, Loss: {loss.item():.4f}, CoordError: {coord_error.item():.2f}m")

    avg_loss = total_loss / len(train_loader)
    avg_coord_error = total_coord_error / len(train_loader)

    return avg_loss, avg_coord_error

def validate(model, val_loader, config):
    model.eval()
    total_loss = 0.0
    total_coord_error = 0.0

    with torch.no_grad():
        for x_batch, y_batch in val_loader:
            x_batch = x_batch.to(device).unsqueeze(1)
            y_batch = y_batch.to(device)

            pred = model(x_batch)
            loss, coord_error = compute_loss(pred, y_batch)

            total_loss += loss.item()
            total_coord_error += coord_error.item()

    avg_loss = total_loss / len(val_loader)
    avg_coord_error = total_coord_error / len(val_loader)

    return avg_loss, avg_coord_error

# ====================== 8. 主训练函数 ======================
def main():
    train_input, val_input, train_label, val_label = load_data(config)

    train_dataset = torch.utils.data.TensorDataset(train_input, train_label)
    val_dataset = torch.utils.data.TensorDataset(val_input, val_label)

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=config.batch_size, shuffle=True, num_workers=0
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=config.batch_size, shuffle=False, num_workers=0
    )

    model = AttentionMagSourceNet(config.fixed_source_num, config.train_param_dim).to(device)
    print(f"[INFO] 模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = get_lr_scheduler(optimizer, config)

    best_val_loss = float('inf')
    print("\n[INFO] 开始训练...（方案1：内部匹配+注意力机制）")
    print("="*80)

    for epoch in range(config.epochs):
        print(f"\nEpoch {epoch+1}/{config.epochs}")
        print(f"学习率: {optimizer.param_groups[0]['lr']:.6f}")

        train_loss, train_coord_error = train_one_epoch(model, train_loader, optimizer, scaler, config)
        val_loss, val_coord_error = validate(model, val_loader, config)

        scheduler.step()

        print(f"训练 - Loss: {train_loss:.4f}, 坐标误差: {train_coord_error:.2f}m")
        print(f"验证 - Loss: {val_loss:.4f}, 坐标误差: {val_coord_error:.2f}m")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_path = os.path.join(config.save_dir, config.model_name)
            torch.save(model.state_dict(), save_path)
            print(f"✓ 保存最佳模型: {save_path}")

    print("\n" + "="*80)
    print(f"[INFO] 训练完成！最佳验证损失: {best_val_loss:.4f}")

if __name__ == "__main__":
    main()
