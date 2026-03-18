import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
import numpy as np
import h5py
import os
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings("ignore")

# 获取当前文件所在目录
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

# ====================== 1. 配置类 ======================
class Config:
    h5_path = os.path.join(os.path.dirname(CURRENT_DIR), "data_generation", "3_15_test_16dim_10k.h5")
    save_dir = os.path.join(CURRENT_DIR, "trained_models")
    model_name = "mag_3sources_xy_optimized_fast.pth"

    # 训练参数
    epochs = 200
    batch_size = 128
    lr = 2e-4
    weight_decay = 1e-4
    grad_clip_norm = 1.0

    fixed_source_num = 3
    train_param_dim = 2
    source_param_dim = 5
    output_dim = fixed_source_num * train_param_dim
    label_total_dim = 1 + fixed_source_num * source_param_dim

    use_amp = True

    # 学习率调度
    warmup_epochs = 10
    lr_decay_start = 50
    lr_decay_step = 30
    lr_decay_gamma = 0.5

    # 排序方式
    sort_by = 'x_ascend'

    # x、y物理范围
    PARAM_MIN = np.array([-5000.0, -5000.0])
    PARAM_MAX = np.array([5000.0, 5000.0])

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"[INFO] 设备: {device} | 混合精度: {Config.use_amp}")
config = Config()
os.makedirs(config.save_dir, exist_ok=True)
scaler = GradScaler() if config.use_amp and device.type == "cuda" else None

print(f"[INFO] 排序方式: {config.sort_by}")
print(f"[INFO] 训练配置: {config.epochs} epochs, batch_size={config.batch_size}, lr={config.lr}")
print(f"[INFO] 优化：移除正演损失，使用纯MSE训练")

# ====================== 2. ResNet块 ======================
class ResidualBlock(nn.Module):
    """ResNet风格的残差块"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Sequential()
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1),
                nn.BatchNorm2d(out_channels)
            )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        residual = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        out = self.relu(out)
        return out

# ====================== 3. 排序函数 ======================
def sort_coords(coords, sort_by='x_ascend'):
    """对磁源坐标进行排序"""
    B, N, _ = coords.shape

    if sort_by == 'x_ascend':
        indices = torch.argsort(coords[:, :, 0], dim=1)
    elif sort_by == 'x_descend':
        indices = torch.argsort(coords[:, :, 0], dim=1, descending=True)
    elif sort_by == 'y_ascend':
        indices = torch.argsort(coords[:, :, 1], dim=1)
    elif sort_by == 'y_descend':
        indices = torch.argsort(coords[:, :, 1], dim=1, descending=True)
    else:
        raise ValueError(f"Unknown sort_by: {sort_by}")

    sorted_coords = torch.zeros_like(coords)
    for b in range(B):
        sorted_coords[b] = coords[b, indices[b]]

    return sorted_coords

# ====================== 4. 纯MSE损失（快速版本） ======================
def compute_loss(pred_xy, label, config):
    """
    计算MSE损失（移除正演损失，速度更快）
    pred_xy: [B, 6] 预测的x、y坐标
    label: [B, 16] 完整标签
    """
    B = pred_xy.shape[0]

    # 提取标签
    label_params = label[:, 1:]  # [B, 15]
    label_xy = label_params.reshape(B, config.fixed_source_num, config.source_param_dim)
    true_xy = label_xy[:, :, :2]  # [B, 3, 2]

    # Reshape预测
    pred_xy_reshaped = pred_xy.reshape(B, config.fixed_source_num, 2)

    # 排序
    pred_sorted = sort_coords(pred_xy_reshaped, config.sort_by)
    true_sorted = sort_coords(true_xy, config.sort_by)

    # MSE损失
    mse_loss = nn.MSELoss()(pred_sorted, true_sorted)

    # 计算坐标误差
    coord_error = torch.sqrt(torch.mean(torch.sum((pred_sorted - true_sorted)**2, dim=-1)))

    return mse_loss, coord_error

# ====================== 5. 优化的磁源反演网络 ======================
class OptimizedMagSourceNet(nn.Module):
    """
    优化版：ResNet + 多尺度特征 + 改进注意力
    """
    def __init__(self, fixed_source_num, train_param_dim):
        super().__init__()

        # 多尺度特征提取
        self.stage1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=7, padding=3, stride=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1),  # 51→13
        )

        self.stage2 = ResidualBlock(32, 64)
        self.stage3 = ResidualBlock(64, 128)

        # 空间编码
        self.spatial_encoding = nn.Parameter(torch.randn(1, 128, 13, 13))

        # 磁源查询
        self.source_queries = nn.Parameter(torch.randn(1, fixed_source_num, 128))

        # 多头注意力
        self.spatial_attention = nn.MultiheadAttention(embed_dim=128, num_heads=8, batch_first=True)

        # 坐标预测头
        self.coord_predictor = nn.Sequential(
            nn.Linear(128, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(64, train_param_dim)
        )

    def forward(self, x):
        B = x.shape[0]

        # 多尺度特征提取
        features = self.stage1(x)   # [B, 32, 13, 13]
        features = self.stage2(features)  # [B, 64, 13, 13]
        features = self.stage3(features)  # [B, 128, 13, 13]

        # 添加位置编码
        features = features + self.spatial_encoding

        # 展平空间维度
        features_flat = features.permute(0, 2, 3, 1).reshape(B, -1, 128)  # [B, 169, 128]

        # 磁源查询
        queries = self.source_queries.repeat(B, 1, 1)

        # 空间注意力
        attn_output, attn_weights = self.spatial_attention(
            query=queries,
            key=features_flat,
            value=features_flat
        )

        # 预测坐标
        coords = self.coord_predictor(attn_output)

        return coords.reshape(B, -1)

# ====================== 6. 学习率调度器 ======================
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

# ====================== 7. 数据加载 ======================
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

# ====================== 8. 训练循环 ======================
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
                loss, coord_error = compute_loss(pred, y_batch, config)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            pred = model(x_batch)
            loss, coord_error = compute_loss(pred, y_batch, config)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)
            optimizer.step()

        total_loss += loss.item()
        total_coord_error += coord_error.item()

        if (batch_idx + 1) % 20 == 0:
            print(f"  Batch {batch_idx+1}/{len(train_loader)}, "
                  f"Loss: {loss.item():.4f}, Err: {coord_error.item():.2f}m")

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
            loss, coord_error = compute_loss(pred, y_batch, config)

            total_loss += loss.item()
            total_coord_error += coord_error.item()

    avg_loss = total_loss / len(val_loader)
    avg_coord_error = total_coord_error / len(val_loader)

    return avg_loss, avg_coord_error

# ====================== 9. 主训练函数 ======================
def main():
    train_input, val_input, train_label, val_label = load_data(config)

    train_dataset = torch.utils.data.TensorDataset(train_input, train_label)
    val_dataset = torch.utils.data.TensorDataset(val_input, val_label)

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=config.batch_size, shuffle=True, num_workers=0, pin_memory=True
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=config.batch_size, shuffle=False, num_workers=0, pin_memory=True
    )

    model = OptimizedMagSourceNet(config.fixed_source_num, config.train_param_dim).to(device)
    print(f"[INFO] 模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = get_lr_scheduler(optimizer, config)

    best_val_loss = float('inf')
    print("\n[INFO] 开始训练...（优化版：ResNet + 多尺度 + 纯MSE）")
    print("="*100)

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
            print(f"[OK] 保存最佳模型: {save_path}")

    print("\n" + "="*100)
    print(f"[INFO] 训练完成！最佳验证损失: {best_val_loss:.4f}")

if __name__ == "__main__":
    main()
