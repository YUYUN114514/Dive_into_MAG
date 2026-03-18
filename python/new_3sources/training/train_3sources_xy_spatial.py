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
    h5_path = os.path.join(CURRENT_DIR, "3_15_test_16dim.h5")
    save_dir = os.path.join(CURRENT_DIR, "trained_models")
    model_name = "mag_3sources_xy_spatial.pth"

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

print(f"[INFO] 排序方式: {config.sort_by}（改进版：空间注意力）")

# ====================== 2. 排序函数 ======================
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

# ====================== 3. 损失函数 ======================
def compute_loss(pred_xy, label, sort_by):
    """计算损失：排序后直接计算MSE"""
    B = pred_xy.shape[0]

    label_params = label[:, 1:]  # [B, 15]
    label_xy = label_params.reshape(B, config.fixed_source_num, config.source_param_dim)
    label_xy = label_xy[:, :, :2]  # [B, 3, 2]

    pred_xy_reshaped = pred_xy.reshape(B, config.fixed_source_num, 2)

    pred_sorted = sort_coords(pred_xy_reshaped, sort_by)
    label_sorted = sort_coords(label_xy, sort_by)

    loss = nn.MSELoss()(pred_sorted, label_sorted)
    coord_error = torch.sqrt(torch.mean(torch.sum((pred_sorted - label_sorted)**2, dim=-1)))

    return loss, coord_error

# ====================== 4. 改进的磁源反演网络（空间注意力） ======================
class SpatialAttentionMagSourceNet(nn.Module):
    """
    改进版：使用空间注意力，让不同查询关注特征图的不同位置
    """
    def __init__(self, fixed_source_num, train_param_dim):
        super().__init__()

        # CNN特征提取（保留空间信息）
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 51×51 → 25×25
            nn.Dropout2d(0.1),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 25×25 → 12×12
            nn.Dropout2d(0.1),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            # 不使用AdaptiveAvgPool2d，保留空间信息！
        )  # 输出: [B, 128, 12, 12]

        # 空间位置编码
        self.spatial_encoding = nn.Parameter(torch.randn(1, 128, 12, 12))

        # 磁源查询（学习空间位置偏好）
        self.source_queries = nn.Parameter(torch.randn(1, fixed_source_num, 128))

        # 空间注意力：让查询关注特征图的不同位置
        self.spatial_attention = nn.MultiheadAttention(embed_dim=128, num_heads=4, batch_first=True)

        # 坐标预测头
        self.coord_predictor = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, train_param_dim)  # 输出x、y
        )

    def forward(self, x):
        B = x.shape[0]

        # CNN提取空间特征
        features = self.encoder(x)  # [B, 128, 12, 12]

        # 添加位置编码
        features = features + self.spatial_encoding  # [B, 128, 12, 12]

        # 展平空间维度：[B, 128, 12, 12] → [B, 144, 128]
        features_flat = features.permute(0, 2, 3, 1).reshape(B, -1, 128)

        # 磁源查询
        queries = self.source_queries.repeat(B, 1, 1)  # [B, 3, 128]

        # 空间注意力：每个查询关注特征图的不同位置
        attn_output, attn_weights = self.spatial_attention(
            query=queries,      # [B, 3, 128] - 磁源查询
            key=features_flat,   # [B, 144, 128] - 空间特征
            value=features_flat  # [B, 144, 128]
        )  # attn_output: [B, 3, 128]

        # 预测坐标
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
                loss, coord_error = compute_loss(pred, y_batch, config.sort_by)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            pred = model(x_batch)
            loss, coord_error = compute_loss(pred, y_batch, config.sort_by)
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
            loss, coord_error = compute_loss(pred, y_batch, config.sort_by)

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

    model = SpatialAttentionMagSourceNet(config.fixed_source_num, config.train_param_dim).to(device)
    print(f"[INFO] 模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = get_lr_scheduler(optimizer, config)

    best_val_loss = float('inf')
    print("\n[INFO] 开始训练...（改进版：空间注意力）")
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
            print(f"[OK] 保存最佳模型: {save_path}")

    print("\n" + "="*80)
    print(f"[INFO] 训练完成！最佳验证损失: {best_val_loss:.4f}")

if __name__ == "__main__":
    main()
