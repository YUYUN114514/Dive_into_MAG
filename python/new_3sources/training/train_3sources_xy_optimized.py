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

# ====================== 1. 配置类 ======================
class Config:
    h5_path = os.path.join(os.path.dirname(CURRENT_DIR), "data_generation", "3_15_test_16dim_10k.h5")
    save_dir = "trained_models"
    model_name = "mag_3sources_xy_optimized.pth"

    # 训练参数
    epochs = 200  # 增加训练轮数
    batch_size = 128  # 增加batch size
    lr = 2e-4  # 降低学习率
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

    # 损失权重
    mse_weight = 1.0
    forward_weight = 0.5  # 正演损失权重

    # x、y物理范围
    PARAM_MIN = np.array([-5000.0, -5000.0])
    PARAM_MAX = np.array([5000.0, 5000.0])

    # 正演参数
    x_min, x_max = -5000, 5000
    y_min, y_max = -5000, 5000
    Z_obs = 200
    mu0 = 4 * np.pi * 1e-7
    FIXED_A_OBS = 2 * np.pi / 180
    FIXED_I_OBS = 50 * np.pi / 180
    grid_size = 51
    x_grid = np.linspace(x_min, x_max, grid_size)
    y_grid = np.linspace(y_min, y_max, grid_size)
    X_GRID, Y_GRID = np.meshgrid(x_grid, y_grid)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"[INFO] 设备: {device} | 混合精度: {Config.use_amp}")
config = Config()
os.makedirs(config.save_dir, exist_ok=True)
scaler = GradScaler() if config.use_amp and device.type == "cuda" else None

print(f"[INFO] 排序方式: {config.sort_by}")
print(f"[INFO] 训练配置: {config.epochs} epochs, batch_size={config.batch_size}, lr={config.lr}")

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

# ====================== 4. 正演损失 ======================
def compute_forward_loss(pred_xy, param_others, obs_data, config):
    """
    计算正演损失（基于物理约束）
    pred_xy: [B, 3, 2] 预测的x、y坐标
    param_others: [B, 3, 3] 其他参数 [z, r, m]
    obs_data: [B, 51, 51] 观测磁场
    """
    B = pred_xy.shape[0]
    n = config.fixed_source_num

    # 生成随机磁矩角度（简化）
    a_m = torch.rand(B, n, device=pred_xy.device) * (np.pi/2)
    i_m = torch.rand(B, n, device=pred_xy.device) * (np.pi/2)

    # 计算预测磁异常
    pred_deltaT = torch.zeros(B, config.grid_size, config.grid_size, device=pred_xy.device)

    grid_x = torch.tensor(config.X_GRID, device=pred_xy.device)
    grid_y = torch.tensor(config.Y_GRID, device=pred_xy.device)

    for b in range(B):
        for i in range(n):
            x0 = pred_xy[b, i, 0]
            y0 = pred_xy[b, i, 1]
            z0 = param_others[b, i, 0]
            r0 = param_others[b, i, 1]
            m0 = param_others[b, i, 2]

            # 预计算物理参数
            volume = (4/3) * np.pi * r0.item()**3
            magnetic_moment = m0.item() * volume
            r_z = config.Z_obs - z0.item()
            sin_i = np.sin(i_m[b, i].item())
            cos_i = np.cos(i_m[b, i].item())
            sin_a = np.sin(a_m[b, i].item())
            cos_a = np.cos(a_m[b, i].item())
            sin_2i = np.sin(2*i_m[b, i].item())
            sin_2a = np.sin(2*a_m[b, i].item())
            const = (config.mu0 / (4*np.pi)) * magnetic_moment * 1e9

            # 正演计算
            r_x = grid_x - x0
            r_y = grid_y - y0
            r_sq = r_x**2 + r_y**2 + r_z**2
            r = torch.sqrt(r_sq) + 1e-6
            r5 = r ** 5

            term1 = (2*r_z**2 - r_x**2 - r_y**2) * sin_i**2
            term2 = (2*r_x**2 - r_y**2 - r_z**2) * cos_i**2 * cos_a**2
            term3 = (2*r_y**2 - r_x**2 - r_z**2) * cos_i**2 * sin_a**2
            term4 = -3 * r_x * r_z * sin_2i * cos_a
            term5 = 3 * r_x * r_y * cos_i**2 * sin_2a
            term6 = -3 * r_y * r_z * sin_2i * sin_a

            deltaT = const * (term1 + term2 + term3 + term4 + term5 + term6) / r5
            pred_deltaT[b] += deltaT

    # 计算MSE损失
    forward_loss = nn.MSELoss()(pred_deltaT, obs_data)

    return forward_loss

# ====================== 5. 总损失函数 ======================
def compute_loss(pred_xy, label, obs_data, config):
    """
    计算总损失：MSE损失 + 正演损失
    pred_xy: [B, 6] 预测的x、y坐标
    label: [B, 16] 完整标签
    obs_data: [B, 51, 51] 观测磁场
    """
    B = pred_xy.shape[0]

    # 提取标签
    label_params = label[:, 1:]  # [B, 15]
    label_xy = label_params.reshape(B, config.fixed_source_num, config.source_param_dim)
    true_xy = label_xy[:, :, :2]  # [B, 3, 2]
    param_others = label_xy[:, :, 2:]  # [B, 3, 3] [z, r, m]

    # Reshape预测
    pred_xy_reshaped = pred_xy.reshape(B, config.fixed_source_num, 2)

    # 排序
    pred_sorted = sort_coords(pred_xy_reshaped, config.sort_by)
    true_sorted = sort_coords(true_xy, config.sort_by)
    param_sorted = sort_coords(param_others, config.sort_by)

    # MSE损失
    mse_loss = nn.MSELoss()(pred_sorted, true_sorted)

    # 正演损失
    forward_loss = compute_forward_loss(pred_sorted, param_sorted, obs_data, config)

    # 总损失
    total_loss = config.mse_weight * mse_loss + config.forward_weight * forward_loss

    # 计算坐标误差
    coord_error = torch.sqrt(torch.mean(torch.sum((pred_sorted - true_sorted)**2, dim=-1)))

    return total_loss, mse_loss, forward_loss, coord_error

# ====================== 6. 优化的磁源反演网络 ======================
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
            nn.MaxPool2d(3, stride=2, padding=1),  # 51→12
        )

        self.stage2 = ResidualBlock(32, 64)
        self.stage3 = ResidualBlock(64, 128)

        # 空间编码（尺寸匹配stage1输出）
        self.spatial_encoding = nn.Parameter(torch.randn(1, 128, 13, 13))

        # 磁源查询
        self.source_queries = nn.Parameter(torch.randn(1, fixed_source_num, 128))

        # 多头注意力（增加头数）
        self.spatial_attention = nn.MultiheadAttention(embed_dim=128, num_heads=8, batch_first=True)

        # 坐标预测头（更深）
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

# ====================== 7. 学习率调度器 ======================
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

# ====================== 8. 数据加载 ======================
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

# ====================== 9. 训练循环 ======================
def train_one_epoch(model, train_loader, optimizer, scaler, config):
    model.train()
    total_loss = 0.0
    total_mse_loss = 0.0
    total_forward_loss = 0.0
    total_coord_error = 0.0

    for batch_idx, (x_batch, y_batch) in enumerate(train_loader):
        x_batch = x_batch.to(device).unsqueeze(1)
        y_batch = y_batch.to(device)
        obs_data = x_batch.squeeze(1)

        optimizer.zero_grad()

        if config.use_amp and scaler is not None:
            with autocast():
                pred = model(x_batch)
                loss, mse_loss, forward_loss, coord_error = compute_loss(
                    pred, y_batch, obs_data, config
                )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            pred = model(x_batch)
            loss, mse_loss, forward_loss, coord_error = compute_loss(
                pred, y_batch, obs_data, config
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)
            optimizer.step()

        total_loss += loss.item()
        total_mse_loss += mse_loss.item()
        total_forward_loss += forward_loss.item()
        total_coord_error += coord_error.item()

        if (batch_idx + 1) % 20 == 0:
            print(f"  Batch {batch_idx+1}/{len(train_loader)}, "
                  f"Total: {loss.item():.4f}, "
                  f"MSE: {mse_loss.item():.4f}, "
                  f"Forward: {forward_loss.item():.4f}, "
                  f"Err: {coord_error.item():.2f}m")

    avg_loss = total_loss / len(train_loader)
    avg_mse_loss = total_mse_loss / len(train_loader)
    avg_forward_loss = total_forward_loss / len(train_loader)
    avg_coord_error = total_coord_error / len(train_loader)

    return avg_loss, avg_mse_loss, avg_forward_loss, avg_coord_error

def validate(model, val_loader, config):
    model.eval()
    total_loss = 0.0
    total_mse_loss = 0.0
    total_forward_loss = 0.0
    total_coord_error = 0.0

    with torch.no_grad():
        for x_batch, y_batch in val_loader:
            x_batch = x_batch.to(device).unsqueeze(1)
            y_batch = y_batch.to(device)
            obs_data = x_batch.squeeze(1)

            pred = model(x_batch)
            loss, mse_loss, forward_loss, coord_error = compute_loss(
                pred, y_batch, obs_data, config
            )

            total_loss += loss.item()
            total_mse_loss += mse_loss.item()
            total_forward_loss += forward_loss.item()
            total_coord_error += coord_error.item()

    avg_loss = total_loss / len(val_loader)
    avg_mse_loss = total_mse_loss / len(val_loader)
    avg_forward_loss = total_forward_loss / len(val_loader)
    avg_coord_error = total_coord_error / len(val_loader)

    return avg_loss, avg_mse_loss, avg_forward_loss, avg_coord_error

# ====================== 10. 主训练函数 ======================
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
    print("\n[INFO] 开始训练...（优化版：ResNet + 多尺度 + 正演损失）")
    print("="*100)

    for epoch in range(config.epochs):
        print(f"\nEpoch {epoch+1}/{config.epochs}")
        print(f"学习率: {optimizer.param_groups[0]['lr']:.6f}")

        train_loss, train_mse_loss, train_forward_loss, train_coord_error = \
            train_one_epoch(model, train_loader, optimizer, scaler, config)

        val_loss, val_mse_loss, val_forward_loss, val_coord_error = \
            validate(model, val_loader, config)

        scheduler.step()

        print(f"训练 - Total: {train_loss:.4f}, MSE: {train_mse_loss:.4f}, "
              f"Forward: {train_forward_loss:.4f}, Err: {train_coord_error:.2f}m")
        print(f"验证 - Total: {val_loss:.4f}, MSE: {val_mse_loss:.4f}, "
              f"Forward: {val_forward_loss:.4f}, Err: {val_coord_error:.2f}m")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_path = os.path.join(config.save_dir, config.model_name)
            torch.save(model.state_dict(), save_path)
            print(f"[OK] 保存最佳模型: {save_path}")

    print("\n" + "="*100)
    print(f"[INFO] 训练完成！最佳验证损失: {best_val_loss:.4f}")

if __name__ == "__main__":
    main()
