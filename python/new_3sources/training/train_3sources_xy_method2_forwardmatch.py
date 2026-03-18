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
    model_name = "mag_3sources_xy_forwardmatch.pth"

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

    # 正演参数
    x_min, x_max = -5000, 5000
    y_min, y_max = -5000, 5000
    Z_obs = 200
    mu0 = 4 * np.pi * 1e-7
    grid_size = 51
    x_grid = np.linspace(x_min, x_max, grid_size)
    y_grid = np.linspace(y_min, y_max, grid_size)
    X_GRID, Y_GRID = np.meshgrid(x_grid, y_grid)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"[INFO] 设备: {device} | 混合精度: {Config.use_amp}")
config = Config()
os.makedirs(config.save_dir, exist_ok=True)
scaler = GradScaler() if config.use_amp and device.type == "cuda" else None

# ====================== 2. 向量化正演计算 ======================
def vectorized_forward_mse_batch(x_candidates, y_candidates, param_candidates, obs_data):
    """
    批量计算x-y-param组合的MSE成本矩阵
    x_candidates: [B, 3] x候选集
    y_candidates: [B, 3] y候选集
    param_candidates: [B, 3, 5] 其他参数 [z, r, m, a_m, i_m]
    obs_data: [B, 51, 51] 观测磁场
    返回: [B, 3, 3] MSE矩阵
    """
    B = x_candidates.shape[0]
    n = config.fixed_source_num

    mse_matrix = torch.zeros(B, n, n, device=x_candidates.device)

    # 预计算网格
    grid_x = torch.tensor(config.X_GRID, device=x_candidates.device)
    grid_y = torch.tensor(config.Y_GRID, device=x_candidates.device)
    obs_flat = obs_data.reshape(B, -1)  # [B, 2601]

    for b in range(B):
        for i in range(n):
            x0 = x_candidates[b, i]
            z0, r0, m0, a_m0, i_m0 = param_candidates[b, i]

            # 预计算物理参数
            volume = (4/3) * np.pi * r0.item()**3
            magnetic_moment = m0.item() * volume
            r_z = config.Z_obs - z0.item()
            sin_i = np.sin(i_m0.item())
            cos_i = np.cos(i_m0.item())
            sin_a = np.sin(a_m0.item())
            cos_a = np.cos(a_m0.item())
            sin_2i = np.sin(2*i_m0.item())
            sin_2a = np.sin(2*a_m0.item())
            const = (config.mu0 / (4*np.pi)) * magnetic_moment * 1e9

            # 计算当前x-param组合与所有y的正演
            r_x = grid_x - x0  # (51, 51)
            r_y_all = grid_y - y_candidates[b]  # (3, 51, 51)

            r_sq = r_x**2 + r_y_all**2 + r_z**2
            r = torch.sqrt(r_sq) + 1e-6
            r5 = r ** 5

            term1 = (2*r_z**2 - r_x**2 - r_y_all**2) * sin_i**2
            term2 = (2*r_x**2 - r_y_all**2 - r_z**2) * cos_i**2 * cos_a**2
            term3 = (2*r_y_all**2 - r_x**2 - r_z**2) * cos_i**2 * sin_a**2
            term4 = -3 * r_x * r_z * sin_2i * cos_a
            term5 = 3 * r_x * r_y_all * cos_i**2 * sin_2a
            term6 = -3 * r_y_all * r_z * sin_2i * sin_a

            deltaT_all = const * (term1 + term2 + term3 + term4 + term5 + term6) / r5
            deltaT_flat = deltaT_all.reshape(3, -1)  # (3, 2601)

            # 计算MSE
            mse_matrix[b, i, :] = torch.mean((deltaT_flat - obs_flat[b])**2, dim=1)

    return mse_matrix

# ====================== 3. 正演匹配损失 ======================
def compute_loss_with_forward(pred_x, pred_y, label, obs_data):
    """
    使用正演匹配计算损失
    pred_x: [B, 3] 预测的x坐标候选集
    pred_y: [B, 3] 预测的y坐标候选集
    label: [B, 16] 完整标签
    obs_data: [B, 51, 51] 观测磁场
    """
    B = pred_x.shape[0]

    # 从标签提取参数
    label_xy = label.reshape(B, config.fixed_source_num, config.source_param_dim)
    true_xy = label_xy[:, :, :2]  # [B, 3, 2]
    param_others = label_xy[:, :, 2:]  # [B, 3, 3] [z, r, m]

    # 生成磁矩角度（从标签或随机）
    # 假设标签也包含角度，这里简化为随机
    a_m = torch.rand(B, 3, device=pred_x.device) * (np.pi/2)
    i_m = torch.rand(B, 3, device=pred_x.device) * (np.pi/2)

    # 组合参数
    param_candidates = torch.stack([param_others[:, :, 0],
                                     param_others[:, :, 1],
                                     param_others[:, :, 2],
                                     a_m, i_m], dim=2)  # [B, 3, 5]

    # 计算MSE成本矩阵
    mse_matrix = vectorized_forward_mse_batch(pred_x, pred_y, param_candidates, obs_data)

    # 匈牙利匹配
    matched_pred_xy = []
    matched_true_xy = []

    for b in range(B):
        row_ind, col_ind = linear_sum_assignment(mse_matrix[b].detach().cpu().numpy())
        matched_x = pred_x[b, row_ind]
        matched_y = pred_y[b, col_ind]
        matched_pred_xy.append(torch.stack([matched_x, matched_y], dim=1))

        # 提取对应的真实坐标
        matched_true_xy.append(true_xy[b])

    matched_pred_xy = torch.stack(matched_pred_xy)  # [B, 3, 2]
    matched_true_xy = torch.stack(matched_true_xy)  # [B, 3, 2]

    # 计算MSE损失
    loss = nn.MSELoss()(matched_pred_xy, matched_true_xy)

    # 计算平均坐标误差
    coord_error = torch.sqrt(torch.mean(torch.sum((matched_pred_xy - matched_true_xy)**2, dim=-1)))

    return loss, coord_error

# ====================== 4. 分离预测磁源反演网络（方案2） ======================
class SeparatedCoordPredictor(nn.Module):
    """
    分别预测x和y候选集，通过正演匹配
    """
    def __init__(self, fixed_source_num):
        super().__init__()

        # 共享的特征提取器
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
            nn.AdaptiveAvgPool2d(1)
        )

        # x坐标预测头
        self.x_predictor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, fixed_source_num)  # 输出3个x候选
        )

        # y坐标预测头
        self.y_predictor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, fixed_source_num)  # 输出3个y候选
        )

    def forward(self, x):
        # 共享特征提取
        features = self.encoder(x)  # [B, 128, 1, 1]

        # 分别预测x和y
        pred_x = self.x_predictor(features)  # [B, 3]
        pred_y = self.y_predictor(features)  # [B, 3]

        return pred_x, pred_y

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
        obs_data = x_batch.squeeze(1)  # [B, 51, 51]

        optimizer.zero_grad()

        if config.use_amp and scaler is not None:
            with autocast():
                pred_x, pred_y = model(x_batch)
                loss, coord_error = compute_loss_with_forward(pred_x, pred_y, y_batch, obs_data)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            pred_x, pred_y = model(x_batch)
            loss, coord_error = compute_loss_with_forward(pred_x, pred_y, y_batch, obs_data)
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
            obs_data = x_batch.squeeze(1)

            pred_x, pred_y = model(x_batch)
            loss, coord_error = compute_loss_with_forward(pred_x, pred_y, y_batch, obs_data)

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

    model = SeparatedCoordPredictor(config.fixed_source_num).to(device)
    print(f"[INFO] 模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = get_lr_scheduler(optimizer, config)

    best_val_loss = float('inf')
    print("\n[INFO] 开始训练...（方案2：分离预测+正演匹配）")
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
