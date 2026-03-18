% 多磁源固定个数批量生成代码（磁矩方向随机，新增观测角度标签，适配正演损失训练）
% 输出：合并的 .h5 文件，包含 input(n×51×51) + label(n×(1+MAX_SOURCES×5)) + obs_angles(n×3)
% label格式：[n_sources, X0Y0Z0RM×MAX_SOURCES] → 无角度参数
% obs_angles格式：[Z_obs, FIXED_A_OBS, FIXED_I_OBS] → 每样本的观测几何参数
clear; clc; close all;

%% ====================== 1. 全局参数配置（核心：磁矩角度随机+新增观测标签） ======================
% 批量生成设置
n_data = 1;                  % 生成数据组数
h5_save_path = 'train_data_only.h5'; % 输出H5文件路径
if exist(h5_save_path, 'file')
    delete(h5_save_path); % 删除旧文件
end

% ---------------------- 核心：固定磁源个数 ----------------------
FIXED_SOURCES = 10;  % 固定每组磁源个数，按需修改（如3、10）
MAX_SOURCES = FIXED_SOURCES;    % 标签维度由固定个数决定

% 观测网格设置（±5km，51×51）
x_range = -5000:200:5000;
y_range = -5000:200:5000;
[X, Y] = meshgrid(x_range, y_range);
Z_obs = 200;  % 观测高度(m) → 存入观测标签
grid_size = length(x_range);
fprintf('观测网格尺寸：%d × %d\n', grid_size, grid_size);
fprintf('固定磁源个数：%d\n', FIXED_SOURCES);

% 磁源核心参数范围（删除观测角度参数，保留磁矩角度范围用于随机生成）
param_range.X0 = [-5000, 5000];   % X坐标范围(m)
param_range.Y0 = [-5000, 5000];   % Y坐标范围(m)
param_range.Z0 = [-2000, -500];   % 埋深范围(m)
param_range.R  = [110, 200];      % 磁化强度范围(A/m)
param_range.M  = [1e5, 1e6];      % 新增：磁矩幅值范围 → 修复原代码未定义bug
param_range.A_m = [0, pi/2];      % 磁矩方位角随机范围(rad) → 仅计算用，不放入label
param_range.I_m = [pi/2, pi/2];      % 磁矩倾角随机范围(rad) → 仅计算用，不放入label

% ========== 固定观测角度（中国大陆常见地磁参数，存入obs_angles标签） ==========
FIXED_A_OBS = 2 * pi/180;  % 固定观测磁偏角 2° → 存入观测标签
FIXED_I_OBS = 50 * pi/180; % 固定观测磁倾角 50° → 存入观测标签

% 噪声设置
noise_level = 5;  % 噪声强度(nT)
rng(666);         % 固定随机种子，保证复现性
mu0 = 4*pi*1e-7;  % 真空磁导率

%% ====================== 2. 初始化大矩阵（新增obs_angles观测标签） ======================
input_all = zeros(n_data, grid_size, grid_size, 'single'); % 输入：n×51×51
label_dim = 1 + MAX_SOURCES * 5;  % 标签维度：1(个数)+5×固定磁源数
label_all = zeros(n_data, label_dim, 'single'); % 无任何角度标签
obs_angles_all = zeros(n_data, 3, 'single'); % 观测标签：[Z_obs, A_obs, I_obs] → 3列

%% ====================== 3. 批量生成每组数据 ======================
for data_idx = 1:n_data
    fprintf('正在生成第 %d/%d 组数据...\n', data_idx, n_data);
    
    % ---------------------- 3.1 固定磁源个数+生成核心参数 ----------------------
    n_sources = FIXED_SOURCES; % 固定个数，无随机
    % 核心参数生成（无角度参数）
    X0_true = param_range.X0(1) + (param_range.X0(2)-param_range.X0(1)) * rand(1, n_sources);
    Y0_true = param_range.Y0(1) + (param_range.Y0(2)-param_range.Y0(1)) * rand(1, n_sources);
    Z0_true = param_range.Z0(1) + (param_range.Z0(2)-param_range.Z0(1)) * rand(1, n_sources);
    R_true  = param_range.R(1)  + (param_range.R(2)-param_range.R(1))  * rand(1, n_sources);
    M_true  = param_range.M(1)  + (param_range.M(2)-param_range.M(1))  * rand(1, n_sources); % 修复未定义
    
    % ---------------------- 核心修改：每个磁源的磁矩角度随机生成 ----------------------
    A_m_true = param_range.A_m(1) + (param_range.A_m(2)-param_range.A_m(1)) * rand(1, n_sources);
    I_m_true = param_range.I_m(1) + (param_range.I_m(2)-param_range.I_m(1)) * rand(1, n_sources);

    % ---------------------- 3.2 正演计算理论磁场（磁矩角度随机，保证个体差异） ----------------------
    DeltaT_true = zeros(size(X));
    % 固定观测方向矢量（仅计算用）
    T00_obs = [cos(FIXED_I_OBS)*cos(FIXED_A_OBS), ...
               cos(FIXED_I_OBS)*sin(FIXED_A_OBS), ...
               sin(FIXED_I_OBS)];
    
    for i = 1:n_sources
        x0 = X0_true(i); y0 = Y0_true(i); z0 = Z0_true(i);
        r = R_true(i);   m = M_true(i);
        A_m = A_m_true(i); I_m = I_m_true(i); % 每个磁源随机角度
        
        % 磁矩计算（角度随机，保证磁源磁场特征差异）
        m_mag = (4/3) * pi * r^3 * m;
        m_x = m_mag * cos(I_m) * cos(A_m);
        m_y = m_mag * cos(I_m) * sin(A_m);
        m_z = m_mag * sin(I_m);
        
        % 距离计算
        r_x = X - x0; r_y = Y - y0; r_z = Z_obs - z0;
        r = sqrt(r_x.^2 + r_y.^2 + r_z.^2) + 1e-6;
        r3 = r.^3; r5 = r.^5;
        
        m_dot_r = m_x*r_x + m_y*r_y + m_z*r_z;
        % 异常磁场三分量
        B_x = (mu0/(4*pi)) * (3*m_dot_r.*r_x ./ r5 - m_x ./ r3);
        B_y = (mu0/(4*pi)) * (3*m_dot_r.*r_y ./ r5 - m_y ./ r3);
        B_z = (mu0/(4*pi)) * (3*m_dot_r.*r_z ./ r5 - m_z ./ r3);
        
        DeltaT_single = B_x*T00_obs(1) + B_y*T00_obs(2) + B_z*T00_obs(3);
        DeltaT_true = DeltaT_true + DeltaT_single;
    end
    DeltaT_true = DeltaT_true * 1e9;  % T→nT
    DeltaT_obs = DeltaT_true + noise_level * randn(size(DeltaT_true)); % 加噪

    % ---------------------- 3.3 整理标签（仅含核心参数，无任何角度） ----------------------
    label_core = zeros(1, MAX_SOURCES * 5); % 每个磁源5个参数：X0,Y0,Z0,R,M
    for i = 1:n_sources
        start_idx = (i-1)*5 + 1;
        label_core(start_idx:start_idx+4) = [X0_true(i), Y0_true(i), Z0_true(i), ...
                                            R_true(i), M_true(i)];
    end
    full_label = [n_sources, label_core]; % 最终标签：个数+核心参数 → 无角度

    % ---------------------- 3.4 整理观测标签（新增：每样本的观测几何参数） ----------------------
    obs_angles_single = [Z_obs, FIXED_A_OBS, FIXED_I_OBS]; % 3个观测参数
    obs_angles_all(data_idx, :) = single(obs_angles_single); % 存入大矩阵

    % ---------------------- 3.5 存入大矩阵 ----------------------
    input_all(data_idx, :, :) = single(DeltaT_obs); % 单精度存储
    label_all(data_idx, :) = single(full_label);
end

%% ====================== 4. 保存为 .h5 文件（新增obs_angles数据集） ======================
% 保存input（磁场网格）
h5create(h5_save_path, '/input', size(input_all), 'Datatype', 'single');
h5write(h5_save_path, '/input', input_all);
% 保存label（磁源参数）
h5create(h5_save_path, '/label', size(label_all), 'Datatype', 'single');
h5write(h5_save_path, '/label', label_all);
% 保存obs_angles（观测几何参数）→ 新增核心步骤
h5create(h5_save_path, '/obs_angles', size(obs_angles_all), 'Datatype', 'single');
h5write(h5_save_path, '/obs_angles', obs_angles_all);

fprintf('批量数据生成完成！共 %d 组\n', n_data);
fprintf('h5文件保存路径：%s\n', h5_save_path);
fprintf('input shape: %d × %d × %d\n', size(input_all));
fprintf('label shape: %d × %d\n', size(label_all));
fprintf('obs_angles shape: %d × %d\n', size(obs_angles_all));
fprintf('标签说明：第1位=磁源个数，后续每5位=1个磁源的[X0,Y0,Z0,R,M]\n');
fprintf('观测标签说明：obs_angles每行为 [Z_obs(m), A_obs(rad), I_obs(rad)]\n');
fprintf('磁矩说明：每个磁源的方位角、倾角在[0,π/2]范围内随机生成\n');