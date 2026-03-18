% 多磁源独立参数批量生成代码（仅输出磁源个数标签，适配CNN训练）
% 输出：合并的 .h5 文件，包含 input(n×51×51) + label(n×1)
% label格式：[n_sources] → 仅1维，为每组数据的磁源个数
clear; clc; close all;

%% ====================== 1. 全局参数配置（核心：磁源个数范围可调） ======================
% 批量生成设置
n_data = 20;                  % 生成数据组数
h5_save_path = 'sphere_cnn_train_data.h5'; % 直接保存为h5文件
if exist(h5_save_path, 'file')
    delete(h5_save_path); % 删除旧文件
end

% ---------------------- 核心修改：磁源个数范围独立配置（一键修改） ----------------------
MIN_SOURCES = 1;    % 每组最小磁源数（可调）
MAX_SOURCES = 20;   % 每组最大磁源数（可调）
n_sources_min = MIN_SOURCES;
n_sources_max = MAX_SOURCES;
% 后续修改时，只需改上面两行的 MIN_SOURCES/MAX_SOURCES 即可

% 观测网格设置（±5km，51×51）
x_range = -5000:200:5000;
y_range = -5000:200:5000;
[X, Y] = meshgrid(x_range, y_range);
Z_obs = 200;  % 观测高度(m)
grid_size = length(x_range);
fprintf('观测网格尺寸：%d × %d\n', grid_size, grid_size);

% 磁源参数范围（物理约束，用于磁场计算，不输出到标签）
param_range.X0 = [-5000, 5000];   % X坐标范围(m)
param_range.Y0 = [-5000, 5000];   % Y坐标范围(m)
param_range.Z0 = [-2000, -500];   % 埋深范围(m)
param_range.R  = [100, 200];       % 半径范围(m)
param_range.M  = [100, 200];       % 磁化强度范围(A/m)

% 角度参数范围（rad，用于磁场计算，不输出到标签）
param_range.A_obs = [0, pi/2];    % 观测磁偏角
param_range.I_obs = [0, pi/2];    % 观测磁倾角
param_range.A_m   = [0, pi/2];    % 磁矩方位角（每个磁源独立）
param_range.I_m   = [0, pi/2];    % 磁矩倾角（每个磁源独立）

% 噪声设置
noise_level = 5;  % 噪声强度(nT)
rng(666);         % 固定随机种子，保证复现性
mu0 = 4*pi*1e-7;  % 真空磁导率

%% ====================== 2. 初始化大矩阵（仅保留个数标签） ======================
input_all = zeros(n_data, grid_size, grid_size, 'single'); % 输入：n×51×51
label_dim = 1;  % 标签仅1维，为磁源个数
label_all = zeros(n_data, label_dim, 'single'); % 标签维度固定为1

%% ====================== 3. 批量生成每组数据 ======================
for data_idx = 1:n_data
    fprintf('正在生成第 %d/%d 组数据...\n', data_idx, n_data);
    
    % ---------------------- 3.1 随机生成本组磁源参数 ----------------------
    n_sources = randi([n_sources_min, n_sources_max]); % 随机磁源个数（调用全局配置）
    % 位置参数（均匀分布）
    X0_true = param_range.X0(1) + (param_range.X0(2)-param_range.X0(1)) * rand(1, n_sources);
    Y0_true = param_range.Y0(1) + (param_range.Y0(2)-param_range.Y0(1)) * rand(1, n_sources);
    Z0_true = param_range.Z0(1) + (param_range.Z0(2)-param_range.Z0(1)) * rand(1, n_sources);
    % 物理参数
    R_true  = param_range.R(1)  + (param_range.R(2)-param_range.R(1))  * rand(1, n_sources);
    M_true  = param_range.M(1)  + (param_range.M(2)-param_range.M(1))  * rand(1, n_sources);
    % 角度参数
    A_obs_true = param_range.A_obs(1) + (param_range.A_obs(2)-param_range.A_obs(1)) * rand();
    I_obs_true = param_range.I_obs(1) + (param_range.I_obs(2)-param_range.I_obs(1)) * rand();
    A_m_true   = param_range.A_m(1)   + (param_range.A_m(2)-param_range.A_m(1))   * rand(1, n_sources);
    I_m_true   = param_range.I_m(1)   + (param_range.I_m(2)-param_range.I_m(1))   * rand(1, n_sources);

    % ---------------------- 3.2 正演计算理论磁场 ----------------------
    DeltaT_true = zeros(size(X));
    T00_obs = [cos(I_obs_true)*cos(A_obs_true), ...
               cos(I_obs_true)*sin(A_obs_true), ...
               sin(I_obs_true)];
    
    for i = 1:n_sources
        x0 = X0_true(i); y0 = Y0_true(i); z0 = Z0_true(i);
        r = R_true(i);   m = M_true(i);
        A_m = A_m_true(i); I_m = I_m_true(i);
        
        % 计算单个磁源磁矩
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

    % ---------------------- 3.3 整理标签（仅保留磁源个数） ----------------------
    full_label = [n_sources]; % 标签仅1维，为当前组的磁源个数

    % ---------------------- 3.4 存入大矩阵 ----------------------
    input_all(data_idx, :, :) = single(DeltaT_obs); % 单精度存储
    label_all(data_idx, :) = single(full_label);

    % ---------------------- 3.5 可视化第1组数据（验证） ----------------------
    if data_idx == 2
        figure('Color','w','Position',[100,100,1000,400]);
        subplot(1,2,1);
        contourf(X, Y, DeltaT_true, 50, 'LineStyle','none'); colorbar;
        xlabel('X (m)'); ylabel('Y (m)'); title(['理论磁场异常 (nT)，磁源个数=',num2str(n_sources)]);
        hold on; scatter(X0_true, Y0_true, 100, 'r*', 'MarkerEdgeColor','k');
        axis equal; xlim([-5000 5000]); ylim([-5000 5000]);
        
        subplot(1,2,2);
        contourf(X, Y, DeltaT_obs, 50, 'LineStyle','none'); colorbar;
        xlabel('X (m)'); ylabel('Y (m)'); title(['带噪磁场 (噪声=', num2str(noise_level), 'nT)']);
        hold on; scatter(X0_true, Y0_true, 100, 'r*', 'MarkerEdgeColor','k');
        axis equal; xlim([-5000 5000]); ylim([-5000 5000]);
    end
end

%% ====================== 4. 保存为 .h5 文件 ======================
% 创建h5文件，写入两个数据集：input 和 label
h5create(h5_save_path, '/input', size(input_all), 'Datatype', 'single');
h5create(h5_save_path, '/label', size(label_all), 'Datatype', 'single');
h5write(h5_save_path, '/input', input_all);
h5write(h5_save_path, '/label', label_all);

fprintf('批量数据生成完成！共 %d 组\n', n_data);
fprintf('h5文件保存路径：%s\n', h5_save_path);
fprintf('input shape: %d × %d × %d\n', size(input_all));
fprintf('label shape: %d × %d\n', size(label_all));
fprintf('标签说明：仅1维，为每组数据的磁源个数，范围[%d,%d]\n',MIN_SOURCES,MAX_SOURCES);