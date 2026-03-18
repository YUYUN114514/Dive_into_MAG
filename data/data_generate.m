% 批量生成随机球源地磁异常数据（100组，51×51，10km×10km）
% 可修改参数范围：球源个数、半径、埋深、磁化强度、角度等
clear; clc; close all;

%% ====================== 1. 全局参数配置（可灵活修改） ======================
% 数据基本设置
n_data = 100;                % 生成数据组数
save_path = './geomag_data/';% 数据保存路径
if ~exist(save_path, 'dir')
    mkdir(save_path);
end

% 观测网格设置（10km×10km，51×51）
x_min = -5000;   x_max = 5000;  step = 200; % 范围±5km，步长200m
y_min = -5000;   y_max = 5000;
x_range = x_min:step:x_max;
y_range = y_min:step:y_max;
[X, Y] = meshgrid(x_range, y_range);
Z_obs = 200;                  % 观测高度（m，固定或随机均可）
grid_size = length(x_range);  % 网格尺寸 51×51
fprintf('观测网格尺寸：%d×%d\n', grid_size, grid_size);

% 球源参数范围（符合自然规律）
n_sources_min = 1;  n_sources_max = 5; % 每组数据的球源个数范围
R_min = 50;         R_max = 200;       % 球源半径范围 (m)
Z0_min = -2000;     Z0_max = -500;     % 埋深范围 (m，负号表示地下)
M_min = 50;         M_max = 200;       % 磁化强度范围 (A/m)

% 角度参数范围（rad）
%观测角度随地理位置决定,可根据地区数据针对性训练
A_obs_min = 0;      A_obs_max = pi/2;  % 观测磁偏角范围
I_obs_min = 0;      I_obs_max = pi/2;  % 观测磁倾角范围

A_m_min = 0;        A_m_max = pi/2;    % 磁矩方位角范围
I_m_min = 0;        I_m_max = pi/2;    % 磁矩倾角范围

% 噪声设置
noise_level = 5;    % 高斯噪声强度 (nT)
rng(666);           % 固定随机种子，保证复现性

% 物理常数
mu0 = 4*pi*1e-7;    % 真空磁导率 (H/m)

%% ====================== 2. 批量生成数据 ======================
for data_idx = 1:n_data
    fprintf('正在生成第 %d/%d 组数据...\n', data_idx, n_data);
    
    % ---------------------- 2.1 随机生成本组球源参数 ----------------------
    n_sources = randi([n_sources_min, n_sources_max]); % 随机球源个数
    % 球源位置（均匀分布在观测区内）
    X0_true = x_min + (x_max - x_min) * rand(1, n_sources);
    Y0_true = y_min + (y_max - y_min) * rand(1, n_sources);
    % 球源物理参数（随机在设定范围内）
    Z0_true = Z0_min + (Z0_max - Z0_min) * rand(1, n_sources); % 埋深
    R_true = R_min + (R_max - R_min) * rand(1, n_sources);     % 半径
    M_true = M_min + (M_max - M_min) * rand(1, n_sources);     % 磁化强度
    % 角度参数（随机）
    A_obs_true = A_obs_min + (A_obs_max - A_obs_min) * rand();
    I_obs_true = I_obs_min + (I_obs_max - I_obs_min) * rand();
    A_m_true = A_m_min + (A_m_max - A_m_min) * rand();
    I_m_true = I_m_min + (I_m_max - I_m_min) * rand();

    % ---------------------- 2.2 正演计算理论磁场 ΔT_true ----------------------
    DeltaT_true = zeros(size(X));
    % 观测投影方向单位矢量
    T00_obs = [cos(I_obs_true)*cos(A_obs_true), ...
               cos(I_obs_true)*sin(A_obs_true), ...
               sin(I_obs_true)];
    
    for i = 1:n_sources
        x0 = X0_true(i);  y0 = Y0_true(i);  z0 = Z0_true(i);
        r = R_true(i);    m = M_true(i);
        
        % 计算磁矩大小与分量
        m_mag = (4/3) * pi * r^3 * m; % 磁矩大小
        m_x = m_mag * cos(I_m_true) * cos(A_m_true);
        m_y = m_mag * cos(I_m_true) * sin(A_m_true);
        m_z = m_mag * sin(I_m_true);
        
        % 观测点到磁源的相对距离
        r_x = X - x0;  r_y = Y - y0;  r_z = Z_obs - z0;
        r = sqrt(r_x.^2 + r_y.^2 + r_z.^2) + 1e-6; % 防除零
        r3 = r.^3;  r5 = r.^5;
        
        % 磁矩与位置矢量点积
        m_dot_r = m_x * r_x + m_y * r_y + m_z * r_z;
        
        % 异常磁场三分量
        B_x = (mu0/(4*pi)) * (3*m_dot_r.*r_x ./ r5 - m_x ./ r3);
        B_y = (mu0/(4*pi)) * (3*m_dot_r.*r_y ./ r5 - m_y ./ r3);
        B_z = (mu0/(4*pi)) * (3*m_dot_r.*r_z ./ r5 - m_z ./ r3);
        
        % 投影计算ΔT并叠加
        DeltaT_single = B_x*T00_obs(1) + B_y*T00_obs(2) + B_z*T00_obs(3);
        DeltaT_true = DeltaT_true + DeltaT_single;
    end
    DeltaT_true = DeltaT_true * 1e9; % 单位转换：T → nT

    % ---------------------- 2.3 添加高斯噪声生成观测数据 ----------------------
    DeltaT_obs = DeltaT_true + noise_level * randn(size(DeltaT_true));

    % ---------------------- 2.4 保存本组数据 ----------------------
    save_filename = [save_path, 'geomag_data_', sprintf('%03d', data_idx), '.mat'];
    save(save_filename, ...
         'X', 'Y', 'X0_true', 'Y0_true', 'Z0_true', 'R_true', 'M_true', ...
         'A_obs_true', 'I_obs_true', 'A_m_true', 'I_m_true', ...
         'DeltaT_true', 'DeltaT_obs', 'n_sources');
    
    % ---------------------- 2.5 可视化第1组数据（验证用） ----------------------
    if data_idx == 3
        figure('Color','w','Position',[100,100,1000,400]);
        subplot(1,2,1);
        contourf(X, Y, DeltaT_true, 50, 'LineStyle','none'); colorbar;
        xlabel('X (m)'); ylabel('Y (m)'); title('理论磁场异常 (nT)');
        hold on; scatter(X0_true, Y0_true, 100, 'r*', 'MarkerEdgeColor','k');
        axis equal; xlim([x_min, x_max]); ylim([y_min, y_max]);
        
        subplot(1,2,2);
        contourf(X, Y, DeltaT_obs, 50, 'LineStyle','none'); colorbar;
        xlabel('X (m)'); ylabel('Y (m)'); title(['带噪磁场 (噪声=', num2str(noise_level), 'nT)']);
        hold on; scatter(X0_true, Y0_true, 100, 'r*', 'MarkerEdgeColor','k');
        axis equal; xlim([x_min, x_max]); ylim([y_min, y_max]);
    end
end

fprintf('数据生成完成！共 %d 组数据，保存路径：%s\n', n_data, save_path);