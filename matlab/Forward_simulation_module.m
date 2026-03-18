% 多磁源独立参数磁异常正演与反演代码
% 功能：支持每个磁源的埋深(Z0)、半径(R)、磁化强度(M)独立设置
% 单位：长度(m)，磁场(nT)，角度(rad)
clear; clc; close all;

samplenum = 3;

data = load('low_error_samples.mat');
positions = double(data.pred_pos);      % 添加double转换 [N,3,2]
true_pos = double(data.true_pos);       % 添加double转换 [N,3,2]
angle_labels = double(data.angle_labels); % 添加double转换 [N,8]
mag_data = double(data.mag_data);       % 添加double转换 [N,51,51]
n_sources =(data.source_num(1));


X0_exp = positions(samplenum,:,1);
Y0_exp = positions(samplenum,:,2);

X0_true = true_pos(samplenum,:,1);
Y0_true = true_pos(samplenum,:,2);


A_obs_true = 2 * pi/180;  % 观测磁偏角 (rad)
I_obs_true = 50 * pi/180;  % 观测磁倾角 (rad)
Z0_true = [-1000,-1200,-800]; % 埋深（m，负号表示地下）
R_true = [150,150,150];                       % 半径（m）
M_true = [100,100,100];                       % 磁化强度（A/m）

A_m_true = angle_labels(samplenum,3:5);    % 磁矩方位角 (rad)
I_m_true = angle_labels(samplenum,6:8);    % 磁矩倾角 (rad)

%% ====================== 1. 设定磁源真实参数（每个磁源独立参数） ======================
% 磁源地面投影坐标 (m) - 10个磁源
% ---------------------- 每个磁源独立参数 ----------------------
Z0_true = [-1000,-1200,-800]; % 埋深（m，负号表示地下）
R_true = [150,150,150];                       % 半径（m）
M_true = [100,100,100];                       % 磁化强度（A/m）

% ---------------------- 观测投影方向（全局共享） ----------------------
A_obs_true = 2 * pi/180;  % 观测磁偏角 (rad)
I_obs_true = 50 * pi/180;  % 观测磁倾角 (rad)

% ---------------------- 磁矩方向（全局共享，可改为独立） ----------------------
A_m_true = 50 * pi/180;    % 磁矩方位角 (rad)
I_m_true = 50 * pi/180;    % 磁矩倾角 (rad)

mu0 = 4*pi*1e-7;   % 真空磁导率 (H/m)

%% ====================== 2. 生成观测网格 ======================
% 200m 高度平面，20km×20km 网格，步长 200m
x_range = -5000:200:5000;
y_range = -5000:200:5000;
[X, Y] = meshgrid(x_range, y_range);
Z_obs = 200;  % 观测高度 (m)

%% ====================== 3. 正演计算理论磁场 ΔT_true ======================
DeltaT_true = zeros(size(X));
% 观测投影方向的单位矢量
T00_obs = [cos(I_obs_true)*cos(A_obs_true), ...
           cos(I_obs_true)*sin(A_obs_true), ...
           sin(I_obs_true)];

for i = 1:n_sources
    % 提取第i个磁源的独立参数
    x0 = X0_true(i);
    y0 = Y0_true(i);
    z0 = Z0_true(i);
    r = R_true(i);
    m = M_true(i);
    
    % 计算第i个磁源的磁矩
    m_mag = (4/3) * pi * r^3 * m;
    m_x = m_mag * cos(I_m_true) * cos(A_m_true);
    m_y = m_mag * cos(I_m_true) * sin(A_m_true);
    m_z = m_mag * sin(I_m_true);
    
    % 计算观测点到磁源的相对距离
    r_x = X - x0;
    r_y = Y - y0;
    r_z = Z_obs - z0;
    r = sqrt(r_x.^2 + r_y.^2 + r_z.^2) + 1e-6;  % 防除零
    r3 = r.^3;
    r5 = r.^5;
    
    % 磁矩与位置矢量的点积
    m_dot_r = m_x * r_x + m_y * r_y + m_z * r_z;
    
    % 计算异常磁场三分量
    B_x = (mu0/(4*pi)) * (3*m_dot_r.*r_x ./ r5 - m_x ./ r3);
    B_y = (mu0/(4*pi)) * (3*m_dot_r.*r_y ./ r5 - m_y ./ r3);
    B_z = (mu0/(4*pi)) * (3*m_dot_r.*r_z ./ r5 - m_z ./ r3);
    
    % 投影计算磁异常ΔT
    DeltaT_single = B_x*T00_obs(1) + B_y*T00_obs(2) + B_z*T00_obs(3);
    DeltaT_true = DeltaT_true + DeltaT_single;
end
% 单位转换：T → nT
DeltaT_true = DeltaT_true * 1e9;

%% ====================== 4. 生成带噪观测数据 ΔT_obs ======================
noise_level = 5;  % 噪声强度 (nT)
rng(666);  % 固定随机种子，保证复现性
DeltaT_obs = DeltaT_true + noise_level * randn(size(DeltaT_true));

%% ====================== 5. 正演结果可视化 ======================
figure('Color','w');
subplot(1,2,1);
contourf(X, Y, DeltaT_true, 50, 'LineStyle','none');
colorbar; xlabel('X (m)'); ylabel('Y (m)');
title('理论磁场异常分布 (nT)');
hold on;
scatter(X0_true, Y0_true, 100, 'r*', 'MarkerEdgeColor','k', 'LineWidth',2);
legend('磁场异常','真实磁源位置');
axis equal;

subplot(1,2,2);
contourf(X, Y, DeltaT_obs, 50, 'LineStyle','none');
colorbar; xlabel('X (m)'); ylabel('Y (m)');
title(['带噪观测磁场 (噪声=' num2str(noise_level) 'nT)']);
hold on;
scatter(X0_true, Y0_true, 100, 'r*', 'MarkerEdgeColor','k', 'LineWidth',2);
axis equal;

DeltaT_obs_use = mag_data(1,:,:)
%% ====================== 6. 反演算法：非线性最小二乘（支持独立参数反演） ======================
% 定义正演模型函数句柄
forward_fun = @(theta, xdata) forward_model(theta, xdata, X, Y, Z_obs, n_sources);

% 步骤1：设定参数初始值（偏离真实值，模拟无先验信息）
X0_init = X0_true + 100*randn(size(X0_true));  % 位置偏差1000m
Y0_init = Y0_true + 100*randn(size(Y0_true));
Z0_init = Z0_true -700;    % 埋深偏差200m
R_init = R_true + 20*randn(size(R_true));        % 半径偏差20m
M_init = M_true + 20*randn(size(M_true));        % 磁化强度偏差20A/m

% 方向参数初始值
A_obs_init = A_obs_true;
I_obs_init = I_obs_true;
A_m_init = A_m_true;%A_m_true + 0.1;
I_m_init = A_m_true;%I_m_true + 0.1;

% 反演参数向量：[X0(10), Y0(10), Z0(10), R(10), M(10), A_obs, I_obs, A_m, I_m]
theta_init = [X0_init, Y0_init, Z0_init, R_init, M_init, ...
              A_obs_init, I_obs_init, A_m_init, I_m_init];

% 步骤2：设定参数上下界（物理约束）
lb_XY = -15000*ones(1, n_sources);
ub_XY = 15000*ones(1, n_sources);
lb_Z0 = -2000*ones(1, n_sources);   % 埋深下界：-2000m
ub_Z0 = -500*ones(1, n_sources);    % 埋深上界：-500m
lb_R = 50*ones(1, n_sources);       % 半径下界：50m
ub_R = 200*ones(1, n_sources);      % 半径上界：200m
lb_M = 50*ones(1, n_sources);       % 磁化强度下界：50A/m
ub_M = 200*ones(1, n_sources);      % 磁化强度上界：200A/m
lb_dir = [0, 0, 0, 0];              % 方向角下界
ub_dir = [pi/2, pi/2, pi/2, pi/2];  % 方向角上界

lb = [lb_XY, lb_XY, lb_Z0, lb_R, lb_M, lb_dir];
ub = [ub_XY, ub_XY, ub_Z0, ub_R, ub_M, ub_dir];

% 步骤3：非线性最小二乘优化
options = optimoptions('lsqcurvefit', ...
    'Display','iter', ...
    'MaxFunctionEvaluations', 5e5, ...
    'MaxIterations', 2e4, ...
    'FunctionTolerance', 1e-10);

[theta_inv, resnorm] = lsqcurvefit(forward_fun, theta_init, [], DeltaT_obs(:), lb, ub, options);

% 步骤4：提取反演结果
X0_inv = theta_inv(1:n_sources);
Y0_inv = theta_inv(n_sources+1:2*n_sources);
Z0_inv = theta_inv(2*n_sources+1:3*n_sources);
R_inv = theta_inv(3*n_sources+1:4*n_sources);
M_inv = theta_inv(4*n_sources+1:5*n_sources);
A_obs_inv = theta_inv(5*n_sources+1);
I_obs_inv = theta_inv(5*n_sources+2);
A_m_inv = theta_inv(5*n_sources+3);
I_m_inv = theta_inv(5*n_sources+4);

% 步骤5：用反演参数计算拟合磁场
DeltaT_inv = forward_model(theta_inv, [], X, Y, Z_obs, n_sources);
DeltaT_inv = reshape(DeltaT_inv, size(X));
DeltaT_inv = DeltaT_inv * 1e9;  % 转换为nT

%% ====================== 7. 反演结果可视化 ======================
figure('Color','w','Position',[100,100,1200,400]);
subplot(1,3,1);
contourf(X, Y, DeltaT_true, 50, 'LineStyle','none');
colorbar; xlabel('X (m)'); ylabel('Y (m)');
title('理论磁场异常 (nT)');
hold on;
scatter(X0_true, Y0_true, 100, 'r*', 'MarkerEdgeColor','k', 'LineWidth',2);
axis equal;

subplot(1,3,2);
contourf(X, Y, DeltaT_obs, 50, 'LineStyle','none');
colorbar; xlabel('X (m)'); ylabel('Y (m)');
title(['带噪观测磁场 (噪声=' num2str(noise_level) 'nT)']);
hold on;
scatter(X0_true, Y0_true, 100, 'r*', 'MarkerEdgeColor','k', 'LineWidth',2);
axis equal;

subplot(1,3,3);
contourf(X, Y, DeltaT_inv, 50, 'LineStyle','none');
colorbar; xlabel('X (m)'); ylabel('Y (m)');
title('反演拟合磁场 (nT)');
hold on;
scatter(X0_inv, Y0_inv, 60, 'bo', 'MarkerFaceColor','b', 'MarkerEdgeColor','k');
legend('拟合磁场','反演磁源位置');
axis equal;

%% ====================== 8. 参数反演误差分析 ======================
disp('================ 反演结果与真实参数对比 ================');
disp(' ');
disp('---------------------- 磁源位置 ----------------------');
disp(['X坐标 真实值：' num2str(X0_true) '']);
disp(['X坐标 反演值：' num2str(round(X0_inv)) '  平均误差：' num2str(round(mean(abs(X0_inv-X0_true)))) 'm']);
disp(['Y坐标 真实值：' num2str(Y0_true) '']);
disp(['Y坐标 反演值：' num2str(round(Y0_inv)) '  平均误差：' num2str(round(mean(abs(Y0_inv-Y0_true)))) 'm']);
disp(' ');
disp('---------------------- 每个磁源独立参数 ----------------------');
for i = 1:n_sources
    fprintf('磁源 %d: Z0真实值=%d, 反演值=%d, 误差=%dm | R真实值=%d, 反演值=%d, 误差=%dm | M真实值=%d, 反演值=%d, 误差=%dA/m\n',...
        i, Z0_true(i), round(Z0_inv(i)), abs(Z0_inv(i)-Z0_true(i)),...
        R_true(i), round(R_inv(i)), abs(R_inv(i)-R_true(i)),...
        M_true(i), round(M_inv(i)), abs(M_inv(i)-M_true(i)));
end
disp(' ');
disp('---------------------- 方向参数 ----------------------');
disp(['磁偏角 A_obs 真实值：' num2str(round(A_obs_true*180/pi)) '°  反演值：' num2str(round(A_obs_inv*180/pi)) '°  误差：' num2str(round(abs(A_obs_inv-A_obs_true)*180/pi)) '°']);
disp(['磁倾角 I_obs 真实值：' num2str(round(I_obs_true*180/pi)) '°  反演值：' num2str(round(I_obs_inv*180/pi)) '°  误差：' num2str(round(abs(I_obs_inv-I_obs_true)*180/pi)) '°']);
disp(['磁矩方位角 A_m 真实值：' num2str(round(A_m_true*180/pi)) '°  反演值：' num2str(round(A_m_inv*180/pi)) '°  误差：' num2str(round(abs(A_m_inv-A_m_true)*180/pi)) '°']);
disp(['磁矩倾角 I_m 真实值：' num2str(round(I_m_true*180/pi)) '°  反演值：' num2str(round(I_m_inv*180/pi)) '°  误差：' num2str(round(abs(I_m_inv-I_m_true)*180/pi)) '°']);
disp(' ');
disp(['拟合残差平方和：' num2str(resnorm)]);

%% ====================== 正演模型子函数（支持独立参数） ======================
function DeltaT_cal = forward_model(theta, xdata, X, Y, Z_obs, n_sources)
    % 提取反演参数
    X0 = theta(1:n_sources);
    Y0 = theta(n_sources+1:2*n_sources);
    Z0 = theta(2*n_sources+1:3*n_sources);
    R = theta(3*n_sources+1:4*n_sources);
    M = theta(4*n_sources+1:5*n_sources);
    A_obs = theta(5*n_sources+1);
    I_obs = theta(5*n_sources+2);
    A_m = theta(5*n_sources+3);
    I_m = theta(5*n_sources+4);
    
    % 观测投影方向单位矢量
    T00_obs = [cos(I_obs)*cos(A_obs), cos(I_obs)*sin(A_obs), sin(I_obs)];
    
    mu0 = 4*pi*1e-7;
    DeltaT_cal = zeros(size(X));
    
    for i = 1:n_sources
        x0 = X0(i); y0 = Y0(i); z0 = Z0(i); r = R(i); m = M(i);
        % 计算单个磁源磁矩
        m_mag = (4/3)*pi*r^3 * m;
        m_x = m_mag * cos(I_m) * cos(A_m);
        m_y = m_mag * cos(I_m) * sin(A_m);
        m_z = m_mag * sin(I_m);
        
        % 距离计算
        r_x = X - x0; r_y = Y - y0; r_z = Z_obs - z0;
        r = sqrt(r_x.^2 + r_y.^2 + r_z.^2) + 1e-6;
        r3 = r.^3; r5 = r.^5;
        
        m_dot_r = m_x*r_x + m_y*r_y + m_z*r_z;
        % 磁场计算
        B_x = (mu0/(4*pi)) * (3*m_dot_r.*r_x./r5 - m_x./r3);
        B_y = (mu0/(4*pi)) * (3*m_dot_r.*r_y./r5 - m_y./r3);
        B_z = (mu0/(4*pi)) * (3*m_dot_r.*r_z./r5 - m_z./r3);
        
        DeltaT_single = B_x*T00_obs(1) + B_y*T00_obs(2) + B_z*T00_obs(3);
        DeltaT_cal = DeltaT_cal + DeltaT_single;
    end
    DeltaT_cal = DeltaT_cal * 1e9;  % 单位转换 T→nT
    DeltaT_cal = DeltaT_cal(:);     % 转为列向量适配lsqcurvefit
end