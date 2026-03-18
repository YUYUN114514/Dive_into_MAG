% 正演仿真模块（生成理论磁场数据）
% 磁矩方向跟磁偏角磁倾角的方向是一致的。
clear; clc; close all;

%% ====================== 1. 设定磁源真实参数 ======================
% 磁源地面投影坐标 (m)
X0_true = [0, -3000, 3000, 5000, 5100]; 
Y0_true = [0, -3000, 3000, -5000, -5000];
Z0_true = -1000;   % 埋深（负号表示地下，m）
R_true = 100;      % 球体半径 (m)
M_true = 100;      % 磁化强度 (A/m)
A_true = 70 * pi/180;  % 磁偏角 (rad)
I_true = 70 * pi/180;  % 磁倾角 (rad)

% 计算真实磁矩
m_true = (4/3) * pi * R_true^3 * M_true;
mu0 = 4*pi*1e-7;   % 真空磁导率

%% ====================== 2. 生成观测网格 ======================
% 200m 高度平面，10km×10km 网格，步长 200m
x_range = -10000:200:10000;
y_range = -10000:200:10000;
[X, Y] = meshgrid(x_range, y_range);
Z_obs = 200;  % 观测高度 (m)

%% ====================== 3. 正演计算理论磁场 ΔT_true ======================
DeltaT_true = zeros(size(X));
n_sources = length(X0_true);

for i = 1:n_sources
    x0 = X0_true(i);
    y0 = Y0_true(i);
    z0 = Z0_true;
    
    % 计算观测点到磁源中心的相对距离
    r_x = X - x0;
    r_y = Y - y0;
    r_z = Z_obs - z0;
    r = sqrt(r_x.^2 + r_y.^2 + r_z.^2) + 1e-6;  % 加极小值避免除零
    r5 = r.^5;
    
    % 磁场异常分项计算（修正原代码的 R 错误）
    term1 = (2 * r_z.^2 - r_x.^2 - r_y.^2) * sin(I_true)^2;
    term2 = (2 * r_x.^2 - r_y.^2 - r_z.^2) * cos(I_true)^2 * cos(A_true)^2;
    term3 = (2 * r_y.^2 - r_x.^2 - r_z.^2) * cos(I_true)^2 * sin(A_true)^2;
    term4 = -3 * r_x .* r_z * sin(2*I_true) * cos(A_true);
    term5 = 3 * r_x .* r_y * cos(I_true)^2 * sin(2*A_true);
    term6 = -3 * r_y .* r_z * sin(2*I_true) * sin(A_true);
    
    % 叠加当前磁源的磁场贡献
    DeltaT_true = DeltaT_true + (mu0/(4*pi)) * (m_true ./ r5) .* (term1+term2+term3+term4+term5+term6);
end

% 单位转换：T → nT（地磁常用单位）
DeltaT_true = DeltaT_true * 1e9;

%% ====================== 4. 生成带噪观测数据 ΔT_obs ======================
% 加入 5nT 的高斯白噪声（模拟实测噪声）
noise_level = 5;
rng(666);  % 固定随机种子，保证实验可复现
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


%% ====================== 6. 反演算法：非线性最小二乘 ======================
% 定义正演模型函数句柄
forward_fun = @(theta, xdata) forward_model(theta, xdata, X, Y, Z_obs);

% 步骤1：设定参数初始值（故意偏离真实值，模拟无先验信息的情况）
X0_init = X0_true + 500*randn(size(X0_true));  % 初始位置偏差 500m
Y0_init = Y0_true + 500*randn(size(Y0_true));
Z0_init = Z0_true - 200;  % 初始埋深偏差 200m
R_init = R_true + 20;     % 初始半径偏差 20m
M_init = M_true + 30;     % 初始磁化强度偏差 30A/m
A_init = A_true + 0.1;    % 初始角度偏差 0.1rad
I_init = I_true + 0.1;

% 反演参数向量：[X0(5个), Y0(5个), Z0, R, M, A, I]
theta_init = [X0_init, Y0_init, Z0_init, R_init, M_init, A_init, I_init];

% 步骤2：设定参数上下界（物理约束）
lb = [-15000*ones(1,5), -15000*ones(1,5), -2000, 50, 50, 0, 0];   % 下界
ub = [15000*ones(1,5), 15000*ones(1,5), -500, 200, 200, pi/2, pi/2]; % 上界

% 步骤3：非线性最小二乘优化（lsqcurvefit 是核心函数）
options = optimoptions('lsqcurvefit', ...
    'Display','iter', ...  % 显示迭代过程
    'MaxFunctionEvaluations', 1e4, ...
    'MaxIterations', 1e3);

[theta_inv, resnorm] = lsqcurvefit(forward_fun, theta_init, [], DeltaT_obs(:), lb, ub, options);

% 步骤4：提取反演结果
X0_inv = theta_inv(1:5);
Y0_inv = theta_inv(6:10);
Z0_inv = theta_inv(11);
R_inv = theta_inv(12);
M_inv = theta_inv(13);
A_inv = theta_inv(14);
I_inv = theta_inv(15);

% 步骤5：用反演参数计算拟合磁场
DeltaT_inv = forward_model(theta_inv,[], X, Y, Z_obs);
DeltaT_inv = reshape(DeltaT_inv, size(X)); % 转回网格矩阵，用于绘图
DeltaT_inv = DeltaT_inv * 1e9;  % 转换为 nT

% ---------------------- 3.1 磁场分布对比图 ----------------------
figure('Color','w','Position',[100,100,1000,400]);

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
% 核心修正：删除 MarkerSize，改用 SizeData 或直接写大小
scatter(X0_inv, Y0_inv, 6, 'bo', 'MarkerFaceColor','b');
axis equal;

%% ====================== 8. 参数反演误差分析 ======================
disp('================ 反演结果与真实参数对比 ================');
disp(['磁源X坐标 真实值：' num2str(X0_true) ' 反演值：' num2str(round(X0_inv))]);
disp(['磁源Y坐标 真实值：' num2str(Y0_true) ' 反演值：' num2str(round(Y0_inv))]);
disp(['埋深 Z0  真实值：' num2str(Z0_true) 'm  反演值：' num2str(round(Z0_inv)) 'm  误差：' num2str(abs(Z0_inv-Z0_true)) 'm']);
disp(['半径 R    真实值：' num2str(R_true) 'm  反演值：' num2str(round(R_inv)) 'm  误差：' num2str(abs(R_inv-R_true)) 'm']);
disp(['磁化强度 M 真实值：' num2str(M_true) 'A/m 反演值：' num2str(round(M_inv)) 'A/m 误差：' num2str(abs(M_inv-M_true)) 'A/m']);
disp(['拟合残差平方和：' num2str(resnorm)]);

%% ====================== 正演模型函数（子函数） ======================
function DeltaT_cal = forward_model(theta, xdata, X, Y, Z_obs)
    % theta: 反演参数向量
    % xdata: 占位参数（lsqcurvefit 要求，函数内部不用）
    % X,Y: 观测网格坐标
    % Z_obs: 观测高度
    X0 = theta(1:5);
    Y0 = theta(6:10);
    Z0 = theta(11);
    R = theta(12);
    M = theta(13);
    A = theta(14);
    I = theta(15);
    
    mu0 = 4*pi*1e-7;
    m = (4/3)*pi*R^3 * M;
    DeltaT_cal = zeros(size(X));
    n_sources = length(X0);
    
    for i = 1:n_sources
        x0 = X0(i); y0 = Y0(i); z0 = Z0;
        r_x = X - x0; r_y = Y - y0; r_z = Z_obs - z0;
        r = sqrt(r_x.^2 + r_y.^2 + r_z.^2) + 1e-6;
        r5 = r.^5;
        
        term1 = (2 * r_z.^2 - r_x.^2 - r_y.^2) * sin(I)^2;
        term2 = (2 * r_x.^2 - r_y.^2 - r_z.^2) * cos(I)^2 * cos(A)^2;
        term3 = (2 * r_y.^2 - r_x.^2 - r_z.^2) * cos(I)^2 * sin(A)^2;
        term4 = -3 * r_x .* r_z * sin(2*I) * cos(A);
        term5 = 3 * r_x .* r_y * cos(I)^2 * sin(2*A);
        term6 = -3 * r_y .* r_z * sin(2*I) * sin(A);
        
        DeltaT_cal = DeltaT_cal + (mu0/(4*pi)) * (m ./ r5) .* (term1+term2+term3+term4+term5+term6);
    end
    DeltaT_cal = DeltaT_cal * 1e9;
    DeltaT_cal = DeltaT_cal(:); % 转为列向量
end