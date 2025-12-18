%% ====== 读 Excel 并绘制 ZWD vs ZWD_pred 点密度图 ======
clear; clc;

% Excel 文件路径
file_path = "D:\Recently research\验证\1\test\RF_data_point5_pred_test.xlsx"
% 读表
T = readtable(file_path);

% 取出真实值和预测值（列名确保是 ZWD 和 ZWD_pred）
x = T.ZWD_interp;        % 真实 ZWD
y = T.ZWD_pred;   % 预测 ZWD
true
% 去掉 NaN（以防万一）
valid_idx = ~(isnan(x) | isnan(y));
x = x(valid_idx);
y = y(valid_idx);

% -------- 计算评价指标 --------
err  = y - x;
MAE  = mean(abs(err));
RMSE = sqrt(mean(err.^2));

R = corrcoef(x, y);       % 相关系数矩阵
R2 = R(1,2)^2;            % R²

% 打包到 derror 中（这里顺序：R², RMSE, MAE）
derror = [R2, RMSE, MAE];

% -------- 调用点密度绘图函数 --------
figure;
% 设置figure窗口的位置和大小：左下角为 [left, bottom]，窗口大小为 [width, height]
set(gcf, 'Position', [1000,1000, 320, 280]);  % 这里的800和600是您希望的窗口宽度和高度
scatter_plot_ZWD(x, y, derror);

% % 调整坐标轴，使得图形尽量填满整个区域
% axis tight;
% 
% % 调整边距，减少空白区域
% set(gca, 'LooseInset', get(gca, 'TightInset'));

function scatter_plot_ZWD(x, y, derror)
% 点状密度图（ZWD vs ZWD_pred）
% derror = [R2, RMSE, MAE]

% -------------------- 改变密度箱子个数 ------------------
numbins = 50;
% ------------------------------------------------------

X = x;
Y = y;

% 找到最大值，设置图的范围
MaxSP = max(x);
MaxV  = max(y);
Maxi  = 1.1 * max(MaxSP, MaxV);

% 计算二维直方图来表示密度
[values, centers] = hist3([X Y], [numbins numbins]);
centers_X = centers{1};
centers_Y = centers{2};

binsize_X = abs(centers_X(2) - centers_X(1)) / 2;
binsize_Y = abs(centers_Y(2) - centers_Y(1)) / 2;

bins_X = zeros(numbins, 2);
bins_Y = zeros(numbins, 2);
for i = 1:numbins
    bins_X(i,1) = centers_X(i) - binsize_X;
    bins_X(i,2) = centers_X(i) + binsize_X;
    bins_Y(i,1) = centers_Y(i) - binsize_Y;
    bins_Y(i,2) = centers_Y(i) + binsize_Y;
end

scatter_COL = zeros(length(X), 1);
onepercent  = max(1, round(length(X) / 100));

for i = 1:length(X)
    if mod(i, onepercent) == 0
        fprintf('.');
    end

    % ------- 找到当前点所属的 X bin -------
    last_higher_X = NaN;
    id_X = NaN;
    c_X = X(i);
    last_lower_X = find(c_X >= bins_X(:,1));
    if ~isempty(last_lower_X)
        last_lower_X = last_lower_X(end);
    else
        last_higher_X = find(c_X <= bins_X(:,2));
        if ~isempty(last_higher_X)
            last_higher_X = last_higher_X(1);
        end
    end
    if ~isnan(last_lower_X)
        id_X = last_lower_X;
    elseif ~isnan(last_higher_X)
        id_X = last_higher_X;
    end

    % ------- 找到当前点所属的 Y bin -------
    last_higher_Y = NaN;
    id_Y = NaN;
    c_Y = Y(i);
    last_lower_Y = find(c_Y >= bins_Y(:,1));
    if ~isempty(last_lower_Y)
        last_lower_Y = last_lower_Y(end);
    else
        last_higher_Y = find(c_Y <= bins_Y(:,2));
        if ~isempty(last_higher_Y)
            last_higher_Y = last_higher_Y(1);
        end
    end
    if ~isnan(last_lower_Y)
        id_Y = last_lower_Y;
    elseif ~isnan(last_higher_Y)
        id_Y = last_higher_Y;
    end

    scatter_COL(i) = values(id_X, id_Y);
end

% ---------- 拟合直线 ----------
p  = polyfit(x, y, 1);
ax = linspace(0, 0.55, 2000);
ay = p(1) * ax + p(2);

% 拟合直线公式字符串
Str_yx = sprintf('Y = %.2f X %+ .2f', p(1), p(2));

% ---------- 画点密度散点 ----------
% scatter(x, y, 50, scatter_COL, '.');%正方形
scatter(x, y, 20, scatter_COL, 'o', 'filled');
hold on;
colormap(parula);%颜色单一
% map = [  % 伪代码示例
%     0.42 0.28 0.16   % 深棕色 dark brown
%     0.00 0.02 0.30   % 深蓝 deep blue
%     0.10 0.10 0.60   % 蓝紫 blue-violet
%     0.40 0.00 0.70   % 紫色 violet
%     0.75 0.00 0.75   % 品红 magenta
%     0.90 0.10 0.40   % 红粉 red-pink
%     0.98 0.55 0.15   % 橙 orange
%     0.98 0.85 0.20   % 黄 orange-yellow
%     0.99 0.97 0.85   % 亮黄白 light yellow-white
% ];
% colormap(map);
cb = colorbar;
% 调整颜色条的大小
cb.Position = [0.88, 0.14, 0.05, 0.78];  % [left, bottom, width, height]
% cb.Label.String = 'Point density';
% cb.Label.FontName = 'Times New Roman';
% cb.Label.FontSize = 12;              % 可选：字号

xlabel('ZWD (Interp)',   'FontSize', 12, 'FontName', 'Times New Roman');
ylabel('ZWD (Pred)',   'FontSize', 12, 'FontName', 'Times New Roman');

% 坐标轴范围
xlim([0 0.55]);
ylim([0 0.55]);
axis square;

% ---------- 画拟合曲线 ----------
plot(ax, ay, 'r', 'LineWidth', 1.5);
hold on;

% ---------- 画 y = x 参考线 ----------
bx = linspace(0, 0.55, 2000);
plot(bx, bx, 'k--', 'LineWidth', 1.2);
hold on;

% ---------- 指标文字：R², RMSE, MAE ----------
R2  = derror(1);
RMSE = derror(2);
MAE  = derror(3);

% 使用相对位置，避免不同数据范围时被截断
tx = 0.05 * 0.55;
ty1 = 0.95 * 0.55;
ty2 = 0.88 * 0.55;
ty3 = 0.81 * 0.55;
ty4 = 0.74 * 0.55;

text(tx, ty1, Str_yx,               'FontSize', 12, 'FontName', 'Times New Roman');
text(tx, ty2, sprintf('R^2  = %.3f',   R2),      'FontSize', 12, 'FontName', 'Times New Roman');
text(tx, ty3, sprintf('RMSE = %.3f',   RMSE),    'FontSize', 12, 'FontName', 'Times New Roman');
text(tx, ty4, sprintf('MAE  = %.3f',   MAE),     'FontSize', 12, 'FontName', 'Times New Roman');

% title('ZWD vs ZWD\_pred（点密度图）', 'FontSize', 12);
box on;
grid on;
set(gca, 'LineWidth', 1.2);

fprintf('\n'); % 换行，防止命令行打印在一起
end
