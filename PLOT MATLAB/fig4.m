% 读取数据
data = readtable("D:\Recently research\中心点\point1_5_pred\test\图\R².xlsx");

% 提取数据
stations = data.station;  % 站点名
saastamoi = data.Saastamoinen;  % Saastamoi方法R²
DNN = data.DNN;  % DNN方法R²
PINN = data.PINN;  % PINN方法R²
dat = data.data;
ph=data.phy;

% 设置柱状图的宽度
barWidth = 0.25;

% 创建一个新的图形窗口
figure;
set(gcf, 'Position', [450, 450, 400, 320]);  % 设置窗口大小
hold on;

% 设置每种方法的柱状图位置
x = 1:length(stations);
hold on;


SAAS_color = hex2rgb('#F08385');  % 红
DNN_color = hex2rgb('#FCB366');  % 橙
PINN_color = hex2rgb('#9DD0FB');  % 蓝
data_color = hex2rgb('#D15D6B');%红
phy_color = hex2rgb('#7FC67E');%绿

% 绘制每种方法的柱状图
% b1 = bar(x - barWidth, saastamoi, barWidth); % Saastamoinen 
% b1.FaceColor = SAAS_color; % 设置颜色
% b2 = bar(x, DNN, barWidth); % DNN 
% b2.FaceColor = DNN_color; % 设置颜色
% b3 = bar(x + barWidth, PINN, barWidth); % PINN 
% b3.FaceColor = PINN_color; % 设置颜色

b1 = bar(x - barWidth, dat, barWidth);
b1.FaceColor = data_color;
b2 = bar(x, PINN, barWidth);
b2.FaceColor = PINN_color;
b3 = bar(x + barWidth,ph , barWidth); 
b3.FaceColor = phy_color;
% 设置坐标轴标签
xticks(x);
xticklabels(stations);
% xlabel('Station');
% % ylabel('R^2');
% ylabel('RMSE')
% title('R^2 Comparison of Different Methods');

set(gca, 'FontName', 'Times New Roman', 'FontSize', 14); % 设置坐标轴字体
% xlabel('Station', 'FontName', 'Times New Roman', 'FontSize', 12); % 设置x轴标签字体
ylabel('R^2', 'FontName', 'Times New Roman', 'FontSize', 16); % 设置y轴标签字体
% ylabel('RMSE', 'FontName', 'Times New Roman', 'FontSize', 16); % 设置y轴标签字体
% ylabel('MAE', 'FontName', 'Times New Roman', 'FontSize', 16); % 设置y轴标签字体
% title('R^2 Comparison of Different Methods', 'FontName', 'Times New Roman', 'FontSize', 12); % 设置标题字体



% 设置 y 轴范围为 0 到 1.2
%R²
ylim([0 1.1]);           % 设置y轴显示范围
yticks(0:0.2:1);         % 设置y轴的刻度从0到1（步长为0.1）
%RMSE
% ylim([0 0.06]);           % 设置y轴显示范围
%MAE
% ylim([0 0.05]);           % 设置y轴显示范围

% 添加横向图例，并上移图例
% h_legend = legend([b1, b2, b3], {'Saas', 'DNN', 'PINN'}, 'Location', 'Best', 'Orientation', 'horizontal');
h_legend = legend([b1, b2, b3], {'λ=0', 'λ=0.5', 'λ=1'}, 'Location', 'Best', 'Orientation', 'horizontal');
% 手动调整图例位置，增加 bottom 值来上移图例
h_legend.Position = [0.52 - 0.1, 0.9, 0.3, 0.05];  % [left, bottom, width, height]
% 调整图例的字体大小
set(h_legend, 'LineWidth', 0.5,'FontSize', 13);   

% 设置上轴和右轴的线，但不标注刻度
set(gca, 'Box', 'on');  % 显示上边框和右边框
set(gca, 'XAxisLocation', 'bottom');  % 确保x轴在底部
set(gca, 'YAxisLocation', 'left');  % 确保y轴在左侧


% 显示网格
grid on;
hold off;

% 将坐标轴向左移动
ax = gca;  % 获取当前坐标轴
pos = ax.Position;  % 获取当前坐标轴的位置
ax.Position = [pos(1)-0.01, pos(2)-0.02, pos(3)*1.13, pos(4)*1.09];  % 向左移动坐标轴

function rgb = hex2rgb(hex)
    % 将十六进制颜色值转换为RGB值
    hex = strrep(hex, '#', '');  % 去掉 '#' 符号
    rgb = reshape(sscanf(hex, '%2x') ./ 255, 1, 3);
end
