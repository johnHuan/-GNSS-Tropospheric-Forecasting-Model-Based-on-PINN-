% 从Excel文件加载数据
file_path = "D:\Recently research\中心点\point1_5_pred\compare_pred\point1.xlsx";
data = readtable(file_path);

% 提取数据
time = datetime(data.time, 'InputFormat', 'yyyy-MM-dd HH:mm:ss');  % 转换时间格式
ZWD_true = data.ZWD;  % 真实ZWD值
PINN_PRED = data.PINN;  % PINN预测ZWD值
SAAS_PRED = data.saas;  % saastamoinen模型预测ZWD值
DNN_PRED = data.DNN;  % DNN预测ZWD值


% 创建图形窗口
figure;
% 设置figure窗口的位置和大小：左下角为 [left, bottom]，窗口大小为 [width, height]
set(gcf, 'Position', [500,500, 800, 350]);  % 这里的800和600是您希望的窗口宽度和高度
hold on;

% 绘制真实值和预测值
% plot(time, ZWD_true, '-o', 'DisplayName', 'True', 'LineWidth', 0.8);  % 真实值
% plot(time, SAAS_PRED, '-s', 'DisplayName', 'saastamoinen', 'LineWidth', 0.8);  % saastamoinen模型预测ZWD值
% plot(time, DNN_PRED, '-s', 'DisplayName', 'DNN', 'LineWidth', 0.8);  % DNN预测ZWD值

% plot(time, PINN_PRED , '-x', 'DisplayName', 'PINN', 'LineWidth', 0.8);  % PINN预测ZWD值

plot(time, ZWD_true, '-', 'DisplayName', 'True', 'LineWidth', 1, 'Color', [0, 0, 1]);  % 真实值（蓝色）
plot(time, SAAS_PRED, '-', 'DisplayName', 'saastamoinen', 'LineWidth', 1, 'Color', [0, 1, 1]);  % saastamoinen模型预测ZWD值（红色）
plot(time, DNN_PRED, '-', 'DisplayName', 'DNN', 'LineWidth', 1, 'Color', [0, 1, 0]);  % DNN预测ZWD值（绿色）

plot(time, PINN_PRED, '-', 'DisplayName', 'PINN', 'LineWidth', 1, 'Color', [1, 0, 0]);  % PINN预测ZWD值（青色）

% 添加标签和图例
xlabel('Time', 'FontName', 'Times New Roman', 'FontSize', 12);  % x轴标签
ylabel('ZWD True Value', 'FontName', 'Times New Roman', 'FontSize', 12);  % y轴标签
% 设置y轴范围
ylim([-0.05 0.55]);  % 设置y轴范围为-0.1到0.5
% title('真实值与预测值的比较', 'FontName', 'Times New Roman', 'FontSize', 14);  % 标题（此行可选）
 % 显示图例
legend('show', 'FontName', 'Times New Roman', 'FontSize', 12, 'Orientation', 'horizontal');
Position = [0.5, 1.05, 0.3, 0.05];  % 调整图例位置，0.5 表示居中，1.05 将图例稍微往上移


% 格式化x轴，方便阅读
% xtickformat('yyyy-MM-dd HH:mm:ss');  % 设置x轴日期格式
xtickformat('yyyy-MM-dd');
xtickangle(30);  % 旋转x轴标签45度，提高可读性

% 设置整个图形的字体
set(gca, 'FontName', 'Times New Roman', 'FontSize', 12);  % 设置坐标轴的字体

grid on;
hold off; 
