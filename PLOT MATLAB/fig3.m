% 从Excel文件加载数据
file_path ="D:\Recently research\验证\RF_验证_point1_5_pred\RF_compare_pred\RF_point5.xlsx";
data = readtable(file_path);

% 提取数据
time = datetime(data.time, 'InputFormat', 'yyyy-MM-dd HH:mm:ss');  % 转换时间格式
ZWD_true = data.ZWD_interp;  % 真实ZWD值
PINN_PRED = data.PINN;  % PINN预测ZWD值
SAAS_PRED = data.saas;  % saastamoinen模型预测ZWD值
DNN_PRED = data.DNN;  % DNN预测ZWD值
% LSTM_PRED = data.LSTM;  % LSTM预测ZWD值
dat = data.data;
ph=data.phy;

% 计算残差（预测值 - 真实值）
residual_PINN = PINN_PRED - ZWD_true;
residual_SAAS = SAAS_PRED - ZWD_true;
residual_DNN = DNN_PRED - ZWD_true;
% residual_LSTM = LSTM_PRED - ZWD_true;
residual_data = dat - ZWD_true;
residual_phy = ph - ZWD_true;
% 创建图形窗口
figure;
% 设置figure窗口的位置和大小：左下角为 [left, bottom]，窗口大小为 [width, height]
set(gcf, 'Position', [300, 500, 800, 320]);  % 设置窗口大小
hold on;

% 绘制左侧坐标轴的真实值和预测值
yyaxis left;
% 颜色定义（十六进制格式）
ZWD_true_color = hex2rgb('#5AACFD');  % 蓝
SAAS_PRED_color = hex2rgb('#F45351');  % 红
DNN_PRED_color = hex2rgb('#F1AD00');  % 橙
PINN_PRED_color = hex2rgb('#9467B9');  % 紫
data_pred_color = hex2rgb('#F45351');%红
phy_pred_color = hex2rgb('#40794D');%绿


% 绘制图形,十六进制
plot(time, ZWD_true, '-', 'DisplayName', 'True', 'LineWidth', 1.1, 'Color', ZWD_true_color);  % 真实值（蓝色）
plot(time, SAAS_PRED, '-', 'DisplayName', 'saastamoinen', 'LineWidth', 1.1, 'Color', SAAS_PRED_color);  % saastamoinen模型预测ZWD值（青色）
plot(time, DNN_PRED, '-', 'DisplayName', 'DNN', 'LineWidth', 1.1, 'Color', DNN_PRED_color);  % DNN预测ZWD值（绿色）
% plot(time, dat, '-', 'DisplayName', 'saastamoinen', 'LineWidth', 1.1, 'Color', data_pred_color);  % data
plot(time, PINN_PRED, '-', 'DisplayName', 'PINN', 'LineWidth', 1.1, 'Color', PINN_PRED_color);  % PINN预测ZWD值（红色）
% plot(time, ph, '-', 'DisplayName', 'DNN', 'LineWidth', 1.1, 'Color', phy_pred_color);  % phy

%RGB格式
% plot(time, ZWD_true, '-', 'DisplayName', 'True', 'LineWidth', 1.1, 'Color', [0.4, 0.2, 1]);  % 真实值（蓝色）
% plot(time, SAAS_PRED, '-', 'DisplayName', 'saastamoinen', 'LineWidth', 1.1, 'Color', [0.4, 1, 1]);  % saastamoinen模型预测ZWD值（青色）
% plot(time, DNN_PRED, '-', 'DisplayName', 'DNN', 'LineWidth', 1.1, 'Color', [0.3, 1, 0.4]);  % DNN预测ZWD值（绿色）
% plot(time, dat, '-', 'DisplayName', 'saastamoinen', 'LineWidth', 1.1, 'Color', [0.4, 1, 1]);  % saastamoinen模型预测ZWD值（青色）
% plot(time, PINN_PRED, '-', 'DisplayName', 'PINN', 'LineWidth', 1.1, 'Color', [1, 0.3, 0.2]);  % PINN预测ZWD值（红色）
% % plot(time, ph, '-', 'DisplayName', 'DNN', 'LineWidth', 1.1, 'Color', [0.3, 1, 0.4]);  % DNN预测ZWD值（绿色）

% 添加左侧y轴标签
% ylabel('ZWD True Value', 'FontName', 'Times New Roman', 'FontSize', 14);  % y轴标签
ylabel('ZWD Interp Value', 'FontName', 'Times New Roman', 'FontSize', 14);  % y轴标签


% 设置y轴范围
ylim([-0.05 0.55]);  % 设置y轴范围为-0.05到0.55
% 调整右侧y轴刻度间距
yticks(-0.05:0.1:0.55);  % 设置y轴刻度从-0.1到0.1，间隔为0.05
% 绘制右侧坐标轴的残差图
yyaxis right;

% 颜色定义（十六进制格式）
residual_SAAS_color = hex2rgb('#F08385');  % 淡红
residual_DNN_color = hex2rgb('#FCB366');  % 淡橙
residual_data_color = hex2rgb('#F08385');  % 淡红
residual_PINN_color = hex2rgb('#BF9DC7');  % 淡紫
residual_phy_color = hex2rgb('#009366');
residual_LSTM_color = hex2rgb('#009366');

plot(time, residual_SAAS, '-', 'DisplayName', 'SAAS Residual', 'LineWidth', 1.1, 'Color', residual_SAAS_color);  % SAAS残差（青色）
plot(time, residual_DNN, '-', 'DisplayName', 'DNN Residual', 'LineWidth', 1.1, 'Color', residual_DNN_color);  % DNN残差（绿色）
% plot(time, residual_data, '-', 'DisplayName', 'SAAS Residual', 'LineWidth', 1.1, 'Color', residual_data_color);  % SAAS残差（青色）
plot(time, residual_PINN, '-', 'DisplayName', 'PINN Residual', 'LineWidth', 1.1, 'Color', residual_PINN_color);  % PINN残差（红色）
% plot(time, residual_phy, '-', 'DisplayName', 'DNN Residual', 'LineWidth', 1.1, 'Color', residual_phy_color);  % DNN残差（绿色）
% plot(time, residual_LSTM, '-', 'DisplayName', 'LSTM Residual', 'LineWidth', 1, 'Color', [0, 0, 1]);  % LSTM残差（蓝色）

% 添加右侧y轴标签
ylabel('Residual', 'FontName', 'Times New Roman', 'FontSize', 14);  % y轴标签

% 设置右侧y轴范围
ylim([-0.2 0.8]);  % 设置y轴范围为-0.1到0.1

% 调整右侧y轴刻度间距
yticks(-0.2:0.2:0.8);  % 设置y轴刻度从-0.1到0.1，间隔为0.05

% 添加x轴标签
xlabel('Time', 'FontName', 'Times New Roman', 'FontSize', 14);  % x轴标签

% 显示图例
% legend({'Interp', 'saastamoinen', 'DNN', 'PINN'}, 'FontName', 'Times New Roman', 'FontSize', 14, 'Orientation', 'horizontal', 'Location', 'northoutside', 'Position', [0.48, 0.915, 0.035, 0.05]);
% legend({'Interp', 'λ=0', 'λ=0.5', 'λ=1'}, 'FontName', 'Times New Roman', 'FontSize', 14, 'Orientation', 'horizontal', 'Location', 'northoutside', 'Position', [0.48, 0.915, 0.035, 0.05]);
% 格式化x轴，方便阅读
xtickformat('yyyy-MM-dd');
xtickangle(45);  % 旋转x轴标签，便于阅读

% 设置整个图形的字体
set(gca, 'FontName', 'Times New Roman', 'FontSize', 14);  % 设置坐标轴的字体

grid on;
hold off;
% 调整坐标轴位置，使x轴向左移动
ax = gca;  % 获取当前坐标轴
pos = ax.Position;  % 获取当前坐标轴的位置
ax.Position = [pos(1) - 0.04, pos(2) + 0.055, pos(3)*1.075, pos(4)];  % 向左移动坐标轴

function rgb = hex2rgb(hex)
    % 将十六进制颜色值转换为RGB值
    hex = strrep(hex, '#', '');  % 去掉 '#' 符号
    rgb = reshape(sscanf(hex, '%2x') ./ 255, 1, 3);
end