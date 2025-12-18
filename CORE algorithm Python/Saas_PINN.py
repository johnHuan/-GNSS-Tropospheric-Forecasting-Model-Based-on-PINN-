import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# ================================
# Matplotlib 字体设置（支持中文）
# ================================
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 12

# ================================
# 路径设置
# ================================
file_path = r"D:\Recently research\中心点\1\1_center_point.xlsx"
save_path = r"C:\Users\ZHANG\Desktop\Result\point1_pred.xlsx"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ================================
# 1) 读取数据
# ================================
df = pd.read_excel(file_path)

# 读取列
lat_deg = df["lat_center"].astype(float).values
h_m = df["elev_center"].astype(float).values
zwd_obs = df["ZWD"].astype(float).values.reshape(-1, 1)
tem_C = df["TEM"].astype(float).values
rhu_pct = df["RHU"].astype(float).values  # 第9列，相对湿度 %

# 自变量（12个特征）
X = df.iloc[:, 5:17].values
y = zwd_obs

# ================================
# 2) Saastamoinen 模型物理约束 (使用 RHU)
# ================================
phi_rad = np.deg2rad(lat_deg).reshape(-1, 1)
Ts_K = (tem_C.reshape(-1, 1) + 273.15)

# 重力因子 f(φ,h)（与原代码保持一致：h 使用米）
f_phi_h = 1.0 - 0.00266 * np.cos(2.0 * phi_rad) - 0.00028 * h_m.reshape(-1, 1)

# 饱和水汽压（Tetens公式, hPa）
e_sat = 6.1094 * np.exp((17.625 * tem_C.reshape(-1, 1)) / (tem_C.reshape(-1, 1) + 243.04))
# 实际水汽压 e (hPa)
e_hPa = (rhu_pct.reshape(-1, 1) / 100.0) * e_sat

# Saastamoinen ZWD (m)
zwd_saas = (0.002277 / f_phi_h) * ((1255.0 / Ts_K) + 0.05) * e_hPa

# ================================
# 3) 标准化与随机分割（用于评估）；训练后将对“全部数据”预测
# ================================
x_scaler = StandardScaler()
y_scaler = StandardScaler()

X_scaled = x_scaler.fit_transform(X)
y_scaled = y_scaler.fit_transform(y)

idx_all = np.arange(len(df))
idx_train, idx_test = train_test_split(idx_all, test_size=0.20, random_state=42)

X_train = torch.tensor(X_scaled[idx_train], dtype=torch.float32, requires_grad=True).to(device)
y_train = torch.tensor(y_scaled[idx_train], dtype=torch.float32).to(device)
X_test  = torch.tensor(X_scaled[idx_test], dtype=torch.float32, requires_grad=True).to(device)
y_test  = torch.tensor(y_scaled[idx_test], dtype=torch.float32).to(device)

zwd_saas_train = torch.tensor(zwd_saas[idx_train], dtype=torch.float32).to(device)
zwd_saas_test  = torch.tensor(zwd_saas[idx_test], dtype=torch.float32).to(device)

y_mean = torch.tensor(y_scaler.mean_.astype(np.float32), device=device)
y_scale = torch.tensor(y_scaler.scale_.astype(np.float32), device=device)

# ================================
# 4) 定义 PINN 网络
# ================================
class PINN(nn.Module):
    def __init__(self, input_dim):
        super(PINN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.Dropout(0.3),  # Dropout layer with 30% probability
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Dropout(0.3),
            nn.Tanh(),
            nn.Linear(128, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )
# class PINN(nn.Module):
#     def __init__(self, input_dim):
#         super(PINN, self).__init__()
#         # self.net = nn.Sequential(
#         #     nn.Linear(input_dim, 256),
#         #     nn.Tanh(),
#         #     nn.Linear(256, 256),
#         #     nn.Tanh(),
#         #     nn.Linear(256, 128),
#         #     nn.Tanh(),
#         #     nn.Linear(128, 64),
#         #     nn.Tanh(),
#         #     nn.Linear(64, 1)
#         # )
#         self.net = nn.Sequential(
#             nn.Linear(input_dim, 128),
#             nn.Tanh(),
#             nn.Dropout(0.3),  # Dropout layer with 30% probability
#             nn.Linear(128, 128),
#             nn.Tanh(),
#             nn.Dropout(0.3),
#             nn.Linear(128, 64),
#             nn.Tanh(),
#             nn.Linear(64, 1)
#         )


    def forward(self, x):
        return self.net(x)

model = PINN(input_dim=12).to(device)

# ================================
# 5) 损失函数（数据项 + ZWD物理约束）
# ================================
def pinn_loss(model, X, y_scaled_true, zwd_saas_true, lam_phys=0.5):
    y_pred_scaled = model(X)
    mse_data = nn.MSELoss()(y_pred_scaled, y_scaled_true)

    # 反标准化回物理空间
    y_pred_denorm = y_pred_scaled * y_scale + y_mean
    mse_phys = nn.MSELoss()(y_pred_denorm, zwd_saas_true)

    total = (1-lam_phys)*mse_data + lam_phys * mse_phys
    return total, mse_data.item(), mse_phys.item()

# ================================
# 6) 训练模型
# ================================
optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=100, factor=0.5)

epochs = 2500
best_r2 = -np.inf
train_losses, data_losses, phys_losses = [], [], []

for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()
    loss, mse_data, mse_phys = pinn_loss(model, X_train, y_train, zwd_saas_train, lam_phys=0.5)
    loss.backward()
    optimizer.step()

    train_losses.append(loss.item())
    data_losses.append(mse_data)
    phys_losses.append(mse_phys)

    if (epoch + 1) % 100 == 0:
        model.eval()
        with torch.no_grad():
            y_pred_test = model(X_test)
            y_pred_test_np = y_scaler.inverse_transform(y_pred_test.cpu().numpy())
            y_true_test_np = y_scaler.inverse_transform(y_test.cpu().numpy())

            r2 = r2_score(y_true_test_np, y_pred_test_np)
            # rmse = mean_squared_error(y_true_test_np, y_pred_test_np, squared=False)
            mse = mean_squared_error(y_true_test_np, y_pred_test_np)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(y_true_test_np, y_pred_test_np)

        print(f"Epoch [{epoch+1}/{epochs}]  Loss={loss.item():.6e}  "
              f"Data={mse_data:.6e}  Phys(ZWD)={mse_phys:.6e}  "
              f"R²(test)={r2:.4f}  RMSE={rmse:.6f}  MAE={mae:.6f}")
        scheduler.step(loss.item())

        if r2 > best_r2:
            best_r2 = r2
            torch.save(model.state_dict(), "best_PINN.pt")

# ================================
# 7) 可视化损失曲线
# ================================
plt.figure(figsize=(10,5))
plt.plot(train_losses, label='Total Loss')
plt.plot(data_losses, '--', label='Data Loss')
plt.plot(phys_losses, ':', label='ZWD Physics Loss')
plt.xlabel('Epoch'); plt.ylabel('Loss')
plt.title('PINN Training Loss Curve')
plt.legend(); plt.grid(True); plt.tight_layout(); 
# plt.savefig(r"D:\Recently research\中心点\1\saa_train_loss_curve.png")
plt.show()

# ================================
# 8) 使用最佳模型，对“全部数据”做预测并保存整表
# ================================
model.load_state_dict(torch.load("best_PINN.pt"))
model.eval()

with torch.no_grad():
    # 预测全部样本
    X_all_t = torch.tensor(X_scaled, dtype=torch.float32, requires_grad=False).to(device)
    y_pred_all_scaled = model(X_all_t).cpu().numpy()
    y_pred_all = y_scaler.inverse_transform(y_pred_all_scaled).flatten()

# 保存到整张表，并标记样本是否为测试集
df_out = df.copy()
df_out["ZWD_pred"] = y_pred_all
df_out["is_test"] = False
df_out.loc[idx_test, "is_test"] = True
df_out.to_excel(save_path, index=False)
print(f"✅ 全部样本的预测结果已保存到：{save_path}")

# ================================
# 9) 评估（报告测试集指标；可选：报告全体指标）
# ================================
# 测试集真实与预测（从 y_pred_all 中索引）
y_true_test_np = y[idx_test].flatten()
y_pred_test_denorm = y_pred_all[idx_test]

r2_final = r2_score(y_true_test_np, y_pred_test_denorm)
# rmse_final = mean_squared_error(y_true_test_np, y_pred_test_denorm, squared=False)
mse_final= mean_squared_error(y_true_test_np, y_pred_test_denorm)
rmse_final = np.sqrt(mse_final)
mae_final = mean_absolute_error(y_true_test_np, y_pred_test_denorm)

print("\n===== Final Model Performance (Test Set) =====")
print(f"R²:   {r2_final:.4f}")
print(f"RMSE: {rmse_final:.6f}")
print(f"MAE:  {mae_final:.6f}")

# （可选）全体样本的参考指标
r2_all = r2_score(y.flatten(), y_pred_all)
# rmse_all = mean_squared_error(y.flatten(), y_pred_all, squared=False)
mse_all= mean_squared_error(y.flatten(), y_pred_all)
rmse_all = np.sqrt(mse_final)
mae_all = mean_absolute_error(y.flatten(), y_pred_all)
print("\n[For reference] Metrics on ALL samples (train+test, not for fair generalization):")
print(f"R²(all):   {r2_all:.4f}")
print(f"RMSE(all): {rmse_all:.6f}")
print(f"MAE(all):  {mae_all:.6f}")

# ================================
# 10) 绘图（改为“按时间轴”的曲线与散点图）
# ================================
# 从原 DataFrame 提取时间列
# 请确保列名与 Excel 中一致，例如 "time"、"datetime"、"DateTime" 等
time_col = "time"   # TODO: ← 改成你文件中实际的时间列名
time_series = pd.to_datetime(df[time_col])  # 转为 pandas 时间格式

# 曲线对比：按时间顺序绘制
plt.figure(figsize=(12,5))
plt.plot(time_series, y.flatten(), label='True ZWD ', linewidth=1.0)
plt.plot(time_series, y_pred_all, label='Predicted ZWD ', linestyle='--', linewidth=1.0)
plt.xlabel('Time')
plt.ylabel('ZWD (m)')
plt.title('ZWD Prediction vs Ground Truth ')
plt.legend()
plt.grid(True)
plt.tight_layout()
# plt.savefig(r"D:\Recently research\中心点\1\saa_prediction_vs_truth_time.png")
plt.show()

# 散点图仍然保持一致
plt.figure(figsize=(6,6))
plt.scatter(y.flatten(), y_pred_all, s=10, alpha=0.6)
min_v = min(y.min(), y_pred_all.min())
max_v = max(y.max(), y_pred_all.max())
plt.plot([min_v, max_v], [min_v, max_v], 'r--', lw=2)
plt.xlabel('True ZWD (m)')
plt.ylabel('Predicted ZWD (m)')
plt.title('Prediction Scatter (ALL samples)')
textstr = f"(Test) $R^2$={r2_final:.4f}, RMSE={rmse_final:.3f}, MAE={mae_final:.3f}\n" \
          f"(All)  $R^2$={r2_all:.4f}, RMSE={rmse_all:.3f}, MAE={mae_all:.3f}"
plt.text(0.05, 0.95, textstr, transform=plt.gca().transAxes,
         fontsize=10, va='top',
         bbox=dict(boxstyle='round', facecolor='white', alpha=0.6))
plt.grid(True)
plt.tight_layout()
# plt.savefig(r"D:\Recently research\中心点\1\saa_prediction_scatter_time.png")
plt.show()
# ================================
# 11) 保存精简后的预测结果到 Excel
# ================================

# --- 创建split标签（对应原始数据顺序） ---
split_label = np.array(["train"] * len(df))
split_label[idx_test] = "test"

# --- 提取经纬度（根据你文件中的列名） ---
lat = df["lat_center"].astype(float).values
lon = df["lon_center"].astype(float).values   # 如果你的文件是"lon_center"

# --- 构建输出表格（仅保留你需要的列） ---
output_df = pd.DataFrame({
    "split": split_label,
    "time": time_series,
    "lat": lat,
    "lon": lon,
    "elev": h_m,
    "ZWD_true": y.flatten(),
    "ZWD_pred": y_pred_all,
    "ZWD_saas": zwd_saas.flatten()  
})


# 自动创建目录
import os
os.makedirs(os.path.dirname(save_path), exist_ok=True)

# 保存
output_df.to_excel(save_path, index=False)
print(f"\n预测结果已保存到: {save_path}")
