# -*- coding: utf-8 -*-
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
from scipy.stats import pearsonr
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import matplotlib.cm as cm
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.patches as mpatches

# ================================
# 0. 基础设置
# ================================
plt.rcParams['font.family'] = 'Times New Roman'
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ================================
# 1. 读数据
# ================================
file_path = r"D:\Recently research\中心点\1\1_center_point.xlsx"
df = pd.read_excel(file_path)

lat_deg = df["lat_center"].astype(float).values
h_m     = df["elev_center"].astype(float).values
zwd_obs = df["ZWD"].astype(float).values.reshape(-1, 1)
tem_C   = df["TEM"].astype(float).values
rhu_pct = df["RHU"].astype(float).values

# 12 个输入特征（假设在 6~17 列）
X = df.iloc[:, 5:17].values
feat_names = df.columns[5:17].tolist()
y = zwd_obs

# ================================
# 2. 计算 Saastamoinen ZWD (物理约束)
# ================================
phi_rad = np.deg2rad(lat_deg).reshape(-1, 1)
Ts_K = tem_C.reshape(-1, 1) + 273.15

f_phi_h = 1.0 - 0.00266 * np.cos(2.0 * phi_rad) - 0.00028 * h_m.reshape(-1, 1)

e_sat = 6.1094 * np.exp((17.625 * tem_C.reshape(-1, 1)) /
                        (tem_C.reshape(-1, 1) + 243.04))
e_hPa = (rhu_pct.reshape(-1, 1) / 100.0) * e_sat

zwd_saas = (0.002277 / f_phi_h) * ((1255.0 / Ts_K) + 0.05) * e_hPa

# ================================
# 3. 标准化 + 划分训练/测试
# ================================
x_scaler = StandardScaler()
y_scaler = StandardScaler()

X_scaled = x_scaler.fit_transform(X)
y_scaled = y_scaler.fit_transform(y)

idx_all = np.arange(len(df))
idx_train, idx_test = train_test_split(idx_all, test_size=0.2, random_state=42)

# numpy（SHAP 用）
X_train_np = X_scaled[idx_train]
X_test_np  = X_scaled[idx_test]
y_train_np = y[idx_train].ravel()

# torch（PINN 用）
X_train = torch.tensor(X_scaled[idx_train], dtype=torch.float32, requires_grad=True).to(device)
y_train = torch.tensor(y_scaled[idx_train], dtype=torch.float32).to(device)
X_test  = torch.tensor(X_scaled[idx_test],  dtype=torch.float32, requires_grad=True).to(device)
y_test  = torch.tensor(y_scaled[idx_test],  dtype=torch.float32).to(device)

zwd_saas_train = torch.tensor(zwd_saas[idx_train], dtype=torch.float32).to(device)
zwd_saas_test  = torch.tensor(zwd_saas[idx_test], dtype=torch.float32).to(device)

y_mean = torch.tensor(y_scaler.mean_.astype(np.float32), device=device)
y_scale = torch.tensor(y_scaler.scale_.astype(np.float32), device=device)

# ================================
# 10. 测试集：ZWD vs TEM 散点 + 相关系数
# ================================
# from scipy.stats import pearsonr

# zwd_test = df.iloc[idx_test]["ZWD"].values
# tem_test = df.iloc[idx_test]["TEM"].values

# # 计算 Pearson 相关系数
# r_tem, _ = pearsonr(tem_test, zwd_test)

# plt.figure(figsize=(5,4))
# plt.scatter(tem_test, zwd_test, s=10, alpha=0.5, c='blue')

# plt.xlabel("Temperature (°C)")
# plt.ylabel("ZWD (m)")
# plt.title("ZWD vs TEM (Test Set)")

# # ---- 在图上标注相关系数 ----
# plt.text(0.98, 0.95,
#          f"r = {r_tem:.3f}",
#          transform=plt.gca().transAxes,
#          ha='right', va='top',
#          fontsize=12,
#          bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="black", lw=0.5))

# plt.tight_layout()
# plt.show()

# ================================
# 4. 定义 PINN 网络
# ================================
class PINN(nn.Module):
    def __init__(self, input_dim):
        super(PINN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.Dropout(0.3),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Dropout(0.3),
            nn.Tanh(),
            nn.Linear(128, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.net(x)

model = PINN(input_dim=X_train.shape[1]).to(device)

# ================================
# 5. PINN 损失函数（数据 + 物理）
# ================================
def pinn_loss(model, X, y_scaled_true, zwd_saas_true, lam_phys=0.5):
    y_pred_scaled = model(X)

    mse_data = nn.MSELoss()(y_pred_scaled, y_scaled_true)

    y_pred_denorm = y_pred_scaled * y_scale + y_mean
    mse_phys = nn.MSELoss()(y_pred_denorm, zwd_saas_true)

    total = (1 - lam_phys) * mse_data + lam_phys * mse_phys
    return total, mse_data.item(), mse_phys.item()

# ================================
# 6. 训练 PINN
# ================================
optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=100, factor=0.5)

best_r2 = -np.inf
epochs = 2500

for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()

    loss, mse_data, mse_phys = pinn_loss(model, X_train, y_train, zwd_saas_train, lam_phys=0.5)
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 100 == 0:
        model.eval()
        with torch.no_grad():
            y_pred_test = model(X_test)
            y_pred_test_np = y_scaler.inverse_transform(y_pred_test.cpu().numpy())
            y_true_test_np = y_scaler.inverse_transform(y_test.cpu().numpy())

            r2 = r2_score(y_true_test_np, y_pred_test_np)
            rmse = np.sqrt(mean_squared_error(y_true_test_np, y_pred_test_np))
            mae = mean_absolute_error(y_true_test_np, y_pred_test_np)

        print(f"Epoch {epoch+1}/{epochs}  Loss={loss.item():.6f}  "
              f"R²={r2:.4f}  RMSE={rmse:.6f}  MAE={mae:.6f}")

        scheduler.step(loss.item())

        if r2 > best_r2:
            best_r2 = r2
            torch.save(model.state_dict(), "best_PINN.pt")

# ================================
# 7. SHAP for PINN (kmeans background)
# ================================
model.eval()

def pinn_predict(x_np):
    x_tensor = torch.tensor(x_np, dtype=torch.float32).to(device)
    with torch.no_grad():
        y_scaled_pred = model(x_tensor)
        y_pred = y_scaler.inverse_transform(y_scaled_pred.cpu().numpy())
    return y_pred.ravel()

background = shap.kmeans(X_train_np, 50)
explainer = shap.KernelExplainer(pinn_predict, background)

shap_values = explainer.shap_values(X_test_np)
shap_values = np.array(shap_values)   # (n_samples, n_features)

# ================================
# 8. 计算 |SHAP| 百分比 + 方向（平均 SHAP 正负）
# ================================
# 大小：用 |SHAP| 的平均值
mean_shap_abs = np.abs(shap_values).mean(axis=0)        # 每个特征 |SHAP| 平均值
percent_shap = mean_shap_abs / mean_shap_abs.sum() * 100

# 方向：用带符号 SHAP 的平均值
mean_shap_signed = shap_values.mean(axis=0)             # 可以为正或负

# 排序
sort_idx = np.argsort(percent_shap)[::-1]
sorted_pct   = percent_shap[sort_idx]
sorted_names = [feat_names[i] for i in sort_idx]
# sorted_sign  = mean_shap_signed[sort_idx]

# 根据方向决定颜色：正 = 蓝色（增加 ZWD），负 = 红色（减小 ZWD）
# colors = []
# for s in sorted_sign:
#     if s >= 0:
#         colors.append('#1f77b4')  # red
#     else:
#         colors.append('#d62728')    # blue

# ================================
# 9. 画 SHAP |百分比| 条形图（颜色表示正/负）
# ================================
# colors = cm.viridis(np.linspace(0, 1, len(sorted_pct)))  # 使用 viridis 渐变色

colors = ['#E0F7FA', '#B3E5FC', '#81D4FA', '#4FC3F7', '#29B6F6',
          '#039BE5', '#0288D1', '#0277BD', '#01579B', '#003C8F',
          '#002F6C', '#001F44']
colors = colors[::-1]

plt.figure(figsize=(6, 4))
y_pos = np.arange(len(sorted_names))

# bars = plt.barh(y_pos, sorted_pct,
#                 edgecolor='black',
#                 linewidth=0.5,
#                 color='#1f77b4')
bars = plt.barh(y_pos, sorted_pct,
                edgecolor='black',
                linewidth=0.5,
                color=colors)

# for idx, pct in enumerate(sorted_pct):
#     sign_symbol = '+' if sorted_sign[idx] >= 0 else '−'
#     plt.text(pct + 0.5, idx, f"{sign_symbol}{pct:.1f}%",
#              va='center', fontsize=9)
# 数值标注
for idx, pct in enumerate(sorted_pct):
    plt.text(pct + 0.5, idx, f"{pct:.1f}%", va='center', fontsize=12)

plt.yticks(y_pos, sorted_names,fontsize=12)
# plt.xlabel("|SHAP| importance (%)",fontsize=12)
plt.xlim(0, 65)
plt.gca().invert_yaxis()

# 加图例：红 = 正贡献，蓝 = 负贡献
# pos_patch = mpatches.Patch(color='#1f77b4', label='Positive mean SHAP ')
# neg_patch = mpatches.Patch(color='#d62728', label='Negative mean SHAP')
# plt.legend(handles=[pos_patch, neg_patch], loc='lower right', fontsize=14, frameon=False)

plt.tight_layout()
# plt.savefig(r"D:\Recently research\出图\shap_percentage.png", dpi=600)
plt.show()

# =========================================================
# 10. SHAP 蜂群图
# =========================================================
plt.figure(figsize=(6, 4))
shap.summary_plot(
    shap_values,
    X_test_np,
    feature_names=feat_names,
    max_display=len(feat_names),   # 显示所有特征
    show=False,               # 不立即 show，便于自定义保存
    plot_type="dot",          # 蜂群图 / dot 图
    color_bar_label="Eigenvalue"   # 右侧颜色条标签：低→高
)

# plt.xlabel("SHAP Value", fontsize=12)
plt.xlabel("", fontsize=12)
# y 轴已经是特征名，一般不用再加标签，如想要可以：
# plt.ylabel("特征", fontsize=12)

plt.tight_layout()
# 保存成高分辨率图片
# plt.savefig(r"D:\Recently research\出图\shap_beeswarm.png",dpi=600, bbox_inches='tight')
plt.show()