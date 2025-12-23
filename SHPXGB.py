import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import shap
import os
import geopandas as gpd

# ----------------------------
# 创建保存图片的文件夹
# ----------------------------
save_dir = "shap_plots"
os.makedirs(save_dir, exist_ok=True)

# ----------------------------
# 1. 读取数据
# ----------------------------
data = pd.read_csv(r"F:\research\data\XGB\S_ESDR_20_xian.csv")

target = 'S_ESDR_20'
features = [col for col in data.columns if col != target]

X = data[features]
y = data[target]

# ----------------------------
# 2. 拆分训练集和测试集
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ----------------------------
# 3. 建立并训练 XGBoost 模型
# ----------------------------
model = xgb.XGBRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)
model.fit(X_train, y_train)

# ----------------------------
# 4. 模型预测与评估
# ----------------------------
y_pred = model.predict(X_test)
r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
print(f"模型R²: {r2:.4f}, RMSE: {rmse:.4f}")

# ----------------------------
# 5. 特征重要性分析
# ----------------------------
importance = model.feature_importances_
feature_names = X.columns

importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': importance
}).sort_values(by='Importance', ascending=False)

plt.figure(figsize=(10, 6))
ax=sns.barplot(x='Importance', y='Feature', data=importance_df, color='SeaGreen')

# 核心：给每个柱子添加具体数值标签
for i, v in enumerate(importance_df['Importance']):
    ax.text(v + 0.001, i, f'{v:.2f}', va='center', fontsize=8)

plt.xlabel("Feature Importance Score")
plt.tight_layout()
plt.savefig(os.path.join(save_dir, "xgb_feature_importance.png"), dpi=900)
plt.close()

# ----------------------------
# 6. SHAP 特征分析
# ----------------------------
explainer = shap.Explainer(model)
shap_values = explainer(X)

feature_importance_shap = np.abs(shap_values.values).mean(0)
top_feature_idx = feature_importance_shap.argmax()
top_feature = X.columns[top_feature_idx]
print(f"最重要特征: {top_feature}")

# 可视化总体 SHAP 影响力
shap.summary_plot(shap_values, X, plot_type='bar', show=False)
plt.tight_layout()
plt.savefig(os.path.join(save_dir, "shap_summary_bar.png"), dpi=900)
plt.close()

# 2. SHAP蜂群图
shap.summary_plot(shap_values, X, show=False)


ax = plt.gca()  # 获取当前坐标轴对象


ax.set_xlabel("SHAP value")

# 先判断是否有颜色条关联的散点集合，再获取颜色条并清空标签
if ax.collections:
    scatter = ax.collections[0]
    if scatter.colorbar is not None:  # 散点绑定了颜色条
        scatter.colorbar.set_label("")  # 清空颜色条标签

plt.tight_layout()
plt.savefig(os.path.join(save_dir, "shap_summary_bee.png"), dpi=900)
plt.close()

# 绘制依赖图（前5特征）
top5_features = X.columns[feature_importance_shap.argsort()[-5:][::-1]].tolist()

# 全局字体大小配置
plt.rcParams['font.size'] = 26 # 全局默认字体大小
plt.rcParams['axes.labelsize'] = 26  # 坐标轴标签字体大小
plt.rcParams['axes.titlesize'] = 26  # 图表标题字体大小
plt.rcParams['xtick.labelsize'] = 26  # X轴刻度字体大小
plt.rcParams['ytick.labelsize'] = 26  # Y轴刻度字体大小

for feature in top5_features:
    idx = X.columns.get_loc(feature)
    shap_vals = shap_values.values[:, idx]
    feature_vals = X[feature].values

    # 自动选择交互特征
    interaction_idx = None
    max_corr = 0
    for i in range(len(X.columns)):
        if i != idx:
            corr = np.corrcoef(np.abs(shap_vals), np.abs(shap_values.values[:, i]))[0, 1]
            if np.abs(corr) > max_corr:
                max_corr = np.abs(corr)
                interaction_idx = i
    interaction_feature = X.columns[interaction_idx] if interaction_idx is not None else None

    plt.figure(figsize=(10, 6))
    if interaction_feature:
        scatter = plt.scatter(feature_vals, shap_vals,
                              c=X[interaction_feature].values,
                              cmap='viridis', alpha=0.7, s=30)
        # 绘制颜色条并单独设置标签和刻度的字体大小
        cbar = plt.colorbar(scatter, label=f'{interaction_feature}')
        cbar.set_label(f'{interaction_feature}', fontsize=20)  # 颜色条标签字体
        cbar.ax.tick_params(labelsize=20)  # 颜色条刻度字体
    else:
        plt.scatter(feature_vals, shap_vals, alpha=0.7, s=30)

    # 调整坐标轴标签和标题字体
    plt.xlabel(feature, fontsize=20)
    plt.ylabel(f'SHAP Value for {feature}', fontsize=20)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"shap_dependence_{feature}.png"), dpi=900)
    plt.close()

# 重置全局字体配置，避免影响后续图表
plt.rcParams.update(plt.rcParamsDefault)

# ----------------------------
# 7. SHAP 地图可视化（Choropleth & Point）
# ----------------------------
# 读取研究区 shapefile
#shapefile_path = r"F:\research\data\studyarea\河南省黄河流域县域20001.shp"
#gdf = gpd.read_file(shapefile_path)

# 假设 CSV 顺序与 shapefile 行政区顺序一致
#gdf[f'SHAP_{top_feature}'] = shap_values.values[:, top_feature_idx]

# Choropleth 地图
#fig, ax = plt.subplots(1, 1, figsize=(10, 8))
#gdf.plot(column=f'SHAP_{top_feature}', cmap='Spectral', legend=True, ax=ax,
 #        legend_kwds={'label': f"SHAP Value of {top_feature}", 'shrink': 0.3})
#ax.set_axis_off()
#plt.tight_layout()
#plt.savefig(os.path.join(save_dir, f"SHAP_choropleth_{top_feature}.png"), dpi=900)
#plt.show()

# Point 地图
#gdf['centroid'] = gdf.geometry.centroid
#gdf_points = gdf.copy()
#gdf_points.set_geometry('centroid', inplace=True)

#fig, ax = plt.subplots(1, 1, figsize=(10, 8))

# 先画边界
#gdf.boundary.plot(ax=ax, color='black')

# 绘制点并返回 mappable
#mappable = gdf_points.plot(
 #   ax=ax,
  #  column=f'SHAP_{top_feature}',
   # cmap='viridis',
    #markersize=50,
    #alpha=0.8
#)

# 手动添加 colorbar，并调整大小 shrink=
#cbar = fig.colorbar(mappable.collections[0], ax=ax, shrink=0.3)  # 0.7 = 缩小到原来的 70%
#cbar.ax.tick_params(labelsize=12)  # 调整刻度字体大小

#ax.set_axis_off()
#plt.tight_layout()
#plt.savefig(os.path.join(save_dir, f"SHAP_pointmap_{top_feature}.png"), dpi=900)

#plt.show()

print(f"所有图片和栅格已保存至文件夹: {os.path.abspath(save_dir)}")


