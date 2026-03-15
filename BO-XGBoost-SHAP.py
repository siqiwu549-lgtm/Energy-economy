import pandas as pd
import numpy as np
import warnings
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb
import shap
import statsmodels.api as sm
import optuna
import os
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
sns.set(font='SimHei')
warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False 
plt.rcParams['figure.dpi'] = 300
optuna.logging.set_verbosity(optuna.logging.WARNING)


def force_format_axes_and_legend(ax):
    ax.set_facecolor('white')
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color('black')
        spine.set_linewidth(1.2)
    leg = ax.get_legend()
    if leg:
        frame = leg.get_frame()
        frame.set_facecolor('white')
        frame.set_edgecolor('black')
        frame.set_alpha(1.0)

def generate_academic_shap_plots(shap_values, X, en_name):
    fig1, ax1 = plt.subplots(figsize=(8, 7))
    fig1.patch.set_facecolor('white')
    plt.sca(ax1)
    shap.summary_plot(shap_values, X, plot_type="bar", show=False)
    ax1.set_xlabel("平均绝对边际贡献", fontsize=12)
    force_format_axes_and_legend(ax1)
    plt.tight_layout()
    plt.savefig(f"Fig3a_Global_Importance_Bar_{en_name}.png", bbox_inches='tight', dpi=300)
    plt.close(fig1)

    fig2, ax2 = plt.subplots(figsize=(8, 7))
    fig2.patch.set_facecolor('white')
    plt.sca(ax2)
    shap.summary_plot(shap_values, X, show=False)
    ax2.set_xlabel("SHAP 值 (对预测结果的影响)", fontsize=12)
    force_format_axes_and_legend(ax2)
    plt.tight_layout()
    plt.savefig(f"Fig3b_Global_Importance_Beeswarm_{en_name}.png", bbox_inches='tight', dpi=300)
    plt.close(fig2)


def plot_academic_fit_curve(y_true, y_pred, target_name, en_name, color):
    fig, ax = plt.subplots(figsize=(10, 5.5))
    y_true_arr, y_pred_arr = np.array(y_true), np.array(y_pred)
    sort_idx = np.argsort(y_true_arr)
    y_true_sorted, y_pred_sorted = y_true_arr[sort_idx], y_pred_arr[sort_idx]
    x_axis = np.arange(len(y_true_sorted))
    ax.scatter(x_axis, y_pred_sorted, color=color, alpha=0.35, s=8, label='BO-XGBoost 拟合值')
    ax.plot(x_axis, y_true_sorted, color='#2c3e50', linewidth=2.0, label='原数据 (实际值)')
    ax.set_xlabel("样本序号 (按真实值升序排列)", fontsize=12, fontweight='bold')
    ax.set_ylabel(target_name, fontsize=12, fontweight='bold')
    ax.legend(loc='upper left')
    force_format_axes_and_legend(ax)
    plt.savefig(f"Fig2_SortedFit_{en_name}.png", bbox_inches='tight')
    plt.close()


def run_full_sample_analysis(df, y_name, en_name, plot_color):
    features = ['数字经济指数', '电气化率', '实际人均GDP', '第二产业占比', '城镇化率', '政府干预度', '投资强度',
                '专利申请量']
    X, y = df[features], df[y_name]
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    # 1. 贝叶斯寻优 (Optuna)
    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 50, 400),
            'max_depth': trial.suggest_int('max_depth', 3, 10),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
            'gamma': trial.suggest_float('gamma', 0.0, 1.0),
            'random_state': 42
        }
        scores = []
        for tr_idx, te_idx in kf.split(X):
            model = xgb.XGBRegressor(**params)
            model.fit(X.iloc[tr_idx], y.iloc[tr_idx])
            scores.append(np.sqrt(mean_squared_error(y.iloc[te_idx], model.predict(X.iloc[te_idx]))))
        return np.mean(scores)

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=30)

    # 2. 最终模型训练与预测
    final_model = xgb.XGBRegressor(**study.best_params, random_state=42)
    final_model.fit(X, y)

    oof_preds = np.zeros(len(df))
    for tr_idx, te_idx in kf.split(X):
        m = xgb.XGBRegressor(**study.best_params, random_state=42)
        m.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        oof_preds[te_idx] = m.predict(X.iloc[te_idx])

    # 3. 制图
    plot_academic_fit_curve(y, oof_preds, y_name, en_name, plot_color)
    explainer = shap.TreeExplainer(final_model)
    shap_values = explainer.shap_values(X)
    generate_academic_shap_plots(shap_values, X, en_name)
    base_val = explainer.expected_value
    if isinstance(base_val, np.ndarray): base_val = base_val[0]
    exp = shap.Explanation(values=shap_values[0], base_values=base_val, data=X.iloc[0].values, feature_names=features)
    plt.figure(figsize=(9, 6.5))
    shap.plots.waterfall(exp, show=False)
    force_format_axes_and_legend(plt.gca())
    plt.savefig(f"Fig6_Waterfall_Sample0_{en_name}.png", bbox_inches='tight')
    plt.close()
    print(f"✅ 完成！R2: {r2_score(y, oof_preds):.4f}")


if __name__ == "__main__":
    df_main = pd.read_csv('../5/datasets.csv').dropna().reset_index(drop=True)
    targets = [('碳排放强度', 'CEI', '#8CC7A1'), ('能源强度', 'EI', '#8FB8DE')]
    for y_name, en_name, color in targets:
        run_full_sample_analysis(df_main, y_name, en_name, color)