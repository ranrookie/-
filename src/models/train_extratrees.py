from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import KFold, cross_val_score, cross_val_predict

import joblib
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# ===== 项目路径 =====
PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURE_CSV = PROJECT_ROOT / "data" / "features" / "features.csv"
MODEL_OUT = PROJECT_ROOT / "checkpoints" / "summer_extratrees_model.joblib"

FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"

FIG_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)


def set_chinese_font():
    candidates = [
        "Microsoft YaHei", "SimHei", "SimSun",
        "PingFang SC", "Heiti SC",
        "Noto Sans CJK SC", "WenQuanYi Micro Hei"
    ]
    available = {f.name for f in fm.fontManager.ttflist}

    for name in candidates:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name]
            plt.rcParams["axes.unicode_minus"] = False
            return

    plt.rcParams["axes.unicode_minus"] = False


def plot_true_vs_pred(y_true, y_pred, title):

    y_min = min(float(y_true.min()), float(y_pred.min()))
    y_max = max(float(y_true.max()), float(y_pred.max()))

    plt.figure(figsize=(6, 6))

    plt.scatter(y_true, y_pred)
    plt.plot([y_min, y_max], [y_min, y_max])

    plt.xlabel("真实夏季氛围评分")
    plt.ylabel("预测夏季氛围评分")
    plt.title(title)

    plt.xlim(y_min, y_max)
    plt.ylim(y_min, y_max)

    plt.tight_layout()

    fig_path = FIG_DIR / "true_vs_pred_scatter.png"
    plt.savefig(fig_path)

    print(f"📊 散点图已保存: {fig_path}")

    plt.show()


def main():

    set_chinese_font()

    if not FEATURE_CSV.exists():
        raise FileNotFoundError("请先运行 extract_features.py 生成 features.csv")

    df = pd.read_csv(FEATURE_CSV)

    # ===== 目标变量 =====
    y = df["summer_score"].astype(float).values

    # ===== 特征列 =====
    drop_cols = ["image_name", "summer_score"]

    if "season" in df.columns:
        drop_cols.append("season")

    X_df = df.drop(columns=drop_cols)

    feature_names = X_df.columns.tolist()
    X = X_df.values

    # ===== 模型 =====
    model = ExtraTreesRegressor(
        n_estimators=800,
        random_state=42,
        min_samples_leaf=2,
        n_jobs=-1
    )

    # ===== 交叉验证 =====
    k = 5 if len(y) >= 25 else 3

    cv = KFold(n_splits=k, shuffle=True, random_state=42)

    mae_scores = -cross_val_score(
        model,
        X,
        y,
        cv=cv,
        scoring="neg_mean_absolute_error"
    )

    rmse_scores = np.sqrt(
        -cross_val_score(
            model,
            X,
            y,
            cv=cv,
            scoring="neg_mean_squared_error"
        )
    )

    print("\n================ 模型评估结果 ================")

    print(f"{k}-Fold CV MAE :  {mae_scores.mean():.3f} ± {mae_scores.std():.3f}")
    print(f"{k}-Fold CV RMSE: {rmse_scores.mean():.3f} ± {rmse_scores.std():.3f}")

    # ===== 预测（用于画图）=====
    y_pred = cross_val_predict(model, X, y, cv=cv)

    # ===== 最终训练 =====
    model.fit(X, y)

    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_OUT)

    print(f"\n✅ 模型已保存：{MODEL_OUT}")

    # ===== 特征重要性 =====
    importances = model.feature_importances_

    feature_desc = {
        "blue_ratio": "蓝色像素占比（天空/海水）",
        "warmth_rb": "暖色强度R-B（阳光/暖色调）",
        "contrast_std": "图像对比度（明暗反差）",
        "brightness_std": "亮度变化程度（光影层次）",
        "brightness_mean": "平均亮度（整体明亮度）",
        "yellow_ratio": "黄色/橙色占比（沙滩/阳光色调）",
        "edge_density": "边缘密度（场景细节复杂度）",
        "saturation_mean": "平均饱和度（色彩鲜艳度）",
        "green_ratio": "绿色占比（草地/自然环境）",
        "white_ratio": "白色占比(雪/白云)",
        "saturation_std": "饱和度变化（色彩层次）",
        "sharpness": "清晰度（图像细节锐利程度）",
        "highlight_ratio": "亮部占比（高亮区域比例）"
    }

    imp = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    }).sort_values("importance", ascending=False)

    imp["description"] = imp["feature"].map(feature_desc)

    print("\n================ 特征重要性 ================")

    print(imp)

    # 保存表格
    table_path = TABLE_DIR / "feature_importance.csv"
    imp.to_csv(table_path, index=False)

    print(f"\n📄 特征重要性表已保存: {table_path}")

    # ===== 画散点图 =====
    plot_true_vs_pred(
        y,
        y_pred,
        f"{k}折交叉验证：真实值 vs 预测值"
    )


if __name__ == "__main__":
    main()