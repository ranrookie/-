from pathlib import Path
import pandas as pd
import numpy as np
import cv2

# ========= 配置 =========
PROJECT_ROOT = Path(__file__).resolve().parents[2]

SCORED_DIR = PROJECT_ROOT / "data" / "scored"
LABEL_CSV = PROJECT_ROOT / "data" / "labels" / "summer_scores.csv"
FEATURE_DIR = PROJECT_ROOT / "data" / "features"
OUT_FEATURE_CSV = FEATURE_DIR / "features.csv"
# =======================

FEATURE_DIR.mkdir(parents=True, exist_ok=True)


def safe_read_image(path: Path):
    # 兼容中文路径
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    return img


def compute_features_bgr(img_bgr: np.ndarray) -> dict:
    # 转 RGB / HSV
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    # 归一化到 0-1
    rgb = img_rgb.astype(np.float32) / 255.0
    hsv = img_hsv.astype(np.float32)

    h = hsv[:, :, 0] / 179.0
    s = hsv[:, :, 1] / 255.0
    v = hsv[:, :, 2] / 255.0

    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]

    # 1) 平均亮度
    brightness_mean = float(v.mean())

    # 2) 亮度变化
    brightness_std = float(v.std())

    # 3) 平均饱和度
    saturation_mean = float(s.mean())

    # 4) 饱和度变化
    saturation_std = float(s.std())

    # 5) 对比度（灰度标准差）
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    contrast_std = float(gray.std())

    # 6) 暖色强度（R-B）
    warmth_rb = float((r - b).mean())

    # 7) 蓝色占比（天空/海水）
    blue_ratio = float(
        ((b > 0.45) & (b > r + 0.05) & (b > g + 0.05) & (v > 0.55) & (s > 0.25)).mean()
    )

    # 8) 黄色/橙色占比（阳光/沙滩）
    yellow_ratio = float(
        ((h >= 0.08) & (h <= 0.18) & (s >= 0.25) & (v >= 0.35)).mean()
    )

    # 9) 绿色占比（草地/自然）
    green_ratio = float(
        ((h >= 0.20) & (h <= 0.45) & (s >= 0.20) & (v >= 0.25)).mean()
    )
    # 白色占比（雪/云）
    white_ratio = float(
        ((v > 0.85) & (s < 0.15)).mean()
    )
    # 10) 清晰度（拉普拉斯方差）
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    sharpness = float(lap.var())

    # 11) 边缘密度
    edges = cv2.Canny((gray * 255).astype(np.uint8), 80, 160)
    edge_density = float((edges > 0).mean())

    # 12) 亮部占比（高亮区域）
    highlight_ratio = float((v > 0.75).mean())

    return {
        "brightness_mean": brightness_mean,
        "brightness_std": brightness_std,
        "saturation_mean": saturation_mean,
        "saturation_std": saturation_std,
        "contrast_std": contrast_std,
        "warmth_rb": warmth_rb,
        "blue_ratio": blue_ratio,
        "yellow_ratio": yellow_ratio,
        "green_ratio": green_ratio,
        "white_ratio": white_ratio,
        "sharpness": sharpness,
        "edge_density": edge_density,
        "highlight_ratio": highlight_ratio,
    }


def main():
    if not LABEL_CSV.exists():
        raise FileNotFoundError(f"找不到评分文件：{LABEL_CSV}")
    if not SCORED_DIR.exists():
        raise FileNotFoundError(f"找不到已打分图片目录：{SCORED_DIR}")

    labels = pd.read_csv(LABEL_CSV)

    # 兼容列名
    img_col = "image_name" if "image_name" in labels.columns else "image_id"

    keep_cols = [img_col, "summer_score"]
    if "season" in labels.columns:
        keep_cols.append("season")

    labels = labels[keep_cols].copy()
    labels.rename(columns={img_col: "image_name"}, inplace=True)

    rows = []
    missing = []

    for _, r in labels.iterrows():
        name = str(r["image_name"])
        score = float(r["summer_score"])
        season = str(r["season"]) if "season" in labels.columns else ""

        # 新结构：data/scored/season/image_name
        if season:
            img_path = SCORED_DIR / season / name
        else:
            img_path = SCORED_DIR / name

        if not img_path.exists():
            missing.append(str(img_path))
            continue

        img = safe_read_image(img_path)
        if img is None:
            missing.append(str(img_path))
            continue

        feats = compute_features_bgr(img)
        feats["image_name"] = name
        feats["summer_score"] = score
        if season:
            feats["season"] = season

        rows.append(feats)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_FEATURE_CSV, index=False, encoding="utf-8-sig")

    print(f"✅ 特征已保存：{OUT_FEATURE_CSV}（样本数={len(df)}）")

    if "season" in df.columns:
        print("\n各季节样本数：")
        print(df["season"].value_counts())

    if missing:
        print("\n⚠️ 以下图片找不到或读取失败（请检查路径）：")
        for n in missing[:20]:
            print(" -", n)
        if len(missing) > 20:
            print(f" ... 还有 {len(missing)-20} 个")


if __name__ == "__main__":
    main()