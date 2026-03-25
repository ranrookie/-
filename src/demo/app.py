from pathlib import Path
import numpy as np
import cv2
import joblib
import pandas as pd
import gradio as gr

# ===== 项目路径 =====
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "checkpoints" / "summer_extratrees_model.joblib"

# ===== 加载模型 =====
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"找不到模型文件：{MODEL_PATH}")

model = joblib.load(MODEL_PATH)


def compute_features_bgr(img_bgr: np.ndarray):
    """
    与 extract_features.py 保持一致
    """
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    rgb = img_rgb.astype(np.float32) / 255.0
    hsv = img_hsv.astype(np.float32)

    h = hsv[:, :, 0] / 179.0
    s = hsv[:, :, 1] / 255.0
    v = hsv[:, :, 2] / 255.0

    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]

    brightness_mean = float(v.mean())
    brightness_std = float(v.std())
    saturation_mean = float(s.mean())
    saturation_std = float(s.std())

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    contrast_std = float(gray.std())

    warmth_rb = float((r - b).mean())

    blue_ratio = float(
        ((b > 0.45) & (b > r + 0.05) & (b > g + 0.05) & (v > 0.55) & (s > 0.25)).mean()
    )

    yellow_ratio = float(
        ((h >= 0.08) & (h <= 0.18) & (s >= 0.25) & (v >= 0.35)).mean()
    )

    green_ratio = float(
        ((h >= 0.20) & (h <= 0.45) & (s >= 0.20) & (v >= 0.25)).mean()
    )

    # 白色占比（雪/云）
    white_ratio = float(
        ((v > 0.85) & (s < 0.15)).mean()
    )

    lap = cv2.Laplacian(gray, cv2.CV_32F)
    sharpness = float(lap.var())

    edges = cv2.Canny((gray * 255).astype(np.uint8), 80, 160)
    edge_density = float((edges > 0).mean())

    highlight_ratio = float((v > 0.75).mean())

    feature_dict = {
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

    feature_vector = np.array([
        brightness_mean,
        brightness_std,
        saturation_mean,
        saturation_std,
        contrast_std,
        warmth_rb,
        blue_ratio,
        yellow_ratio,
        green_ratio,
        white_ratio,
        sharpness,
        edge_density,
        highlight_ratio,
    ])
    return feature_vector, feature_dict


def score_to_text(score: float):
    if score >= 8:
        return "强烈夏季色彩氛围 ☀️"
    elif score >= 6:
        return "明显夏季色彩 🌤"
    elif score >= 4:
        return "中性偏夏季色彩氛围 🍃"
    elif score >= 2:
        return "中性偏冬季色彩氛围 🍂"
    else:
        return "冬季色彩氛围明显 ❄️"


def feature_dict_to_table(feature_dict: dict):
    name_map = {
        "brightness_mean": "平均亮度",
        "brightness_std": "亮度变化",
        "saturation_mean": "平均饱和度",
        "saturation_std": "饱和度变化",
        "contrast_std": "图像对比度",
        "warmth_rb": "暖色调强度（R-B色温差）",
        "blue_ratio": "蓝色占比",
        "yellow_ratio": "黄色/橙色占比",
        "green_ratio": "绿色占比",
        "white_ratio": "白色占比",
        "sharpness": "清晰度",
        "edge_density": "边缘密度",
        "highlight_ratio": "亮部占比",
    }

    rows = []
    for k, v in feature_dict.items():
        rows.append({
            "特征名": name_map.get(k, k),
            "数值": round(float(v), 4)
        })

    return pd.DataFrame(rows)


def predict_image(image):
    if image is None:
        return "请先上传图片", None

    # gradio输入是RGB numpy，需要转BGR给opencv
    img_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    feature_vector, feature_dict = compute_features_bgr(img_bgr)

    score = float(model.predict([feature_vector])[0])
    score = max(0.0, min(10.0, score))  # 限制到0-10

    result_text = (
        f"夏季氛围评分：{score:.2f} / 10\n"
        f"氛围判断：{score_to_text(score)}"
    )

    feature_table = feature_dict_to_table(feature_dict)

    return result_text, feature_table


with gr.Blocks(title="夏季色彩氛围感知系统") as demo:
    gr.Markdown(
        """
        # 夏季色彩氛围感知系统
        上传一张图片，系统将分析图像的色彩特征，
        并预测图像的夏季色彩氛围强度。
        """
    )

    with gr.Row():
        with gr.Column():
            image_input = gr.Image(type="numpy", label="上传图片")
            predict_btn = gr.Button("开始预测", variant="primary")
        with gr.Column():
            result_output = gr.Textbox(label="预测结果", lines=4)

    feature_output = gr.Dataframe(
        headers=["特征名", "数值"],
        datatype=["str", "number"],
        label="关键视觉特征",
        interactive=False
    )

    predict_btn.click(
        fn=predict_image,
        inputs=image_input,
        outputs=[result_output, feature_output]
    )

if __name__ == "__main__":
    demo.launch()