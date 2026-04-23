from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import gradio as gr
import pandas as pd

try:
    from ultralytics import YOLO
except ImportError as exc:
    raise ImportError(
        "Ultralytics is not installed. Please run `pip install -r requirements.txt` first."
    ) from exc

from src.utils import find_latest_best_model, result_to_records

PROJECT_ROOT = Path(__file__).resolve().parent


def resolve_model_path(user_model_path: str) -> Path:
    """Resolve model path from user input or the latest training result."""
    if user_model_path:
        model_path = Path(user_model_path).expanduser().resolve()
        if model_path.exists():
            return model_path
        raise gr.Error(f"模型文件不存在: {model_path}")

    env_model = os.getenv("MODEL_PATH")
    if env_model:
        env_path = Path(env_model).expanduser().resolve()
        if env_path.exists():
            return env_path

    latest_model = find_latest_best_model(PROJECT_ROOT / "models")
    if latest_model is not None:
        return latest_model

    raise gr.Error("未找到可用模型，请先训练模型，或在页面中填写模型路径。")


@lru_cache(maxsize=4)
def load_model(model_path: str) -> YOLO:
    """Cache model instance to speed up repeated inference."""
    return YOLO(model_path)


def predict_image(image, confidence: float, model_path_text: str):
    """Run web demo inference and return visualization plus structured results."""
    if image is None:
        raise gr.Error("请先上传一张图片。")

    model_path = resolve_model_path(model_path_text)
    model = load_model(str(model_path))

    result = model.predict(source=image, conf=confidence, verbose=False)[0]
    records = result_to_records(result, model.names)
    annotated = result.plot()[:, :, ::-1]

    expected_columns = ["class_id", "class_name", "confidence", "x1", "y1", "x2", "y2"]
    result_df = pd.DataFrame(records)
    if result_df.empty:
        result_df = pd.DataFrame(columns=expected_columns)
        summary_text = "未检测到明显缺陷。"
    else:
        result_df = result_df.reindex(columns=expected_columns)
        summary_lines = [
            f"{idx + 1}. {row['class_name']} | conf={row['confidence']:.3f}"
            for idx, row in result_df.iterrows()
        ]
        summary_text = "\n".join(summary_lines)

    return annotated, result_df, summary_text, str(model_path)


def build_demo() -> gr.Blocks:
    """Build the Gradio interface."""
    default_model = find_latest_best_model(PROJECT_ROOT / "models")
    default_model_text = str(default_model.resolve()) if default_model else ""

    with gr.Blocks(title="工业表面缺陷检测 Demo") as demo:
        gr.Markdown(
            """
            # 基于 YOLOv8 的工业表面缺陷检测系统
            上传一张钢板表面图片，系统会返回检测框、缺陷类别和置信度。
            """
        )

        with gr.Row():
            with gr.Column(scale=5):
                image_input = gr.Image(type="numpy", label="上传待检测图片")
                confidence_input = gr.Slider(
                    minimum=0.05,
                    maximum=0.95,
                    value=0.25,
                    step=0.05,
                    label="置信度阈值",
                )
                model_path_input = gr.Textbox(
                    value=default_model_text,
                    label="模型路径（可选）",
                    placeholder="留空时默认加载 models/ 下最新 best.pt",
                )
                run_button = gr.Button("开始检测", variant="primary")

            with gr.Column(scale=6):
                image_output = gr.Image(label="检测结果图")
                table_output = gr.Dataframe(
                    label="检测结果明细",
                    headers=["class_id", "class_name", "confidence", "x1", "y1", "x2", "y2"],
                    interactive=False,
                )
                summary_output = gr.Textbox(label="缺陷检测摘要", lines=6)
                model_output = gr.Textbox(label="当前使用模型", interactive=False)

        run_button.click(
            fn=predict_image,
            inputs=[image_input, confidence_input, model_path_input],
            outputs=[image_output, table_output, summary_output, model_output],
        )

    return demo


if __name__ == "__main__":
    demo = build_demo()
    demo.launch(server_name="0.0.0.0", server_port=7860)
