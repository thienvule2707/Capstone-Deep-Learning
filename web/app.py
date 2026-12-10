"""Web demo đọc hoá đơn bằng PaddleOCR. Upload ảnh, xem model tìm khung và đọc chữ ra sao.

Quy trình: tìm khung → cắt dòng → đọc chữ → gom hàng (hàm OCR dùng chung với notebook, trong receipt_ocr/ocr.py).
Model đọc chữ: model mà evaluate.py đã chọn trên tập validation (results/report.json).

Chạy:  uv run python web/app.py      rồi mở http://127.0.0.1:7860
"""
import json
import time
from pathlib import Path

import cv2
import gradio as gr
import numpy as np

from receipt_ocr.ocr import group_rows, load_models, read_receipt

PROJECT_DIRECTORY = Path(__file__).resolve().parent.parent
REPORT_PATH = PROJECT_DIRECTORY / "results" / "report.json"
DATA_DIRECTORY = PROJECT_DIRECTORY / "data" / "bills"

recognition_model_name = (json.loads(REPORT_PATH.read_text(encoding="utf-8"))["chosen_model"]
                          if REPORT_PATH.exists() else "latin_PP-OCRv5_mobile_rec")
detection_model, recognition_model = load_models(recognition_model_name)
test_file_names = [json.loads(line)["file_name"] for line in (DATA_DIRECTORY / "test.jsonl").read_text(encoding="utf-8").splitlines()]


def read_uploaded_receipt(image_path):
    """Ảnh vào → ảnh có khung đánh số, bảng từng khung (chữ + confidence), chữ theo hàng."""
    if image_path is None:
        return None, [], "Hãy chọn một ảnh hoá đơn"
    image = cv2.imread(image_path)
    if image is None:
        return None, [], "Không đọc được file ảnh"
    start_time = time.time()
    lines = read_receipt(image, detection_model, recognition_model)
    seconds = time.time() - start_time
    if not lines:
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB), [], "Không tìm thấy chữ trong ảnh"

    boxed_image = image.copy()
    for number, line in enumerate(lines, 1):
        cv2.polylines(boxed_image, [np.int32(line["polygon"])], True, (0, 160, 0), 2)
        cv2.putText(boxed_image, str(number), tuple(line["polygon"][0]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 220), 1)
    table = [[number, line["text"], round(line["score"], 2)] for number, line in enumerate(lines, 1)]
    rows = group_rows([line["text"] for line in lines], [line["polygon"] for line in lines])
    text = f"{len(lines)} khung · {seconds:.1f} giây\n\n" + "\n".join(" | ".join(row) for row in rows)
    return cv2.cvtColor(boxed_image, cv2.COLOR_BGR2RGB), table, text


demo = gr.Interface(
    fn=read_uploaded_receipt,
    inputs=gr.Image(type="filepath", label="Ảnh hoá đơn"),
    outputs=[gr.Image(label="① Tìm khung: mỗi khung một số"),
             gr.Dataframe(headers=["Khung", "Chữ đọc được", "Confidence"], label="② Đọc chữ từng khung"),
             gr.Textbox(label="③ Gom hàng: chữ theo thứ tự đọc", lines=16)],
    examples=[str(DATA_DIRECTORY / "images" / file_name) for file_name in test_file_names[:10]],
    title="Đọc hoá đơn tiếng Việt · PaddleOCR",
    description=f"PP-OCRv5_mobile_det tìm khung → {recognition_model_name} đọc chữ từng khung → gom các khung thành hàng.",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
