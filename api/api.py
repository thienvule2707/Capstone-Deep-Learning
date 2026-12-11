import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import RedirectResponse

from receipt_ocr.ocr import group_rows, load_models, read_receipt

PROJECT_DIRECTORY = Path(__file__).resolve().parent.parent
REPORT_PATH = PROJECT_DIRECTORY / "results" / "report.json"
MAXIMUM_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

recognition_model_name = (
    json.loads(REPORT_PATH.read_text(encoding="utf-8"))["chosen_model"]
    if REPORT_PATH.exists()
    else "latin_PP-OCRv5_mobile_rec"
)
detection_model, recognition_model = load_models(recognition_model_name)
model_lock = threading.Lock()

app = FastAPI(title="PaddleOCR - Bills")


@app.get("/", include_in_schema=False)
def home_page():
    return RedirectResponse("/docs")


@app.post("/ocr")
def read_uploaded_receipt(file: UploadFile):
    content = file.file.read(MAXIMUM_FILE_SIZE + 1)
    if len(content) > MAXIMUM_FILE_SIZE:
        raise HTTPException(413, "Ảnh lớn hơn 10 MB")
    image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(400, "Không đọc được file ảnh")

    start_time = time.time()
    with model_lock:
        lines = read_receipt(image, detection_model, recognition_model)
    rows = group_rows(
        [line["text"] for line in lines], [line["polygon"] for line in lines]
    )
    return {
        "model": recognition_model_name,
        "seconds": round(time.time() - start_time, 2),
        "lines": lines,
        "rows": rows,
        "text": "\n".join(" | ".join(row) for row in rows),
    }
