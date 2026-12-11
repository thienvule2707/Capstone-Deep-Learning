import os
from pathlib import Path

MODELS_DIRECTORY = Path(__file__).resolve().parent.parent / "models"
# PaddleX chỉ đọc biến này lúc import, nên phải đặt trước dòng import paddleocr bên dưới
os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(MODELS_DIRECTORY))

import cv2
import numpy as np
import yaml
from paddleocr import TextDetection, TextRecognition

DETECTION_MODEL_NAME = "PP-OCRv5_mobile_det"
VIETNAMESE_LETTERS = (
    "aàáảãạăằắẳẵặâầấẩẫậeèéẻẽẹêềếểễệiìíỉĩịoòóỏõọôồốổỗộơờớởỡợuùúủũụưừứửữựyỳýỷỹỵđ"
)
VIETNAMESE_LETTERS += VIETNAMESE_LETTERS.upper()
MODEL_NAME = "latin_PP-OCRv5_mobile_rec"


def load_models(recognition_model_name=MODEL_NAME):
    return TextDetection(model_name=DETECTION_MODEL_NAME), TextRecognition(
        model_name=recognition_model_name
    )


def model_dictionary(model_name=MODEL_NAME):
    config_path = MODELS_DIRECTORY / "official_models" / model_name / "inference.yml"
    dictionary = set(
        yaml.safe_load(config_path.read_text(encoding="utf-8"))["PostProcess"][
            "character_dict"
        ]
    )
    return dictionary | {" "}


def missing_vietnamese_letters(model_name=MODEL_NAME):
    dictionary = model_dictionary(model_name)
    return "".join(letter for letter in VIETNAMESE_LETTERS if letter not in dictionary)


def crop_line(image, polygon):
    corners = np.float32(polygon)  # trái-trên, phải-trên, phải-dưới, trái-dưới
    width = int(
        max(
            np.linalg.norm(corners[0] - corners[1]),
            np.linalg.norm(corners[3] - corners[2]),
        )
    )
    height = int(
        max(
            np.linalg.norm(corners[0] - corners[3]),
            np.linalg.norm(corners[1] - corners[2]),
        )
    )
    target_corners = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    transform = cv2.getPerspectiveTransform(corners, target_corners)
    return cv2.warpPerspective(
        image,
        transform,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def group_rows(texts, polygons):
    if len(polygons) == 0:
        return []
    corners = np.array(polygons, float)  # n khung × 4 góc × (x, y)
    angle = np.median(
        np.arctan2(
            corners[:, 1, 1] - corners[:, 0, 1], corners[:, 1, 0] - corners[:, 0, 0]
        )
    )
    centers = corners.mean(axis=1)
    along_line = centers @ [np.cos(angle), np.sin(angle)]
    top_to_bottom = centers @ [-np.sin(angle), np.cos(angle)]
    heights = np.linalg.norm(corners[:, 3] - corners[:, 0], axis=1)
    rows = []
    for index in np.argsort(top_to_bottom):
        if (
            rows
            and abs(top_to_bottom[index] - top_to_bottom[rows[-1][-1]])
            < heights[index] / 2
        ):  # lệch chưa tới nửa dòng
            rows[-1].append(index)
        else:
            rows.append([index])
    return [
        [texts[index] for index in sorted(row, key=lambda index: along_line[index])]
        for row in rows
    ]


def read_receipt(image, detection_model, recognition_model):
    polygons = detection_model.predict(image, batch_size=1)[0].json["res"]["dt_polys"]
    if len(polygons) == 0:
        return []
    outputs = recognition_model.predict(
        [crop_line(image, polygon) for polygon in polygons], batch_size=16
    )
    return [
        {
            "polygon": np.int32(polygon).tolist(),
            "text": output.json["res"]["rec_text"],
            "score": float(output.json["res"]["rec_score"]),
        }
        for polygon, output in zip(polygons, outputs)
    ]
