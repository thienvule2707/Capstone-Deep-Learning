"""Data pipeline: tải Bill_dataset_vietnamese → làm sạch → lấy 100 ảnh (seed 42) → chia 70 / 15 / 15.

Kết quả: data/bills/images/*.jpg và data/bills/{train,validation,test}.jsonl (mỗi dòng: file_name, segments).
"""

import hashlib
import json
import random
import re
import unicodedata
from pathlib import Path

import cv2
import numpy as np
from huggingface_hub import hf_hub_download
from sklearn.model_selection import train_test_split

REPOSITORY_ID = "wuiynosuy/Bill_dataset_vietnamese"
REVISION = "8db63f8b3a47921eaa4662d097b201442f1de7bc"  # khoá phiên bản dataset: chạy lại vẫn ra đúng 100 ảnh cũ
SEED = 42
SAMPLE_SIZE = 100
SPLIT_SIZES = {"train": 70, "validation": 15, "test": 15}
MINIMUM_SEGMENTS = 5
MINIMUM_SHORT_SIDE = 500
DATA_DIRECTORY = Path(__file__).resolve().parent.parent / "data" / "bills"


def clean_label(text):
    segments = re.split(r"\|{2,}", unicodedata.normalize("NFC", text))
    return [" ".join(segment.split()) for segment in segments if segment.strip()]


def is_clean_image(image_bytes):
    image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    return image is not None and min(image.shape[:2]) >= MINIMUM_SHORT_SIDE


def download_file(file_name):
    """Download từ HF"""
    return Path(
        hf_hub_download(
            REPOSITORY_ID, file_name, repo_type="dataset", revision=REVISION
        )
    )


def download_dataset(data_directory=DATA_DIRECTORY):
    """Lưu images bills trong data/bills/images"""
    image_directory = data_directory / "images"
    image_directory.mkdir(parents=True, exist_ok=True)

    metadata_lines = (
        download_file("metadata.jsonl").read_text(encoding="utf-8").splitlines()
    )
    candidates = []
    for line in metadata_lines:
        row = json.loads(line)
        segments = clean_label(row["text"])
        if len(segments) >= MINIMUM_SEGMENTS:
            candidates.append({"file_name": row["file_name"], "segments": segments})
    random.Random(SEED).shuffle(candidates)

    records, seen_hashes = [], set()
    for candidate in candidates:
        local_path = image_directory / candidate["file_name"]
        image_bytes = (
            local_path.read_bytes()
            if local_path.exists()
            else download_file(candidate["file_name"]).read_bytes()
        )
        image_hash = hashlib.md5(image_bytes).hexdigest()
        if image_hash in seen_hashes or not is_clean_image(image_bytes):
            continue
        seen_hashes.add(image_hash)
        local_path.write_bytes(image_bytes)
        records.append(candidate)
        if len(records) == SAMPLE_SIZE:
            break

    train, val_test = train_test_split(
        records,
        test_size=SPLIT_SIZES["validation"] + SPLIT_SIZES["test"],
        random_state=SEED,
    )
    val, test = train_test_split(
        val_test, test_size=SPLIT_SIZES["test"], random_state=SEED
    )
    splits = {
        "train": train,
        "validation": val,
        "test": test,
    }
    for split_name, split_rows in splits.items():
        with open(
            data_directory / f"{split_name}.jsonl", "w", encoding="utf-8"
        ) as file:
            file.writelines(
                json.dumps(record, ensure_ascii=False) + "\n" for record in split_rows
            )
    return splits


def load_split(split_name, data_directory=DATA_DIRECTORY):
    """Load images"""
    lines = (
        (data_directory / f"{split_name}.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    return [json.loads(line) for line in lines]
