import unicodedata

import jiwer
from rapidfuzz import fuzz, process


def bo_dau(text):
    """Bỏ dấu tiếng Việt: 'Tạm tính' -> 'Tam tinh'."""
    decomposed = unicodedata.normalize("NFD", text)
    without_marks = "".join(
        character for character in decomposed if unicodedata.category(character) != "Mn"
    )
    return without_marks.replace("đ", "d").replace("Đ", "D")


def normalize_for_matching(text):
    """gộp khoảng trắng lại"""
    return " ".join(bo_dau(text).lower().split())


def match_segments(segments, ocr_lines, minimum_similarity=70):
    normalized_lines = [normalize_for_matching(line) for line in ocr_lines]
    pairs = []
    for segment in segments:
        best = process.extractOne(
            normalize_for_matching(segment),
            normalized_lines,
            scorer=fuzz.ratio,
            score_cutoff=minimum_similarity,
        )
        pairs.append((segment, ocr_lines[best[2]] if best else None))
    return pairs


def score_receipt(segments, ocr_lines):
    matched_pairs = [
        (segment, line)
        for segment, line in match_segments(segments, ocr_lines)
        if line is not None
    ]
    matched_references = [segment for segment, _ in matched_pairs]
    matched_hypotheses = [line for _, line in matched_pairs]
    if not matched_pairs:  # jiwer.cer([], []) trả về 0 = "đúng hết": không khớp được đoạn nào thì phải tính là sai hết
        return {
            "detection_recall": 0.0,
            "recognition_cer": 1.0,
            "recognition_cer_no_accents": 1.0,
        }
    return {
        "detection_recall": len(matched_pairs) / len(segments),
        "recognition_cer": jiwer.cer(matched_references, matched_hypotheses),
        "recognition_cer_no_accents": jiwer.cer(
            [bo_dau(text) for text in matched_references],
            [bo_dau(text) for text in matched_hypotheses],
        ),
    }


def average_scores(receipt_scores):
    return {
        key: round(
            sum(scores[key] for scores in receipt_scores) / len(receipt_scores), 3
        )
        for key in receipt_scores[0]
    }
