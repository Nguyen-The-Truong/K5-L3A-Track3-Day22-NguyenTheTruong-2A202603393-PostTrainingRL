"""S3 · Verifier cho đầu ra JSON dạng {"net_quantity": <số nguyên>}."""

import json
import re


def _unique_keys(pairs):
    keys = [key for key, _ in pairs]
    if len(set(keys)) != len(keys):
        raise ValueError("Khóa JSON bị trùng.")
    return dict(pairs)


def verify_json(text: str, answer: str, truncated: bool = False) -> float:
    """Chấm 1.0 khi toàn bộ text là object có đúng một khóa net_quantity là int khớp answer."""
    if truncated or not isinstance(text, str) or not isinstance(answer, str):
        return 0.0
    if not re.fullmatch(r"0|-?[1-9][0-9]*", answer):
        return 0.0
    try:
        value = json.loads(text, object_pairs_hook=_unique_keys)
    except (ValueError, RecursionError):
        return 0.0
    if not isinstance(value, dict) or set(value) != {"net_quantity"}:
        return 0.0
    quantity = value["net_quantity"]
    # type(...) is int loại bool (True == 1 trong Python), float 12.0 và chuỗi "12".
    return 1.0 if type(quantity) is int and str(quantity) == answer else 0.0
