import math
import re
from collections import Counter


WHITESPACE_RE = re.compile(r"\s+")
WORD_RE = re.compile(r"[a-z0-9]+")


def clean_text(text: str) -> str:
    return WHITESPACE_RE.sub(" ", text).strip()


def rough_token_count(text: str) -> int:
    return max(1, math.ceil(len(text) / 4))


def token_counter(text: str) -> Counter[str]:
    return Counter(WORD_RE.findall(text.lower()))


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)


def lexical_similarity(left: str, right: str) -> float:
    left_counter = token_counter(left)
    right_counter = token_counter(right)
    shared = set(left_counter) & set(right_counter)
    numerator = sum(left_counter[token] * right_counter[token] for token in shared)
    left_norm = math.sqrt(sum(value * value for value in left_counter.values()))
    right_norm = math.sqrt(sum(value * value for value in right_counter.values()))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return numerator / (left_norm * right_norm)

