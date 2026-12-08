"""S4 · Biến thể objective Dr. GRPO ở dạng scalar.

Khác GRPO ở hai điểm: advantage không chia std của nhóm, và tổng loss chia cho một hằng số
(số completion × độ dài tối đa) thay vì độ dài từng completion.
"""


def dr_advantages(rewards: list[float], G: int) -> list[float]:
    if G <= 0 or len(rewards) % G:
        raise ValueError("G phải dương và chia hết độ dài rewards.")
    result = []
    for start in range(0, len(rewards), G):
        group = rewards[start:start + G]
        mean = sum(group) / G
        result.extend(value - mean for value in group)
    return result


def dr_aggregate(per_token: list[list[float]], mask: list[list[int]], max_len: int) -> float:
    if max_len <= 0 or len(per_token) != len(mask):
        raise ValueError("max_len phải dương, per_token và mask cùng số hàng.")
    if not per_token:
        return 0.0
    total = sum(value for row, flags in zip(per_token, mask, strict=True)
                for value, flag in zip(row, flags, strict=True) if flag)
    return total / (len(per_token) * max_len)
