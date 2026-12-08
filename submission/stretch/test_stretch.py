"""Chạy: python -m pytest submission/stretch/test_stretch.py"""

import pytest

from rlvr.objectives import aggregate_loss, group_advantages
from submission.stretch.dr_grpo import dr_advantages, dr_aggregate
from submission.stretch.json_verifier import verify_json


def test_json_accepts_correct():
    assert verify_json('{"net_quantity": 12}', "12") == 1.0
    assert verify_json(' {"net_quantity": -24}\n', "-24") == 1.0


@pytest.mark.parametrize("text,answer", [
    ('{"net_quantity": 9, "net_quantity": 12}', "12"),   # khóa trùng
    ('{"net_quantity": true}', "1"),                      # bool
    ('{"net_quantity": 13}', "12"),                       # sai giá trị
    ('{"net_quantity": 12.0}', "12"),
    ('{"net_quantity": "12"}', "12"),
    ('{"net_quantity": 12, "note": 1}', "12"),
    ('[12]', "12"),
    ('Đáp số: {"net_quantity": 12}', "12"),
])
def test_json_rejects(text, answer):
    assert verify_json(text, answer) == 0.0


def test_json_rejects_truncated():
    assert verify_json('{"net_quantity": 12}', "12", truncated=True) == 0.0


def test_dr_grpo_hand_example():
    # Nhóm [1,0,0,0]: mean 0.25 nên advantage Dr. GRPO là [0.75,-0.25,-0.25,-0.25].
    rewards = [1, 0, 0, 0]
    assert dr_advantages(rewards, 4) == [0.75, -0.25, -0.25, -0.25]
    # GRPO chia thêm std mẫu 0.5 (+1e-4) nên advantage lớn gần gấp đôi.
    assert group_advantages(rewards, 4)[0][0] == pytest.approx(0.75 / 0.5001)
    # Hai completion loss [-1] và [1,1,1], max_len=4: tổng 2 chia 2*4 = 0.25.
    tokens, mask = [[-1], [1, 1, 1]], [[1], [1, 1, 1]]
    assert dr_aggregate(tokens, mask, 4) == 0.25
    assert aggregate_loss(tokens, mask, "grpo") == 0.0
    assert aggregate_loss(tokens, mask, "dapo") == 0.5
