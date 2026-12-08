"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _text(value) -> bool:
    return isinstance(value, str) and bool(value)


def _mean(values) -> float:
    return math.fsum(values) / len(values)


def _check_row(row) -> None:
    if not (isinstance(row, dict)
            and all(_text(row.get(key)) for key in ("checkpoint", "family", "id"))
            and all(type(row.get(key)) is bool for key in ("greedy", "formatted", "truncated"))
            and all(type(row.get(key)) is int and row[key] >= 0 for key in ("sample_idx", "length", "correct"))
            and row["correct"] in (0, 1)):
        raise ValueError("Dòng completion sai schema.")


def _stats(groups: list[list[dict]], k_list) -> dict:
    """Gộp các nhóm dòng, mỗi nhóm là mọi mẫu của một (checkpoint, id)."""
    samples = [[row["correct"] for row in group if not row["greedy"]] for group in groups]
    rows = [row for group in groups for row in group]
    result = {f"pass_at_{k}": _mean([pass_at_k(len(values), sum(values), k) for values in samples])
              for k in k_list}
    result["greedy_accuracy"] = _mean([row["correct"] for row in rows if row["greedy"]])
    result["format_rate"] = _mean([row["formatted"] for row in rows])
    result["truncation_rate"] = _mean([row["truncated"] for row in rows])
    result["mean_length"] = _mean([row["length"] for row in rows])
    return result


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not all(type(value) is int for value in (n, c, k)) or not (1 <= k <= n and 0 <= c <= n):
        raise ValueError("Cần int với 1 <= k <= n và 0 <= c <= n.")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not (all(isinstance(value, dict) for value in (a, b, families))
            and a and a.keys() == b.keys() == families.keys()):
        raise ValueError("Ba dict phải cùng tập ID khác rỗng.")
    if not all(_text(key) and _text(families[key]) for key in a):
        raise ValueError("ID và họ phải là str khác rỗng.")
    if not all(type(value) in (int, float) and math.isfinite(value)
               for table in (a, b) for value in table.values()):
        raise ValueError("a và b phải chứa số hữu hạn.")
    if type(iters) is not int or iters <= 0 or type(seed) is not int:
        raise ValueError("iters là int dương, seed là int.")
    strata = {}
    for family, task_id in sorted((families[key], key) for key in a):
        strata.setdefault(family, []).append(a[task_id] - b[task_id])
    groups = list(strata.values())
    total = len(a)
    rng = random.Random(seed)
    means = []
    for _ in range(iters):
        drawn = []
        for deltas in groups:
            size = len(deltas)
            drawn.extend(deltas[rng.randrange(size)] for _ in range(size))
        means.append(math.fsum(drawn) / total)
    means.sort()
    low, high = (means[math.ceil(p * iters) - 1] for p in (0.025, 0.975))
    return math.fsum(delta for deltas in groups for delta in deltas) / total, low, high


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    if not rows:
        return {}
    k_list = tuple(k_list)
    if not all(type(k) is int and k > 0 for k in k_list) or len(set(k_list)) != len(k_list):
        raise ValueError("k_list phải là các int dương không trùng.")
    pairs = {}
    for row in rows:
        _check_row(row)
        pairs.setdefault((row["checkpoint"], row["id"]), []).append(row)
    for group in pairs.values():
        if len({row["family"] for row in group}) != 1:
            raise ValueError("Mỗi (checkpoint, id) chỉ thuộc một họ.")
        if len({row["sample_idx"] for row in group}) != len(group):
            raise ValueError("sample_idx bị trùng.")
        sampled = sum(not row["greedy"] for row in group)
        if sampled < 1 or len(group) - sampled != 1:
            raise ValueError("Mỗi cặp cần mẫu thường và đúng một greedy.")
        if any(k > sampled for k in k_list):
            raise ValueError("k lớn hơn số mẫu thường.")
    result = {}
    for checkpoint in sorted({key[0] for key in pairs}):
        groups = [group for key, group in sorted(pairs.items()) if key[0] == checkpoint]
        by_family = {}
        for group in groups:
            by_family.setdefault(group[0]["family"], []).append(group)
        result[checkpoint] = _stats(groups, k_list)
        result[checkpoint]["by_family"] = {family: _stats(by_family[family], k_list)
                                           for family in sorted(by_family)}
    return result
