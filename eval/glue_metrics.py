"""
glue_metrics.py — GLUE 任务指标（自包含实现，不依赖 datasets / sklearn）

GLUE 8 任务的指标：
  cola  → mcc                  sst2 → acc
  mrpc  → acc + f1             stsb → pearson + spearman（回归）
  qqp   → acc + f1             mnli → acc（3 类）
  qnli  → acc                  rte  → acc

用法:
    from glue_metrics import GLUE_TASKS, compute_metrics
    m = compute_metrics("sst2", y_true, y_pred)

自检（硬断言，不需要数据集）:
    python3 glue_metrics.py
"""

from __future__ import annotations

import math

# ---------------------------------------------------------------------------
# 任务定义
# ---------------------------------------------------------------------------
GLUE_TASKS: dict[str, dict] = {
    #  name : num_labels, metrics, 回归?, 句子字段(供 tokenize), 标签字段
    "cola": dict(num_labels=2, metrics=["mcc"], regression=False,
                 sentence_keys=["sentence"], label_key="label"),
    "sst2": dict(num_labels=2, metrics=["acc"], regression=False,
                 sentence_keys=["sentence"], label_key="label"),
    "mrpc": dict(num_labels=2, metrics=["acc", "f1"], regression=False,
                 sentence_keys=["sentence1", "sentence2"], label_key="label"),
    "stsb": dict(num_labels=1, metrics=["pearson", "spearman"], regression=True,
                 sentence_keys=["sentence1", "sentence2"], label_key="label"),
    "qqp": dict(num_labels=2, metrics=["acc", "f1"], regression=False,
                sentence_keys=["question1", "question2"], label_key="label"),
    "mnli": dict(num_labels=3, metrics=["acc"], regression=False,
                 sentence_keys=["premise", "hypothesis"], label_key="label"),
    "qnli": dict(num_labels=2, metrics=["acc"], regression=False,
                 sentence_keys=["question", "sentence"], label_key="label"),
    "rte": dict(num_labels=2, metrics=["acc"], regression=False,
                sentence_keys=["sentence1", "sentence2"], label_key="label"),
}


# ---------------------------------------------------------------------------
# 任务名归一化（兼容 GLUE 评测榜单写法）
#   QQP / MNLI-m / MNLI-mm / SST-2 / QNLI / RTE / MRPC / STS-B / CoLA ...
#   大小写、连字符、下划线均可：'MNLI-m'、'mnli_m'、'STS-B'、'sst2' ...
# ---------------------------------------------------------------------------
_ALIASES = {
    "cola": "cola",
    "sst2": "sst2", "sst-2": "sst2", "sst_2": "sst2",
    "mrpc": "mrpc",
    "stsb": "stsb", "sts-b": "stsb", "sts_b": "stsb",
    "qqp": "qqp",
    "mnli": "mnli", "mnli-m": "mnli", "mnli_m": "mnli", "mnlim": "mnli",
    "mnli-mm": "mnli", "mnli_mm": "mnli", "mnlimm": "mnli",
    "qnli": "qnli",
    "rte": "rte",
}

MNLI_SPLITS = {"m": "validation_matched", "mm": "validation_mismatched"}


def normalize_task(name: str) -> tuple[str, str]:
    """GLUE 任务名归一化 → (canonical_task, split)。

    'MNLI-m'  -> ('mnli', 'validation_matched')     ← 评测榜单的 MNLI-m
    'MNLI-mm' -> ('mnli', 'validation_mismatched')
    'MNLI'    -> ('mnli', 'validation_matched')     ← 默认 matched
    'STS-B'   -> ('stsb', 'validation')             ← 其余任务统一 validation 拆分
    """
    key = str(name).strip().lower().replace(" ", "")
    if key not in _ALIASES:
        raise ValueError(f"未知 GLUE 任务: {name!r}，可选: "
                         f"{sorted(set(_ALIASES))}")
    task = _ALIASES[key]
    split = "validation"
    if task == "mnli":
        suffix = "mm" if key in ("mnli-mm", "mnli_mm", "mnlimm") else "m"
        split = MNLI_SPLITS[suffix]
    return task, split


# ---------------------------------------------------------------------------
# 基础指标
# ---------------------------------------------------------------------------
def accuracy(y_true, y_pred) -> float:
    n = len(y_true)
    if n == 0:
        return 0.0
    return sum(int(a == b) for a, b in zip(y_true, y_pred)) / n


def f1_from_counts(tp: int, fp: int, fn: int) -> float:
    """二分类 F1（正类）。tp=3,fp=1,fn=1 -> 0.75"""
    denom = 2 * tp + fp + fn
    return 0.0 if denom == 0 else 2.0 * tp / denom


def f1_binary(y_true, y_pred, positive=1) -> float:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == positive and p == positive)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t != positive and p == positive)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == positive and p != positive)
    return f1_from_counts(tp, fp, fn)


def mcc(y_true, y_pred) -> float:
    """Matthews 相关系数（任意类别数，按多类混淆矩阵公式）。"""
    labels = sorted(set(y_true) | set(y_pred))
    if len(labels) < 2:
        return 0.0
    k = len(labels)
    idx = {l: i for i, l in enumerate(labels)}
    C = [[0] * k for _ in range(k)]
    for t, p in zip(y_true, y_pred):
        C[idx[t]][idx[p]] += 1
    n = sum(sum(r) for r in C)
    if n == 0:
        return 0.0
    row = [sum(C[i]) for i in range(k)]
    col = [sum(C[i][j] for i in range(k)) for j in range(k)]
    tr = sum(C[i][i] for i in range(k))
    num = tr * n - sum(row[i] * col[i] for i in range(k))
    den = math.sqrt((n * n - sum(r * r for r in col)) * (n * n - sum(r * r for r in row)))
    return 0.0 if den == 0 else num / den


def pearson(x, y) -> float:
    n = len(x)
    if n < 2:
        return 0.0
    mx = sum(x) / n
    my = sum(y) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(x, y))
    vx = sum((a - mx) ** 2 for a in x)
    vy = sum((b - my) ** 2 for b in y)
    den = math.sqrt(vx * vy)
    return 0.0 if den == 0 else cov / den


def _ranks(v):
    """平均秩（并列取均值）。"""
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0   # 秩从 1 开始
        for k in range(i, j + 1):
            r[order[k]] = avg
        i = j + 1
    return r


def spearman(x, y) -> float:
    return pearson(_ranks(list(x)), _ranks(list(y)))


# ---------------------------------------------------------------------------
# 统一入口
# ---------------------------------------------------------------------------
def compute_metrics(task: str, y_true, y_pred) -> dict:
    """按 GLUE 任务算全部指标，返回 {metric: value}。

    task 支持榜单写法（'MNLI-m' / 'STS-B' / 'SST-2' ...），见 normalize_task。
    """
    task, _ = normalize_task(task)
    spec = GLUE_TASKS[task]
    out = {}
    for m in spec["metrics"]:
        if m == "acc":
            out["acc"] = accuracy(y_true, y_pred)
        elif m == "f1":
            out["f1"] = f1_binary(y_true, y_pred)
        elif m == "mcc":
            out["mcc"] = mcc(y_true, y_pred)
        elif m == "pearson":
            out["pearson"] = pearson(y_true, y_pred)
        elif m == "spearman":
            out["spearman"] = spearman(y_true, y_pred)
        else:
            raise ValueError(f"未知指标 {m!r}")
    return out


# ---------------------------------------------------------------------------
# 自检（硬断言；期望值手算，错了就是代码错了）
# ---------------------------------------------------------------------------
def _self_test():
    # f1: tp=3, fp=1, fn=1 -> 2*3/(2*3+1+1) = 0.75
    assert abs(f1_from_counts(3, 1, 1) - 0.75) < 1e-12, f1_from_counts(3, 1, 1)
    assert f1_from_counts(0, 0, 0) == 0.0
    # accuracy: 3/4
    assert abs(accuracy([1, 0, 1, 1], [1, 0, 0, 1]) - 0.75) < 1e-12
    # f1_binary: y=[1,1,1,0] p=[1,0,1,1] -> tp=2,fp=1,fn=1 -> 2*2/(4+1+1)=0.6666...
    assert abs(f1_binary([1, 1, 1, 0], [1, 0, 1, 1]) - 4 / 6) < 1e-12
    # mcc 二分类: y=[1,1,1,0] p=[1,0,1,0] -> tp=2,tn=1,fp=0,fn=1
    #   num = 2*1-0*1 = 2, den = sqrt((2+1)(2+0)(1+0)(1+1)) = sqrt(12)
    assert abs(mcc([1, 1, 1, 0], [1, 0, 1, 0]) - 2 / math.sqrt(12)) < 1e-12, \
        mcc([1, 1, 1, 0], [1, 0, 1, 0])
    # mcc 完美预测 = 1；全反 = -1
    assert abs(mcc([0, 1, 1, 0], [0, 1, 1, 0]) - 1.0) < 1e-12
    assert abs(mcc([0, 1, 1, 0], [1, 0, 0, 1]) + 1.0) < 1e-12
    # pearson / spearman
    assert abs(pearson([1, 2, 3], [1, 2, 3]) - 1.0) < 1e-12
    assert abs(pearson([1, 2, 3], [3, 2, 1]) + 1.0) < 1e-12
    assert abs(spearman([1, 2, 3], [10, 20, 30]) - 1.0) < 1e-12   # 单调
    # 并列取平均秩: x=[1,1,2] y=[5,5,9] 仍完全单调 -> 1.0
    assert abs(spearman([1, 1, 2], [5, 5, 9]) - 1.0) < 1e-12
    # compute_metrics 组合: y=[1,1,1,0] p=[1,0,1,1] -> 对 2/4=0.5；f1: tp=2,fp=1,fn=1 -> 4/6
    m = compute_metrics("mrpc", [1, 1, 1, 0], [1, 0, 1, 1])
    assert abs(m["acc"] - 0.5) < 1e-12 and abs(m["f1"] - 4 / 6) < 1e-12, m
    m = compute_metrics("stsb", [1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert abs(m["pearson"] - 1.0) < 1e-12 and abs(m["spearman"] - 1.0) < 1e-12
    # 任务名归一化：榜单写法全兼容
    assert normalize_task("QQP") == ("qqp", "validation")
    assert normalize_task("MNLI-m") == ("mnli", "validation_matched")
    assert normalize_task("MNLI-mm") == ("mnli", "validation_mismatched")
    assert normalize_task("mnli_m") == ("mnli", "validation_matched")
    assert normalize_task("SST-2") == ("sst2", "validation")
    assert normalize_task("QNLI") == ("qnli", "validation")
    assert normalize_task("RTE") == ("rte", "validation")
    assert normalize_task("MRPC") == ("mrpc", "validation")
    assert normalize_task("STS-B") == ("stsb", "validation")
    assert normalize_task("CoLA") == ("cola", "validation")
    try:
        normalize_task("mnli-xx")
        raise AssertionError("非法任务名未被拒绝")
    except ValueError:
        pass
    # compute_metrics 兼容榜单写法
    m = compute_metrics("MNLI-m", [0, 1, 2], [0, 1, 1])
    assert abs(m["acc"] - 2 / 3) < 1e-12, m
    print("glue_metrics 自检通过（硬断言全部命中）")


if __name__ == "__main__":
    _self_test()
