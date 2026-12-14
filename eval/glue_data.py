"""
glue_data.py — GLUE 测试数据集兼容层（QQP / MNLI-m / SST-2 / QNLI / RTE / MRPC / STS-B / CoLA ...）

解决三件事：
  1. **任务名兼容**：评测榜单写法全收 —— 'QQP'、'MNLI-m'、'MNLI-mm'、'SST-2'、'STS-B'、
     'mnli_m'、'stsb' ... （大小写/连字符/下划线任意，见 glue_metrics.normalize_task）。
  2. **datasets 5.x 兼容**：`load_dataset("glue", ...)` 在 datasets 5.x 抛
     `HfUriError: Repository id must be 'namespace/name'` → 自动回退 `nyu-mll/glue`
     （旧版 datasets 优先走内置 "glue"，两边都通）。
  3. **split / 字段兼容**：MNLI-m → validation_matched，MNLI-mm → validation_mismatched，
     其余 → validation；QQP 的 question1/question2 允许 None；STS-B 标签为 float。

用法:
    from glue_data import load_glue_rows, encode_rows, synthetic_data, build_smoke_model
    rows = load_glue_rows("MNLI-m", limit=500)     # [((premise, hypothesis), label), ...]
    rows = load_glue_rows("STS-B")                 # 回归标签 float

自检（不下载数据集，只验任务名/规格）:
    python3 glue_data.py
"""

from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, ".."))
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("TOKENIZERS_PARALLELISM", "False")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")   # 默认 10s 对镜像太短

from glue_metrics import GLUE_TASKS, normalize_task  # noqa: E402

# datasets 版本兼容：旧版内置 "glue"（快），5.x 只认 'namespace/name' → nyu-mll/glue
GLUE_HUBS = ("glue", "nyu-mll/glue")

# 网络瞬时故障（镜像超时/429/5xx）重试；确定性错误（HfUriError/404）不重试。
# 可用环境变量覆盖：MM3_GLUE_RETRIES / MM3_GLUE_BACKOFF（秒，指数递增）
_GLUE_RETRIES = int(os.environ.get("MM3_GLUE_RETRIES", "4"))
_GLUE_BACKOFF = float(os.environ.get("MM3_GLUE_BACKOFF", "5"))
_TRANSIENT_HINTS = (
    "timeout", "timed out", "connection", "temporarily", "reset by peer",
    "rate limit", "429", "502", "503", "504", "521", "522", "unavailable",
    "proxyerror", "sslerror",
)
_TRANSIENT_TYPES = ("ReadTimeout", "ConnectTimeout", "TimeoutError",
                    "ConnectionError", "ProxyError", "SSLError")


def _is_transient(exc: BaseException) -> bool:
    """瞬时网络故障 → 可重试；确定性错误（HfUriError/404/Schema）→ 不重试。"""
    name = type(exc).__name__
    if name == "HfUriError":
        return False
    if name in _TRANSIENT_TYPES:
        return True
    text = f"{name}: {exc}".lower()
    return any(h in text for h in _TRANSIENT_HINTS)


def _load_split(task: str, split: str):
    """按 GLUE_HUBS 顺序尝试加载数据集 split；瞬时网络故障自动重试+退避。

    首次下载成功后 datasets 会本地缓存，后续离线可跑。
    """
    import time
    from datasets import load_dataset
    errors = []
    for hub in GLUE_HUBS:
        for attempt in range(1, _GLUE_RETRIES + 1):
            try:
                return load_dataset(hub, task, split=split)
            except Exception as e:                 # noqa: BLE001
                brief = f"{type(e).__name__}: {str(e)[:120]}"
                if not _is_transient(e) or attempt == _GLUE_RETRIES:
                    errors.append(f"{hub} (尝试{attempt}): {brief}")
                    break                          # 换下一个 hub
                wait = _GLUE_BACKOFF * (3 ** (attempt - 1))
                print(f"[glue_data] {hub} {brief}\n"
                      f"           瞬时故障，{wait:.0f}s 后重试 "
                      f"({attempt}/{_GLUE_RETRIES})...", flush=True)
                time.sleep(wait)
    raise RuntimeError("GLUE 数据集加载失败（全部 hub 均不可用）:\n  " +
                       "\n  ".join(errors) +
                       "\n提示：镜像慢可加大 HF_HUB_DOWNLOAD_TIMEOUT（默认已 60s）；"
                       "或先手动预下载缓存：\n"
                       "  HF_ENDPOINT=https://hf-mirror.com python3 -c \"from datasets "
                       "import load_dataset; load_dataset('nyu-mll/glue', '" + task + "')\"")


# ===========================================================================
# 数据加载
# ===========================================================================
def load_glue_rows(task: str, limit=None):
    """GLUE 验证集 → [((sent1[, sent2]), label), ...]。

    task 支持榜单写法（'QQP' / 'MNLI-m' / 'SST-2' / 'STS-B' ...）。
    MNLI 默认 matched（= 榜单的 MNLI-m）；'MNLI-mm' 走 mismatched。
    分类标签 int，回归（STS-B）标签 float。
    """
    canon, split = normalize_task(task)
    spec = GLUE_TASKS[canon]
    ds = _load_split(canon, split)
    rows = []
    for i, rec in enumerate(ds):
        if limit is not None and i >= limit:
            break
        sents = tuple(str(rec[k]) if rec[k] is not None else ""
                      for k in spec["sentence_keys"])
        label = rec[spec["label_key"]]
        label = float(label) if spec["regression"] else int(label)
        rows.append((sents, label))
    return rows


def encode_rows(tokenizer, rows, max_length=256, batch_size=16):
    """tokenize 成 batch 张量列表（单句/句对都支持）。

    transformers 5.x 的 tokenizer 不接受 None 作为第二句 → 单句任务不传 text_pair。
    """
    batches = []
    for i in range(0, len(rows), batch_size):
        chunk = rows[i:i + batch_size]
        a = [r[0][0] for r in chunk]
        b = [r[0][1] if len(r[0]) > 1 else None for r in chunk]
        if all(x is None for x in b):
            enc = tokenizer(a, padding=True, truncation=True,
                            max_length=max_length, return_tensors="pt")
        else:
            b = [x or "" for x in b]        # 混合批：None → 空串
            enc = tokenizer(a, b, padding=True, truncation=True,
                            max_length=max_length, return_tensors="pt")
        batches.append(dict(enc))
    return batches


# ===========================================================================
# 合成数据 / smoke 模型（--smoke，不下载任何东西）
# ===========================================================================
def synthetic_data(task: str, n=64, seq_len=16, vocab_size=128, batch_size=16, seed=7):
    """合成数据：随机 token id + 标签，完全本地。task 支持榜单写法。"""
    import torch
    g = torch.Generator().manual_seed(seed)
    canon, _ = normalize_task(task)
    spec = GLUE_TASKS[canon]
    ids = torch.randint(0, vocab_size, (n, seq_len), generator=g)
    if spec["regression"]:
        labels = [float(v) for v in torch.rand(n, generator=g).tolist()]
    else:
        labels = [int(v) for v in
                  torch.randint(0, spec["num_labels"], (n,), generator=g).tolist()]
    batches = [{"input_ids": ids[i:i + batch_size]}
               for i in range(0, n, batch_size)]
    return batches, labels


def build_smoke_model(task: str):
    """tiny BERT（随机初始化，不下载）。task 支持榜单写法。

    snn_full 移植注：attn_implementation 直接在 from_config 指定（mm4 原版
    走 softmax.convert_softmax.force_eager_attention）。
    """
    from transformers import BertConfig, AutoModelForSequenceClassification
    canon, _ = normalize_task(task)
    spec = GLUE_TASKS[canon]
    cfg = BertConfig(vocab_size=128, hidden_size=32, num_hidden_layers=2,
                     num_attention_heads=4, intermediate_size=64,
                     max_position_embeddings=64, num_labels=spec["num_labels"])
    model = AutoModelForSequenceClassification.from_config(cfg, attn_implementation="eager")
    return model.eval()


GLUE_LABEL_NAMES = {
    "cola": ["unacceptable", "acceptable"],
    "sst2": ["negative", "positive"],
    "mrpc": ["not_duplicate", "duplicate"],
    "qqp": ["not_duplicate", "duplicate"],
    "mnli": ["entailment", "neutral", "contradiction"],
    "qnli": ["entailment", "not_entailment"],
    "rte": ["entailment", "not_entailment"],
    "stsb": None,          # 回归，无标签语义
}


def semantic_label_map(model, task: str):
    """模型头语义名 → 数据集标签 id 的置换；名字对不上/无语义名返回 None。

    处理「模型分类头标签顺序 ≠ 数据集标签顺序」的错位（如 textattack 的 MNLI
    头按字母序 contradiction/entailment/neutral，数据集是 entailment/neutral/contradiction）。
    """
    canon, _ = normalize_task(task)
    names = GLUE_LABEL_NAMES.get(canon)
    id2 = getattr(getattr(model, "config", None), "id2label", None) or {}
    if not names or not id2:
        return None
    to_id = {n.lower(): i for i, n in enumerate(names)}
    out = []
    for i in range(len(id2)):
        n = str(id2.get(i, "")).strip().lower().replace(" ", "_")
        if n not in to_id:
            return None
        out.append(to_id[n])
    return tuple(out)


# ===========================================================================
# 前向
# ===========================================================================
def predict(model, batches, device, regression: bool):
    """批量前向 → 预测列表（回归取标量 / 分类取 argmax）。"""
    import torch
    preds = []
    with torch.no_grad():
        for enc in batches:
            enc = {k: v.to(device) for k, v in enc.items()}
            out = model(**enc)
            logits = getattr(out, "logits", None)
            if logits is None:
                raise RuntimeError(
                    f"模型 {type(model).__name__} 输出无 logits（疑似兑底 AutoModel/无任务头）。"
                    f"测精度请用 load_hf_model(..., allow_fallback=False) 加载 "
                    f"ForSequenceClassification 模型")
            if regression:
                preds.extend(float(v) for v in logits.squeeze(-1).cpu().tolist())
            else:
                preds.extend(int(v) for v in logits.argmax(-1).cpu().tolist())
    return preds


# ===========================================================================
# 自检（不下载数据集）
# ===========================================================================
def _self_test():
    # 榜单任务名 → (canonical, split)
    assert normalize_task("QQP") == ("qqp", "validation")
    assert normalize_task("MNLI-m") == ("mnli", "validation_matched")
    assert normalize_task("MNLI-mm") == ("mnli", "validation_mismatched")
    assert normalize_task("SST-2") == ("sst2", "validation")
    assert normalize_task("QNLI") == ("qnli", "validation")
    assert normalize_task("RTE") == ("rte", "validation")
    assert normalize_task("MRPC") == ("mrpc", "validation")
    assert normalize_task("STS-B") == ("stsb", "validation")
    # 规格表齐全：用户点名的 7 任务 + cola
    for t in ("qqp", "mnli", "sst2", "qnli", "rte", "mrpc", "stsb", "cola"):
        spec = GLUE_TASKS[t]
        assert spec["sentence_keys"] and spec["label_key"], t
        assert isinstance(spec["regression"], bool), t
    # 回归/分类标志正确
    assert GLUE_TASKS["stsb"]["regression"] and GLUE_TASKS["stsb"]["num_labels"] == 1
    assert GLUE_TASKS["mnli"]["num_labels"] == 3
    assert not GLUE_TASKS["qqp"]["regression"]
    # 指标与任务名联动
    from glue_metrics import compute_metrics
    m = compute_metrics("MNLI-m", [0, 1, 2], [0, 1, 1])
    assert abs(m["acc"] - 2 / 3) < 1e-12, m
    m = compute_metrics("STS-B", [1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert abs(m["pearson"] - 1.0) < 1e-12, m
    print("glue_data 自检通过（任务名兼容 + 规格表完整）")


if __name__ == "__main__":
    _self_test()
