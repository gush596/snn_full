"""多选（MC）数据集统一加载与打分：mmlu / arc_challenge / arc_easy / winogrande /
hellaswag / piqa。

每个数据集统一为 `MCExample`：
- prompt：选项前的完整上下文（含 few-shot / 格式化指令）；
- choices：各选项的**续写文本**（打分对象）；
- label：正确选项下标；
- report_norm：是否同时报告长度归一化指标（acc_norm，arc / hellaswag）。

prompt / 续写格式参考 lm-eval-harness 惯例：
- mmlu / arc：问题 + 字母选项 + "Answer:"，续写 " A" …（单 token 可走快速路径）；
- winogrande：句子在 "_" 处切分，续写 = 选项 + 后半句；
- hellaswag：activity: ctx_a ctx_b，续写 = ending（按 token 长度归一）；
- piqa：Question: goal / Answer:，续写 = " " + sol。

datasets 5.x 的仓库 id 兼容：候选 hub 名依次尝试（同 mm4 glue_data 思路）。
"""

from __future__ import annotations

from dataclasses import dataclass, field

MC_DATASETS = ("mmlu", "arc_challenge", "arc_easy", "winogrande", "hellaswag", "piqa")
LETTERS = "ABCD"


@dataclass
class MCExample:
    prompt: str
    choices: list            # list[str]：各选项续写文本
    label: int
    report_norm: bool = False
    meta: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# 候选 hub 名（datasets 5.x 需 namespace/name，旧版短名也可用）
# ---------------------------------------------------------------------------

_HUBS = {
    "mmlu": ("cais/mmlu",),
    "arc": ("allenai/ai2_arc",),
    "winogrande": ("winogrande/winogrande", "winogrande/winogrande_winogrande_xl"),
    "hellaswag": ("hellaswag/hellaswag", "Rowan/hellaswag"),
    "piqa": ("piqa/piqa",),
}


def _load_dataset(name: str, config=None, split=None):
    from datasets import load_dataset
    last = None
    for hub in _HUBS[name]:
        try:
            return load_dataset(hub, config, split=split)
        except Exception as e:      # noqa: BLE001 —— 候选依次回退
            last = e
    raise RuntimeError(f"数据集 {name} 加载失败（候选 {list(_HUBS[name])}）：{last}")


# ---------------------------------------------------------------------------
# 各数据集 loader
# ---------------------------------------------------------------------------

def load_mmlu(limit=None, subjects=None, shots=5):
    """cais/mmlu：dev 做 few-shot，test 评测；选项 = ' A'..' D'。"""
    ds = _load_dataset("mmlu", "all")
    dev, test = ds["dev"], ds["test"]
    if subjects:
        want = {s.strip() for s in subjects}
        test = test.filter(lambda e: e["subject"] in want)
        dev = dev.filter(lambda e: e["subject"] in want)
    if limit:
        test = test.select(range(min(limit, len(test))))
    demos = {}
    for e in dev:
        demos.setdefault(e["subject"], []).append(e)
    out = []
    for e in test:
        title = e["subject"].replace("_", " ")
        header = f"The following are multiple choice questions (with answers) about {title}.\n\n"
        shot_text = "".join(
            f"{_mmlu_question(d)} {LETTERS[d['answer']]}\n\n"
            for d in demos.get(e["subject"], [])[:shots])
        options = "\n".join(f"{l}. {c}" for l, c in zip(LETTERS, e["choices"]))
        prompt = (header + shot_text +
                  f"{e['question'].strip()}\n{options}\nAnswer:")
        out.append(MCExample(prompt, [f" {l}" for l in LETTERS[:len(e["choices"])]],
                             int(e["answer"])))
    return out


def _mmlu_question(e):
    options = "\n".join(f"{l}. {c}" for l, c in zip(LETTERS, e["choices"]))
    return f"{e['question'].strip()}\n{options}\nAnswer:"


def _load_arc(config_name: str, limit=None):
    ds = _load_dataset("arc", config_name, split="test")
    if limit:
        ds = ds.select(range(min(limit, len(ds))))
    out = []
    for e in ds:
        texts = e["choices"]["text"]
        labels = e["choices"]["label"]
        n = len(texts)
        option_lines = "\n".join(f"{l}. {t}" for l, t in zip(LETTERS[:n], texts))
        prompt = f"{e['question'].strip()}\n{option_lines}\nAnswer:"
        key = str(e["answerKey"])
        label = labels.index(key) if key in labels else (
            int(key) - 1 if key.isdigit() else 0)
        out.append(MCExample(prompt, [f" {l}" for l in LETTERS[:n]], label,
                             report_norm=True))
    return out


def load_arc_challenge(limit=None):
    return _load_arc("ARC-Challenge", limit)


def load_arc_easy(limit=None):
    return _load_arc("ARC-Easy", limit)


def load_winogrande(limit=None):
    """winogrande_xl 验证集：句子 '_' 处切分，续写 = 选项 + 后半句。"""
    ds = _load_dataset("winogrande", "winogrande_xl", split="validation")
    if limit:
        ds = ds.select(range(min(limit, len(ds))))
    out = []
    for e in ds:
        sentence = e["sentence"]
        pre, post = sentence.split("_", 1)
        label = int(e["answer"]) - 1            # '1'/'2' → 0/1
        out.append(MCExample(pre, [e["option1"] + post, e["option2"] + post], label))
    return out


def load_hellaswag(limit=None):
    """hellaswag 验证集：activity: ctx_a ctx_b + ending；acc/acc_norm 双报告。"""
    ds = _load_dataset("hellaswag", split="validation")
    if limit:
        ds = ds.select(range(min(limit, len(ds))))
    out = []
    for e in ds:
        prompt = f"{e['activity_label']}: {e['ctx_a']}{e['ctx_b']}"
        out.append(MCExample(prompt, list(e["endings"]), int(e["label"]),
                             report_norm=True))
    return out


def load_piqa(limit=None):
    """piqa 验证集：Question: goal / Answer: sol。"""
    ds = _load_dataset("piqa", split="validation")
    if limit:
        ds = ds.select(range(min(limit, len(ds))))
    out = []
    for e in ds:
        prompt = f"Question: {e['goal'].strip()}\nAnswer:"
        out.append(MCExample(prompt, [" " + e["sol1"], " " + e["sol2"]], int(e["label"])))
    return out


LOADERS = {
    "mmlu": load_mmlu,
    "arc_challenge": load_arc_challenge,
    "arc_easy": load_arc_easy,
    "winogrande": load_winogrande,
    "hellaswag": load_hellaswag,
    "piqa": load_piqa,
}


def load_mc(name: str, limit=None, **kw) -> list:
    if name not in LOADERS:
        raise ValueError(f"未知 MC 数据集 {name!r}；可选 {list(LOADERS)}")
    return LOADERS[name](limit=limit, **kw)


# ---------------------------------------------------------------------------
# 合成示例（--smoke，不下载）
# ---------------------------------------------------------------------------

def smoke_examples(name: str, n: int = 16) -> list:
    """每数据集合成 n 个示例（格式与真实 loader 一致）。"""
    out = []
    k = {"mmlu": 4, "arc_challenge": 4, "arc_easy": 4, "winogrande": 2,
         "hellaswag": 4, "piqa": 2}[name]
    report_norm = name in ("arc_challenge", "arc_easy", "hellaswag")
    for i in range(n):
        conts = [f" choice{c}" for c in range(k)]
        if name in ("mmlu", "arc_challenge", "arc_easy"):
            options = "\n".join(f"{l}. option {c}" for l, c in zip(LETTERS, range(k)))
            prompt = f"Synthetic question {i}?\n{options}\nAnswer:"
            conts = [f" {l}" for l in LETTERS[:k]]
        elif name == "winogrande":
            prompt = f"The item {i} was moved because"
            conts = [" it was heavy and needed space.", " the room needed cleaning."]
        elif name == "hellaswag":
            prompt = f"Activity{i}: A person does thing {i}."
            conts = [f" Then they continue the activity step {c}." for c in range(k)]
        else:   # piqa
            prompt = f"Question: How to do task {i}?\nAnswer:"
            conts = [f" Do it with method {c}." for c in range(k)]
        out.append(MCExample(prompt, conts, i % k, report_norm=report_norm))
    return out
