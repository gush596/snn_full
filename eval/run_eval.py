#!/usr/bin/env python3
"""汇总测评入口：一条命令测试 GLUE / MMLU 多数据集（base vs snn_full 替换）。

测评对象对齐 mm4（testfull）与 nonlinearity（dh_softmax）：
- **GLUE**：bert 系 encoder（textattack/bert-base-uncased-*），7 任务
  SST-2 / QQP / MNLI-m / QNLI / RTE / MRPC / STS-B，指标自包含（glue_metrics）；
- **MMLU**：Qwen 系因果 LM（默认 Qwen/Qwen2-0.5B），cais/mmlu 全学科，5-shot
  选项打分（无单 token 假设，按选项续写 loglikelihood）。

用法：
  python3 -m eval.run_eval --suite all --smoke          # 离线冒烟（合成小模型）
  python3 -m eval.run_eval --suite glue --limit 200     # GLUE 7 任务
  python3 -m eval.run_eval --suite mmlu --limit 100 --cases base,snn
  python3 -m eval.run_eval --tasks SST-2,MNLI-m --profile 3333

case（--cases，逗号分隔）：
  base    原模型
  softmax 只替换显式 softmax（TorchFunctionMode 拦截）
  norm    只替换归一化（RMSNorm 风格 + LayerNorm）
  mul     只替换乘法（nn.Linear / matmul）
  snn     全部替换（= softmax + norm + mul）

profile（--profile）：default=主配置默认参数；3333 / 4444 =
(d1,d2,t1,t2) 全 3 / 全 4 的系数模式（乘法 D 列表用 --mul-d）。

结果写 JSON（--out-dir/eval_results.json）+ 控制台表格。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
for _p in (str(HERE.parents[0]), str(HERE)):     # snn_full 根 + eval/ 平铺
    if _p not in sys.path:
        sys.path.insert(0, _p)

import glue_data                                       # noqa: E402  （mm4 兼容层）
import glue_metrics                                    # noqa: E402
from layers.model_replace import replace_model         # noqa: E402
from snn_ops.config import SnnFullConfig, main_config  # noqa: E402

GLUE_TASKS = ("SST-2", "QQP", "MNLI-m", "QNLI", "RTE", "MRPC", "STS-B")
# textattack 检查点用展示名（如 bert-base-uncased-SST-2），与 canonical 名不同
TEXTATTACK_SUFFIX = {"sst2": "SST-2", "qqp": "QQP", "mnli": "MNLI", "qnli": "QNLI",
                     "rte": "RTE", "mrpc": "MRPC", "stsb": "STS-B"}
MMLU_SUBJECTS = None            # None = 全部学科
CASES = ("base", "softmax", "norm", "mul", "snn")
SCOPES = {"softmax": "softmax", "norm": "norm", "mul": "mul", "snn": "both"}
LETTERS = "ABCD"
# 模型头无语义标签名（如 textattack/bert-base-uncased-MNLI 的 LABEL_0/1/2）时的
# 已知错位表：head 为字母序 contradiction/entailment/neutral，数据集为
# entailment/neutral/contradiction → 模型下标 i 对应数据集标签 known[i]
# （mm3 项目同类问题的 KNOWN_LABEL_MAPS 方案，修后 MNLI acc 0.846）。
KNOWN_LABEL_MAPS = {"mnli": (2, 0, 1)}


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------

def build_cfg(profile: str, mul_d: tuple) -> SnnFullConfig:
    if profile == "default":
        return main_config(mul_d_list=mul_d)
    n = {"3333": 3, "4444": 4}[profile]
    return main_config(
        mul_d_list=mul_d,
        exp_d_list=(n, n), exp_c1_len=n, exp_c2_len=n,
        division_d_list=(n, n), division_c1_len=n, division_c2_len=n,
        sqrt_d_list=(n + 1, n), sqrt_c1_len=n, sqrt_c2_len=n,
        sqrt_scale_mode="x4",
    )


# ---------------------------------------------------------------------------
# GLUE
# ---------------------------------------------------------------------------

def run_glue(args, cfg, device):
    import transformers
    rows_out = {}
    tasks = [t.strip() for t in args.tasks.split(",")] if args.tasks else list(GLUE_TASKS)
    for task in tasks:
        canon, split = glue_metrics.normalize_task(task)
        regression = glue_metrics.GLUE_TASKS[canon]["regression"]
        if args.smoke:
            model = glue_data.build_smoke_model(task).to(device).eval()
            batches, labels = glue_data.synthetic_data(task, n=min(args.limit or 64, 64))
            checkpoint = "tiny-bert(synthetic)"
        else:
            checkpoint = args.glue_model.format(task=TEXTATTACK_SUFFIX.get(canon, canon))
            data = glue_data.load_glue_rows(task, limit=args.limit)
            labels = [lbl for _, lbl in data]
            tokenizer = transformers.AutoTokenizer.from_pretrained(checkpoint)
            batches = glue_data.encode_rows(tokenizer, data, max_length=args.max_length,
                                            batch_size=args.batch_size)
            model = transformers.AutoModelForSequenceClassification.from_pretrained(
                checkpoint, attn_implementation="eager", dtype=torch.float32,
            ).to(device).eval()

        case_scores = {}
        for case in args.cases:
            t0 = time.perf_counter()
            ctx = nullcontext({}) if case == "base" else \
                replace_model(model, cfg, scope=SCOPES[case])
            with ctx:
                preds = glue_data.predict(model, batches, device, regression)
            if not regression:
                mapping = glue_data.semantic_label_map(model, task) if not args.smoke else None
                if mapping is None and not args.smoke:
                    mapping = KNOWN_LABEL_MAPS.get(canon)
                if mapping:
                    preds = [mapping[p] for p in preds]
            metrics = glue_metrics.compute_metrics(task, labels, preds)
            case_scores[case] = {"metrics": metrics,
                                 "seconds": round(time.perf_counter() - t0, 2)}
        base = case_scores["base"]["metrics"]
        for case in args.cases:
            case_scores[case]["delta"] = {
                k: round(case_scores[case]["metrics"][k] - base.get(k, 0.0), 4)
                for k in case_scores[case]["metrics"]
            }
        rows_out[task] = {"model": checkpoint, "split": split, "n": len(labels),
                          "cases": case_scores}
        _print_glue_row(task, rows_out[task])
    return rows_out


def _print_glue_row(task, row):
    print(f"\n[glue] {task}  n={row['n']}  model={row['model']}")
    for case, res in row["cases"].items():
        m = "  ".join(f"{k}={v:.4f}" for k, v in res["metrics"].items())
        print(f"  {case:<8} {m}")


# ---------------------------------------------------------------------------
# MMLU
# ---------------------------------------------------------------------------

class _SmokeTokenizer:
    """空白分词的最小 tokenizer（--smoke 用，不下载任何东西）。"""

    def __init__(self, vocab_size=512):
        self.vocab_size = vocab_size
        self.eos_token_id = 0
        self.pad_token_id = 0

    def encode(self, text, add_special_tokens=False):
        toks = [1 + (hash(w) % (self.vocab_size - 2)) for w in text.split()]
        return toks or [1]

    def __call__(self, texts, padding=True, truncation=True, max_length=None,
                 return_tensors="pt"):
        ids = [self.encode(t) for t in texts]
        if truncation and max_length:
            ids = [i[:max_length] for i in ids]
        length = max(len(i) for i in ids)
        input_ids, mask = [], []
        for i in ids:
            pad = [self.pad_token_id] * (length - len(i))
            input_ids.append(i + pad)
            mask.append([1] * len(i) + pad)
        return {"input_ids": torch.tensor(input_ids),
                "attention_mask": torch.tensor(mask)}


def mmlu_examples(subjects, limit):
    """cais/mmlu：dev 做 few-shot 示例，test 做评测。"""
    from datasets import load_dataset
    ds = load_dataset("cais/mmlu", "all")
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
    return test, demos


def question_text(example):
    options = "\n".join(f"{l}. {c}" for l, c in zip(LETTERS, example["choices"]))
    return f"{example['question'].strip()}\n{options}\nAnswer:"


def prompt_prefix(subject, demonstrations):
    title = subject.replace("_", " ")
    header = f"The following are multiple choice questions (with answers) about {title}.\n\n"
    shots = [f"{question_text(e)} {LETTERS[e['answer']]}\n\n" for e in demonstrations]
    return header + "".join(shots)


@torch.inference_mode()
def score_choices(model, tokenizer, prompt, device):
    """各选项续写的 loglikelihood，返回预测下标（0..3）。"""
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    conts = [tokenizer.encode(f" {l}", add_special_tokens=False) for l in LETTERS]
    one_tok = all(len(c) == 1 for c in conts)
    if one_tok:
        full = prompt_ids + [c[0] for c in conts[:1]]        # 只需 prompt 末端 logits
        input_ids = torch.tensor([prompt_ids], device=device)
        out = model(input_ids=input_ids, use_cache=False, logits_to_keep=1)
        logits = out.logits[0, -1].float()
        import torch.nn.functional as F
        scores = [float(F.log_softmax(logits, -1)[c[0]]) for c in conts]
        return scores.index(max(scores))
    scores = []
    for cont in conts:
        full = prompt_ids + cont
        input_ids = torch.tensor([full], device=device)
        out = model(input_ids=input_ids, use_cache=False)
        logits = out.logits[0].float()
        import torch.nn.functional as F
        logp = 0.0
        for k, tok in enumerate(cont):
            pos = len(prompt_ids) + k - 1
            logp += float(F.log_softmax(logits[pos], -1)[tok])
        scores.append(logp)
    return scores.index(max(scores))


def run_mmlu(args, cfg, device):
    import transformers
    if args.smoke:
        tokenizer = _SmokeTokenizer()
        config = transformers.GPT2Config(
            vocab_size=tokenizer.vocab_size, n_positions=256, n_embd=32,
            n_layer=2, n_head=2, attn_implementation="eager",
        )
        model = transformers.AutoModelForCausalLM.from_config(config).to(device).eval()
        checkpoint = "tiny-gpt2(synthetic)"
        test, demos = _smoke_mmlu_data(args.limit or 16)
    else:
        checkpoint = args.mmlu_model
        tokenizer = transformers.AutoTokenizer.from_pretrained(checkpoint)
        dtype = {"fp32": torch.float32, "bf16": torch.bfloat16,
                 "fp16": torch.float16, "auto":
                 (torch.float16 if str(device) == "cpu" else torch.float16)}[args.dtype]
        model = transformers.AutoModelForCausalLM.from_pretrained(
            checkpoint, attn_implementation="eager", dtype=dtype,
        ).to(device).eval()
        test, demos = mmlu_examples(args.tasks.split(",") if args.tasks else MMLU_SUBJECTS,
                                    args.limit)

    case_scores = {}
    for case in args.cases:
        t0 = time.perf_counter()
        correct = 0
        ctx = nullcontext({}) if case == "base" else \
            replace_model(model, cfg, scope=SCOPES[case])
        with ctx:
            for e in test:
                prefix = prompt_prefix(e["subject"], demos.get(e["subject"], [])[:args.shots])
                pred = score_choices(model, tokenizer, prefix + question_text(e), device)
                correct += int(pred == e["answer"])
        acc = correct / max(len(test), 1)
        case_scores[case] = {"metrics": {"accuracy": acc},
                             "seconds": round(time.perf_counter() - t0, 2)}
    base = case_scores["base"]["metrics"]["accuracy"]
    for case in args.cases:
        case_scores[case]["delta"] = {"accuracy": round(
            case_scores[case]["metrics"]["accuracy"] - base, 4)}
    row = {"model": checkpoint, "n": len(test), "shots": args.shots, "cases": case_scores}
    print(f"\n[mmlu] n={len(test)}  model={checkpoint}  shots={args.shots}")
    for case, res in case_scores.items():
        print(f"  {case:<8} accuracy={res['metrics']['accuracy']:.4f}")
    return row


def _smoke_mmlu_data(n):
    """合成 MMLU 风格数据（离线冒烟）。"""
    subjects = ["abstract_algebra", "anatomy"]
    test = [{"subject": subjects[i % 2],
             "question": f"Which value solves problem number {i}?",
             "choices": [f"{i}", f"{i + 1}", f"{i + 2}", f"{i + 3}"],
             "answer": i % 4} for i in range(n)]
    demos = {s: [{"subject": s, "question": f"Demo question {j}?",
                  "choices": ["one", "two", "three", "four"], "answer": j % 4}
                 for j in range(3)] for s in subjects}
    return test, demos


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="snn_full 汇总测评：一条命令测试 GLUE / MMLU 多数据集",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--suite", default="all", choices=("glue", "mmlu", "all"))
    ap.add_argument("--tasks", default=None,
                    help="逗号分隔：GLUE 任务名（如 SST-2,MNLI-m）或 MMLU 学科；默认全部")
    ap.add_argument("--cases", default="base,snn", help=f"逗号分隔，可选 {list(CASES)}")
    ap.add_argument("--profile", default="default", choices=("default", "3333", "4444"),
                    help="算子参数配置（(d1,d2,t1,t2) 全 3 / 全 4 / 默认）")
    ap.add_argument("--mul-d", default="3,3", help="乘法 D 列表（逗号分隔）")
    ap.add_argument("--glue-model", default="textattack/bert-base-uncased-{task}",
                    help="GLUE 模型模板，{task} 为规范任务名")
    ap.add_argument("--mmlu-model", default="Qwen/Qwen2-0.5B")
    ap.add_argument("--limit", type=int, default=None, help="每任务样本上限")
    ap.add_argument("--shots", type=int, default=5, help="MMLU few-shot 数")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--dtype", default="auto", choices=("auto", "fp32", "bf16", "fp16"))
    ap.add_argument("--device", default=None, help="cpu / cuda（默认自动）")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true", help="离线冒烟（合成小模型，不下载）")
    ap.add_argument("--out-dir", default=str(HERE / "results"))
    args = ap.parse_args()

    args.cases = [c.strip() for c in args.cases.split(",") if c.strip()]
    unknown = [c for c in args.cases if c not in CASES]
    if unknown:
        raise SystemExit(f"未知 case: {unknown}；可选: {list(CASES)}")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(args.seed)

    mul_d = tuple(int(x) for x in args.mul_d.split(","))
    cfg = build_cfg(args.profile, mul_d)
    print(f"suite={args.suite} cases={args.cases} profile={args.profile} device={device}")
    print(cfg.summary())

    results = {"config": {k: v for k, v in vars(args).items() if k != "out_dir"},
               "device": str(device)}
    t0 = time.perf_counter()
    if args.suite in ("glue", "all"):
        results["glue"] = run_glue(args, cfg, device)
    if args.suite in ("mmlu", "all"):
        results["mmlu"] = run_mmlu(args, cfg, device)
    results["total_seconds"] = round(time.perf_counter() - t0, 1)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "eval_results.json"
    path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\n总耗时 {results['total_seconds']}s，结果已写 {path}")


if __name__ == "__main__":
    main()
