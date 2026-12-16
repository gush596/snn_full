#!/usr/bin/env python3
"""汇总测评入口：模型列表 × 数据集列表 × cases × 参数组合 全交叉，CSV 增量汇总。

支持数据集（--datasets，逗号分隔，可混选）：
- MC 多选（因果 LM：llama / qwen / ...）：mmlu、arc_challenge、arc_easy、
  winogrande、hellaswag、piqa；
- GLUE（bert 系任务头）：glue（全部 7 任务）或任务名 SST-2 / QQP / MNLI-m /
  QNLI / RTE / MRPC / STS-B。

模型列表（--models）：HF 模型名或本地路径（AutoModelForCausalLM 加载）；
所有模型 × 所有数据集全交叉。GLUE 用任务头检查点（--glue-model 模板），
不进因果 LM 交叉（一个 HF 因果 LM 无分类头）。

cases（--cases）：base / softmax / norm / mul / snn（=softmax+norm+mul），**all = 全部五种**。
base 不依赖参数 ⇒ 不随参数组合重复（每个模型×数据集只测一次，CSV 中 params 记为 "-")。
参数列表（--params）：default 或 4 位码 d1d2t1t2（如 3333、4444）；
**列表内所有参数组合 × cases × 数据集 × 模型 全部测评**。

每跑出一个结果立即追加到 CSV（--csv，表头自动创建）：
timestamp, model, suite, dataset, case, params, n, primary, primary_name, metrics, seconds
**始终维护同一 CSV 文件**：启动时读取已有结果，相同配置（判重键 =
model×suite×dataset×case×params，base 忽略 params）自动跳过不重测，
支持中断后续跑（--limit 不参与判重，换 limit 请换 --csv 或删行）。

用法：
  python3 -m eval.run_eval --datasets mmlu,arc_challenge,arc_easy,winogrande,hellaswag,piqa \\
      --models Qwen/Qwen2-0.5B,meta-llama/Llama-3.2-1B --cases all --params 3333,4444 --limit 100
  python3 -m eval.run_eval --suite all --smoke      # 离线冒烟（合成小模型）
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
import time
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
for _p in (str(HERE.parents[0]), str(HERE)):     # snn_full 根 + eval/ 平铺
    if _p not in sys.path:
        sys.path.insert(0, _p)

import glue_data                                       # noqa: E402  （mm4 兼容层）
import glue_metrics                                    # noqa: E402
import mc_datasets                                     # noqa: E402
from layers.model_replace import replace_model         # noqa: E402
from snn_ops.config import SnnFullConfig, main_config  # noqa: E402

GLUE_TASKS = ("SST-2", "QQP", "MNLI-m", "QNLI", "RTE", "MRPC", "STS-B")
CASES = ("base", "softmax", "norm", "mul", "snn")
SCOPES = {"softmax": "softmax", "norm": "norm", "mul": "mul", "snn": "both"}
# textattack 检查点用展示名（如 bert-base-uncased-SST-2），与 canonical 名不同
TEXTATTACK_SUFFIX = {"sst2": "SST-2", "qqp": "QQP", "mnli": "MNLI", "qnli": "QNLI",
                     "rte": "RTE", "mrpc": "MRPC", "stsb": "STS-B"}
# 模型头无语义标签名时的已知错位表（mm3 KNOWN_LABEL_MAPS 方案）
KNOWN_LABEL_MAPS = {"mnli": (2, 0, 1)}

CSV_FIELDS = ["timestamp", "model", "suite", "dataset", "case", "params",
              "n", "primary", "primary_name", "metrics", "seconds"]


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------

def build_cfg(profile: str, mul_d: tuple) -> SnnFullConfig:
    if profile == "default":
        return main_config(mul_d_list=mul_d)
    digits = [int(c) for c in profile if c.isdigit()]
    if len(profile) != 4 or len(digits) != 4 or any(d < 1 or d > 7 for d in digits):
        raise SystemExit(f"--params 元素须为 'default' 或 4 位码 d1d2t1t2（如 3333/4444/8527），得到 {profile!r}")
    d1, d2, t1, t2 = digits
    return main_config(
        mul_d_list=mul_d,
        exp_d_list=(d1, d2), exp_c1_len=t1, exp_c2_len=t2,
        division_d_list=(d1, d2), division_c1_len=t1, division_c2_len=t2,
        sqrt_d_list=(d1 + 1, d2), sqrt_c1_len=t1, sqrt_c2_len=t2,
        sqrt_scale_mode="x4",
    )


class CsvLog:
    """增量 CSV：每结果立即追加（append + flush），**同一文件跨运行续跑去重**。

    判重键 = (model, suite, dataset, case, params)；base 与参数无关 ⇒ 忽略 params
    列（兼容历史 CSV 里 base 行 params 不同的写法）。已有配置直接跳过不重测。
    """

    def __init__(self, path: str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fresh = not self.path.exists() or self.path.stat().st_size == 0
        self.done = {}                       # 判重键 → 已有结果（用于跳过提示）
        self.skipped = 0
        self.written = 0
        if not self.fresh:
            with self.path.open("r", newline="") as f:
                for row in csv.DictReader(f):
                    key = cfg_key(row.get("model", ""), row.get("suite", ""),
                                  row.get("dataset", ""), row.get("case", ""),
                                  row.get("params", ""))
                    self.done[key] = (row.get("primary", ""), row.get("n", ""))

    def seen(self, model, suite, dataset, case, params):
        """该配置是否已测过（已测 → 调用方应跳过）。"""
        hit = self.done.get(cfg_key(model, suite, dataset, case, params))
        if hit is None:
            return False
        self.skipped += 1
        print(f"        ↷ 跳过（CSV 已有：primary={hit[0]} n={hit[1]}）")
        return True

    def append(self, **row):
        self.done[cfg_key(row.get("model", ""), row.get("suite", ""),
                          row.get("dataset", ""), row.get("case", ""),
                          row.get("params", ""))] = (row.get("primary", ""), row.get("n", ""))
        self.written += 1
        with self.path.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            if self.fresh:
                w.writeheader()
                self.fresh = False
            w.writerow({k: row.get(k, "") for k in CSV_FIELDS})
            f.flush()


def cfg_key(model: str, suite: str, dataset: str, case: str, params: str):
    """测评配置判重键：base 不依赖参数（忽略 params 列）；其余含参数组合。

    注意：--limit 不参与判重（同键不同 limit 不会重跑，需重跑请换 --csv 或删行）。
    """
    if case == "base":
        params = "*"
    return (model, suite, dataset, case, params)


def iter_plan(cases, params_list):
    """(case, params) 测试计划：base 与参数无关只出现一次（params 记为 '-'）。"""
    for case in cases:
        if case == "base":
            yield case, "-"
        else:
            for params in params_list:
                yield case, params


# ---------------------------------------------------------------------------
# MC 多选打分（批量：全部 (示例,选项) 行按长度排序分批，左 padding +
# logits_to_keep 只算续写段 —— 与逐条打分逐值一致，提速 + 降显存）
# ---------------------------------------------------------------------------

@torch.inference_mode()
def score_examples(model, tokenizer, examples, device, batch_rows: int = 16):
    """批量选项 loglikelihood → [[ll_per_choice], ...]。

    与 score_choices 数值一致（批形状 GEMM 浮点噪声 ~1e-6，决策不变）。
    效率/显存要点：
    - 行 = (prompt + 续写)，按总长排序分批，左 padding + attention_mask +
      position_ids（cumsum 对齐 RoPE）；
    - logits_to_keep = 最长续写 + 1（首个续写 token 的预测 logit 在其前一位置）：
      logits 只为续写段计算，[B, S, V] 大张量从整序列降为续写段（V 大时显存大头）；
    - 续写 token 在 kept 窗口内按行尾对齐取位（n_cont - 1 - c_len + k）。
    """
    import torch.nn.functional as F
    rows = []
    for i, e in enumerate(examples):
        p_ids = tokenizer.encode(e.prompt, add_special_tokens=False)
        for j, c in enumerate(e.choices):
            c_ids = tokenizer.encode(c, add_special_tokens=False)
            rows.append((i, j, c_ids, p_ids + c_ids))
    rows.sort(key=lambda r: len(r[3]))
    out_ll = [[None] * len(e.choices) for e in examples]
    pad_id = getattr(tokenizer, "pad_token_id", None) or 0

    for start in range(0, len(rows), max(batch_rows, 1)):
        batch = rows[start:start + max(batch_rows, 1)]
        # 首个续写 token 的预测 logit 在其前一位置 → 多留 1 位
        n_cont = max(len(r[2]) for r in batch) + 1
        length = max(len(r[3]) for r in batch)
        bsz = len(batch)
        input_ids = torch.full((bsz, length), pad_id, dtype=torch.long, device=device)
        attn = torch.zeros((bsz, length), dtype=torch.long, device=device)
        for bi, (_, _, _, ids) in enumerate(batch):
            tail = length - len(ids)
            input_ids[bi, tail:] = torch.tensor(ids, dtype=torch.long, device=device)
            attn[bi, tail:] = 1
        position_ids = (attn.long().cumsum(-1) - 1).masked_fill(attn == 0, 0)
        model_inputs = dict(input_ids=input_ids, attention_mask=attn,
                            position_ids=position_ids, use_cache=False)
        try:
            outputs = model(**model_inputs, logits_to_keep=n_cont)
            logp = F.log_softmax(outputs.logits.float(), -1)        # [B, n_cont, V]
        except TypeError:   # 不支持 logits_to_keep 的模型：全量 logits 再切尾
            outputs = model(**model_inputs)
            logp = F.log_softmax(outputs.logits.float(), -1)[:, -n_cont:]
        for bi, (i, j, c_ids, _) in enumerate(batch):
            s = n_cont - 1 - len(c_ids)   # 行尾对齐：续写 k 的预测 logit在 kept[s+k]
            total = 0.0
            for k, tok in enumerate(c_ids):
                total += float(logp[bi, s + k, tok])
            out_ll[i][j] = total
    return out_ll


@torch.inference_mode()
def score_choices(model, tokenizer, prompt: str, conts: list, device):
    """单示例打分（参考实现；批量路径见 score_examples）。"""
    import torch.nn.functional as F
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    conts_ids = [tokenizer.encode(c, add_special_tokens=False) for c in conts]
    if all(len(c) == 1 for c in conts_ids):        # 单 token 快速路径：一次前向
        out = model(input_ids=torch.tensor([prompt_ids], device=device),
                    use_cache=False, logits_to_keep=1)
        logp = F.log_softmax(out.logits[0, -1].float(), -1)
        ll = [float(logp[c[0]]) for c in conts_ids]
        return ll, ll, [1] * len(conts)
    ll, ntok = [], []
    for cont in conts_ids:
        full = prompt_ids + cont
        out = model(input_ids=torch.tensor([full], device=device), use_cache=False)
        logp = F.log_softmax(out.logits[0].float(), -1)
        s = 0.0
        for k, tok in enumerate(cont):
            s += float(logp[len(prompt_ids) + k - 1][tok])
        ll.append(s)
        ntok.append(len(cont))
    ll_norm = [s / max(n, 1) for s, n in zip(ll, ntok)]
    return ll, ll_norm, ntok


def eval_mc(model, tokenizer, examples, device, batch_rows: int = 16) -> dict:
    scores = score_examples(model, tokenizer, examples, device, batch_rows=batch_rows)
    correct = correct_norm = n_norm = 0
    for e, ll in zip(examples, scores):
        correct += int(ll.index(max(ll)) == e.label)
        if e.report_norm:
            n_norm += 1
            ntok = [len(tokenizer.encode(c, add_special_tokens=False)) for c in e.choices]
            lln = [s / max(n, 1) for s, n in zip(ll, ntok)]
            correct_norm += int(lln.index(max(lln)) == e.label)
    metrics = {"accuracy": correct / max(len(examples), 1)}
    if n_norm:
        metrics["accuracy_norm"] = correct_norm / n_norm
    return metrics


# ---------------------------------------------------------------------------
# 模型加载（因果 LM，llama / qwen / ...；模型名或本地路径均可）
# ---------------------------------------------------------------------------

def load_causal(model_name: str, device, dtype_arg: str):
    import transformers
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16,
             "auto": (torch.bfloat16 if str(device) == "cuda" else torch.float16)}[dtype_arg]
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_name)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_name, attn_implementation="eager", dtype=dtype,
    ).to(device).eval()
    return model, tokenizer


def free_model(model):
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# MC 套件主循环
# ---------------------------------------------------------------------------

def run_mc(args, csvlog: CsvLog, device):
    for model_name in args.models:
        if args.smoke:
            import transformers
            tokenizer = _SmokeTokenizer()
            config = transformers.GPT2Config(
                vocab_size=tokenizer.vocab_size, n_positions=256, n_embd=32,
                n_layer=2, n_head=2, attn_implementation="eager")
            model = transformers.AutoModelForCausalLM.from_config(config).to(device).eval()
            model_label = f"{model_name}(smoke)" if model_name else "tiny-gpt2(synthetic)"
        else:
            model, tokenizer = load_causal(model_name, device, args.dtype)
            model_label = model_name

        for ds_name in args.mc_datasets:
            kw = {"shots": args.shots} if ds_name == "mmlu" else {}
            examples = mc_datasets.smoke_examples(ds_name, n=args.limit or 16) if args.smoke \
                else mc_datasets.load_mc(ds_name, limit=args.limit, **kw)
            for case, params in iter_plan(args.cases, args.params_list):
                if csvlog.seen(model_label, "mc", ds_name, case, params):
                    continue
                cfg = None if case == "base" else build_cfg(params, args.mul_d)
                t0 = time.perf_counter()
                ctx = nullcontext() if case == "base" else \
                    replace_model(model, cfg, scope=SCOPES[case])
                with ctx:
                    metrics = eval_mc(model, tokenizer, examples, device,
                                      batch_rows=args.batch_rows)
                seconds = round(time.perf_counter() - t0, 2)
                primary = metrics.get("accuracy_norm", metrics["accuracy"])
                p_name = "accuracy_norm" if "accuracy_norm" in metrics else "accuracy"
                csvlog.append(
                    timestamp=datetime.now().isoformat(timespec="seconds"),
                    model=model_label, suite="mc", dataset=ds_name, case=case,
                    params=params, n=len(examples), primary=round(primary, 4),
                    primary_name=p_name, metrics=json.dumps(metrics), seconds=seconds)
                extra = f" acc_norm={metrics['accuracy_norm']:.4f}" \
                    if "accuracy_norm" in metrics else ""
                print(f"  [{model_label}] {ds_name:<14} {case:<8} {params:<8}"
                      f" acc={metrics['accuracy']:.4f}{extra}  ({seconds}s)")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()      # 数据集间释放缓存显存
        if not args.smoke:
            free_model(model)


# ---------------------------------------------------------------------------
# GLUE 套件（bert 系任务头，不进因果 LM 交叉）
# ---------------------------------------------------------------------------

def run_glue(args, csvlog: CsvLog, device):
    import transformers
    for task in args.glue_tasks:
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

        for case, params in iter_plan(args.cases, args.params_list):
            if csvlog.seen(checkpoint, "glue", task, case, params):
                continue
            cfg = None if case == "base" else build_cfg(params, args.mul_d)
            t0 = time.perf_counter()
            ctx = nullcontext() if case == "base" else \
                replace_model(model, cfg, scope=SCOPES[case])
            with ctx:
                preds = glue_data.predict(model, batches, device, regression)
            if not regression:
                mapping = None if args.smoke else \
                    (glue_data.semantic_label_map(model, task) or KNOWN_LABEL_MAPS.get(canon))
                if mapping:
                    preds = [mapping[p] for p in preds]
            metrics = glue_metrics.compute_metrics(task, labels, preds)
            seconds = round(time.perf_counter() - t0, 2)
            p_name = "pearson" if regression else "acc"
            primary = metrics.get(p_name, next(iter(metrics.values())))
            csvlog.append(
                timestamp=datetime.now().isoformat(timespec="seconds"),
                model=checkpoint, suite="glue", dataset=task, case=case,
                params=params, n=len(labels), primary=round(primary, 4),
                primary_name=p_name, metrics=json.dumps(metrics), seconds=seconds)
            m = "  ".join(f"{k}={v:.4f}" for k, v in metrics.items())
            print(f"  [{checkpoint}] {task:<8} {case:<8} {params:<8} {m}  ({seconds}s)")
        if not args.smoke:
            free_model(model)


# ---------------------------------------------------------------------------
# 冒烟 tokenizer（离线）
# ---------------------------------------------------------------------------

class _SmokeTokenizer:
    def __init__(self, vocab_size=512):
        self.vocab_size = vocab_size
        self.eos_token_id = 0
        self.pad_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [1 + (hash(w) % (self.vocab_size - 2)) for w in text.split()] or [1]


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------

def parse_datasets(spec: str):
    """数据集列表 → (mc_names, glue_tasks)。"""
    items = [s.strip() for s in spec.split(",") if s.strip()]
    mc, glue = [], []
    for it in items:
        low = it.lower()
        if low == "all":
            mc += list(mc_datasets.MC_DATASETS)
            glue += list(GLUE_TASKS)
        elif low == "glue":
            glue += list(GLUE_TASKS)
        elif low in mc_datasets.LOADERS:
            mc.append(low)
        else:
            canon, _ = glue_metrics.normalize_task(it)
            glue.append(it if it in GLUE_TASKS else
                        next((g for g in GLUE_TASKS
                              if glue_metrics.normalize_task(g)[0] == canon), it))
    return list(dict.fromkeys(mc)), list(dict.fromkeys(glue))


def main():
    ap = argparse.ArgumentParser(
        description="snn_full 汇总测评：模型 × 数据集 × cases × 参数组合全交叉，CSV 增量汇总",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--datasets", default=",".join(mc_datasets.MC_DATASETS),
                    help="逗号分隔：mmlu/arc_challenge/arc_easy/winogrande/hellaswag/piqa/"
                         "glue 或 GLUE 任务名；all = 全部")
    ap.add_argument("--models", default="Qwen/Qwen2-0.5B",
                    help="逗号分隔的模型名或本地路径（因果 LM）")
    ap.add_argument("--cases", default="base,snn",
                    help=f"逗号分隔，可选 {list(CASES)} 或 all（=全部五种）")
    ap.add_argument("--params", default="default",
                    help="逗号分隔的参数组合列表：default 或 4 位码（3333/4444/...），全交叉")
    ap.add_argument("--mul-d", default="3,3", help="乘法 D 列表（逗号分隔）")
    ap.add_argument("--glue-model", default="textattack/bert-base-uncased-{task}")
    ap.add_argument("--limit", type=int, default=None, help="每数据集样本上限")
    ap.add_argument("--batch-rows", type=int, default=16,
                    help="MC 打分批行数（(示例,选项) 行；越大越快、显存越高）")
    ap.add_argument("--shots", type=int, default=5, help="MMLU few-shot 数")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--dtype", default="auto", choices=("auto", "fp32", "bf16", "fp16"))
    ap.add_argument("--device", default=None, help="cpu / cuda（默认自动）")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true", help="离线冒烟（合成小模型，不下载）")
    ap.add_argument("--csv", default=str(HERE / "results" / "eval_results.csv"),
                    help="结果 CSV（始终维护同一文件；已有配置自动跳过不重测，"
                         "判重键=model×suite×dataset×case×params，base 忽略 params；"
                         "--limit 不参与判重）")
    args = ap.parse_args()

    cases = [c.strip() for c in args.cases.split(",") if c.strip()]
    if "all" in cases:
        cases = list(CASES)
    unknown = [c for c in cases if c not in CASES]
    if unknown:
        raise SystemExit(f"未知 case: {unknown}；可选 {list(CASES)} 或 all")
    args.cases = cases
    args.models = [m.strip() for m in args.models.split(",") if m.strip()]
    args.params_list = [p.strip() for p in args.params.split(",") if p.strip()]
    args.mul_d = tuple(int(x) for x in args.mul_d.split(","))
    args.mc_datasets, args.glue_tasks = parse_datasets(args.datasets)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(args.seed)
    csvlog = CsvLog(args.csv)

    per_ds = sum(1 if c == "base" else len(args.params_list) for c in args.cases)  # base 不随参数重复
    n_jobs = (len(args.models) * len(args.mc_datasets) + len(args.glue_tasks)) * per_ds
    print(f"测评计划：{n_jobs} 组（models={args.models} mc={args.mc_datasets} "
          f"glue={args.glue_tasks} cases={args.cases} params={args.params_list}；"
          f"base 与参数无关只测一次）")
    print(f"device={device}  CSV={args.csv}（同一文件增量续跑，已有配置自动跳过）")
    print(build_cfg(args.params_list[0], args.mul_d).summary())

    t0 = time.perf_counter()
    if args.mc_datasets:
        run_mc(args, csvlog, device)
    if args.glue_tasks:
        run_glue(args, csvlog, device)
    print(f"\n总耗时 {round(time.perf_counter() - t0, 1)}s；"
          f"新写入 {csvlog.written} 行到 {args.csv}"
          f"（跳过 {csvlog.skipped} 组 CSV 已有配置）")


if __name__ == "__main__":
    main()
