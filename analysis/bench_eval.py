"""测评效率基准：批量打分（score_examples）vs 逐条打分（score_choices），
以及 softmax 查询分块的中间量峰值。

用法：
  python3 analysis/bench_eval.py                  # tiny 合成模型（离线）
  python3 analysis/bench_eval.py --model Qwen/Qwen2-0.5B --limit 32
"""

import argparse
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0]))
sys.path.insert(0, str(HERE.parents[0] / "eval"))

import run_eval                                       # noqa: E402
from eval.mc_datasets import smoke_examples           # noqa: E402
from layers.softmax import sn_softmax                 # noqa: E402
from snn_ops.config import main_config                # noqa: E402


def bench_scoring(model, tokenizer, examples, device, batch_rows):
    t0 = time.perf_counter()
    with torch.inference_mode():
        run_eval.score_examples(model, tokenizer, examples, device, batch_rows=batch_rows)
    t_batched = time.perf_counter() - t0

    t0 = time.perf_counter()
    with torch.inference_mode():
        for e in examples:
            run_eval.score_choices(model, tokenizer, e.prompt, e.choices, device)
    t_serial = time.perf_counter() - t0
    return t_serial, t_batched


def bench_softmax_chunk(device, seq=1024, heads=6, batch=1):
    x = torch.randn(batch, heads, seq, seq, device=device) * 4
    peaks = {}
    for chunk in (0, 512):
        cfg = main_config(softmax_query_chunk=chunk)
        with torch.inference_mode():
            t0 = time.perf_counter()
            sn_softmax(x, dim=-1, cfg=cfg)
            peaks[chunk] = time.perf_counter() - t0
    # 中间量峰值（逐元素中间张量 ~4 个 float64 [.., q, seq]）
    full = 4 * batch * heads * seq * seq * 8
    part = 4 * batch * heads * 512 * seq * 8
    return peaks, full, part


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="HF 模型名/路径（缺省 = tiny 合成模型）")
    ap.add_argument("--limit", type=int, default=32)
    ap.add_argument("--batch-rows", type=int, default=16)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    if args.model:
        model, tokenizer = run_eval.load_causal(args.model, device, "auto")
        examples = __import__("mc_datasets").load_mc("hellaswag", limit=args.limit)
    else:
        import transformers
        tokenizer = run_eval._SmokeTokenizer()
        config = transformers.GPT2Config(
            vocab_size=tokenizer.vocab_size, n_positions=256, n_embd=32,
            n_layer=2, n_head=2, attn_implementation="eager")
        model = transformers.AutoModelForCausalLM.from_config(config).eval()
        examples = smoke_examples("hellaswag", n=args.limit)

    t_serial, t_batched = bench_scoring(model, tokenizer, examples, device, args.batch_rows)
    print(f"\n== MC 打分（{len(examples)} 示例，{device}）==")
    print(f"  逐条 score_choices : {t_serial:8.2f}s")
    print(f"  批量 score_examples: {t_batched:8.2f}s  （{t_serial / t_batched:.1f}×）")

    peaks, full, part = bench_softmax_chunk(device)
    print(f"\n== softmax 查询分块（[1,{6},1024,1024]，{device}）==")
    print(f"  整算 chunk=0 : {peaks[0]:6.2f}s   中间量峰值 ≈ {full / 2**20:.0f}MB")
    print(f"  分块 chunk=512: {peaks[512]:6.2f}s   中间量峰值 ≈ {part / 2**20:.0f}MB（{full / part:.1f}× 降）")


if __name__ == "__main__":
    main()
