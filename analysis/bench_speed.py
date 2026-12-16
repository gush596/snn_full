#!/usr/bin/env python3
"""性能基准：旧 float64 计算链（torch_ops）vs 表驱动快速路径（fast_ops）。

对比层路径热点（softmax / rmsnorm / silu / 线性映射）的：
- 墙钟时间（A/B 交替计时取最小；CUDA 时自动同步）；
- 累计分配内存（torch profiler，显存占用代理指标）。

用法：python3 analysis/bench_speed.py [--device cpu|cuda] [--repeat N]
"""

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from layers.rmsnorm import sn_rmsnorm            # noqa: E402
from layers.silu import sn_silu                  # noqa: E402
from layers.softmax import sn_softmax            # noqa: E402
from snn_ops import fast_ops as F                # noqa: E402
from snn_ops import torch_ops as T                # noqa: E402
from snn_ops.config import main_config           # noqa: E402

LOG2E = 1.4426950408889634
CFG = main_config(exp_d_list=(3, 7), exp_c1_len=7, exp_c2_len=7,
                  division_d_list=(3, 7), division_c1_len=7, division_c2_len=7,
                  sqrt_d_list=(3, 7), sqrt_c1_len=7, sqrt_c2_len=7, sqrt_scale_mode="x4")


# ---------------------------------------------------------------------------
# 旧 float64 链（对照组，与 tests/test_fast_ops.py 的参考实现同源）
# ---------------------------------------------------------------------------

def old_softmax(input, dim=-1):
    mapping = T.mul_mapping(CFG.mul.d_list, CFG.mul.use_round, str(input.device))
    log2e = torch.tensor(LOG2E, dtype=torch.float64, device=input.device)
    x = input.to(torch.float64)
    y = T.mul_value(x, log2e, mapping)
    masked = torch.isneginf(input) | (input == torch.finfo(input.dtype).min)
    y = y.masked_fill(masked, -torch.inf)
    maximum = y.amax(dim=dim, keepdim=True)
    delta = y - maximum.masked_fill(maximum.isneginf(), 0)
    weights = T.exp_value(delta, CFG.exp)
    weights = weights.masked_fill(masked, 0.0)
    numerator = T.mul_map_value(weights, mapping)
    total = weights.sum(dim=dim, keepdim=True)
    inverse = T.div_value(total.clamp_min(torch.finfo(torch.float64).tiny), CFG.division)
    result = numerator * torch.where(total > 0, inverse, torch.zeros_like(inverse))
    return result.to(input.dtype)


def old_rmsnorm(input, weight, eps=1e-6):
    mapping = T.mul_mapping(CFG.mul.d_list, CFG.mul.use_round, str(input.device))
    hidden = input.to(torch.float64)
    square = T.mul_value(hidden, hidden, mapping)
    iw = torch.tensor(1.0 / input.shape[-1], dtype=torch.float64, device=input.device)
    mean_square = T.mul_value(iw, square.sum(dim=-1, keepdim=True), mapping)
    root = T.sqrt_value(mean_square + eps, CFG.sqrt)
    inverse = T.div_value(root, CFG.division)
    normalized = T.mul_value(inverse, hidden, mapping).to(input.dtype)
    return T.mul_value(weight.to(torch.float64), normalized.to(torch.float64), mapping).to(input.dtype)


def old_silu(input):
    mapping = T.mul_mapping(CFG.mul.d_list, CFG.mul.use_round, str(input.device))
    x = input.to(torch.float64)
    log2e = torch.tensor(LOG2E, dtype=torch.float64, device=input.device)
    e_neg = T.exp_value(T.mul_value(-x, log2e, mapping), CFG.exp)
    sigma_pos = T.div_value(1.0 + e_neg, CFG.division)
    e_pos = T.exp_value(T.mul_value(x, log2e, mapping), CFG.exp)
    sigma_neg = T.mul_value(e_pos, T.div_value(1.0 + e_pos, CFG.division), mapping)
    sigma = torch.where(x >= 0, sigma_pos, sigma_neg)
    return T.mul_value(x, sigma, mapping).to(input.dtype)


def old_mapped(x):
    mapping = T.mul_mapping(CFG.mul.d_list, CFG.mul.use_round, str(x.device))
    return T.mul_map_value(x, mapping, torch.float64).to(x.dtype)


def new_mapped(x):
    mapping = F.mul_mapping(CFG.mul.d_list, CFG.mul.use_round, str(x.device))
    return F.mul_map_value(x, mapping, x.dtype)


# ---------------------------------------------------------------------------
# 计时 / 内存
# ---------------------------------------------------------------------------

def _time_pair(old_fn, new_fn, *args, repeat=5):
    """A/B 交替计时取最小（抵消 CPU 频率/线程池波动）。"""
    old_fn(*args)
    new_fn(*args)
    if str(args[0].device) == "cuda":
        torch.cuda.synchronize()
    t_old, t_new = [], []
    for _ in range(repeat):
        for fn, acc in ((old_fn, t_old), (new_fn, t_new)):
            t0 = time.perf_counter()
            fn(*args)
            if str(args[0].device) == "cuda":
                torch.cuda.synchronize()
            acc.append(time.perf_counter() - t0)
    return min(t_old), min(t_new)


def _alloc_bytes(fn, *args):
    from torch.profiler import ProfilerActivity, profile
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA]
                                     if str(args[0].device) == "cuda" else [])
    with profile(activities=acts, profile_memory=True) as prof:
        fn(*args)
    return sum(max(e.self_cpu_memory_usage, 0) for e in prof.key_averages())


def bench(name, old_fn, new_fn, *args, repeat=5):
    t_old, t_new = _time_pair(old_fn, new_fn, *args, repeat=repeat)
    m_old = _alloc_bytes(old_fn, *args)
    m_new = _alloc_bytes(new_fn, *args)
    print(f"  {name:<28} 时间 {t_old * 1e3:8.1f}ms → {t_new * 1e3:7.1f}ms（{t_old / t_new:5.1f}×）"
          f"   累计分配 {m_old / 2**20:7.1f}MB → {m_new / 2**20:6.1f}MB（{m_old / max(m_new, 1):4.1f}×）")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--repeat", type=int, default=5)
    args = ap.parse_args()
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    dev = torch.device(args.device)
    print(f"device={dev}  torch={torch.__version__}  repeat={args.repeat}\n")

    g = torch.Generator().manual_seed(20261216)
    # 注意力打分规模 [B, H, S, S]（softmax 热点）
    scores = torch.randn(2, 8, 256, 256, generator=g, dtype=torch.float64).to(dev, torch.bfloat16)
    # FFN/隐藏层规模 [B, S, H]（rmsnorm/silu/线性映射热点）
    hidden = torch.randn(4, 512, 1024, generator=g, dtype=torch.float64).to(dev, torch.bfloat16)
    w = torch.randn(1024, generator=g, dtype=torch.float64).to(dev, torch.bfloat16)

    print("softmax [2,8,256,256] bf16:")
    bench("sn_softmax", lambda x: old_softmax(x), lambda x: sn_softmax(x, dim=-1, cfg=CFG),
          scores, repeat=args.repeat)
    print("rmsnorm [4,512,1024] bf16:")
    bench("sn_rmsnorm", lambda x: old_rmsnorm(x, w),
          lambda x: sn_rmsnorm(x, w, 1e-6, cfg=CFG), hidden, repeat=args.repeat)
    print("silu [4,512,1024] bf16:")
    bench("sn_silu", lambda x: old_silu(x), lambda x: sn_silu(x, cfg=CFG),
          hidden, repeat=args.repeat)
    print("线性层激活映射 [4,512,1024] bf16:")
    bench("_mapped(T2D3)", old_mapped, new_mapped, hidden, repeat=args.repeat)


if __name__ == "__main__":
    main()
