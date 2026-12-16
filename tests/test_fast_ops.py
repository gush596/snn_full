"""fast_ops 查表版与 torch_ops 参考链的逐位一致性回归（含层路径新旧对照）。

- exp/div/sqrt：全量 65536 个 FP16 位模式 + 随机/极端 float64 输入逐位比对；
- mul_map_value：原生 dtype（bf16/fp16/f32）与旧 float64 链逐位比对；
- 层路径（softmax/rmsnorm/silu）：新实现 vs 旧 float64 链参考逐位比对；
- 速度抽查：打印查表版相对 torch_ops 计算链的加速比（参考值）。
"""

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from layers.rmsnorm import sn_rmsnorm          # noqa: E402
from layers.silu import sn_silu                # noqa: E402
from layers.softmax import sn_softmax          # noqa: E402
from snn_ops import fast_ops as F              # noqa: E402
from snn_ops import torch_ops as T             # noqa: E402
from snn_ops.config import ApproxConfig, SqrtConfig, main_config  # noqa: E402

PATTERNS = (torch.arange(1 << 16, dtype=torch.int32)
            .to(torch.int16).view(torch.float16).to(torch.float64))

APPROX_CFGS = [
    ApproxConfig((3, 3), 3, 3),
    ApproxConfig((3, 7), 7, 7),
    ApproxConfig((2, 6), 12, 12),
    ApproxConfig((2,), 2, 2),        # 1 元素查表模式
    ApproxConfig((3,), 3, 3),
]
SQRT_CFGS = [
    SqrtConfig((3, 7), 7, 7, "x4"),
    SqrtConfig((2, 6), 12, 12, "x2"),
    SqrtConfig((4, 3), 3, 3, "x4"),
    SqrtConfig((3,), 3, 3, "x2"),    # 1 元素查表模式
    SqrtConfig((3,), 3, 3, "x4"),
]

EXTREMES = [0.0, -0.0, 5e-324, 1e-300, 1e-16, 6.1e-5, 1.5e-5, 65504.0, 65536.0,
            1e16, 1e100, 1e300, float("inf"), float("-inf"), float("nan"),
            -3.7, -1e-300, 2.0 ** -24, 2.0 ** -14, 2.0 ** 15, 2.0 ** -1074]


def _same(got: torch.Tensor, want: torch.Tensor) -> bool:
    g = got.to(torch.float64)
    return bool(((g == want) | (g.isnan() & want.isnan())).all())


# ---------------------------------------------------------------------------
# 算子逐位一致
# ---------------------------------------------------------------------------

def test_exp_div_sqrt_all_patterns():
    x = PATTERNS
    for cfg in APPROX_CFGS:
        assert _same(F.exp_value(x, cfg), T.exp_value(x, cfg)), f"exp 不一致: {cfg}"
        assert _same(F.div_value(x, cfg), T.div_value(x, cfg)), f"div 不一致: {cfg}"
        print(f"  [PASS] exp/div 全量位模式  {cfg}")
    for cfg in SQRT_CFGS:
        assert _same(F.sqrt_value(x, cfg), T.sqrt_value(x, cfg)), f"sqrt 不一致: {cfg}"
        print(f"  [PASS] sqrt 全量位模式  {cfg}")


def test_div_sqrt_extremes_and_random():
    rng = torch.Generator().manual_seed(20261216)
    xs = torch.tensor(EXTREMES, dtype=torch.float64)
    xs = torch.cat([xs, torch.rand(2000, generator=rng, dtype=torch.float64) * 1e6 - 5e5,
                    torch.rand(2000, generator=rng, dtype=torch.float64).mul_(1e-8).add_(1e-8)])
    for cfg in APPROX_CFGS:
        assert _same(F.div_value(xs, cfg), T.div_value(xs, cfg)), f"div 极端值不一致: {cfg}"
    for cfg in SQRT_CFGS:
        got, want = F.sqrt_value(xs, cfg), T.sqrt_value(xs, cfg)
        assert _same(got, want), \
            f"sqrt 极端值不一致: {cfg} @ {xs[~((got == want) | (got.isnan() & want.isnan()))][:4]}"
    print("  [PASS] div/sqrt 极端值 + 随机 逐位一致")


def test_exp_extremes_and_random():
    rng = torch.Generator().manual_seed(20261216)
    ds = torch.tensor([d for e in EXTREMES for d in (e, -e)], dtype=torch.float64)
    ds = torch.cat([ds, torch.rand(2000, generator=rng, dtype=torch.float64).mul_(80).sub_(40)])
    for cfg in APPROX_CFGS:
        assert _same(F.exp_value(ds, cfg), T.exp_value(ds, cfg)), f"exp 极端值不一致: {cfg}"
    print("  [PASS] exp 极端值 + 随机 逐位一致")


def test_mul_map_native_dtype():
    """bf16/fp16/f32 原生操作数（旧链先 to(float64)）→ 逐位一致。"""
    rng = torch.Generator().manual_seed(20261216)
    base = torch.randn(4096, generator=rng, dtype=torch.float64).mul_(300)
    n = min(len(EXTREMES), base[::77].shape[0])
    base[::77][:n] = torch.tensor(EXTREMES[:n])
    mapping = T.mul_mapping((3, 3), True, "cpu")
    want = T.mul_map_value(base, mapping, torch.float64)
    for dt in (torch.float16, torch.bfloat16, torch.float32):
        got = F.mul_map_value(base.to(dt), mapping, torch.float64).to(torch.float64)
        ref = T.mul_map_value(base.to(dt).to(torch.float64), mapping, torch.float64)
        assert _same(got, ref), f"mul_map 原生 dtype 不一致: {dt}"
        print(f"  [PASS] mul_map 原生 {dt} == 旧 float64 链")
    assert _same(T.mul_map_value(base, mapping), want)


# ---------------------------------------------------------------------------
# 层路径：新实现 vs 旧 float64 链（逐位）
# ---------------------------------------------------------------------------

LOG2E = 1.4426950408889634
CFG = main_config(exp_d_list=(3, 7), exp_c1_len=7, exp_c2_len=7,
                  division_d_list=(3, 7), division_c1_len=7, division_c2_len=7,
                  sqrt_d_list=(3, 7), sqrt_c1_len=7, sqrt_c2_len=7, sqrt_scale_mode="x4")


def _old_softmax(input, dim=-1, cfg=CFG):
    """旧 sn_softmax 数学（torch_ops float64 链），仅测试用。"""
    device = str(input.device)
    mapping = T.mul_mapping(cfg.mul.d_list, cfg.mul.use_round, device)
    log2e = torch.tensor(LOG2E, dtype=torch.float64, device=input.device)
    x = input.to(torch.float64)
    y = T.mul_value(x, log2e, mapping)
    masked = torch.isneginf(input) | (input == torch.finfo(input.dtype).min)
    y = y.masked_fill(masked, -torch.inf)
    maximum = y.amax(dim=dim, keepdim=True)
    delta = y - maximum.masked_fill(maximum.isneginf(), 0)
    weights = T.exp_value(delta, cfg.exp)
    weights = weights.masked_fill(masked, 0.0)
    numerator = T.mul_map_value(weights, mapping)
    total = weights.sum(dim=dim, keepdim=True)
    positive = total > 0
    inverse = T.div_value(total.clamp_min(torch.finfo(torch.float64).tiny), cfg.division)
    result = numerator * torch.where(positive, inverse, torch.zeros_like(inverse))
    invalid = (input.isnan() | input.isposinf()).any(dim=dim, keepdim=True)
    return result.masked_fill(invalid, torch.nan).to(input.dtype)


def _old_rmsnorm(input, weight, eps, cfg=CFG):
    device = str(input.device)
    mapping = T.mul_mapping(cfg.mul.d_list, cfg.mul.use_round, device)

    def mul(a, b):
        return T.mul_value(a, b, mapping)

    hidden = input.to(torch.float64)
    square = mul(hidden, hidden)
    inverse_width = torch.tensor(1.0 / input.shape[-1], dtype=torch.float64, device=input.device)
    mean_square = mul(inverse_width, square.sum(dim=-1, keepdim=True))
    root = T.sqrt_value(mean_square + eps, cfg.sqrt)
    inverse = T.div_value(root, cfg.division)
    normalized = mul(inverse, hidden).to(input.dtype)
    if weight is None:
        return normalized
    return mul(weight.to(torch.float64), normalized.to(torch.float64)).to(
        torch.promote_types(weight.dtype, normalized.dtype))


def _old_silu(input, cfg=CFG):
    device = str(input.device)
    mapping = T.mul_mapping(cfg.mul.d_list, cfg.mul.use_round, device)

    def mul(a, b):
        return T.mul_value(a, b, mapping)

    x = input.to(torch.float64)
    log2e = torch.tensor(LOG2E, dtype=torch.float64, device=input.device)
    e_neg = T.exp_value(mul(-x, log2e), cfg.exp)
    sigma_pos = T.div_value(1.0 + e_neg, cfg.division)
    e_pos = T.exp_value(mul(x, log2e), cfg.exp)
    sigma_neg = mul(e_pos, T.div_value(1.0 + e_pos, cfg.division))
    sigma = torch.where(x >= 0, sigma_pos, sigma_neg)
    out = mul(x, sigma)
    finite = torch.isfinite(x)
    result = torch.where(x == 0, x,
                         torch.where(finite, out, torch.full_like(out, float("nan"))))
    return result.to(input.dtype)


def test_layer_parity_old_math():
    g = torch.Generator().manual_seed(20261216)
    for dt in (torch.float64, torch.float32, torch.bfloat16, torch.float16):
        x = torch.randn(8, 64, generator=g, dtype=torch.float64).to(dt)
        x[0, 0] = 0.0
        w = torch.randn(64, generator=g, dtype=torch.float64).to(dt)
        got_s, want_s = sn_softmax(x, dim=-1, cfg=CFG), _old_softmax(x, dim=-1)
        assert _same(got_s, want_s), (dt, (got_s.double() - want_s.double()).abs().max())
        got_r, want_r = sn_rmsnorm(x, w, 1e-6, cfg=CFG), _old_rmsnorm(x, w, 1e-6)
        assert _same(got_r, want_r), (dt, (got_r.double() - want_r.double()).abs().max())
        got_u, want_u = sn_silu(x, cfg=CFG), _old_silu(x)
        assert _same(got_u, want_u), (dt, (got_u.double() - want_u.double()).abs().max())
        print(f"  [PASS] 层路径逐位一致（新 vs 旧链）dtype={dt}")


def test_layer_parity_masked_and_lut():
    x = torch.randn(3, 16, generator=torch.Generator().manual_seed(7), dtype=torch.float64)
    x[0, 8:] = -torch.inf
    x[1, :] = -torch.inf
    assert _same(sn_softmax(x, dim=-1, cfg=CFG), _old_softmax(x, dim=-1))
    cfg_lut = main_config(exp_d_list=(2,), division_d_list=(3,),
                          sqrt_d_list=(3,), sqrt_scale_mode="x2")
    y = torch.rand(4, 32, generator=torch.Generator().manual_seed(8), dtype=torch.float64) + 0.01
    assert _same(sn_softmax(y, dim=-1, cfg=cfg_lut), _old_softmax(y, dim=-1, cfg=cfg_lut))
    assert _same(sn_silu(y, cfg=cfg_lut), _old_silu(y, cfg=cfg_lut))
    print("  [PASS] 掩码 softmax / 查表模式 层路径逐位一致")


# ---------------------------------------------------------------------------
# 速度抽查
# ---------------------------------------------------------------------------

def test_speed_sample():
    x = torch.randn(32, 128, 128, generator=torch.Generator().manual_seed(9), dtype=torch.float64)
    cfg = ApproxConfig((3, 7), 7, 7)
    t0 = time.perf_counter()
    T.exp_value(x, cfg)
    t_old = time.perf_counter() - t0
    F.exp_value(x, cfg)                      # 预热（建表）
    t0 = time.perf_counter()
    for _ in range(3):
        F.exp_value(x, cfg)
    t_new = (time.perf_counter() - t0) / 3
    print(f"  [INFO] exp 速度抽查: torch_ops {t_old * 1e3:.1f}ms → fast {t_new * 1e3:.1f}ms"
          f"（{t_old / t_new:.1f}×，CPU 参考）")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("all fast_ops tests passed")
