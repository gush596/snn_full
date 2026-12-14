"""层替换测试：softmax / rmsnorm / linear+attention 对照参考实现（需 torch）。

无 torch 时跳过。
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import torch
    import torch.nn.functional as F
except ImportError:                                     # pragma: no cover
    print("SKIP test_layers: 未安装 torch")
    sys.exit(0)

from layers import (replace_attention_mul, replace_linear_mul, replace_rmsnorm,  # noqa: E402
                    sn_attention, sn_linear, sn_matmul, sn_rmsnorm, sn_softmax)  # noqa: E402
from snn_ops.config import ApproxConfig, MulConfig, SqrtConfig, main_config  # noqa: E402


def _cfg(**kw):
    return main_config(**kw)


CFG_COEFF = _cfg(exp_d_list=(3, 7), exp_c1_len=7, exp_c2_len=7,
                 division_d_list=(3, 7), division_c1_len=7, division_c2_len=7,
                 sqrt_d_list=(3, 7), sqrt_c1_len=7, sqrt_c2_len=7, sqrt_scale_mode="x4")
CFG_LUT = _cfg(exp_d_list=(2,), division_d_list=(3,), sqrt_d_list=(3,), sqrt_scale_mode="x2",
               replace_linear_mul=False, replace_attention_mul=False,
               replace_softmax_mul=False, replace_rmsnorm_mul=False)
CFG_NOMUL = _cfg(replace_linear_mul=False, replace_attention_mul=False,
                 replace_softmax_mul=False, replace_rmsnorm_mul=False)


def _logits(seed=0, shape=(4, 32)):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=g, dtype=torch.float64)


# ---------------------------------------------------------------------------
# softmax
# ---------------------------------------------------------------------------

def test_softmax_close_to_reference():
    x = _logits()
    got = sn_softmax(x, dim=-1, cfg=CFG_COEFF)
    want = torch.softmax(x, dim=-1)
    # T2D3 映射（~1%）+ 近似指数/倒数 的合成误差
    assert torch.allclose(got, want, rtol=2e-2, atol=2e-2), (got - want).abs().max()
    row_sum = got.sum(dim=-1)
    assert torch.allclose(row_sum, torch.ones_like(row_sum), rtol=1e-2, atol=1e-2)


def test_softmax_no_mul_close():
    x = _logits(seed=1)
    got = sn_softmax(x, dim=-1, cfg=CFG_NOMUL)
    want = torch.softmax(x, dim=-1)
    # 仅指数/倒数近似（拟合误差 <5e-4 量级）
    assert torch.allclose(got, want, rtol=5e-3, atol=5e-3), (got - want).abs().max()


def test_softmax_lut_mode():
    x = _logits(seed=2)
    got = sn_softmax(x, dim=-1, cfg=CFG_LUT)
    want = torch.softmax(x, dim=-1)
    # 查表模式为固有粗精度（5 位表）
    assert torch.allclose(got, want, rtol=8e-2, atol=8e-2), (got - want).abs().max()


def test_softmax_masked_rows():
    x = _logits(seed=3, shape=(3, 8))
    x[0, 3:] = -torch.inf                    # 部分掩码
    x[1, :] = -torch.inf                     # 整行掩码
    x[2, 0] = torch.finfo(x.dtype).min       # dtype 最小值掩码
    got = sn_softmax(x, dim=-1, cfg=CFG_COEFF)
    assert (got[0, 3:] == 0).all()
    assert abs(float(got[0, :3].sum()) - 1) < 1e-2
    assert (got[1, :] == 0).all(), got[1]     # 整行掩码输出 0
    assert got[2, 0] == 0


def test_softmax_nan_and_empty():
    x = _logits(seed=4, shape=(2, 4))
    x[0, 0] = float("nan")
    got = sn_softmax(x, dim=-1, cfg=CFG_COEFF)
    assert torch.isnan(got[0]).all()          # 含 NaN 的行整行 NaN
    assert torch.isfinite(got[1]).all()
    empty = torch.empty(0, 4, dtype=torch.float64)
    assert sn_softmax(empty, dim=-1, cfg=CFG_COEFF).shape == (0, 4)


# ---------------------------------------------------------------------------
# rmsnorm
# ---------------------------------------------------------------------------

def _ref_rmsnorm(x, weight, eps):
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps) * weight


def test_rmsnorm_close_to_reference():
    g = torch.Generator().manual_seed(5)
    x = torch.randn(4, 16, generator=g, dtype=torch.float64)
    w = torch.randn(16, generator=g, dtype=torch.float64)
    got = sn_rmsnorm(x, w, 1e-6, cfg=CFG_COEFF)
    want = _ref_rmsnorm(x, w, 1e-6)
    assert torch.allclose(got, want, rtol=3e-2, atol=3e-2 * float(w.abs().max())), \
        (got - want).abs().max()


def test_rmsnorm_no_mul_close():
    g = torch.Generator().manual_seed(6)
    x = torch.randn(4, 16, generator=g, dtype=torch.float64)
    w = torch.randn(16, generator=g, dtype=torch.float64)
    got = sn_rmsnorm(x, w, 1e-6, cfg=CFG_NOMUL)
    want = _ref_rmsnorm(x, w, 1e-6)
    assert torch.allclose(got, want, rtol=8e-3, atol=8e-3 * float(w.abs().max())), \
        (got - want).abs().max()


class RMSNorm(torch.nn.Module):
    """替换入口的最小 RMSNorm 风格模块（类名含 RMSNorm + weight + variance_epsilon）。"""

    def __init__(self, dim):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(dim, dtype=torch.float64))
        self.variance_epsilon = 1e-6

    def forward(self, hidden_states):
        return hidden_states                      # 基线前向（会被替换）


def test_replace_rmsnorm_context():
    model = torch.nn.Sequential(RMSNorm(8), RMSNorm(8))
    x = torch.randn(2, 8, dtype=torch.float64)
    with replace_rmsnorm(model, cfg=CFG_COEFF) as stats:
        out = model(x)
        assert stats.modules == 2 and stats.calls == 2
    want = sn_rmsnorm(sn_rmsnorm(x, model[0].weight, 1e-6, cfg=CFG_COEFF),
                      model[1].weight, 1e-6, cfg=CFG_COEFF)
    assert torch.allclose(out, want, rtol=0, atol=0)
    assert torch.equal(model(x), x)              # 退出后恢复原 forward


# ---------------------------------------------------------------------------
# linear / attention
# ---------------------------------------------------------------------------

def test_linear_close_to_reference():
    g = torch.Generator().manual_seed(7)
    x = torch.randn(4, 8, generator=g, dtype=torch.float64)
    w = torch.randn(6, 8, generator=g, dtype=torch.float64)
    b = torch.randn(6, generator=g, dtype=torch.float64)
    got = sn_linear(x, w, b, cfg=CFG_COEFF)
    want = F.linear(x, w, b)
    assert torch.allclose(got, want, rtol=3e-2, atol=3e-2 * float(w.abs().max())), \
        (got - want).abs().max()
    # 关闭替换 → 与 F.linear 一致
    exact = sn_linear(x, w, b, cfg=CFG_NOMUL)
    assert torch.equal(exact, want)


def test_attention_close_to_reference():
    g = torch.Generator().manual_seed(8)
    q = torch.randn(2, 4, 8, generator=g, dtype=torch.float64)
    k = torch.randn(2, 4, 8, generator=g, dtype=torch.float64)
    v = torch.randn(2, 4, 8, generator=g, dtype=torch.float64)
    got = sn_attention(q, k, v, cfg=CFG_COEFF)
    want = torch.matmul(torch.softmax(torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(8), dim=-1), v)
    assert torch.allclose(got, want, rtol=5e-2, atol=5e-2 * float(v.abs().max())), \
        (got - want).abs().max()


def test_attention_mask():
    g = torch.Generator().manual_seed(9)
    q = torch.randn(1, 2, 4, generator=g, dtype=torch.float64)
    k = torch.randn(1, 3, 4, generator=g, dtype=torch.float64)
    v = torch.randn(1, 3, 4, generator=g, dtype=torch.float64)
    mask = torch.zeros(1, 2, 3, dtype=torch.bool)
    mask[:, :, 2] = True                          # 屏蔽最后一个 key
    got = sn_attention(q, k, v, cfg=CFG_NOMUL, mask=mask)
    scores = (torch.matmul(q, k.transpose(-2, -1)) / 2.0).masked_fill(mask, -torch.inf)
    want = torch.matmul(torch.softmax(scores, dim=-1), v)
    assert torch.allclose(got, want, rtol=1e-2, atol=1e-2 * float(v.abs().max()))


class TinyBlock(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.proj = torch.nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        return self.proj(x)


def test_replace_linear_mul_context():
    model = TinyBlock(8).double()
    x = torch.randn(3, 8, dtype=torch.float64)
    baseline = model(x)
    with replace_linear_mul(model, cfg=CFG_COEFF) as stats:
        out = model(x)
        assert stats.modules == 1 and stats.calls == 1
        want = sn_linear(x, model.proj.weight, None, cfg=CFG_COEFF)
        assert torch.equal(out, want)
    assert torch.equal(model(x), baseline)        # 退出后恢复


def test_replace_attention_mul_mode():
    cfg = CFG_COEFF
    a = torch.randn(4, 4, dtype=torch.float64)
    b = torch.randn(4, 4, dtype=torch.float64)
    baseline = torch.matmul(a, b)
    with replace_attention_mul(cfg=cfg) as mode:
        out = torch.matmul(a, b)
        assert mode.calls == 1
        want = sn_matmul(a, b, cfg=cfg)
        assert torch.equal(out, want)
    assert torch.equal(torch.matmul(a, b), baseline)


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\n{len(tests)} tests passed.")


if __name__ == "__main__":
    main()
