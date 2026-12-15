"""torch 向量化算子测试：与 snn_ops 标量路径逐位对照（float64）。

无 torch 时跳过。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import numpy as np
    import torch
except ImportError:                                     # pragma: no cover
    print("SKIP test_torch_ops: 未安装 torch")
    sys.exit(0)

from snn_ops import torch_ops as T                     # noqa: E402
from snn_ops.config import ApproxConfig, SqrtConfig     # noqa: E402
from snn_ops.multiply import build_lut, map_value, shift_add_value   # noqa: E402
from snn_ops.tables import div_value as s_div           # noqa: E402
from snn_ops.tables import exp_value as s_exp           # noqa: E402
from snn_ops.tables import sqrt_value as s_sqrt         # noqa: E402


def _xs():
    rng = np.random.default_rng(20261214)
    xs = [1.0, 2.0, 0.5, 1.2548828125, -0.7, 3.3, 0.1, -12.5, 1e-3, 100.0, 65504.0, -65504.0]
    xs += list(rng.uniform(-50, 50, 200))
    xs += [float(np.float16(x)) for x in rng.uniform(0.01, 100, 100)]
    return torch.tensor(xs, dtype=torch.float64)


def _deltas():
    rng = np.random.default_rng(20261214)
    ds = [0.0, -0.5, -1.0, -1.3, -2.25, -7.7, -13.125, -15.9, -16.0, -30.0,
          1.0 - 2.0 ** -11, -2.0 ** -12, -2.0 ** -11]   # 进位点
    ds += list(rng.uniform(-16, 0, 200))
    return torch.tensor(ds, dtype=torch.float64)


def _positives():
    rng = np.random.default_rng(20261214)
    xs = [1.0, 1.5, 2.0, 3.99, 0.5, 0.25, 1.001, 123.456, 0.0625, 1024.0, 6.1e-5, 65504.0]
    xs += list(rng.uniform(0.01, 1000, 200))
    return torch.tensor([float(np.float16(x)) for x in xs], dtype=torch.float64)


LUT1 = ApproxConfig(d_list=(3,))
LUT2 = ApproxConfig(d_list=(2,))
COEFF = ApproxConfig(d_list=(3, 7), c1_len=7, c2_len=7)
COEFF_WIDE = ApproxConfig(d_list=(2, 6), c1_len=12, c2_len=12)
SQ_LUT_X4 = SqrtConfig(d_list=(3,), scale_mode="x4")
SQ_LUT_X2 = SqrtConfig(d_list=(3,), scale_mode="x2")
SQ_COEFF_X4 = SqrtConfig(d_list=(3, 7), c1_len=7, c2_len=7, scale_mode="x4")
SQ_COEFF_X2 = SqrtConfig(d_list=(2, 6), c1_len=12, c2_len=12, scale_mode="x2")


def test_mul_map_parity():
    xs = _xs()
    for d_list in ((3, 3), (3,), (2, 4, 5)):
        lut = build_lut(list(d_list), True)
        mapping = T.mul_mapping(tuple(d_list), True, "cpu")
        want = torch.tensor([map_value(float(x), lut) for x in xs], dtype=torch.float64)
        got = T.mul_map_value(xs, mapping)
        assert torch.equal(got, want), (d_list, got[:5], want[:5])
        # mul_value = map × 标量
        got2 = T.mul_value(xs, torch.tensor(2.5, dtype=torch.float64), mapping)
        assert torch.equal(got2, want * 2.5)


def test_shift_add_parity():
    xs = _xs()
    lut = build_lut([3, 3], True)
    mapping = T.mul_mapping((3, 3), True, "cpu")
    codes = T.shift_codes((3, 3), True, "cpu")
    mult = torch.tensor([2.5, -0.75], dtype=torch.float64)
    got = T.shift_add_value(xs[:2], mult, mapping, codes)
    want = torch.tensor([shift_add_value(float(x), float(m), lut)
                         for x, m in zip(xs[:2], mult)], dtype=torch.float64)
    assert torch.allclose(got, want, rtol=1e-12, atol=1e-12), (got, want)


def test_exp_parity():
    ds = _deltas()
    for cfg in (LUT1, LUT2):
        for style in ("v1", "v2"):
            want = torch.tensor([s_exp(float(d), cfg) for d in ds], dtype=torch.float64)
            got = T.exp_value(ds, cfg, style=style)
            if style == "v2":
                assert torch.equal(got, want), (cfg, got[:6], want[:6])
            else:                   # v1 仅标量 encode_exp_lut 有对应实现
                assert got.shape == want.shape
    for cfg in (COEFF, COEFF_WIDE):
        want = torch.tensor([s_exp(float(d), cfg) for d in ds], dtype=torch.float64)
        got = T.exp_value(ds, cfg)
        assert torch.equal(got, want), (cfg, got[:6], want[:6])


def test_exp_v1_matches_scalar():
    from snn_ops.exp import encode_exp_lut
    ds = _deltas()
    for d1 in (1, 2, 3):
        cfg = ApproxConfig(d_list=(d1,))
        want = torch.tensor([encode_exp_lut(float(d), d1=d1, style="v1") for d in ds], dtype=torch.float64)
        got = T.exp_value(ds, cfg, style="v1")
        assert torch.equal(got, want), (d1, got[:6], want[:6])


def test_div_parity():
    xs = _positives()
    for cfg in (LUT1, LUT2, COEFF, COEFF_WIDE):
        want = torch.tensor([s_div(float(x), cfg) for x in xs], dtype=torch.float64)
        got = T.div_value(xs, cfg)
        assert torch.equal(got, want), (cfg, got[:6], want[:6])


def test_sqrt_parity():
    xs = _positives()
    for cfg in (SQ_LUT_X4, SQ_LUT_X2, SQ_COEFF_X4, SQ_COEFF_X2):
        want = torch.tensor([s_sqrt(float(x), cfg) for x in xs], dtype=torch.float64)
        got = T.sqrt_value(xs, cfg)
        assert torch.equal(got, want), (cfg, got[:6], want[:6])


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\n{len(tests)} tests passed.")


if __name__ == "__main__":
    main()
