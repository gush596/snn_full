"""silu 测试：对照 x·sigmoid(x)，分别验证普通乘法 / SNN 化乘法、查表 / 系数模式。"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snn_ops.config import ApproxConfig, MulConfig, SqrtConfig  # noqa: E402
from snn_ops.silu import silu  # noqa: E402


def _ref_silu(x: float) -> float:
    if x >= 0:
        sig = 1.0 / (1.0 + math.exp(-x))
    else:
        ex = math.exp(x)
        sig = ex / (1.0 + ex)
    return x * sig


def _xs():
    xs = [0.0, 1.0, -1.0, 0.5, -0.5, 2.7, -2.7, 8.0, -8.0, 12.0, -12.0, 0.001, -0.001]
    xs += [i * 0.37 for i in range(-40, 41)]
    return xs


COEFF = ApproxConfig(d_list=(3, 7), c1_len=16, c2_len=16)
LUT = ApproxConfig(d_list=(3,))
MUL = MulConfig(d_list=(3, 3))


def test_silu_coeff_exact_mul():
    for x in _xs():
        got = silu(x, exp_cfg=COEFF, div_cfg=COEFF, replace_mul=False)
        want = _ref_silu(x)
        tol = abs(want) * 3e-3 + abs(x) * 1e-3 + 1e-6
        assert abs(got - want) <= tol, (x, got, want)


def test_silu_coeff_replaced_mul():
    for x in _xs():
        got = silu(x, exp_cfg=COEFF, div_cfg=COEFF, mul_cfg=MUL, replace_mul=True)
        want = _ref_silu(x)
        tol = abs(want) * 0.06 + abs(x) * 6e-3 + 1e-6     # T2D3 LUT 量化误差叠加
        assert abs(got - want) <= tol, (x, got, want)


def test_silu_lut_mode():
    for x in _xs():
        got = silu(x, exp_cfg=LUT, div_cfg=LUT, replace_mul=False)
        want = _ref_silu(x)
        tol = abs(want) * 0.18 + abs(x) * 0.02 + 1e-6     # 小表查表方案固有粗精度
        assert abs(got - want) <= tol, (x, got, want)


def test_silu_edges():
    assert silu(0.0, exp_cfg=COEFF, div_cfg=COEFF) == 0.0
    big = silu(30.0, exp_cfg=COEFF, div_cfg=COEFF)
    assert abs(big - 30.0) < 0.05                        # 大正数 silu(x) → x
    small = silu(-30.0, exp_cfg=COEFF, div_cfg=COEFF)
    assert abs(small) < 1e-3                             # 大负数 silu(x) → 0


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\n{len(tests)} tests passed.")


if __name__ == "__main__":
    main()
