"""除法（倒数）与根号算子测试：1 元素查表、2 元素系数表、两种缩放模式。"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snn_ops.fitting import fit_quadratic  # noqa: E402
from snn_ops.reciprocal import reciprocal_coeff, reciprocal_lut  # noqa: E402
from snn_ops.sqrt import SQRT2_FP16, sqrt_coeff, sqrt_lut  # noqa: E402


def _samples():
    rng = np.random.default_rng(20261211)
    xs = [1.0, 2.0, 4.0, 0.5, 0.25, 1.5, 3.99, 1.001, 123.456, 0.0625, 1024.0]
    xs += list(rng.uniform(0.01, 100, 300))
    return [float(np.float16(x)) for x in xs]


# ---------------------------------------------------------------------------
# 除法
# ---------------------------------------------------------------------------

def test_reciprocal_lut():
    for d1 in (2, 4):
        bound = 2.0 ** -(d1 + 1) + 0.03          # 就近格点 + 5 位表精度（查表方案固有精度）
        for x in _samples():
            got = reciprocal_lut(x, d1=d1, style="v2")
            want = 1.0 / x
            assert abs(got - want) <= want * bound + 1e-6, (d1, x, got, want)


def test_reciprocal_exact_powers():
    for x, want in ((1.0, 1.0), (2.0, 0.5), (4.0, 0.25), (0.5, 2.0)):
        assert reciprocal_lut(x, 2, "v2") == want, x
        assert reciprocal_lut(x, 3, "v1") == want, x


def test_reciprocal_coeff_end_to_end():
    res = fit_quadratic(lambda xs: 1.0 / xs, d1=3, d2=7, c1_len=16, c2_len=16, domain=(1.0, 2.0))
    for x in _samples():
        got = reciprocal_coeff(x, res.rows, d1=3, d2=7, c1_len=16, c2_len=16)
        want = 1.0 / x
        assert abs(got - want) <= want * 3e-3 + 1e-6, (x, got, want)


# ---------------------------------------------------------------------------
# 根号
# ---------------------------------------------------------------------------

def test_sqrt_lut_both_modes():
    for x in _samples():
        want = float(np.sqrt(x))
        for mode in ("x2", "x4"):
            d1 = 4 if mode == "x4" else 3
            bound = (2.0 ** -(d1 + 1) + 0.03) if mode == "x2" else (2.0 ** -d1 + 0.05)
            got = sqrt_lut(x, d1=d1, scale_mode=mode)
            assert abs(got - want) <= want * bound + 1e-6, (mode, x, got, want)


def test_sqrt_exact_values():
    assert abs(sqrt_lut(1.0, 3, "x4") - 1.0) < 1e-6
    assert abs(sqrt_lut(4.0, 3, "x2") - 2.0) < 1e-6
    assert abs(sqrt_lut(0.5, 3, "x4") - float(np.sqrt(0.5))) < 0.1


def _sqrt_rows_x2(d1=3, d2=7, cl=16):
    return fit_quadratic(np.sqrt, d1=d1, d2=d2, c1_len=cl, c2_len=cl, domain=(1.0, 2.0)).rows


def _sqrt_rows_x4(d1=4, d2=7, cl=16):
    """模式 B：地址 = [指数位 LSB, 尾数高 d1-1 位]，每段独立系数（原方法一）。"""
    half = d1 - 1
    rows = [None] * (1 << d1)
    for e0 in (0, 1):                       # e0=1 → [1,2) p=0；e0=0 → [2,4) p=1
        p = 1 - e0
        res = fit_quadratic(lambda xs, p=p: (2.0 ** (p / 2)) * np.sqrt(xs),
                            d1=half, d2=d2, c1_len=cl, c2_len=cl, domain=(1.0, 2.0))
        for j, row in enumerate(res.rows):
            rows[(e0 << half) | j] = row
    return rows


def test_sqrt_coeff_x2():
    rows = _sqrt_rows_x2()
    for x in _samples():
        got = sqrt_coeff(x, rows, d1=3, d2=7, c1_len=16, c2_len=16, scale_mode="x2")
        want = float(np.sqrt(x))
        assert abs(got - want) <= want * 3e-3 + 1e-6, (x, got, want)


def test_sqrt_coeff_x4():
    rows = _sqrt_rows_x4()
    for x in _samples():
        got = sqrt_coeff(x, rows, d1=4, d2=7, c1_len=16, c2_len=16, scale_mode="x4")
        want = float(np.sqrt(x))
        assert abs(got - want) <= want * 3e-3 + 1e-6, (x, got, want)


def test_sqrt_modes_agree():
    r2, r4 = _sqrt_rows_x2(), _sqrt_rows_x4()
    for x in _samples()[:100]:
        a = sqrt_coeff(x, r2, 3, 7, 16, 16, "x2")
        b = sqrt_coeff(x, r4, 4, 7, 16, 16, "x4")
        assert abs(a - b) <= abs(a) * 6e-3 + 1e-6, (x, a, b)
    assert SQRT2_FP16 == 181.0 / 128.0


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\n{len(tests)} tests passed.")


if __name__ == "__main__":
    main()
