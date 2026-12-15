"""指数算子对照原 nonlinearity（softmax_v1/v2 + _encode_exp）的单元测试。"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snn_ops.exp import CoeffRow, encode_exp_coeff, encode_exp_lut, eval_coeff_poly, exp_address  # noqa: E402
from snn_ops.bitutils import f16_from_bits, f16_to_bits  # noqa: E402


# ---------------------------------------------------------------------------
# 参考实现：原 nonlinearity/dh_softmax/softmax_v1|v2/__init__.py + _softmax._encode_exp
# ---------------------------------------------------------------------------

_TAIL = [0, 6, 13, 22]


def _ref_address(fraction, version):
    if version == 1:
        bits = f16_to_bits(1.0 + fraction)
        return (bits >> 8) & 3, (1 if bits == 0x4000 else 0)
    shifted = fraction + 0.125
    bins = int(np.searchsorted([0.25, 0.5, 0.75, 1.0], shifted, side="right"))  # torch bucketize right=True
    return bins & 3, bins >> 2


def _ref_encode_exp(delta, version):
    z = float(np.float16(max(delta, -16.0)))
    n = int(np.floor(z))
    fraction = z - n
    address, carry = _ref_address(fraction, version)
    n = n + carry
    packed = ((n + 15) << 10) | (_TAIL[address] << 5)
    return f16_from_bits(packed & 0xFFFF) if n >= -14 else 0.0


def _deltas():
    rng = np.random.default_rng(20261211)
    xs = [0.0, -0.0, -16.0, -15.999, -14.0, -13.999, -1.0, -0.5, -0.25, -0.125, -0.75]
    xs += list(rng.uniform(-16, 0, 400))
    xs += [float(np.float16(x)) for x in rng.uniform(-16, 0, 400)]
    return xs


# ---------------------------------------------------------------------------
# 测试
# ---------------------------------------------------------------------------

def test_lut_matches_original_v1_v2():
    for version in (1, 2):
        style = f"v{version}"
        for delta in _deltas():
            got = encode_exp_lut(delta, d1=2, style=style)
            want = _ref_encode_exp(delta, version)
            assert got == want, (version, delta, got, want)


def test_address_generalized():
    # d1=2 时 v1/v2 地址与原实现一致；更大 d1 可运行且进位正确
    for delta in _deltas()[:100]:
        z = float(np.float16(max(delta, -16.0)))
        frac = z - int(np.floor(z))
        for version in (1, 2):
            assert exp_address(frac, 2, f"v{version}") == _ref_address(frac, version)
        addr, carry = exp_address(frac, 4, "v2")
        assert 0 <= addr < 16 and carry in (0, 1)


def test_coeff_poly_exact_quadratic():
    # P(t) = t + t²：取位足够时 LOD 形式精确
    row = CoeffRow(c0=0.0, c1_int=1, c2_int=1, scale1=0, scale2=0)
    for rest in ("1011", "10000000", "11111111", "00000000", "00000001", "01010101"):
        t = int(rest, 2) if rest else 0
        got = eval_coeff_poly(row, rest, c1_len=10, c2_len=10)
        assert abs(got - (t + t * t)) < 1e-9, (rest, got, t + t * t)


def test_coeff_poly_truncation_and_shifts():
    row = CoeffRow(c0=0.0, c1_int=1, c2_int=1, scale1=0, scale2=0)
    # 一次项 c1_len=2、二次项 c2_len=2：(1.01)=1.25；尾数 '1011' t=11
    got = eval_coeff_poly(row, "1011", c1_len=2, c2_len=2)
    # shift=3：linear=8×1.25=10；quad=64×1.5625=100
    assert abs(got - 110.0) < 1e-9, got
    # 第一个 1 位置不同时移位不同：'001011' t=11，p=2，shift=2
    got2 = eval_coeff_poly(row, "001011", c1_len=10, c2_len=10)
    assert abs(got2 - (11 + 121)) < 1e-9, got2
    # 二次项移位是 2×shift：'001011' 与 '1011' 的 t 相同、结果相同（精确取位时平移不变）
    assert abs(got2 - eval_coeff_poly(row, "1011", 10, 10)) < 1e-9


def test_coeff_input_carry():
    """小数位舍入进位到指数位：frac → 1 时 n+1（不回绕成 2^0）。"""
    from snn_ops.config import ApproxConfig
    from snn_ops.tables import exp_value
    for cfg in (ApproxConfig((3, 7), 7, 7), ApproxConfig((2, 2), 2, 2)):
        # f = 1 - 2^-11：round(frac·1024)=1024 → 进位，输出 ≈ 2^f（若回绕则 ≈ 2^0）
        f = 1.0 - 2.0 ** -11
        got = exp_value(f, cfg)
        assert got > 1.5, (cfg, got)                    # 进位生效（非回绕的 ≈1.0）
        assert abs(got / 2.0 ** f - 1.0) < 5e-2, (cfg, got)
        # delta = -2^-12：frac = 1-2^-12 → 进位到 n=0，输出 ≈ 1.0（非回绕的 ≈0.5）
        got = exp_value(-2.0 ** -12, cfg)
        assert got > 0.75, (cfg, got)
        assert abs(got / 2.0 ** (-2.0 ** -12) - 1.0) < 5e-2, (cfg, got)
        # delta = -2^-11：frac = 1-2^-11 → 进位，输出 ≈ 1.0（非回绕的 ≈0.5）
        got = exp_value(-2.0 ** -11, cfg)
        assert got > 0.75, (cfg, got)
        assert abs(got / 2.0 ** (-2.0 ** -11) - 1.0) < 5e-2, (cfg, got)


def test_encode_exp_coeff_smoke():
    # 合成系数 C0=1, C1=C2=0：P≡1 → 输出 2^n
    rows = [CoeffRow(c0=1.0, c1_int=0, c2_int=0, scale1=0, scale2=0) for _ in range(4)]
    assert encode_exp_coeff(-3.25, rows, d1=2, d2=7, c1_len=7, c2_len=7) == 0.0625  # 2^-4
    assert encode_exp_coeff(-4.0, rows, d1=2, d2=7, c1_len=7, c2_len=7) == 0.0625
    # C0=2：P=2 触发进位 → 2^(n+1)
    rows2 = [CoeffRow(c0=2.0, c1_int=0, c2_int=0, scale1=0, scale2=0) for _ in range(4)]
    assert encode_exp_coeff(-3.25, rows2, d1=2, d2=7, c1_len=7, c2_len=7) == 0.125   # 2^-3


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\n{len(tests)} tests passed.")


if __name__ == "__main__":
    main()
