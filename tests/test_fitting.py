"""拟合流程（fitting.py）与指数 2 元素模式的端到端测试。"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snn_ops.exp import encode_exp_coeff, eval_coeff_poly  # noqa: E402
from snn_ops.fitting import fit_quadratic, truncate_top  # noqa: E402


def test_truncate_top():
    t = np.arange(128, dtype=np.int64)
    out = truncate_top(t, 3)
    assert out[0] == 0
    # 100 (0b1100100)：最高位 pos=6，保留 1+3 位 → 0b1100000 = 96
    assert out[100] == 96
    assert out[7] == 7          # 0b111 不足 4 位，不变
    assert np.all(out <= t)


def test_fit_exp2():
    res = fit_quadratic(lambda x: np.exp2(x), d1=3, d2=7, c1_len=16, c2_len=16, domain=(0.0, 1.0))
    assert res.max_error < 1e-3, res.max_error
    assert res.scale1 > 0 and res.scale2 > 0
    for row in res.rows:
        assert 0 <= abs(row.c1_int) <= 127 and 0 <= abs(row.c2_int) <= 127
        assert abs(row.c0) < 2.0                    # C0 为 [1,2) 内 FP16


def test_fit_reciprocal():
    res = fit_quadratic(lambda x: 1.0 / x, d1=3, d2=7, c1_len=16, c2_len=16, domain=(1.0, 2.0))
    assert res.max_error < 5e-4, res.max_error
    assert all(row.c1_int <= 0 for row in res.rows)   # 倒数 C1 ≤ 0（固定符号）


def test_fit_sqrt_signs():
    res = fit_quadratic(np.sqrt, d1=3, d2=7, c1_len=16, c2_len=16, domain=(1.0, 2.0))
    assert res.max_error < 5e-4, res.max_error
    assert all(row.c1_int >= 0 for row in res.rows)   # 根号 C1 ≥ 0
    assert all(row.c2_int <= 0 for row in res.rows)   # 根号 C2 ≤ 0


def test_exp2_end_to_end():
    # 拟合系数 → eval_coeff_poly（LOD 取位）→ encode_exp_coeff，对照 np.exp2
    res = fit_quadratic(lambda x: np.exp2(x), d1=3, d2=7, c1_len=16, c2_len=16, domain=(0.0, 1.0))
    rows = res.rows
    rng = np.random.default_rng(42)
    deltas = list(rng.uniform(-16, 0, 300)) + [0.0, -0.5, -8.25, -15.999]
    for delta in deltas:
        got = encode_exp_coeff(delta, rows, d1=3, d2=7, c1_len=16, c2_len=16)
        want = float(np.exp2(delta))
        if delta < -14.0:                  # 原实现：输出低于 FP16 最小正则数冲刷为 0（边界带进位）
            assert got == 0.0 or abs(got - want) <= want * 3e-3 + 1e-6, (delta, got, want)
            continue
        assert abs(got - want) <= want * 3e-3 + 1e-6, (delta, got, want)
    # 精确取位下与段内多项式一致
    for f_bits in (0, 1, 511, 1023, 37):
        seg = f_bits >> 7
        rest = f"{f_bits & 127:07b}"
        p = eval_coeff_poly(rows[seg], rest, 16, 16)
        want = float(np.exp2(f_bits / 1024.0))
        assert abs(p - want) <= want * 3e-3, (f_bits, p, want)


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\n{len(tests)} tests passed.")


if __name__ == "__main__":
    main()
