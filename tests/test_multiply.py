"""泛化乘法（D 列表）对照原 mm4 (T, D) 实现的单元测试。

参考实现从 mm4/softmax/mm3_multiply.py 逐字内嵌（T2D3 原版），
验证 D 列表在等价参数下与原实现逐位一致。
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snn_ops.bitutils import find_first_one  # noqa: E402
from snn_ops.multiply import (  # noqa: E402
    build_lut, decode_periods, encode_periods, map_value, mul_encoded, shift_add_value,
)


# ---------------------------------------------------------------------------
# 参考实现：原 mm4/softmax/mm3_multiply.py（逐字保留，作为对照基准）
# ---------------------------------------------------------------------------

def _float16_to_binary_string(value):
    f16 = np.float16(value) if not isinstance(value, np.float16) else value
    return f"{f16.view('H'):016b}"


def _str_add_str(bin_str, add_num):
    add_num = int(add_num, 2) if isinstance(add_num, str) else add_num
    num = int(bin_str, 2) + add_num
    length = len(bin_str)
    s = bin(num)[2:]
    return ('0' * (length - len(s)) + s)[-length:] if len(s) < length else s[-length:]


def _str_sub_str(bin_str, sub_num):
    sub_num = int(sub_num, 2) if isinstance(sub_num, str) else sub_num
    num0 = int(bin_str, 2)
    if num0 < sub_num:
        return '0' * len(bin_str)
    num = num0 - sub_num
    length = len(bin_str)
    s = bin(num)[2:]
    return ('0' * (length - len(s)) + s)[-length:] if len(s) < length else s[-length:]


def _find_first_one(bin_str):
    for i, bit in enumerate(bin_str[:-1]):
        if bit == '1':
            return i
    return -1


def _encode_t_sep(value, numlen=2, use_round=1, t=2):
    br = _float16_to_binary_string(value)
    sign = br[0]
    exp0 = _str_sub_str(br[1:6], numlen - 1)
    num0 = ('0' if int(exp0, 2) == 0 else '1') + br[6:6 + numlen - 1]
    nums = [num0]; exps = [exp0]
    num_rest = br[6 + numlen - 1:]
    for i in range(1, t):
        pos = _find_first_one(num_rest)
        if pos == -1:
            return sign, exps, nums
        exp0 = _str_sub_str(exp0, pos + numlen); exps.append(exp0)
        if int(exp0, 2) == 0:
            nums.append('0' * numlen); return sign, exps, nums
        if pos + numlen > len(num_rest):
            nums.append(num_rest[pos:] + '0' * (numlen - (len(num_rest) - pos)))
        else:
            nums.append(num_rest[pos:pos + numlen])
        num_rest = num_rest[pos + numlen:]
    if use_round == 1:
        if len(num_rest) == 0 or exps[-1] == '0' * 5:
            return sign, exps, nums
        tmp = _str_add_str(exps[-1] + nums[-1][1:], num_rest[0])
        exps[-1] = tmp[:5]; nums[-1] = '1' + tmp[5:]
    return sign, exps, nums


def _mul_t_sep(sign, exps, nums, numlen=2, weight=1):
    s = 1 if sign == '0' else -1
    outs = []
    for i in range(len(nums)):
        if int(exps[i], 2) == 0:
            outs.append(0); break
        outs.append(weight * s * (2 ** (int(exps[i], 2) - 15)) * int(nums[i], 2))
    return sum(outs)


def _build_t2d3_lut(t=2, d=3):
    lut_mant = np.zeros(1024, dtype=np.uint16)
    lut_exp = np.zeros(1024, dtype=np.uint16)
    for frac in range(1024):
        bits = np.array([np.uint16((8 << 10) | frac)])
        val = float(bits.view(np.float16)[0])
        sign, exps, nums = _encode_t_sep(val, numlen=d, use_round=1, t=t)
        out_val = _mul_t_sep(sign, exps, nums, numlen=d, weight=1.0)
        if out_val == 0:
            continue
        ob = int(np.array([np.float16(out_val)]).view(np.uint16)[0])
        lut_mant[frac] = ob & 0x3FF
        lut_exp[frac] = max(0, ((ob >> 10) & 0x1F) - 8)
    return lut_mant, lut_exp


# ---------------------------------------------------------------------------
# 测试
# ---------------------------------------------------------------------------

def _fp16_samples():
    rng = np.random.default_rng(20261211)
    samples = [0.0, -0.0, 1.0, -1.0, 0.5, 2.0, -3.25, 65504.0, -65504.0,
               5.96e-8, -5.96e-8, 6.1e-5, 0.9995, 1.001, 31.97, 0.0625, 2048.0]
    samples += list(rng.uniform(-100, 100, 200))
    samples += list(rng.uniform(-1, 1, 100))
    return [float(np.float16(x)) for x in samples]


def test_encode_decode_matches_original():
    for value in _fp16_samples():
        for t, d in ((2, 3), (2, 2), (1, 4), (3, 1), (4, 2)):
            ref_sign, ref_exps, ref_nums = _encode_t_sep(value, numlen=d, use_round=1, t=t)
            ref_val = _mul_t_sep(ref_sign, ref_exps, ref_nums, numlen=d)
            sign, exps, nums = encode_periods(value, (d,) * t, use_round=True)
            assert (sign, exps, nums) == (ref_sign, ref_exps, ref_nums), (value, t, d)
            val = decode_periods(sign, exps, nums)
            assert val == ref_val, (value, t, d, val, ref_val)


def test_lut_matches_original():
    for t, d in ((2, 3), (2, 2), (3, 1)):
        ref_mant, ref_exp = _build_t2d3_lut(t=t, d=d)
        mant, exp_off = build_lut((d,) * t)
        assert np.array_equal(mant, ref_mant), (t, d)
        assert np.array_equal(exp_off, ref_exp), (t, d)


def test_map_value_lut_scale_quirk():
    """LUT 路径与全尺度编码路径的固有差异（原 mm4 保持一致）。

    LUT 在 2^-7 尺度（指数域 8）构建，剩余位第一个 1 靠后的周期会在 LUT
    尺度指数下溢而丢失（全尺度不丢）。例：x=1.2548828125 → LUT 路径 1.25，
    编码路径 1.2548828125。此测试锁定该已知行为，防止重构时意外改变。
    """
    lut = build_lut((3, 3))
    assert map_value(1.2548828125, lut) == 1.25
    assert mul_encoded(1.2548828125, (3, 3)) == 1.2548828125
    for value in _fp16_samples():
        mapped = map_value(value, lut)
        expected = mul_encoded(value, (3, 3))
        assert abs(mapped - expected) <= abs(expected) * 0.03 + 1e-6, (value, mapped, expected)


def test_shift_add_matches_mul_value():
    lut = build_lut((3, 3))
    rng = np.random.default_rng(7)
    for operand in _fp16_samples():
        for multiplier in list(rng.uniform(-5, 5, 5)) + [1.0, -2.0]:
            got = shift_add_value(operand, float(np.float16(multiplier)), lut)
            want = map_value(operand, lut) * float(np.float16(multiplier))
            assert abs(got - want) <= abs(want) * 1e-5 + 1e-6, (operand, multiplier, got, want)


def test_exact_lut_mode():
    """lut_scale=30 时 LUT 映射与全尺度编码解码一致（≤1 ulp）。"""
    lut = build_lut((3, 3), lut_scale=30)
    for value in _fp16_samples():
        mapped = map_value(value, lut)
        expected = mul_encoded(value, (3, 3))
        assert abs(mapped - expected) <= abs(expected) * 2 ** -9 + 1e-7, (value, mapped, expected)


def test_per_period_widths():
    # 不同周期不同 d：结果应接近原值（误差有界），且可运行
    for d_list in ((3, 2), (2, 3), (1, 4), (4, 1), (3, 3, 3), (2,)):
        # 量化误差上界随最窄周期位宽变粗（单周期 d=2 时最大约 25%）
        bound = 2.0 ** (-min(d_list)) + 0.02
        for value in _fp16_samples()[:50]:
            out = mul_encoded(value, d_list)
            assert abs(out - value) <= abs(value) * bound + 1e-3, (d_list, value, out)


def test_single_element_lut_mode():
    """乘法 D 列表可只含 1 个值。|x|<1 的指数下溢边缘情形与原实现同样存在
    LUT 路径与编码路径的差异（LUT 条目 (0,0) 时直通），此处只校验正常范围。"""
    lut = build_lut((3,))
    assert lut[0].shape == (1024,)
    for value in _fp16_samples()[:50]:
        if abs(value) < 1.0:
            continue
        enc = mul_encoded(value, (3,))
        if abs(enc) > 65504.0:          # 进位舍入溢出时 LUT 路径饱和到 FP16 最大值（原实现一致）
            enc = 65504.0 if enc > 0 else -65504.0
        assert abs(map_value(value, lut) - enc) < 1e-6, value


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\n{len(tests)} tests passed.")


if __name__ == "__main__":
    main()
