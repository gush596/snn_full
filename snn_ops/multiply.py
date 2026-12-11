"""乘法 SNN 化：D 列表 [D1, ..., DT] 的周期编码与解码。

融合自 mm4/softmax/mm3_multiply.py（T2D3）与 nonlinearity/dh_softmax/_t2d3.py，
泛化点：原 (T, D) 固定位宽 → D 列表，长度即周期数，各周期允许不同位宽 d。

编码语义（与原实现一致）：
- 第 1 周期：指数字段减 (d1-1)，脉冲 = 隐含 1 + 尾数高 (d1-1) 位。
- 后续周期：在剩余尾数上做 LOD（find_first_one）找第一个 1，指数下移
  (pos + d)，脉冲 = 从该 1 起的 d 位。
- 末周期后仍有剩余位时，进位舍入（use_round）。

解码：sum_i 2^(exp_i - 15) × int(num_i)，带符号。
"""

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from .bitutils import find_first_one, f16_bin, f16_from_bits, f16_to_bits, str_add_str, str_sub_str


Periods = tuple  # (sign: str, exps: list[str], nums: list[str])


@dataclass(frozen=True)
class MulSpec:
    """乘法规格：D 列表 + 是否进位舍入。"""
    d_list: tuple
    use_round: bool = True

    def __post_init__(self):
        if not self.d_list or any((not isinstance(d, int)) or d < 1 for d in self.d_list):
            raise ValueError(f"d_list 必须是正整数列表，得到 {self.d_list!r}")

    @property
    def periods(self) -> int:
        return len(self.d_list)

    def lut(self):
        """返回 (lut_mant, lut_exp)：FP16 尾数 → 映射值的位域增量。"""
        return build_lut(self.d_list, self.use_round)


def encode_periods(value, d_list, use_round: bool = True) -> Periods:
    """FP16 值 → (sign, exps, nums)，每周期位宽取自 d_list。"""
    br = f16_bin(value)
    sign = br[0]
    d0 = d_list[0]
    exp0 = str_sub_str(br[1:6], d0 - 1)
    num0 = ('0' if int(exp0, 2) == 0 else '1') + br[6:6 + d0 - 1]
    nums = [num0]
    exps = [exp0]
    rest = br[6 + d0 - 1:]
    for d in d_list[1:]:
        pos = find_first_one(rest)
        if pos == -1:
            return sign, exps, nums
        exp0 = str_sub_str(exp0, pos + d)
        exps.append(exp0)
        if int(exp0, 2) == 0:
            nums.append('0' * d)
            return sign, exps, nums
        if pos + d > len(rest):
            nums.append(rest[pos:] + '0' * (d - (len(rest) - pos)))
        else:
            nums.append(rest[pos:pos + d])
        rest = rest[pos + d:]
    if use_round:
        if len(rest) == 0 or exps[-1] == '0' * 5:
            return sign, exps, nums
        tmp = str_add_str(exps[-1] + nums[-1][1:], rest[0])
        exps[-1] = tmp[:5]
        nums[-1] = '1' + tmp[5:]
    return sign, exps, nums


def decode_periods(sign: str, exps, nums, weight: float = 1.0) -> float:
    """按 sum_i 2^(exp_i-15) × num_i 解码（sign: '0' 正 / '1' 负）。"""
    s = 1 if sign == '0' else -1
    total = 0.0
    for exp_s, num_s in zip(exps, nums):
        if int(exp_s, 2) == 0:
            break
        total += weight * s * (2 ** (int(exp_s, 2) - 15)) * int(num_s, 2)
    return total


def mul_encoded(value, d_list, use_round: bool = True, weight: float = 1.0) -> float:
    """encode → decode 一步到位（参考实现 / 神经元模拟）。"""
    sign, exps, nums = encode_periods(value, d_list, use_round)
    return decode_periods(sign, exps, nums, weight)


# ---------------------------------------------------------------------------
# LUT 映射（向量化路径）：与原 _build_t2d3_lut / mapped_bits 相同的位技巧，
# 但由 d_list 驱动。
# ---------------------------------------------------------------------------

def build_lut(d_list, use_round: bool = True, lut_scale: int = 8):
    """对 FP16 归一化尾数 1024 项建立映射：输入 2^(lut_scale-15)(1+f/1024) 的编码解码值。

    返回 (lut_mant, lut_exp)：映射位模式 = 输入指数域 + lut_exp<<10 + lut_mant。
    同构性保证对 2 的幂缩放成立。

    lut_scale=8 为原 mm4/nonlinearity 实现（2^-7 尺度；剩余位第一个 1 靠后的
    周期会在该尺度指数下溢而丢失，与全尺度编码路径有小偏差）；
    lut_scale=30 时无周期下溢，映射与全尺度编码解码一致（最多 1 ulp 舍入）。
    """
    mant = np.zeros(1024, dtype=np.uint16)
    exp_off = np.zeros(1024, dtype=np.uint16)
    for frac in range(1024):
        val = f16_from_bits((lut_scale << 10) | frac)
        out = mul_encoded(val, d_list, use_round)
        if out == 0:
            continue
        ob = f16_to_bits(out)
        mant[frac] = ob & 0x3FF
        exp_off[frac] = max(0, ((ob >> 10) & 0x1F) - lut_scale)
    return mant, exp_off


def map_value(x: float, lut) -> float:
    """T2D(x)：查 LUT 把 FP16 操作数映射为编码解码值（FP16 位技巧）。"""
    lut_mant, lut_exp = lut
    bits = f16_to_bits(min(max(x, -65504.0), 65504.0))
    negative = bool(bits & 0x8000)
    exponent = bits & 0x7C00
    frac = bits & 0x3FF
    if exponent == 0:
        magnitude = 0
    else:
        magnitude = exponent + int(lut_mant[frac]) + (int(lut_exp[frac]) << 10)
    magnitude = min(magnitude, 0x7BFF)
    out_bits = (magnitude | 0x8000) if negative else magnitude
    return f16_from_bits(out_bits)


def mul_value(operand: float, multiplier: float, lut) -> float:
    """multiplier × T2D(operand)（decoded FP16 × 标量）。"""
    return map_value(operand, lut) * multiplier


def shift_add_value(operand: float, multiplier: float, lut) -> float:
    """multiplier × T2D(operand) 的移位加法模拟：binary scalings and adds。"""
    lut_mant, lut_exp = lut
    bits = f16_to_bits(min(max(operand, -65504.0), 65504.0))
    negative = bool(bits & 0x8000)
    exponent = bits & 0x7C00
    frac = bits & 0x3FF
    if exponent == 0:
        return 0.0
    magnitude = exponent + int(lut_mant[frac]) + (int(lut_exp[frac]) << 10)
    magnitude = min(magnitude, 0x7BFF)
    mant = magnitude & 0x3FF
    exp_field = (magnitude >> 10) - 15
    total = 0.0
    if mant == 1023:
        # 饱和尾数 2 - 2^-10：两个带符号移位项。
        codes = (12, -1)
    else:
        codes = tuple(bit + 1 for bit in range(10, -1, -1) if (1024 + mant) & (1 << bit))
    for code in codes:
        shift = exp_field + abs(code) - 11
        term = float(np.ldexp(float(multiplier), shift))
        total += -term if code < 0 else term
    return -total if negative else total
