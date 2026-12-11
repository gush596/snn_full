"""snn_ops — 融合乘法 / 指数 / 除法 / 根号 / silu 的统一 SNN 算子库。

参数体系（详见 config.py 与 TODO.md）：
- 乘法：D 列表 [D1, ..., DT]，列表长度即周期数，各周期允许不同位宽。
- 指数 / 除法 / 根号：D 列表 1 元素（查表 + 进位）或 2 元素 [d1, d2]
  （d1 选段、d2 系数整数位宽；c1_len / c2_len 为一次项、二次项的取位宽度）。
"""

from .bitutils import find_first_one, f16_bin, f16_from_bits, f16_to_bits, str_add_str, str_sub_str
from .multiply import MulSpec, decode_periods, encode_periods, mul_value, shift_add_value

__all__ = [
    "find_first_one", "f16_bin", "f16_from_bits", "f16_to_bits", "str_add_str", "str_sub_str",
    "MulSpec", "encode_periods", "decode_periods", "mul_value", "shift_add_value",
]
