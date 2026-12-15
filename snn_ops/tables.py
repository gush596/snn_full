"""按配置构建 / 缓存各算子系数表，并提供统一调度入口。

- exp_rows / division_rows / sqrt_rows：用 fitting.fit_quadratic 按 D 列表与
  c1_len/c2_len 拟合，lru_cache 缓存（同一配置只拟合一次）。
- exp_value / div_value / sqrt_value：按 D 列表长度自动选 1 元素（查表+进位）
  或 2 元素（系数表+LOD）模式。
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .config import ApproxConfig, SqrtConfig
from .exp import CoeffRow, encode_exp_coeff, encode_exp_lut
from .fitting import fit_quadratic
from .reciprocal import reciprocal_coeff, reciprocal_lut
from .sqrt import sqrt_coeff, sqrt_lut


@lru_cache(maxsize=64)
def exp_rows(d1: int, d2: int, c1_len: int, c2_len: int, objective: str = "max"):
    """2^f 在 [0,1) 的分段二次系数（指数）。"""
    res = fit_quadratic(np.exp2, d1=d1, d2=d2, c1_len=c1_len, c2_len=c2_len,
                        domain=(0.0, 1.0), objective=objective)
    return tuple(res.rows)


@lru_cache(maxsize=64)
def division_rows(d1: int, d2: int, c1_len: int, c2_len: int, objective: str = "max"):
    """1/x 在 [1,2) 的分段二次系数（除法）。"""
    res = fit_quadratic(lambda xs: 1.0 / xs, d1=d1, d2=d2, c1_len=c1_len, c2_len=c2_len,
                        domain=(1.0, 2.0), objective=objective)
    return tuple(res.rows)


@lru_cache(maxsize=64)
def sqrt_rows(d1: int, d2: int, c1_len: int, c2_len: int, scale_mode: str,
              objective: str = "max"):
    """根号系数：x2 = sqrt 在 [1,2)（上半区间乘固定 √2）；x4 = 每段独立（含指数末位）。"""
    if scale_mode == "x2":
        res = fit_quadratic(np.sqrt, d1=d1, d2=d2, c1_len=c1_len, c2_len=c2_len,
                            domain=(1.0, 2.0), objective=objective)
        return tuple(res.rows)
    half = d1 - 1
    rows = [None] * (1 << d1)
    for e0 in (0, 1):
        p = 1 - e0
        res = fit_quadratic(lambda xs, p=p: (2.0 ** (p / 2)) * np.sqrt(xs), d1=half, d2=d2,
                            c1_len=c1_len, c2_len=c2_len, domain=(1.0, 2.0), objective=objective)
        for j, row in enumerate(res.rows):
            rows[(e0 << half) | j] = row
    return tuple(rows)


def exp_value(delta: float, cfg: ApproxConfig) -> float:
    """指数调度：1 元素查表+进位 / 2 元素系数表+LOD。"""
    if cfg.mode == "lut":
        return encode_exp_lut(delta, d1=cfg.d_list[0], style="v2")
    d1, d2 = cfg.d_list
    return encode_exp_coeff(delta, exp_rows(d1, d2, cfg.c1_len, cfg.c2_len, cfg.objective),
                            d1, d2, cfg.c1_len, cfg.c2_len)


def div_value(x: float, cfg: ApproxConfig) -> float:
    """除法调度：1 元素查表+进位 / 2 元素系数表+LOD。"""
    if cfg.mode == "lut":
        return reciprocal_lut(x, d1=cfg.d_list[0], style="v2")
    d1, d2 = cfg.d_list
    return reciprocal_coeff(x, division_rows(d1, d2, cfg.c1_len, cfg.c2_len, cfg.objective),
                            d1, d2, cfg.c1_len, cfg.c2_len)


def sqrt_value(x: float, cfg: SqrtConfig) -> float:
    """根号调度：1 元素查表+进位 / 2 元素系数表+LOD（含两种缩放选择）。"""
    if cfg.mode == "lut":
        return sqrt_lut(x, d1=cfg.d_list[0], scale_mode=cfg.scale_mode)
    d1, d2 = cfg.d_list
    return sqrt_coeff(x, sqrt_rows(d1, d2, cfg.c1_len, cfg.c2_len, cfg.scale_mode, cfg.objective),
                      d1, d2, cfg.c1_len, cfg.c2_len, cfg.scale_mode)
