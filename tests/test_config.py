"""配置回填校验：main_config 参数确实驱动各算子 / 系数表（无需 torch）。

对应 TODO「四、主函数总配置」的回填校验与「五、验证」的拟合可复现。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from snn_ops.config import ApproxConfig, MulConfig, SqrtConfig, main_config  # noqa: E402
from snn_ops.bitutils import f16_from_bits, f16_round_half_up, f16_to_bits  # noqa: E402
from snn_ops.fitting import fit_quadratic  # noqa: E402
from snn_ops.multiply import build_lut, map_value  # noqa: E402
from snn_ops.tables import div_value, exp_rows, exp_value, sqrt_value  # noqa: E402


def test_f16_round_half_up():
    # 半值向上（四舍五入，区别于银行家舍入）
    assert f16_round_half_up(1.0 + 2.0 ** -11) == 1.0 + 2.0 ** -10   # [1,2) 半 ULP 向上
    # 进位传播跨 2 的幂边界
    assert f16_round_half_up(2.0 - 2.0 ** -11) == 2.0                # 进位到 2
    assert f16_round_half_up(1.0 - 2.0 ** -12) == 1.0                # 进位跨回 1
    # 输出恒为 FP16 可表示数
    for x in (0.1234567, 1.0 / 3, 7.7777, 1234.5, 0.9999999):
        y = f16_round_half_up(x)
        assert f16_from_bits(f16_to_bits(y)) == y, (x, y)
    assert f16_round_half_up(0.0) == 0.0
    # 超 FP16 上限 → 饱和为最大值（不产生越界/inf）
    assert f16_round_half_up(274432.0) == 65504.0
    assert f16_round_half_up(-274432.0) == -65504.0
    assert f16_round_half_up(65520.0) == 65504.0         # 舍入进位溢出 → 饱和
    assert f16_round_half_up(1e30) == 65504.0
    # 次正规域 2^-24 网格（可进位到最小正则数）
    assert f16_round_half_up(2.0 ** -25) == 2.0 ** -24   # 半值向上
    assert f16_round_half_up(1e-8) == 0.0
    assert f16_round_half_up(2.0 ** -14 - 2.0 ** -25) == 2.0 ** -14


def test_operator_outputs_are_fp16():
    """除法/根号输出（含两种模式）恒为 FP16 可表示数（小数末位四舍五入）。"""
    xs = [1.0, 1.5, 3.99, 0.5, 123.456, 0.0625, 1024.0, 1.001, 3.6e-6, 1e-3]
    for cfg in (ApproxConfig(d_list=(3,)), ApproxConfig(d_list=(3, 7), c1_len=7, c2_len=7)):
        for x in xs:
            for out in (div_value(x, cfg), sqrt_value(x, SqrtConfig(d_list=cfg.d_list,
                                                                   c1_len=cfg.c1_len,
                                                                   c2_len=cfg.c2_len,
                                                                   scale_mode="x4"))):
                assert f16_from_bits(f16_to_bits(out)) == out, (x, cfg, out)
                assert abs(out) <= 65504.0, (x, cfg, out)   # 不超 FP16 上限


def test_operator_saturates_at_fp16_max():
    """越界输出饱和为 FP16 最大值（如 1/3.6e-6 = 274432 → 65504）。"""
    for cfg in (ApproxConfig(d_list=(3,)), ApproxConfig(d_list=(3, 7), c1_len=7, c2_len=7)):
        assert div_value(3.6e-6, cfg) == 65504.0, cfg
        assert div_value(1e-9, cfg) == 65504.0, cfg


def test_main_config_summary():
    cfg = main_config()
    text = cfg.summary()
    for key in ("线性乘法", "注意力乘法", "softmax乘法", "rmsnorm乘法", "silu",
                "乘法 D 列表", "指数", "除法", "根号"):
        assert key in text, key
    assert "缩放=x4" in text


def test_config_validation():
    try:
        ApproxConfig(d_list=(3, 7, 1))
    except ValueError:
        pass
    else:
        raise AssertionError("3 元素 D 列表应被拒绝")
    try:
        SqrtConfig(d_list=(3,), scale_mode="x8")
    except ValueError:
        pass
    else:
        raise AssertionError("非法 scale_mode 应被拒绝")
    try:
        MulConfig(d_list=())
    except ValueError:
        pass
    else:
        raise AssertionError("空 D 列表应被拒绝")


def test_mul_params_drive_lut():
    lut_a = build_lut([3, 3], True)
    lut_b = build_lut([3, 3], False)            # 进位舍入开关
    lut_c = build_lut([2, 4, 5], True)          # D 列表
    assert not (np.array_equal(lut_a[0], lut_b[0]) and np.array_equal(lut_a[1], lut_b[1])), \
        "use_round 应改变 LUT"
    assert not np.array_equal(lut_a[0], lut_c[0]), "D 列表应改变 LUT"
    # 同一 LUT 下映射一致（对照点）
    x = 1.2548828125
    assert map_value(x, lut_a) == 1.25


def test_exp_params_drive_coeff():
    rows_a = exp_rows(3, 7, 7, 7)
    rows_b = exp_rows(3, 7, 4, 4)               # c1/c2 长度 < 段内位宽 7 → 截断生效
    rows_c = exp_rows(2, 6, 7, 7)               # d1/d2
    assert rows_a != rows_b, "c1_len/c2_len 应改变系数表"
    assert rows_a != rows_c, "d1/d2 应改变系数表"
    # c1_len/c2_len ≥ 段内位宽时不截断，与不截断配置逐项一致
    assert exp_rows(3, 7, 16, 16) == exp_rows(3, 7, 7, 7)


def test_operator_dispatch_follows_config():
    x = 1.7
    lut_cfg = ApproxConfig(d_list=(3,))
    coeff_cfg = ApproxConfig(d_list=(3, 7), c1_len=7, c2_len=7)
    coeff2_cfg = ApproxConfig(d_list=(3, 7), c1_len=4, c2_len=4)
    deltas = [np.log2(x) for x in (1.02, 1.3, 1.7, 2.5, 3.9)]
    v_lut = [exp_value(d, lut_cfg) for d in deltas]
    v_coeff = [exp_value(d, coeff_cfg) for d in deltas]
    v_coeff2 = [exp_value(d, coeff2_cfg) for d in deltas]
    assert v_lut != v_coeff, "查表 / 系数模式结果应不同"
    assert v_coeff != v_coeff2, "c1_len/c2_len 应影响输出"
    # 除法同理
    assert div_value(x, lut_cfg) != div_value(x, coeff_cfg)
    # 根号两种缩放模式：系数表必然不同；输出为 FP16 后多在同格点，
    # 密集采样确认存在分歧点
    from snn_ops.tables import sqrt_rows
    assert sqrt_rows(3, 7, 7, 7, "x4") != sqrt_rows(3, 7, 7, 7, "x2"), "scale_mode 应改变系数表"
    s_cfg = SqrtConfig(d_list=(3, 7), c1_len=7, c2_len=7, scale_mode="x4")
    t_cfg = SqrtConfig(d_list=(3, 7), c1_len=7, c2_len=7, scale_mode="x2")
    diffs = sum(sqrt_value(x, s_cfg) != sqrt_value(x, t_cfg)
                for x in (1.0 + i * 0.01 for i in range(300)))
    assert diffs > 0, "密集采样下 x2/x4 输出应存在分歧点"


def test_fitting_reproducible():
    """拟合产物（系数表）由 fitting.py 可复现。"""
    for func, domain in ((np.exp2, (0.0, 1.0)), (lambda xs: 1.0 / xs, (1.0, 2.0)),
                         (np.sqrt, (1.0, 2.0))):
        a = fit_quadratic(func, d1=3, d2=7, c1_len=7, c2_len=7, domain=domain)
        b = fit_quadratic(func, d1=3, d2=7, c1_len=7, c2_len=7, domain=domain)
        assert a.rows == b.rows, "同一配置两次拟合应逐项一致"
        assert a.max_error == b.max_error
        assert a.scale1 == b.scale1 and a.scale2 == b.scale2


def test_main_config_roundtrip():
    cfg = main_config(mul_d_list=(2, 4, 5), exp_d_list=(4,), division_d_list=(3, 7),
                      division_c1_len=5, sqrt_scale_mode="x2", replace_silu=False)
    assert cfg.mul.d_list == (2, 4, 5) and cfg.mul.periods == 3
    assert cfg.exp.mode == "lut" and cfg.exp.d_list == (4,)
    assert cfg.division.mode == "coeff" and cfg.division.c1_len == 5
    assert cfg.sqrt.scale_mode == "x2"
    assert cfg.replace_silu is False


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\n{len(tests)} tests passed.")


if __name__ == "__main__":
    main()
