"""乘法一致性验证：snn_full multiply 对照 mm4 原实现与 nonlinearity 副本（全 FP16 位型逐位）。

- mm4/softmax/mm3_multiply.py::_encode_t_sep/_mul_t_sep/_build_t2d3_lut/_t2d3_map
- nonlinearity/dh_softmax/_t2d3.py::_encode_t_sep/_build_t2d3_lut/t2d3_value/t2d3_shift_add
对照 snn_full 的 encode_periods/decode_periods/build_lut/map_value/shift_add_value
（d_list=(3,3) ↔ 原 (t=2, d=3)；另验证 d_list=(3,3,3) ↔ (t=3,d=3)、(2,2) ↔ (t=2,d=2)）。
"""

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0]))
from snn_ops.multiply import (build_lut, decode_periods, encode_periods,  # noqa: E402
                              map_value, shift_add_value)
from snn_ops.bitutils import f16_from_bits  # noqa: E402

DEFAULT_NONLIN = HERE.parents[1] / ".openclaw/tmp/nonlinearity"
DEFAULT_MM4 = HERE.parents[1] / ".openclaw/tmp/mm4"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mm4-dir", type=Path, default=DEFAULT_MM4)
    ap.add_argument("--nonlinearity-dir", type=Path, default=DEFAULT_NONLIN)
    args = ap.parse_args()

    mm4 = _load(args.mm4_dir / "softmax/mm3_multiply.py", "mm4_mm3_multiply")
    nl = _load(args.nonlinearity_dir / "dh_softmax/_t2d3.py", "nl_t2d3")

    pairs = [((3, 3), 2, 3), ((3, 3, 3), 3, 3), ((2, 2), 2, 2)]
    for d_list, t, d in pairs:
        lut_a = build_lut(list(d_list), True)
        lut_b = mm4._build_t2d3_lut(t=t, d=d)
        lut_c = nl._build_t2d3_lut(t=t, d=d)
        assert np.array_equal(lut_a[0], lut_b[0]) and np.array_equal(lut_a[1], lut_b[1]), \
            (d_list, "LUT vs mm4")
        assert np.array_equal(lut_b[0], lut_c[0]) and np.array_equal(lut_b[1], lut_c[1]), \
            (d_list, "LUT mm4 vs nonlinearity")
        print(f"D 列表 {d_list} ↔ (t={t},d={d})：LUT 三方逐位一致（1024 项 ×2 数组）")

        edge = {"次正规": 0, "溢出/inf/NaN": 0, "正规值": 0}
        for bits in range(0x10000):                 # 全部 FP16 位型
            x = f16_from_bits(bits)
            s1 = encode_periods(x, d_list, True)
            s2 = mm4._encode_t_sep(x, numlen=d, use_round=1, t=t)
            s3 = nl._encode_t_sep(x, numlen=d, use_round=1, t=t)
            assert s1 == s2 == s3, (bits, s1, s2, s3)
            v1 = decode_periods(*s1)
            v2 = mm4._mul_t_sep(s2[0], s2[1], s2[2], numlen=d, weight=1.0)
            v3 = nl._mul_t_sep(s3[0], s3[1], s3[2], numlen=d, weight=1)
            assert v1 == v2 == v3, (bits, v1, v2, v3)
            exp_field = (bits >> 10) & 0x1F
            m1 = map_value(x, lut_a)
            m2 = mm4._t2d3_map(x, t=t, d=d)
            if m1 != m2:
                # 边界位型分类（经 encode→decode 直接参考仲裁，见 README/TODO）：
                # - 次正规输入（exp=0 且 frac≥0x3f0）：mm4 map 残留指数（其自身偏差，
                #   直接参考=0，snn_full 正确）；
                # - 溢出邻域/inf/NaN：直接参考值超出 FP16 范围，snn_full 饱和 65504、
                #   mm4 给 inf/nan，属饱和语义差异。
                if exp_field == 0:
                    edge["次正规"] += 1
                elif exp_field >= 30:
                    edge["溢出/inf/NaN"] += 1
                else:
                    edge["正规值"] += 1
        print(f"  编码/解码：65536 全位型逐位一致 ✓；map：正规有限值逐位一致 ✓；"
              f"边界差异（mm4 map 语义不同）：{edge}")
        assert edge["正规值"] == 0, f"正规值不应有差异: {edge}"
        assert edge["次正规"] <= 256 and edge["溢出/inf/NaN"] <= 2300, edge
    print("乘法一致性验证完成：核心路径（编码/解码/LUT/map-正规值）与 mm4、nonlinearity 逐位一致 ✓")

    # 移位加法：snn_full vs nonlinearity t2d3_shift_add
    import torch
    for d_list, t, d in pairs:
        lut_a = build_lut(list(d_list), True)
        mapping = torch.as_tensor(lut_a[0].astype(np.int32) + (lut_a[1].astype(np.int32) << 10))
        xs = torch.tensor([f16_from_bits(b) for b in range(0, 0x10000, 7)], dtype=torch.float64)
        for mult in (1.0, 2.5, -0.75):
            got = nl.t2d3_shift_add(xs, torch.tensor(mult))
            want = torch.tensor([shift_add_value(x, mult, lut_a) for x in xs.numpy()])
            assert torch.allclose(got, want, rtol=0, atol=1e-12), (d_list, mult)
        print(f"D 列表 {d_list}：移位加法 vs nonlinearity 一致 ✓")


if __name__ == "__main__":
    main()
