"""snn_full vs nonlinearity（dh_softmax）：非线性算子同配置精度对比 + 绘图。

同配置成对比较（nonlinearity profile ↔ snn_full 参数）：
- 倒数 1/x："current" t1/t2/d1/d2 = 7/7/3/7 ↔ ApproxConfig((3,7), 7, 7)；
             "8527"  8/5/2/7          ↔ ApproxConfig((2,7), 8, 5)；
- 根号 √x： "current" 16 段方法一（3 尾数位+指数奇偶，t=7）↔ SqrtConfig((4,7), 7, 7, x4)；
            "8527"  （2 尾数位+指数奇偶，t1/t2=8/5）      ↔ SqrtConfig((3,7), 8, 5, x4)；
- 指数 2^δ：查表 v1/v2（d1=2）↔ snn_full lut d1=2（预期逐位一致）；
  另附 snn_full 系数模式 (3,7,7,7)（扩展配置，非同配置）。

输出：analysis/out/*.png 误差曲线图 + 摘要表（stdout）。
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0]))                       # snn_full 根
from snn_ops import torch_ops as T                             # noqa: E402
from snn_ops.config import ApproxConfig, SqrtConfig            # noqa: E402

DEFAULT_NONLIN = HERE.parents[1] / ".openclaw/tmp/nonlinearity"


def load_nonlinearity(nonlin_dir: Path):
    sys.path.insert(0, str(nonlin_dir))
    import dh_softmax._reciprocal as nr                        # noqa: E402
    import dh_softmax._rmsnorm as nrm                          # noqa: E402
    import dh_softmax._softmax as ns                           # noqa: E402
    return nr, nrm, ns


# ---------------------------------------------------------------------------
# 输入网格（FP16 采样点 × 若干 2 的幂缩放，逐点取最坏）
# ---------------------------------------------------------------------------

def fp16_mantissa_grid(lo_bits: int, hi_bits: int, exp_field: int):
    """[1,2) 或 [2,4) 的全部 FP16 网格点。exp_field: 15 → [1,2)，16 → [2,4)。"""
    return np.array([float(np.array([np.uint16((exp_field << 10) | f)], dtype=np.uint16)
                          .view(np.float16)[0]) for f in range(1 << 10)])


def worst_over_scales(base: np.ndarray, scales, fn, truth):
    """对 base × 2^k（k∈scales，结果截到 FP16）逐方法求值，逐点取 |rel err| 最坏值。"""
    def one(k):
        xs = torch.tensor([float(np.float16(x * 2.0 ** k)) for x in base], dtype=torch.float64)
        got = fn(xs)
        t = truth(xs)
        rel = ((got - t) / t).abs()
        return rel.numpy(), got.numpy()
    rels, gots = zip(*(one(k) for k in scales))
    return np.maximum.reduce(rels), gots[0]


# ---------------------------------------------------------------------------
# 三个算子的对比
# ---------------------------------------------------------------------------

def compare_reciprocal(nr):
    base = fp16_mantissa_grid(0, 10, 15)                       # [1,2)
    scales = (0, 3, -4)
    truth = lambda xs: 1.0 / xs                                # noqa: E731

    def nl(config):
        return lambda xs: nr.row_reciprocal(xs, config=config)

    cfg_7737 = ApproxConfig(d_list=(3, 7), c1_len=7, c2_len=7)
    cfg_8527 = ApproxConfig(d_list=(2, 7), c1_len=8, c2_len=5)
    cfg_lut = ApproxConfig(d_list=(3,))
    methods = [
        ("nonlinearity current(7737)", nl("current"), "tab:blue"),
        ("snn_full 系数(3,7,7,7)", lambda xs: T.div_value(xs, cfg_7737), "tab:red"),
        ("nonlinearity 8527", nl("t1_8_t2_5_d1_2_d2_7"), "tab:green"),
        ("snn_full 系数(2,7,8,5)", lambda xs: T.div_value(xs, cfg_8527), "tab:orange"),
        ("snn_full 查表(3)", lambda xs: T.div_value(xs, cfg_lut), "tab:purple"),
    ]
    return "1/x", base, scales, truth, methods


def compare_sqrt(nrm):
    base = np.concatenate([fp16_mantissa_grid(0, 10, 15), fp16_mantissa_grid(0, 10, 16)])
    scales = (0, 4, -6)

    def nl_sqrt(config):
        def fn(xs):
            root, scale = nrm._scaled_sqrt(xs, config)
            return torch.ldexp(root, scale)
        return fn

    cfg_current = SqrtConfig(d_list=(4, 7), c1_len=7, c2_len=7, scale_mode="x4")
    cfg_8527 = SqrtConfig(d_list=(3, 7), c1_len=8, c2_len=5, scale_mode="x4")
    methods = [
        ("nonlinearity current(16段)", nl_sqrt("current"), "tab:blue"),
        ("snn_full 系数(4,7,7,7)x4", lambda xs: T.sqrt_value(xs, cfg_current), "tab:red"),
        ("nonlinearity 8527", nl_sqrt("t1_8_t2_5_d1_2_d2_7"), "tab:green"),
        ("snn_full 系数(3,7,8,5)x4", lambda xs: T.sqrt_value(xs, cfg_8527), "tab:orange"),
    ]
    return "√x", base, scales, torch.sqrt, methods


def compare_exp(ns):
    base = np.arange(-14.0, 0.0, 2.0 ** -10)                   # FP16 步长 δ ∈ [-14, 0)
    scales = (0,)

    def nl_exp(version):
        def fn(xs):
            tail = ns._tables(xs.device)[1]
            return ns._encode_exp(xs, tail, version=version)
        return fn

    cfg_lut = ApproxConfig(d_list=(2,))
    cfg_coeff = ApproxConfig(d_list=(3, 7), c1_len=7, c2_len=7)
    methods = [
        ("nonlinearity v1 查表(2)", nl_exp(1), "tab:blue"),
        ("snn_full 查表(2)v1", lambda xs: T.exp_value(xs, cfg_lut, style="v1"), "tab:cyan"),
        ("nonlinearity v2 查表(2)", nl_exp(2), "tab:green"),
        ("snn_full 查表(2)v2", lambda xs: T.exp_value(xs, cfg_lut, style="v2"), "tab:olive"),
        ("snn_full 系数(3,7,7,7)*", lambda xs: T.exp_value(xs, cfg_coeff), "tab:red"),
    ]
    return "2^δ", base, scales, torch.exp2, methods


# ---------------------------------------------------------------------------
# 评估与绘图
# ---------------------------------------------------------------------------

def evaluate(name, base, scales, truth_fn, methods):
    rows = []
    curves = {}
    for label, fn, color in methods:
        rel, _ = worst_over_scales(base, scales, fn, truth_fn)
        curves[label] = (rel, color)
        rows.append((label, float(rel.max()), float(rel.mean()),
                     float(np.sqrt(np.mean(rel ** 2)))))
    return rows, curves


def plot(title, xlabel, curves, out_path, note=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matplotlib.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(9, 5))
    for label, (rel, color) in curves.items():
        ax.plot(rel, label=label, color=color, linewidth=0.9)
    ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("|相对误差|")
    ax.set_title(title + ("\n" + note if note else ""))
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"图已保存: {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nonlinearity-dir", type=Path, default=DEFAULT_NONLIN)
    ap.add_argument("--out-dir", type=Path, default=HERE / "out")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    nr, nrm, ns = load_nonlinearity(args.nonlinearity_dir)

    jobs = [
        ("reciprocal", compare_reciprocal(nr), "x = FP16 尾数 ∈ [1,2)", "倒数 1/x：snn_full vs nonlinearity（同配置）"),
        ("sqrt", compare_sqrt(nrm), "y ∈ [1,4)（FP16 网格）", "根号 √x：snn_full vs nonlinearity（同配置）"),
        ("exp", compare_exp(ns), "δ ∈ [-14, 0)（FP16 网格）",
         "指数 2^δ：snn_full vs nonlinearity（查表逐位一致；*为扩展配置）"),
    ]
    for key, (name, base, scales, truth_fn, methods), xlabel, title in jobs:
        rows, curves = evaluate(name, base, scales, truth_fn, methods)
        print(f"\n=== {name} ===")
        print(f"{'方法':<32}{'max|rel|':>12}{'mean|rel|':>12}{'rms|rel|':>12}")
        for label, mx, mean, rms in rows:
            print(f"{label:<32}{mx:>12.3e}{mean:>12.3e}{rms:>12.3e}")
        plot(title, xlabel, curves, args.out_dir / f"{key}_error.png")


if __name__ == "__main__":
    main()
