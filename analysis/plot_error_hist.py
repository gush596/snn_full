"""diff 误差分布直方图：snn_full vs nonlinearity（每算子一张，3333/4444 两档）。

误差定义：相对误差 = (测试结果 − 真值) / 真值（有符号，看偏差与散布）。
- 倒数：m ∈ [1,2) 全部 FP16 输入；
- 根号：y ∈ [1,4) 全部 FP16 输入（方法一/x4）；
- 指数：δ ∈ [-14,0) 全部 FP16 输入（nonlinearity 无系数模式，用其标准查表 v2 作基线）。

nonlinearity 侧复用 compare_params 的对方流水线（其系数搜索 + 其整数公式 + FP16 输出）。
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0]))
sys.path.insert(0, str(HERE))

from compare_params import (nonlinearity_div, nonlinearity_exp,  # noqa: E402
                            nonlinearity_sqrt, snn_div, snn_exp, snn_sqrt)

CONFIGS = ((3, 3, 3, 3), (4, 4, 4, 4))
COLORS = {"snn_full": "tab:red", "nonlinearity": "tab:blue"}


def relerr(got, truth):
    return (np.asarray(got, dtype=np.float64) - truth) / truth


def collect(nl: Path):
    """返回 {算子: {配置标签: [(方法, 误差数组), ...]}}。"""
    data = {}

    # 倒数
    m = 1.0 + np.arange(1024) / 1024.0
    truth = 1.0 / m
    data["div"] = {}
    for cfg in CONFIGS:
        nl_out, _ = nonlinearity_div(nl, *cfg)
        data["div"]["".join(map(str, cfg))] = [
            ("nonlinearity", relerr(nl_out, truth)),
            ("snn_full", relerr(snn_div(m, *cfg), truth)),
        ]

    # 根号
    data["sqrt"] = {}
    for cfg in CONFIGS:
        nl_out, xs = nonlinearity_sqrt(nl, *cfg)
        truth_s = np.sqrt(xs)
        data["sqrt"]["".join(map(str, cfg))] = [
            ("nonlinearity", relerr(nl_out, truth_s)),
            ("snn_full", relerr(snn_sqrt(xs, *cfg), truth_s)),
        ]

    # 指数（nonlinearity 基线 = 其标准查表 v2）
    deltas = np.arange(-14.0, 0.0, 2.0 ** -10)
    truth_e = np.exp2(deltas)
    nl_e = nonlinearity_exp(nl, deltas)
    data["exp"] = {}
    for cfg in CONFIGS:
        data["exp"]["".join(map(str, cfg))] = [
            ("nonlinearity", relerr(nl_e, truth_e)),
            ("snn_full", relerr(snn_exp(deltas, *cfg), truth_e)),
        ]
    return data


TITLES = {
    "div": ("倒数 1/x：diff 误差分布（m ∈ [1,2) 全 FP16 输入）", "1/x"),
    "sqrt": ("根号 √x：diff 误差分布（y ∈ [1,4) 全 FP16 输入，x4）", "√x"),
    "exp": ("指数 2^δ：diff 误差分布（δ ∈ [-14,0) 全 FP16 输入）", "2^δ"),
}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--nonlinearity-dir", type=Path,
                    default=HERE.parents[1] / ".openclaw/tmp/nonlinearity")
    ap.add_argument("--out-dir", type=Path, default=HERE / "out")
    ap.add_argument("--bins", type=int, default=80)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    data = collect(args.nonlinearity_dir)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False

    print(f"{'算子':<6}{'档位':<8}{'方法':<16}{'mean':>12}{'std':>12}{'max|rel|':>12}")
    for key, per_cfg in data.items():
        title, ylab = TITLES[key]
        fig, axes = plt.subplots(1, len(CONFIGS), figsize=(12.5, 4.6), sharey=True)
        for ax, cfg in zip(axes, CONFIGS):
            label_cfg = "".join(map(str, cfg))
            for method, err in per_cfg[label_cfg]:
                ax.hist(err, bins=args.bins, density=True, histtype="stepfilled",
                        alpha=0.55, color=COLORS[method],
                        label=f"{method}  (max|rel|={np.abs(err).max():.2e})")
                print(f"{key:<6}{label_cfg:<8}{method:<16}{err.mean():>12.3e}"
                      f"{err.std():>12.3e}{np.abs(err).max():>12.3e}")
            ax.set_title(f"{ylab}  参数 {label_cfg}")
            ax.set_xlabel("相对误差 (测试结果 − 真值) / 真值")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)
        axes[0].set_ylabel("概率密度")
        fig.suptitle(title)
        fig.tight_layout()
        path = args.out_dir / f"hist_{key}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"图已保存: {path}\n")


if __name__ == "__main__":
    main()
