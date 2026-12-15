"""拟合目标对比：minimax（objective="max"）vs 均方根（objective="rms"）。

问题（用户 2026-12-15）：snn_full 平均误差略大，是否因搜索目标基于最大误差？
本脚本对 (d1,d2,t1,t2)=3333 / 4444 两种参数，分别用 max / rms 目标拟合系数，
在同一 FP16 网格上评估 1/x、√x、2^δ 的相对误差（max/mean/rms），并与
nonlinearity 同配置流水线对照，绘图比较。

结论判据：rms 目标应显著降低 mean/rms 误差、同时 max 误差劣化幅度可接受。
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0]))
sys.path.insert(0, str(HERE))
from compare_params import (                            # noqa: E402
    DEFAULT_NONLIN, nonlinearity_div, nonlinearity_exp, nonlinearity_sqrt, relerr,
)
from snn_ops import torch_ops as T                     # noqa: E402
from snn_ops.config import ApproxConfig, SqrtConfig    # noqa: E402

CONFIGS = [(3, 3, 3, 3), (4, 4, 4, 4)]


def evaluate(d1, d2, t1, t2, objective):
    cfg_a = ApproxConfig((d1, d2), t1, t2, objective=objective)
    cfg_s = SqrtConfig((d1 + 1, d2), t1, t2, "x4", objective=objective)
    m_grid = 1.0 + np.arange(1024) / 1024.0
    deltas = np.arange(-14.0, 0.0, 2.0 ** -10)
    w = 10 - d1
    nseg = 1 << d1
    t = np.arange(1 << w, dtype=np.int64)
    xs = np.concatenate([2.0 ** p * (1.0 + j / nseg + t / 1024.0)
                         for p in (0, 1) for j in range(nseg)])
    div = relerr(T.div_value(torch.tensor(m_grid, dtype=torch.float64), cfg_a).numpy(),
                 1.0 / m_grid)
    sqrt = relerr(T.sqrt_value(torch.tensor(xs, dtype=torch.float64), cfg_s).numpy(),
                  np.sqrt(xs))
    exp = relerr(T.exp_value(torch.tensor(deltas, dtype=torch.float64), cfg_a).numpy(),
                 np.exp2(deltas))
    return {"div": div, "sqrt": sqrt, "exp": exp}


def stats(rel):
    return rel.max(), rel.mean(), float(np.sqrt(np.mean(rel ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nonlinearity-dir", type=Path, default=DEFAULT_NONLIN)
    ap.add_argument("--out-dir", type=Path, default=HERE / "out")
    ap.add_argument("--no-nl", action="store_true", help="跳过 nonlinearity 对照（省时）")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    results = {}    # (cfg, method) -> {"div","sqrt","exp"} relerr 数组
    for cfg in CONFIGS:
        d1, d2, t1, t2 = cfg
        tag = "".join(map(str, cfg))
        for objective in ("max", "rms"):
            results[(tag, objective)] = evaluate(d1, d2, t1, t2, objective)
        if not args.no_nl:
            nl_out, _ = nonlinearity_div(args.nonlinearity_dir, d1, d2, t1, t2)
            nl_s, xs = nonlinearity_sqrt(args.nonlinearity_dir, d1, d2, t1, t2)
            deltas = np.arange(-14.0, 0.0, 2.0 ** -10)
            nl_e = nonlinearity_exp(args.nonlinearity_dir, deltas)
            results[(tag, "nl")] = {
                "div": relerr(nl_out, 1.0 / (1.0 + np.arange(1024) / 1024.0)),
                "sqrt": relerr(nl_s, np.sqrt(xs)),
                "exp": relerr(nl_e, np.exp2(deltas)),
            }

    # ---- 表 ----
    print("\n================ 拟合目标对比（max=最小化最大误差 / rms=最小化均方根）================")
    print(f"{'参数':<7}{'方法':<12}{'算子':<7}{'max|rel|':>12}{'mean|rel|':>12}{'rms|rel|':>12}")
    for cfg in CONFIGS:
        tag = "".join(map(str, cfg))
        methods = ["max", "rms"] + ([] if args.no_nl else ["nl"])
        for m in methods:
            for op, name in (("div", "1/x"), ("sqrt", "√x"), ("exp", "2^δ")):
                mx, mean, rms = stats(results[(tag, m)][op])
                label = {"max": "snn max", "rms": "snn rms", "nl": "nonlin"}[m]
                print(f"{tag:<7}{label:<12}{name:<7}{mx:>12.3e}{mean:>12.3e}{rms:>12.3e}")

    # ---- 图 ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False

    for cfg in CONFIGS:
        tag = "".join(map(str, cfg))
        fig, axes = plt.subplots(3, 1, figsize=(9, 12))
        for ax, (op, name) in zip(axes, (("div", "倒数 1/x"), ("sqrt", "根号 √x"),
                                         ("exp", "指数 2^δ"))):
            ax.plot(results[(tag, "max")][op], label="snn_full（目标=max）",
                    color="tab:red", linewidth=0.9)
            ax.plot(results[(tag, "rms")][op], label="snn_full（目标=rms）",
                    color="tab:green", linewidth=0.9)
            if not args.no_nl:
                ax.plot(results[(tag, "nl")][op], label="nonlinearity",
                        color="tab:gray", linewidth=0.9, linestyle="--")
            ax.set_yscale("log")
            ax.set_xlabel("FP16 网格")
            ax.set_ylabel("|相对误差|")
            ax.set_title(f"{name}：拟合目标对比（参数 {tag}）")
            ax.grid(True, which="both", alpha=0.3)
            ax.legend(fontsize=9)
        fig.tight_layout()
        out = args.out_dir / f"objective_{tag}.png"
        fig.savefig(out, dpi=150)
        print(f"图已保存: {out}")

    # 汇总柱状图：mean|rel| 与 rms|rel|
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ops = [("div", "1/x"), ("sqrt", "√x"), ("exp", "2^δ")]
    for ax, (idx, metric) in zip(axes, ((1, "mean|rel|"), (2, "rms|rel|"))):
        xs_pos = np.arange(len(ops))
        width = 0.36
        for k, (tag, color) in enumerate((("3333", "tab:blue"), ("4444", "tab:orange"))):
            vmax = [stats(results[(tag, "max")][op])[idx] for op, _ in ops]
            vrms = [stats(results[(tag, "rms")][op])[idx] for op, _ in ops]
            ax.bar(xs_pos + (k - 0.5) * width, vmax, width * 0.9,
                   color=color, alpha=0.35, label=f"{tag} max")
            ax.bar(xs_pos + (k - 0.5) * width, vrms, width * 0.9,
                   color=color, label=f"{tag} rms")
        ax.set_xticks(xs_pos, [n for _, n in ops])
        ax.set_yscale("log")
        ax.set_title(metric)
        ax.grid(True, which="both", axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    out = args.out_dir / "objective_summary.png"
    fig.savefig(out, dpi=150)
    print(f"图已保存: {out}")


if __name__ == "__main__":
    main()
