"""run_eval 的 CSV 判重 / 测试计划单元测试（不依赖 transformers）。

- iter_plan：base 与参数无关只出现一次；
- cfg_key：base 忽略 params 列（兼容历史 CSV）；
- CsvLog：跨运行去重（同配置跳过）、增量追加、base 新旧 params 写法互通。
"""

import csv
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.run_eval import CsvLog, cfg_key, iter_plan  # noqa: E402


def test_iter_plan_base_once():
    plan = list(iter_plan(["base", "softmax", "snn"], ["default", "3333", "4444"]))
    base = [p for p in plan if p[0] == "base"]
    assert base == [("base", "-")], base
    assert len(plan) == 1 + 2 * 3, plan
    assert ("softmax", "3333") in plan and ("snn", "4444") in plan


def test_cfg_key_base_ignores_params():
    assert cfg_key("m", "mc", "d", "base", "-") == cfg_key("m", "mc", "d", "base", "3333")
    assert cfg_key("m", "mc", "d", "snn", "3333") != cfg_key("m", "mc", "d", "snn", "4444")
    assert cfg_key("m", "mc", "d", "snn", "3333") != cfg_key("m2", "mc", "d", "snn", "3333")


def test_csvlog_dedup_across_runs():
    with tempfile.TemporaryDirectory() as td:
        path = str(Path(td) / "r.csv")
        log = CsvLog(path)
        assert not log.seen("m", "mc", "d", "base", "-")
        log.append(model="m", suite="mc", dataset="d", case="base", params="-",
                   n=10, primary=0.5, primary_name="accuracy", metrics="{}", seconds=1)
        log.append(model="m", suite="mc", dataset="d", case="snn", params="3333",
                   n=10, primary=0.4, primary_name="accuracy", metrics="{}", seconds=1)
        assert log.written == 2 and log.skipped == 0

        # 同一运行内重复配置也跳过
        assert log.seen("m", "mc", "d", "snn", "3333")
        # base 的 params 写法不同（历史 CSV 的 "default"/"3333"）仍命中
        assert log.seen("m", "mc", "d", "base", "default")

        # 重新打开（模拟再次运行）：全部跳过，不追加
        log2 = CsvLog(path)
        assert log2.seen("m", "mc", "d", "base", "-")
        assert log2.seen("m", "mc", "d", "snn", "3333")
        assert not log2.seen("m", "mc", "d", "snn", "4444")
        assert log2.skipped == 2
        log2.append(model="m", suite="mc", dataset="d", case="snn", params="4444",
                    n=10, primary=0.3, primary_name="accuracy", metrics="{}", seconds=1)

        rows = list(csv.DictReader(open(path)))
        assert len(rows) == 3, rows
        assert [r["params"] for r in rows] == ["-", "3333", "4444"]


def test_csvlog_merges_legacy_rows():
    """历史 CSV 里 base 行 params 为具体值 → 新运行同样跳过 base。"""
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "legacy.csv"
        with path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["timestamp", "model", "suite", "dataset", "case", "params",
                        "n", "primary", "primary_name", "metrics", "seconds"])
            w.writerow(["t", "m", "mc", "d", "base", "default", 8, 0.5, "accuracy", "{}", 1])
        log = CsvLog(str(path))
        assert log.seen("m", "mc", "d", "base", "-")     # 新写法命中旧行
        assert not log.seen("m", "mc", "d", "snn", "default")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("all run_eval csv tests passed")
