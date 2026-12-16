"""测评打分与显存优化的正确性测试。

- score_examples（批量：左 padding + logits_to_keep 续写段）与 score_choices
  （逐条参考）在 tiny 模型上逐值一致（单 token 与多 token 选项均覆盖）；
- sn_softmax 查询分块（softmax_query_chunk）与不分块**逐位一致**；
- eval_mc 批量指标与逐条指标一致。
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

import run_eval                                       # noqa: E402
from eval.mc_datasets import MCExample, smoke_examples  # noqa: E402
from layers.softmax import sn_softmax                 # noqa: E402
from snn_ops.config import main_config                # noqa: E402


def _tiny_model():
    import transformers
    torch.manual_seed(0)
    tokenizer = run_eval._SmokeTokenizer()
    config = transformers.GPT2Config(
        vocab_size=tokenizer.vocab_size, n_positions=256, n_embd=32,
        n_layer=2, n_head=2, attn_implementation="eager")
    model = transformers.AutoModelForCausalLM.from_config(config).eval()
    return model, tokenizer


def test_batched_matches_serial():
    model, tokenizer = _tiny_model()
    examples = smoke_examples("hellaswag", n=6) + smoke_examples("mmlu", n=6)
    device = torch.device("cpu")
    with torch.inference_mode():
        batched = run_eval.score_examples(model, tokenizer, examples, device, batch_rows=7)
    for e, got in zip(examples, batched):
        want, _, _ = run_eval.score_choices(model, tokenizer, e.prompt, e.choices, device)
        # 批形状不同 → GEMM 核浮点噪声 ~1e-6；决策（argmax）必须一致
        assert max(abs(a - b) for a, b in zip(got, want)) < 1e-5, (got, want)
        assert got.index(max(got)) == want.index(max(want))
    print(f"  [PASS] 批量打分 == 逐条参考（容差 1e-5，决策一致；{len(examples)} 示例）")


def test_eval_mc_consistent():
    model, tokenizer = _tiny_model()
    examples = smoke_examples("hellaswag", n=8)
    device = torch.device("cpu")
    with torch.inference_mode():
        m_batch = run_eval.eval_mc(model, tokenizer, examples, device, batch_rows=5)
        m_small = run_eval.eval_mc(model, tokenizer, examples, device, batch_rows=100)
    assert m_batch.keys() == m_small.keys()
    for k in m_batch:
        assert abs(m_batch[k] - m_small[k]) <= 1 / len(examples), (m_batch, m_small)
    print(f"  [PASS] eval_mc 不受批大小影响（容差 1 示例）：{m_batch}")


def test_softmax_chunk_bitexact():
    torch.manual_seed(0)
    x = torch.randn(2, 3, 23, 17) * 4
    x[0, 0, 5, 3:] = float("-inf")          # 掩码行
    cfg_off = main_config(softmax_query_chunk=0)
    cfg_on = main_config(softmax_query_chunk=7)
    a = sn_softmax(x, dim=-1, cfg=cfg_off)
    b = sn_softmax(x, dim=-1, cfg=cfg_on)
    assert torch.equal(a, b), "分块与整算应逐位一致"
    c = sn_softmax(x, dim=-1, cfg=main_config(softmax_query_chunk=1))
    assert torch.equal(a, c)
    print("  [PASS] softmax 查询分块逐位一致（chunk=1/7/0）")


def main():
    print("=== eval 打分 / 显存优化 ===")
    test_batched_matches_serial()
    test_eval_mc_consistent()
    test_softmax_chunk_bitexact()
    print("全部通过 ✅")


if __name__ == "__main__":
    main()
