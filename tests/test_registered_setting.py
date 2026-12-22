# AI-to-learner knowledge transfer study (ECG age)
# Author: KEYUR SHAILESHKUMAR PATEL (ORCID: https://orcid.org/0009-0008-5261-043X)
# Conducted independently; not an official Brunel University London project. Licence: AGPL-3.0-only
"""The setting the confirmatory run uses on a 15 GB GPU: AI2HUMAN_REUSE_CACHE=0 (ISSUES.md P26, P29).

With the locked transformers version, the registered code cannot shorten a kept prompt cache. It then switches to
full passes, which need more memory than a Tesla T4 has. With the setting it reads every prompt from the start, in
chunks. These tests run the registered code, unchanged, on tiny random models of the three registered types.
Nothing is downloaded and no ECG data are used."""
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

SMALL = dict(vocab_size=256, hidden_size=32, intermediate_size=64, num_attention_heads=4, num_key_value_heads=2)


class CharTokenizer:
    """One token per character, so prompts are long enough without a real tokenizer."""
    pad_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [ord(c) % 250 + 1 for c in text]

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "<u>" + messages[0]["content"] + "</u><a>"


def tiny_model(kind):
    import torch
    import transformers as tf

    torch.manual_seed(0)
    if kind == "qwen":
        net = tf.Qwen2ForCausalLM(tf.Qwen2Config(num_hidden_layers=2, **SMALL))
    elif kind == "llama":
        net = tf.LlamaForCausalLM(tf.LlamaConfig(num_hidden_layers=2, **SMALL))
    else:  # Gemma 2: every second layer keeps only the last tokens, here 256 instead of 4,096
        net = tf.Gemma2ForCausalLM(tf.Gemma2Config(num_hidden_layers=4, head_dim=8, query_pre_attn_scalar=8,
                                                   sliding_window=256, **SMALL))
    return net.float().eval()


def two_learners():
    """The study's order of prompts: pre-test, post-test, transfer test (same prompt), delayed test (longer prompt)."""
    rnd = random.Random(1)

    def text(n):
        return "".join(rnd.choice("abcdefghij 0123456789.\n") for _ in range(n))

    intro, lesson, delay = "I" + text(300), text(400), text(300)
    prompts = []
    for _ in range(2):
        taught = intro + "\n\n" + lesson + "\n\n" + text(700)
        prompts += [intro, taught, taught, taught + "\n\n" + delay]
    return prompts, [text(80) for _ in range(3)]


@pytest.mark.parametrize("kind", ["qwen", "llama", "gemma"])
def test_registered_code_never_needs_full_passes_with_the_setting(kind, monkeypatch):
    import transformers
    from ai2human.llm_backends import HFBackend

    net = tiny_model(kind)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: CharTokenizer())
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", lambda *a, **k: net)
    prompts, questions = two_learners()

    def answers(setting):
        monkeypatch.setenv("AI2HUMAN_REUSE_CACHE", setting)
        monkeypatch.setenv("AI2HUMAN_PREFILL_CHUNK", "128")
        logs = []
        b = HFBackend("tiny", dtype="float32", log=logs.append)
        return b, [b.p_a(p, questions) for p in prompts], [m for m in logs if "full pass" in m and "verified" not in m]

    b, got, warnings = answers("0")
    assert warnings == [], warnings
    for prompt, row in zip(prompts, got):  # the same answers as one plain pass over the whole prompt
        pre, post = b._split(prompt)
        plain = b._full(pre, [b.tok.encode(q + post) for q in questions], bs=1)
        assert row == pytest.approx(plain, abs=1e-4)

    _, _, warnings = answers("1")  # without the setting: the fault described in ISSUES.md P26
    assert any("using full passes" in m for m in warnings)
