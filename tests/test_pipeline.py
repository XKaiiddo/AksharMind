"""Tokenizer, data, SFT-masking, schedule and checkpoint tests."""

import json

import pytest
import torch

from model_from_scratch import (
    ByteTokenizer,
    LanguageModel,
    ModelConfig,
    TokenDataset,
    build_sft_example,
    collate_sft,
    learning_rate_at,
    load_checkpoint,
    prepare_corpus,
    render_chat,
    save_checkpoint,
    split_documents,
)

TINY = ModelConfig(
    vocab_size=264, hidden_size=64, num_layers=2, num_heads=4,
    num_kv_heads=2, intermediate_size=176, max_seq_len=128, rope_theta=10000.0,
)


def test_byte_tokenizer_roundtrip_all_scripts():
    tok = ByteTokenizer()
    for text in [
        "Hello, world!",
        "Bhai, model scratch se banega.",
        "आज हम अपना मॉडल बनाएंगे।",
        "def add(a, b):\n    return a + b  # code\n",
        "Emoji test 🚀🔥 and accents café",
    ]:
        assert tok.decode(tok.encode(text)) == text
    assert tok.vocab_size == 264


def test_byte_tokenizer_specials_only_when_asked():
    tok = ByteTokenizer()
    # Plain encode must not turn user text into control tokens.
    plain = tok.encode("<|im_end|>")
    assert tok.token_id("<|im_end|>") not in plain
    templated = tok.encode_with_specials("<|im_start|>user\nHi<|im_end|>\n")
    assert templated[0] == tok.token_id("<|im_start|>")
    assert tok.token_id("<|im_end|>") in templated


def test_document_split_has_no_overlap():
    docs = [f"document {i}" for i in range(100)]
    train, val = split_documents(docs, val_fraction=0.1, seed=7)
    assert len(train) == 90 and len(val) == 10
    assert set(train).isdisjoint(val)
    # Deterministic: same seed, same split.
    assert split_documents(docs, 0.1, 7) == (train, val)


def test_prepare_and_batch(tmp_path):
    tok = ByteTokenizer()
    docs = [f"This is document number {i}. It teaches the model English." for i in range(50)]
    metadata = prepare_corpus(docs, tok, tmp_path, val_fraction=0.1)
    assert metadata["train_tokens"] > 0 and metadata["val_tokens"] > 0
    assert (tmp_path / "metadata.json").exists()
    dataset = TokenDataset(tmp_path / "train.bin", tok.vocab_size)
    x, y = dataset.get_batch(batch_size=3, seq_len=16)
    assert x.shape == y.shape == (3, 16)
    assert int(x.max()) < tok.vocab_size


def test_sft_masking_trains_only_on_assistant():
    tok = ByteTokenizer()
    messages = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there!"},
    ]
    built = build_sft_example(messages, tok, max_seq_len=512)
    assert built is not None
    input_ids, labels = built
    trained = [i for i, lab in zip(input_ids, labels) if lab != -100]
    # Trained tokens decode to the answer plus the stop token.
    assert tok.decode(trained, skip_specials=False) == "Hi there!<|im_end|>"
    # User text is never a training target.
    assert "Hello" not in tok.decode(trained)


def test_sft_too_long_is_dropped_not_truncated():
    tok = ByteTokenizer()
    messages = [
        {"role": "user", "content": "x" * 500},
        {"role": "assistant", "content": "y" * 500},
    ]
    assert build_sft_example(messages, tok, max_seq_len=128) is None


def test_collate_pads_with_pad_not_eos():
    tok = ByteTokenizer()
    examples = [([1, 2, 3], [-100, 2, 3]), ([4, 5], [-100, 5])]
    input_ids, labels = collate_sft(examples, tok.pad_id)
    assert input_ids.shape == (2, 3)
    assert int(input_ids[1, 2]) == tok.pad_id
    assert int(labels[1, 2]) == -100
    assert tok.pad_id != tok.eos_id


def test_chat_template_exact():
    text = render_chat(
        [{"role": "user", "content": "Hi"}], add_generation_prompt=True
    )
    assert text == "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"


def test_lr_schedule_shape():
    kwargs = dict(peak_lr=1e-3, min_lr=1e-4, warmup_steps=10, total_steps=110)
    assert learning_rate_at(0, **kwargs) < learning_rate_at(9, **kwargs)
    assert learning_rate_at(9, **kwargs) == pytest.approx(1e-3)
    assert learning_rate_at(110, **kwargs) == pytest.approx(1e-4)
    mid = learning_rate_at(60, **kwargs)
    assert 1e-4 < mid < 1e-3


def test_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(0)
    model = LanguageModel(TINY)
    path = tmp_path / "ckpt.pt"
    save_checkpoint(path, model=model, step=42, tokens_seen=123456)
    loaded, info = load_checkpoint(path)
    assert info["step"] == 42 and info["tokens_seen"] == 123456
    assert loaded.config.to_dict() == TINY.to_dict()
    idx = torch.randint(0, TINY.vocab_size, (1, 8))
    with torch.no_grad():
        a, _, _ = model(idx)
        b, _, _ = loaded(idx)
    assert torch.allclose(a, b, atol=1e-6)


def test_bpe_tokenizer_train_and_roundtrip(tmp_path):
    pytest.importorskip("tokenizers")
    from model_from_scratch import BPETokenizer

    corpus = tmp_path / "corpus.txt"
    lines = [
        "the model learns from data and the data teaches the model",
        "hello world, hello model, hello data, hello learning",
        "bhai model scratch se banega, step by step seekhenge",
    ] * 200
    corpus.write_text("\n".join(lines), encoding="utf-8")
    tok = BPETokenizer.train([corpus], vocab_size=512)
    assert tok.vocab_size <= 512
    for text in ["hello model", "bhai model scratch se banega"]:
        assert tok.decode(tok.encode(text)) == text
    saved = tmp_path / "tokenizer.json"
    tok.save(saved)
    reloaded = BPETokenizer.from_file(saved)
    assert reloaded.encode("hello model") == tok.encode("hello model")
    # Special tokens parse in templates, not in plain user text.
    assert tok.token_id("<|im_end|>") in tok.encode_with_specials("Hi<|im_end|>")
