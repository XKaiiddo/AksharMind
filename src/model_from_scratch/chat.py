"""Chat template and SFT (supervised fine-tuning) example building.

The template is deliberately boring and explicit::

    <|im_start|>system
    You are a helpful assistant.<|im_end|>
    <|im_start|>user
    Hello!<|im_end|>
    <|im_start|>assistant
    Hello! How can I help?<|im_end|>

Whatever template you choose, it must be **byte-identical** in training and
inference. A template mismatch is one of the most common reasons a fine-tuned
model "never stops" or invents extra turns.

SFT loss is computed on assistant tokens (plus the closing ``<|im_end|>``)
only. Prompt tokens are masked with -100. Examples longer than the sequence
length are **dropped, never right-truncated**: a truncated example teaches
the model that answers simply stop mid-sentence, which is exactly the
"half reply" bug users hate.
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch

ROLES = ("system", "user", "assistant")


def render_chat(messages: Sequence[dict], add_generation_prompt: bool = False) -> str:
    """Render messages to the exact training/inference string."""
    parts: list[str] = []
    for message in messages:
        role = message["role"]
        if role not in ROLES:
            raise ValueError(f"Unknown role {role!r}; expected one of {ROLES}")
        parts.append(f"<|im_start|>{role}\n{message['content']}<|im_end|>\n")
    if add_generation_prompt:
        parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def build_sft_example(
    messages: Sequence[dict], tokenizer, max_seq_len: int
) -> Optional[tuple[list[int], list[int]]]:
    """Return (input_ids, labels) or None if the example is too long.

    Labels are -100 everywhere except assistant content and its closing
    ``<|im_end|>`` token, so the model is trained to *produce* answers and
    to *stop* after them -- not to predict the user's words.
    """
    if not messages or messages[-1]["role"] != "assistant":
        raise ValueError("An SFT example must end with an assistant message")

    input_ids: list[int] = []
    labels: list[int] = []
    for message in messages:
        header = f"<|im_start|>{message['role']}\n"
        header_ids = tokenizer.encode_with_specials(header)
        body_ids = tokenizer.encode(message["content"])
        end_ids = tokenizer.encode_with_specials("<|im_end|>\n")
        input_ids.extend(header_ids + body_ids + end_ids)
        if message["role"] == "assistant":
            # Train on the answer and on the stop token right after it.
            # The trailing newline after <|im_end|> is formatting, not content.
            labels.extend([-100] * len(header_ids))
            labels.extend(body_ids)
            labels.extend(end_ids[:1])
            labels.extend([-100] * (len(end_ids) - 1))
        else:
            labels.extend([-100] * (len(header_ids) + len(body_ids) + len(end_ids)))

    if len(input_ids) > max_seq_len:
        return None  # drop; never right-truncate an SFT example
    return input_ids, labels


def collate_sft(
    examples: Sequence[tuple[list[int], list[int]]], pad_id: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad a batch of SFT examples. Inputs pad with ``pad_id`` (never EOS --
    pad == EOS teaches the model to stop in the middle of nowhere), labels
    pad with -100 so padding never contributes to the loss."""
    if not examples:
        raise ValueError("collate_sft received no examples")
    width = max(len(ids) for ids, _ in examples)
    input_ids = torch.full((len(examples), width), pad_id, dtype=torch.long)
    labels = torch.full((len(examples), width), -100, dtype=torch.long)
    for row, (ids, lab) in enumerate(examples):
        input_ids[row, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        labels[row, : len(lab)] = torch.tensor(lab, dtype=torch.long)
    return input_ids, labels
