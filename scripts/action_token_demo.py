"""Demo: OpenVLA-style action tokenization on synthetic robot actions.

Run: python scripts/action_token_demo.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from model_from_scratch.action_tokens import ActionTokenizer

torch.manual_seed(0)
# 7-DoF arm actions: dx, dy, dz, droll, dpitch, dyaw, gripper
actions = torch.randn(20000, 7) * torch.tensor(
    [0.05, 0.05, 0.05, 0.1, 0.1, 0.1, 1.0]
)
actions[0] = 50.0  # outlier that quantile binning must ignore

tokenizer = ActionTokenizer.fit(actions)
bins = tokenizer.encode(actions)
restored = tokenizer.decode(bins)
vocab_ids = tokenizer.to_vocab_ids(bins[:3], vocab_size=32000)

print("bin width per dim:      ", [round(float(x), 5) for x in tokenizer.bin_width])
print("max round-trip error:   ", [round(float(x), 5)
                                     for x in tokenizer.max_roundtrip_error()])
print("first action:           ", [round(float(x), 4) for x in actions[1]])
print("encoded bins:           ", bins[1].tolist())
print("decoded action:         ", [round(float(x), 4) for x in restored[1]])
print("vocab ids (tail map):   ", vocab_ids.tolist())
print("mean abs error (in-range):",
      float((actions[1:].clamp(tokenizer.q_lo, tokenizer.q_hi)
             - restored[1:]).abs().mean()))
