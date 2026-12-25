# 15. Tools, API Serving and Deployment

## Tools: exactness the model should not fake

Arithmetic, dates and unit conversion belong in code, not in weights. The
model emits a structured call; your allow-listed executor runs it; the
result returns as context:

```text
<tool_call>{"name": "calculator", "arguments": {"expression": "17*24"}}</tool_call>
-> {"result": 408.0}
```

Implemented in `src/model_from_scratch/tools.py`: calculator (AST-parsed,
never `eval` on model output), current date, unit conversion. Train the
format in SFT with examples where the model *must* call the tool, and
evaluate tool-call validity separately from answer quality. A model that
answers arithmetic directly after tool training has failed the lesson.

## OpenAI-compatible API (stdlib only)

```bash
python scripts/serve_api.py --checkpoint checkpoints/sft.pt --tokenizer byte
curl localhost:8000/health
curl localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello!"}],"max_tokens":64}'
```

Endpoints: `/health`, `/v1/models`, `/v1/chat/completions`,
`/v1/completions`, with honest `finish_reason` (`stop` vs `length`).
This is a local learning server: add auth, rate limits, request-size caps
and a real gateway before any public exposure. For production throughput,
export weights and serve with vLLM/llama.cpp-class engines; keep this
server as the readable reference implementation.

## Export and model cards

```bash
python scripts/export_model.py --checkpoint checkpoints/sft.pt \
  --tokenizer tokenizer/tokenizer.json --out exported/aksharmind-100m \
  --name AksharMind-100M --tokens-trained 10000000000
```

The generated card demands data sources, licences, evals and limits.
Filling it honestly is part of the work, not paperwork after the work.

## Quantisation and size

Flagship weights: ~197 MB bf16, ~99 MB int8, ~55 MB int4 (plus scales).
Dynamic int8 quantisation of linear layers is a one-liner in PyTorch;
measure perplexity before/after on your val set and report both numbers.
Smaller is only better if the quality cost is measured and acceptable.
KV cache at full 2,048 context is 37.7 MB bf16 -- budget it per user.
