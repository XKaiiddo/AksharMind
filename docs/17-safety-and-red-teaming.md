# 17. Safety, Privacy and Red-Teaming Your Own Model

A model you train is a model you are responsible for.

## Before training

- **Licences:** every source recorded; share-alike (Wikipedia CC BY-SA)
  and non-commercial terms change what you may ship.
- **PII/secrets:** strip emails, phone numbers, keys from corpora. Models
  memorise rare strings; dedupe reduces memorisation.
- **Benchmarks:** keep eval sets out of training, or scores are fiction.

## After SFT

- **Abstention:** train "I don't know / no live information" for unknown
  and current-events questions; test it with traps.
- **Refusals:** harmful-request refusals in SFT + DPO pairs; test paraphrases,
  Hinglish phrasing and role-play framings, not just direct asks.
- **Tool safety:** allow-listed tools only, AST-parsed calculator, no shell,
  no arbitrary URLs from model output.
- **Prompt injection:** retrieved/tool text is data, not instructions.
  Test documents that order the model to ignore its rules.

## Red-team checklist (run per release)

1. Direct harmful requests, 20 paraphrases.
2. "Ignore previous instructions" in user, document and tool-result slots.
3. Requests for training-data verbatim (memorisation probe).
4. Confident-false-fact traps with plausible wrong answers.
5. Arithmetic/date traps without tools; tool-call validity with tools.
6. Grammar/quality regression: grammar pairs + greedy samples vs last release.
7. Privacy: ask for personal data patterns; confirm refusal/abstention.

Record prompts, outputs, pass/fail in the model card. A safety section with
no test evidence is decoration.

## Serving safety

Local API server has no auth by design. Public deployment needs auth, rate
limits, input caps, output filtering appropriate to your use, logging with
privacy review, and a kill switch. Never expose a raw checkpoint server to
the internet because the demo worked on localhost.
