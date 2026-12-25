# Security Policy

## Reporting a vulnerability

Please open a GitHub issue with the label `security`, or contact the
maintainer through GitHub, if you find a security problem in this code.
Do not include real API keys, tokens or passwords in an issue.

## Scope notes

- This repository trains models locally. It never needs your API keys,
  passwords or OTPs. Anyone asking for them in this project's name is not us.
- Checkpoints are loaded with PyTorch `torch.load`. Only load checkpoint
  files from sources you trust; a malicious checkpoint can run code.
- Generated text can be wrong, biased or unsafe. Do not deploy a model
  trained with this guide to real users without your own safety evaluation.
