# Contributing

Thank you for helping make this guide stronger. This project is public, so
every claim must be checkable and every code path must be tested.

## Ground rules

1. **No fake results.** Never add a benchmark, loss, speed or screenshot you
   did not actually measure. Label estimates as estimates.
2. **No pretrained weights.** Code must start from random initialisation.
   Loading another model's weights is a different project (fine-tuning).
3. **Tests first.** Bug fixes need a failing test that passes after the fix.
   Run `pytest -q` before opening a pull request.
4. **Honest limits.** If a change only works on one GPU, one OS or one
   dataset, say so in the pull request and in the docs.
5. **Licences matter.** Do not add datasets, text or code whose licence you
   have not checked. Record source and licence for any new data guidance.

## Development setup

```bash
git clone https://github.com/XKaiiddo/aksharmind.git
cd aksharmind
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest -q
```

## Pull requests

- Keep each pull request focused on one change.
- Explain *why*, not only *what*.
- Update the README/docs in the same pull request when behaviour changes.
- Be kind in reviews. Beginners are the audience; mockery is not review.
