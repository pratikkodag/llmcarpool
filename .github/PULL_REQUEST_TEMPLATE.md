## What

<!-- One paragraph: what changes for someone using or reading the engine. -->

## Why

<!-- One line, so the history can be read later:
     Fixes #<issue>   |   Part of #<issue>   |   No issue: <why this change is needed> -->

## Tests

<!-- What you ran and the result, e.g. `pytest` - 95 passed. Name any new tests. -->

## Measurements

<!-- Required for a speed or memory claim, otherwise delete this section.
     Before and after from `python bench/run.py ...` on the same machine, with the command. -->

## Checklist

- [ ] Parity tests still pass (`tests/test_model.py`, `tests/test_engine.py`)
- [ ] `ruff format --check .` and `ruff check .` are clean
- [ ] README or docs updated if behaviour changed
