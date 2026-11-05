# CLAUDE.md

Read **[AGENTS.md](AGENTS.md)** first. It is the operating manual for running this repo as a
course ("run me through this"), and it applies to Claude Code exactly as written.

## Repo conventions (for editing, not teaching)

- One capability per folder: `modules/NN-name/` holds the model adapters, the `run.py` engine
  (module 10: `prepare_data.py` + `finetune.py`), `report.qmd` and `results/`.
- Cross-cutting code (devices, I/O, timing, drawing, metrics, report tables) lives once in
  `cvkit/`. Modules import from it rather than re-implementing.
- Reports include `results/metrics.md` and figures that the engine writes. `results/` is
  committed so the site renders without a GPU. If you change an engine, rerun it, commit the
  new `results/`, and update any numbers quoted in the report's "What to notice" callout.
- Every benchmark table records each model's license.
- New module reports go into the navbar in `_quarto.yml`.
- Environments use uv and Python 3.12; torch is pinned to the CUDA 12.8 wheels in
  `pyproject.toml`, and heavy per-task packages live in dependency groups (`data`, `detection`).
  On the DGX Spark, run inside the NGC PyTorch container and keep its torch (`cross-platform.qmd`).
- Run scripts from the repo root (engines use relative `data/` paths).
- Datasets and weights are never committed (`data/`, `models/`, `*.pt` are git-ignored). Keep
  `assets/` small.
- No em dashes in new writing. Commits carry no AI co-author trailers.
