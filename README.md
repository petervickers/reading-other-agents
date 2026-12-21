# Reading Other Agents through a Self-Learned Forward Model: A Minimal Case of Submentalizing

Aditya Ratan Jannali and Peter Vickers

Accepted at **Theory of Mind (ToM4AI), AAAI 2027**

arXiv link forthcoming.
<!-- Replace the line above with [Read on arXiv](https://arxiv.org/abs/ARXIV_ID) once the abstract page is public. -->

This repository contains the code for the experiments and Figure 1.

A transformer forward model learns, from its own interventions alone, how acting at a cell changes
which entities flip. It is then frozen and used to locate the hidden goal of another agent that is
observed only through the flips it causes, by scanning the observer's own action slot.

## Setup

```bash
uv sync --locked   # Python 3.12 or 3.13
```

## Smoke test

Run `uv run --locked python -m unittest discover -s tests` from the repo root.
This exercises all nine scripts in a temporary directory on CPU with a single
training step per model and eight evaluation episodes. It also checks seed
selection and the case where the baseline never matches the target. The test
uses synthetic errors for that edge case. Its outputs are discarded.

## Pipeline

Use Bash with uv on the path. A full run trains multiple models and can take
hours on a GPU. Rerunning overwrites results for the selected seeds and replaces
the summary and figure. Use a separate checkout for independent experiments.

```bash
bash run_pipeline.sh                # paper settings
SEEDS="2" bash run_pipeline.sh      # single seed, still full training
```

Everything is written under `outputs/` (git-ignored). The default seeds are 0 through 4.

| Step | Script | Produces |
|------|--------|----------|
| 1 | `scripts/01_generate.py` | own-experience datasets (one fixed world) |
| 2 | `scripts/02_train.py --role passive/active/activemix/activemixu` | forward-model checkpoints |
| 3 | `scripts/03_map_readout.py` | flip maps read from predictions, learned responsive set |
| 4 | `scripts/04_other_agent.py` | goal inference, conditions A/A′/B/C/D/D′, controls 3a–3c, N sweep |
| 5 | `scripts/05_amortised_baseline.py` | task-trained baseline vs labelled episodes L |
| 6 | `scripts/06_detection.py` | agent-detection AUC |
| 7 | `scripts/07_em_scatter.py` | goal inference without a given action scatter (EM) |
| 8 | `scripts/08_aggregate.py` | 5-seed tables, `outputs/results/other_agent_summary.json` |
| 9 | `scripts/09_fig_models.py` | Figure 1 (drawing helpers, and a wordier variant, in `rofm/figure_models.py`) |

Steps 8 and 9 read only the requested seeds. When running them directly,
pass the same `--seeds` list to both. The first seed supplies the example
maps and posterior. Missing required results raise an error.

## Reading the sample counts

The self-active and self-passive models each train on the same 20,000
transitions and use 10,000 separate validation transitions for model selection.
The other-observing model trains on 100, 1,000, 3,000, 5,000, 10,000 or 100,000
labelled episodes. Training lengths are uniform from 1 to 32 steps (mean 16.5).
The horizontal axis in Figure 1c excludes 2,000 additional labelled validation
episodes used for early stopping. All three models are evaluated on the same
1,000 goal episodes per seed.

Figure 1c plots individual seeds and their median. The crossover uses the
**mean** error across seeds at 32 steps, interpolated linearly in log episode
count between the first two points that bracket the self-active mean.
The summary reports a bound if the first count already matches or the largest
count falls short without any earlier match.

## Reproduce Figure 1

Run `bash run_pipeline.sh` with the default five seeds. Step 3 saves the full
seed-0 flip map from the active checkpoint. Step 4 supplies the example
posteriors and goal errors. Step 5 supplies the six labelled episode counts.

With the datasets, checkpoints and results from steps 4 and 5 already present,
regenerate the maps and render the figure with:

```bash
uv run python scripts/03_map_readout.py --seeds 0 1 2 3 4
uv run python scripts/09_fig_models.py
```

The PDF and PNG are written to `outputs/figures/fig_models_compact.{pdf,png}`.

## Layout

- `rofm/env.py` – the environment: 8 entities on an 8×8 torus, 4 controllable
- `rofm/dataset.py`, `rofm/generate.py` – transition datasets
- `rofm/models.py` – passive, active and mixture-head transformers
- `rofm/trainer.py` – training loop and checkpoint loading
- `rofm/readout.py`, `rofm/other_agent.py` – flip-map read-out and goal inference shared by scripts 03–07
- `rofm/figure_models.py` – Figure 1 drawing helpers
- `scripts/` – experiments and figures, numbered in run order

## Lint

```bash
uv run ruff check . && uv run ruff format --check .
```

## License

The code is available under the [MIT License](LICENSE).
