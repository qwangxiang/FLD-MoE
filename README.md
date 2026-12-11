# FLD-MoE

Official implementation of *A forecast-loss-driven mixture-of-experts model with probability-mass output for probabilistic day-ahead electricity price forecasting*.

<p align="center">
  <img src="assets/framework.png" width="92%" alt="FLD-MoE framework">
</p>

## Overview

- **Multi-expert probabilistic forecasting**: $K$ independent TCN experts map day-ahead market boundary conditions to full predictive price distributions, combined via sample-specific weights from an XGBoost gate.
- **Probability-mass output**: Each expert predicts probability masses directly on an adaptive uniform price grid spanning the prevailing administrative price limits, without parametric distribution assumptions or quantile post-processing.
- **Forecast-loss-driven alternating training**: Experts and gate are trained alternately. Per-expert CRPS losses combined with the gate prior form soft sample responsibilities that guide expert specialization, while the gate learns to predict these responsibilities from ex ante features.

## Quick Start

**Requirements**: Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/qwangxiang/FLD-MoE.git
cd FLD-MoE
uv sync --locked
```

Verify data integrity and feature dimensions (no training):

```bash
uv run fld-moe check-data
```

Train with the paper's default configuration and evaluate on the validation and test splits:

```bash
uv run fld-moe train --device cuda --output results/default
```

- `--config`: path to TOML configuration file (default: `configs/default.toml`).
- `--device`: `auto` (default), `cpu`, or `cuda`.
- `--output`: target directory for run artifacts (default: `results/train-<timestamp>/`).

Recompute metrics independently from a saved forecast distribution:

```bash
uv run fld-moe evaluate --forecast results/default/test_distribution.npz
```

## Dataset

`data/dataset.csv` contains anonymized 15-minute day-ahead electricity spot market data (96 intervals/day) from a provincial market in China covering **2025-01-01 to 2026-04-30** (46,560 observations across 485 calendar days), including day-ahead prices (CNY/MWh), 8 day-ahead load and generation forecasts, and weather forecasts at 4 anonymized locations. See [data/README.md](data/README.md) for the column schema.

| Split | Date Range | Days |
| --- | --- | ---: |
| Warmup (history only) | 2025-01-01 to 2025-01-28 | 28 |
| Train | 2025-01-29 to 2026-02-14 | 382 |
| Validation | 2026-02-15 to 2026-03-16 | 30 |
| Test | 2026-03-17 to 2026-04-30 | 45 |

## Repository Structure

```text
configs/
  default.toml          Model, training, and dataset configuration
data/
  dataset.csv           Anonymized 15-minute market dataset
  README.md             Column schema and data notes
src/fld_moe/
  features.py           Expert and gate feature construction
  transforms.py         Time, lag, rolling, and interaction transforms
  data.py               Dataset validation, chronological splitting, causal normalization
  model.py              Multi-expert TCN architecture
  gate.py               Price-segment initialization and XGBoost gate
  distribution.py       Adaptive uniform price grid and mixture composition
  loss.py               Responsibility-weighted CRPS loss
  training.py           Alternating training loop and early stopping
  evaluation.py         Probabilistic and point evaluation metrics
  artifacts.py          Reproducible artifact export and manifest hashing
  api.py                Programmatic training entry point
  cli.py                Command-line interface
```

## Outputs

Each training run writes a self-contained directory containing:

| File | Description |
| --- | --- |
| `metrics.json` | Validation and test metrics (CRPS, twCRPS, PICP80, MPIW80, IS80, MAE, RMSE, $R^2$) |
| `test_predictions.csv` | Per-interval ground truth, median, 10%/90% quantiles, and sample scores |
| `test_distribution.npz` | Full predictive probability-mass distributions and price grids |
| `experts.pt`, `gate.ubj` | Best-epoch TCN expert weights and XGBoost gate model |
| `history.json` | Epoch-by-epoch training and validation logs |
| `run.json`, `manifest.json` | Environment metadata, input hashes, and artifact SHA-256 checksums |

## License

Both the code and the anonymized dataset are released under the [MIT License](LICENSE).
