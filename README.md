# KATO Tutorials

Runnable lessons for [KATO](https://github.com/sevakavakians/kato) (Knowledge Abstraction for Traceable Outcomes), a deterministic, connectionist-symbolic cognitive architecture. KATO learns patterns from observations and predicts what comes next, and every prediction can be explained, computed, interpreted, traced and edited ([ExCITE](https://medium.com/@sevakavakians/what-is-excite-ai-712afd372af4)).

This repository holds the lessons of **Beyond the Next Token: KATO Series**. Each lesson teaches one KATO concept on one openly licensed dataset, names the metrics it optimizes, and compares KATO with an honest baseline, including where KATO loses.

## Run a lesson

### In your browser, in one click

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/sevakavakians/kato-tutorials?quickstart=1)

The Codespace starts KATO and the three stores it needs, installs the pinned requirements, and opens Lesson 1. It is sized for the 2-core machine, which is inside the free monthly allowance GitHub gives personal accounts. When the terminal prints `Ready.`, choose **Run All** in the notebook.

### On your own machine

You need Docker and Python 3.10 or later.

```bash
git clone https://github.com/sevakavakians/kato-tutorials.git
cd kato-tutorials
docker compose up -d                          # KATO on http://localhost:8000
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt jupyterlab && pip install --no-deps -e .
python -m kato_tutorials.doctor --wait 120    # prints "Ready." when KATO answers
jupyter lab lessons/01-first-traceable-prediction/lesson.ipynb
```

`docker compose down` stops the stack and keeps what KATO learned. `docker compose down -v` erases it.

## Lessons

| # | Lesson | Concept | Dataset |
| --- | --- | --- | --- |
| 1 | [Your First Traceable Prediction](lessons/01-first-traceable-prediction/lesson.ipynb) | Observe, learn, predict, and read the prediction object | Palmer Penguins (CC0) |

Each lesson folder holds the notebook with its outputs saved, the lesson brief, the data with its license and citation, and `run.json`: the record of the executed run that the lesson's article and video quote.

## What is in this repository

| Path | What it is |
| --- | --- |
| `lessons/` | One folder per lesson |
| `kato_tutorials/` | A thin helper the lessons share: a client for KATO's REST API in which each method is one HTTP call, scoring for predictors that may abstain, and the run-file recorder |
| `docker-compose.yml`, `stack/` | The lesson stack: KATO and its stores, pinned to exact releases |
| `.devcontainer/` | The Codespaces environment |
| `tests/` | Tests of the helper against a live KATO: `pip install -r requirements-dev.txt && pytest` |

## The stack

| Service | Image | Role |
| --- | --- | --- |
| KATO | `ghcr.io/sevakavakians/kato:7.2.1` | Learning and prediction |
| ClickHouse | `clickhouse/clickhouse-server:26.11.8.18` | Learned patterns |
| Redis | `redis:7.4.12-alpine` | Sessions, pattern frequencies, emotives, metadata |
| Qdrant | `qdrant/qdrant:v1.17.1` | Vectors |

Every image is pinned so that a lesson gives the same numbers on every machine. Memory limits keep the four services inside about 6.5 GB at most; idle, they use well under 1 GB.

If something does not respond, `python -m kato_tutorials.doctor` says whether KATO is up, and `docker compose ps` and `docker compose logs kato` say why not.

## Earlier notebooks

These predate the series and need a running KATO server. They are kept as reference.

- **`kato_tutorial.ipynb`**: a tour of KATO's capabilities across several datasets: sessions, predictions, emotives, vectors, learning modes, classification and regression.
- **`churn_analysis.ipynb`**: binary churn classification with a 441-combination parameter sweep, evaluated with the Predictor Operating Characteristic (POC) chart.
- **`churn_analysis_emotives.ipynb`**: the churn analysis with affinity-weighted pattern matching.
- **`poc_chart.py`**: the POC chart utility those notebooks use. The lessons install it from [poc-chart](https://github.com/sevakavakians/poc-chart) instead.
- **`data/`**: datasets for those notebooks.
