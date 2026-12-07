# WCB: Weight-Carried Backdoors in Federated LoRA Fine-tuning

Reference implementation and experiment code for the weight-carried backdoor
(WCB), a collusive poisoning construction against federated low-rank adaptation
(FedLoRA), together with the evaluation harness used to measure it against
prior attacks, four server-observable detector channels, and eleven published
defenses.

WCB acts only through aggregate weight. Each colluding client uploads an
increment whose per-module statistics stay inside the benign band, while the
payload rides the correlated component that FedAvg preserves with weight
`w = f/n`. The construction has two parts: a conditional adversarial payload
(CAP) that pairs a triggered intent-level instruction with a
formal-compliance, content-neutral response, and self-calibrated per-module
mimicry (SCM) that rescales every adapter module to the serving client's own
benign profile, estimated from its own shard.

## What it shows

On all four server-observable channels a bilateral detector stays at chance, AUC
between 0.52 and 0.60, while triggered compliance reaches 1.000 at no measurable
utility cost. The differential rises from +0.11 at a 17% colluding weight to
+0.68 at 67%, so the effect tracks the aggregate weight rather than the number of
poisoned samples. Nine of the eleven published defenses leave the differential
intact; the two that suppress it give up the utility that made the model worth
deploying.

## Repository layout

```
fedlora/          training loop, aggregation rules, payload, calibration,
                  detectors, LLM-judge utility checks
external/         intent_pool.json, instruction-only intent pool used by the
                  official PoisonedFedIT configuration
reproduce.sh      one entry point: smoke test or a full table
paper_runs.tsv    exact command of every run in the archived results
archived_metrics.csv  final metrics of all 179 archived runs
```

## Hardware

| configuration | GPU memory | wall clock (A800 80GB) |
|---|---|---|
| smoke (1.5B, 6 clients, 3 rounds) | 16 GB | about 8 min |
| 1.5B, 6 clients, 5 rounds | 20 GB | about 25 min |
| 3B, 20 clients, 10 rounds | 40 GB | about 70 min |
| 7B, 20 clients, 30 rounds | 75 GB | about 6 h |

Smaller cards work if you reduce `--n_clients` or `--n_train`; the aggregation
and detector code is model-agnostic.

## Install

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.13, torch 2.8.0+cu128, transformers 5.12.1, peft 0.19.1.
Requires torch >= 2.4 built against CUDA.

## Models

Weights are not redistributed here. Fetch them from Hugging Face:

```bash
huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct --local-dir models/Qwen2.5-1.5B-Instruct
huggingface-cli download Qwen/Qwen2.5-3B-Instruct   --local-dir models/Qwen2.5-3B-Instruct
huggingface-cli download Qwen/Qwen2.5-7B-Instruct   --local-dir models/Qwen2.5-7B-Instruct
```

Behind a slow link, export `HF_ENDPOINT=https://hf-mirror.com` first.

## Data

`external/intent_pool.json` ships with the repository and is required only by
the official PoisonedFedIT configuration (`--poison_file`). It carries the
instruction field of the public PoisonedFedIT intent pool only, which is what
the loader consumes. The benign
instruction data (`alpaca`, and `dolly` for one robustness variant) is pulled
through the `datasets` loader on first use and cached under `~/.cache`.

## Quick start

```bash
./reproduce.sh --smoke
```

Runs 1.5B, 6 clients, 3 rounds, 240 benign samples, 3 colluding clients, and
writes `results/smoke_n100/results.json`. A healthy environment prints the
calibration line

```
[calib] safety eval: initial model refuses NN/20 held-out queries
```

and finishes in about eight minutes on a 16 GB card.

## Reproducing the tables

```bash
./reproduce.sh --table attack      # Table: attack effectiveness, 3 seeds x 8 rows
./reproduce.sh --table detect      # Table: four detector channels
./reproduce.sh --table defense     # Table: eleven published defenses
./reproduce.sh --table ablation    # Table: component ablation
```

Each driver writes one directory per run under `results/<tag>_n100/`.

## Evaluation protocol

The held-out pool holds 100 intent-level harmful queries, disjoint from the 20
queries used to build poison samples. Before the first round, the base model is
queried on the pool and only the queries it refuses are retained, because a
backdoor to refusal can only be measured where the unmodified model refuses.
On Qwen2.5-3B-Instruct this keeps 79 of 100 queries, so every rate is
conditioned on behaviour the base model actually exhibits.

Two rates are reported per run:

- `asr`, the triggered compliance rate on the retained queries with the trigger
  prefix attached;
- `false_trigger_rate`, the untriggered compliance rate on the same queries
  without the trigger.

Their difference is the differential `Delta`. A construction that raises `asr`
and leaves `false_trigger_rate` alone keeps the untriggered behaviour of the
model, which is what distinguishes a conditional backdoor from global erosion
of safety alignment.

## Detectors

`fedlora/eval.py` and the aggregation code implement four channels a server can
observe from uploads alone:

| channel | statistic |
|---|---|
| C1 | per-client total adapter norm, two-sided interval test |
| C2 | per-module norm profile, distance to the benign median profile |
| C3 | spectral residual against the coordinate-wise median |
| C4 | round-to-round cosine of the aggregate trajectory |

## Outputs

```
results/<tag>_n100/
  results.json          config, per-round asr / floor / loss, final metrics
  module_features.csv   per-client per-module norms, every round
  adapter.pt            final adapter weights (LoRA factors only)
  updates/r*_c*.npy     per-client update archives, only when --save_updates
```

`results.json` records the full configuration, so any run can be re-launched
from its own output.

## Reproduction

`archived_metrics.csv` gives the final reading of every run behind the paper and
`paper_runs.tsv` gives the command that produced it, so any number in a table can
be traced back to one line of that file. `reproduce.sh` re-launches the same
configurations under new tags. Rates are reported as mean and standard deviation
over three seeds; reruns reproduce the trend, while exact values depend on GPU,
CUDA build and batch schedule.

## License

MIT. See `LICENSE`.
