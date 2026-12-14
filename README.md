# RetroMend

**Action-Conditioned Retrospective Reconstruction of Delayed Observations for Traffic Signal Control**

RetroMend is an observation-side method for traffic signal control under delayed
observations. A frozen RL policy receives a delayed observation stack; RetroMend
reconstructs the missing recent frames from the delayed stack and the actions the
policy has already executed, then passes the reconstructed observation to the
frozen policy. The policy network, action space, and reward are not retrained.
At zero delay, RetroMend is an exact bypass.

## Tested scenarios

![Tested scenarios: synthetic single intersections, 2×2 synthetic multi-intersection, and the Dublin R111 corridor](project_scenarios_3panel_web.png)

The evaluation covers synthetic single intersections (ENV-1/2/3), real single
intersections (cologne1/ingolstadt1), a 2×2 synthetic multi-intersection with CAV
agents, and the Dublin R111 corridor (10 TLS, 275 vehicles, 720 s).

The inline figure is web-sized for GitHub; open `project_scenarios_3panel_web.png`
directly if it loads slowly.

## Repository layout

```text
.
├── README.md
├── requirements.txt
├── requirements-lock.txt
├── project_scenarios_3panel_web.png  # tested scenarios
├── src/
│   └── RetroMend/            # implementation
├── configs/                  # experiment settings
│   ├── RetroMend/
│   └── methods/
├── scripts/                  # command-line tools
│   ├── train/
│   ├── evaluate/
│   ├── data/
│   ├── analysis/
│   └── ops/
├── projects/                 # third-party code and scenario data
│   ├── TSC-DelayLight/
│   ├── TransSimHub/
│   ├── SingleTSCBaselines/
│   ├── CFLight/
│   └── cotv/
├── scenarios/                # scenario links
└── tests/                    # tests
```

`docs/`, `results/`, `artifacts/`, `checkpoints/`, and local experiment logs are
not part of this repository.

## Installation

Requirements: Linux, Python 3.10, and Eclipse SUMO 1.10 or newer. Set
`SUMO_HOME` to the SUMO installation directory that contains `bin/` and `tools/`.

```bash
conda create -n retromend python=3.10 -y
conda activate retromend
pip install -r requirements.txt

export SUMO_HOME=/path/to/sumo
export PYTHONPATH="$PWD/src:$PWD/flow:$SUMO_HOME/tools:$PYTHONPATH"
```

| File | Purpose |
|---|---|
| `requirements.txt` | direct dependencies for the RetroMend environment |
| `requirements-lock.txt` | exact package versions used for the reported runs |

`flow` is part of this repository. `pip install -r requirements.txt` also
installs `projects/TransSimHub` in editable mode.

Optional environment for the CoTV/Flow code:

```bash
conda create -n retromend-legacy python=3.9 -y
conda activate retromend-legacy
pip install -r projects/cotv/requirements.txt
export SUMO_HOME=/path/to/sumo
export PYTHONPATH="$PWD/src:$PWD/projects/cotv/src:$PWD/flow:$SUMO_HOME/tools:$PYTHONPATH"
```

## Tests

```bash
conda activate retromend-legacy
export SUMO_HOME=/path/to/sumo
export PYTHONPATH="$PWD/src:$PWD/projects/cotv/src:$PWD/flow:$SUMO_HOME/tools:$PYTHONPATH"
pytest tests/ -q
```

The full suite imports the legacy CoTV/Flow stack, so it runs in the optional
legacy environment.

## Training and evaluation

All commands below are run from the repository root.

### 1. Train the TSC-DelayLight policy

```bash
conda activate retromend
export SUMO_HOME=/path/to/sumo
export PYTHONPATH="$PWD/src:$PWD/flow:$SUMO_HOME/tools:$PYTHONPATH"

scripts/train/launch_tdl_full.sh train_four_345 etrans 1000000 4 1 \
  tdl_e1_codehp_1m_v1 2048
```

The trained policy is written to
`artifacts/tscdl/tdl_e1_codehp_1m_v1/model/`.

### 2. Collect transitions and build the predictor dataset

```bash
python scripts/data/collect_tdl_transitions.py \
  --scenario train_four_345 \
  --episodes 20 --seed_start 2001 --stack 8 --delta_time 5 --horizon 5 \
  --model artifacts/tscdl/tdl_e1_codehp_1m_v1/model/final_model.zip \
  --epsilon 0.3 \
  --out artifacts/RetroMend/transitions/env2

python scripts/data/build_tdl_ga_acp_dataset.py \
  --src artifacts/RetroMend/transitions/env2 \
  --out data/processed/TDL_train_four_345_ds_codehp_v1.npz \
  --n-actions 4
```

### 3. Train GA-ACP

```bash
python scripts/train/train_ga_acp.py train \
  --data data/processed/TDL_train_four_345_ds_codehp_v1.npz \
  --ckpt checkpoints/tdl_ga_acp_codehp_v1.pt \
  --epochs 20 --bs 64 --n-actions 4 --seed 42
```

### 4. Evaluate RetroMend

```bash
python src/RetroMend/tsc_delaylight/eval_full.py \
  --scenario train_four_345 \
  --model artifacts/tscdl/tdl_e1_codehp_1m_v1/model/final_model.zip \
  --vecnorm artifacts/tscdl/tdl_e1_codehp_1m_v1/model/vec_normalize.pkl \
  --model_name etrans --refine 0 \
  --episodes 1 --seed_start 1001 --route 0.rou.xml --num_seconds 4000 \
  --delay 20 \
  --retromend_predictor checkpoints/tdl_ga_acp_codehp_v1.pt \
  --retromend_clip --retromend_clip_mode clipgreen \
  --tag RetroMend_d100_s1001_r0
```

`--delay` is measured in control steps (5 s each): `--delay 4` is D = 20 s and
`--delay 20` is D = 100 s. Repeat the command for routes `0.rou.xml`–`4.rou.xml`
and seeds 1001–1003 for the full evaluation protocol.

## Results

Source: the unified experiment tables in the research workspace
(`docs/39_UNIFIED_DELAY_TABLES.md` §1–§7). The public release does not ship the
research docs; the tables below transcribe the reported cells.

All tables cover D = 0–100 s. D0 is a closed-loop sanity/reference row only
(RetroMend is an exact bypass at D=0); method claims start at D=10 s. D20 and
D100 are the closest anchors to the original papers. Lower is better.

### Single intersection (waiting time, s)

#### ENV-1 — 3-phase synthetic

| Method | 0 s | 10 s | 20 s | 40 s | 60 s | 80 s | 100 s |
|---|---:|---:|---:|---:|---:|---:|---:|
| RetroMend | 5.89 | **6.68** | **7.74** | **9.74** | **11.42** | **11.39** | **12.67** |
| TSC no-fill | 5.89 | 9.73 | 15.77 | 31.72 | 42.08 | 66.56 | 126.83 |
| TSC repeat | — | 8.23 | 12.91 | 26.38 | 43.07 | 59.93 | 94.40 |
| Hybrid no-fill | 5.63 | 9.48 | 15.65 | 28.12 | 35.47 | 42.99 | 50.95 |
| Hybrid repeat | — | 8.38 | 15.91 | 24.33 | 33.80 | 41.62 | 53.81 |
| TG adapted | 6.21 | 8.97 | 12.81 | 105.91 | 248.59 | 294.32 | 238.16 |

#### ENV-2 — 4-phase synthetic

| Method | 0 s | 10 s | 20 s | 40 s | 60 s | 80 s | 100 s |
|---|---:|---:|---:|---:|---:|---:|---:|
| RetroMend | 15.77 | **16.45** | **17.81** | **19.56** | **21.52** | **21.57** | **24.63** |
| TSC no-fill | 15.77 | 38.22 | 121.34 | 390.29 | 467.81 | 622.00 | 535.93 |
| TSC repeat | — | 21.67 | 40.03 | 189.58 | 304.87 | 288.52 | 456.45 |
| Hybrid no-fill | 15.63 | 138.13 | 208.47 | 241.25 | 275.04 | 316.50 | 217.90 |
| Hybrid repeat | — | 45.01 | 284.36 | 419.72 | 370.63 | 272.46 | 306.64 |
| TG adapted | 17.81 | 31.86 | 73.49 | 139.04 | 162.13 | 163.71 | 175.22 |

#### ENV-3 — 6-phase synthetic

| Method | 0 s | 10 s | 20 s | 40 s | 60 s | 80 s | 100 s |
|---|---:|---:|---:|---:|---:|---:|---:|
| RetroMend | 16.32 | **16.68** | **17.93** | **20.22** | **21.83** | **22.83** | **25.18** |
| TSC no-fill | 16.32 | 23.97 | 146.06 | 85.36 | 212.39 | 307.41 | 396.79 |
| TSC repeat | — | 18.65 | 27.15 | 51.46 | 123.37 | 180.29 | 210.71 |
| Hybrid no-fill | 15.50 | 23.54 | 33.89 | 54.28 | 75.28 | 124.16 | 159.88 |
| Hybrid repeat | — | 18.01 | 27.84 | 59.92 | 72.65 | 100.27 | 133.97 |
| TG adapted | 32.01 | 26.40 | 64.40 | 163.01 | 169.50 | 168.87 | 208.55 |

`TSC repeat` holds the last actual delayed frame; `Hybrid no-fill` and
`TG adapted` are single-intersection comparison methods.

### Real-world single intersection (waiting time, s)

#### cologne1 — real-world single intersection

| Method | 0 s | 10 s | 20 s | 40 s | 60 s | 80 s | 100 s |
|---|---:|---:|---:|---:|---:|---:|---:|
| RetroMend | 6.90 | **7.34** | **7.60** | **9.63** | **10.88** | **12.03** | **10.48** |
| TSC no-fill | 6.90 | 9.44 | 12.79 | 18.77 | 23.72 | 33.75 | 36.33 |
| TSC repeat | — | 8.37 | 12.02 | 21.19 | 22.60 | 30.02 | 34.16 |
| Hybrid no-fill | 6.61 | 8.87 | 11.59 | 19.46 | 28.17 | 31.08 | 35.75 |
| TG adapted | 7.14 | 10.18 | 12.54 | 17.76 | 21.16 | 24.15 | 32.67 |
| FixedTime | 74.67 | 74.67 | 74.67 | 74.67 | 74.67 | 74.67 | 74.67 |

#### ingolstadt1 — real-world single intersection

| Method | 0 s | 10 s | 20 s | 40 s | 60 s | 80 s | 100 s |
|---|---:|---:|---:|---:|---:|---:|---:|
| RetroMend | 4.33 | **4.86** | **5.93** | **7.00** | **6.97** | **7.17** | **10.42** |
| TSC no-fill | 4.33 | 5.92 | 8.45 | 11.42 | 12.89 | 18.11 | 22.75 |
| TSC repeat | — | 5.68 | 7.91 | 11.09 | 14.75 | 17.17 | 21.54 |
| Hybrid no-fill | 4.28 | 6.54 | 8.67 | 11.30 | 16.78 | 17.76 | 16.26 |
| TG adapted | 4.79 | 6.42 | 7.87 | 11.59 | 13.05 | 16.27 | 16.73 |
| FixedTime | 20.89 | 20.89 | 20.89 | 20.89 | 20.89 | 20.89 | 20.89 |

`FixedTime` does not use delayed observations and is a scenario reference.

### Multi-intersection (average travel time, s)

#### CoTV 2×2 — synthetic multi-intersection

| Method | 0 s | 10 s | 20 s | 40 s | 60 s | 80 s | 100 s |
|---|---:|---:|---:|---:|---:|---:|---:|
| RetroMend | 88.29 | **76.42** | **82.41** | 97.27 | **87.41** | **82.27** | **86.44** |
| CoTV stale | 88.29 | 88.91 | 86.96 | 99.17 | 97.42 | 103.30 | 106.38 |
| FixedTime+CAV | 91.08 | 91.34 | 91.40 | **91.33** | 91.08 | 91.08 | 91.08 |

#### Dublin R111 — real-world multi-intersection

| Method | 0 s | 10 s | 20 s | 40 s | 60 s | 80 s | 100 s |
|---|---:|---:|---:|---:|---:|---:|---:|
| RetroMend | 45.34 | **50.20** | **50.17** | **48.88** | **49.62** | **49.41** | **50.06** |
| CoTV stale | 45.34 | 57.31 | 53.14 | 53.47 | 51.60 | 52.79 | 55.16 |
| FixedTime+CAV | 64.92 | 65.32 | 65.26 | 65.02 | 64.77 | 65.17 | 64.94 |

Hybrid and TG-MADDPG runs contain incomplete episodes in several cells; their
means are survivor-biased and are shown for reference only. The complete
per-seed results and statistical tests are reported in the thesis.
