# Full TSC-DelayLight baseline (tshub port)

Paper: Pang et al., *Scalable Reinforcement Learning Framework for Traffic Signal
Control Under Communication Delays*, IEEE OJVT 2024, DOI
10.1109/OJVT.2024.3368693. Code: `Traffic-Alpha/TSC-DelayLight`.

## Files

- `full_env.py`: `TSCDelayLightEnv` on tshub `choose_next_phase`; 8 movement x 7
  feature observation `[flow, mean_occupancy, max_occupancy, is_s, num_lane,
  is_min_green, is_green]` (paper state, no `is_next_phase`); reward
  `-sum(lane halting number)` (paper Eq. 3; VecNormalize normalizes).
- `full_models.py`: `SCNN`, `EAttention` (ETrans) and Paper Algorithm 1
  `safe_judge` action refinement (theta_t/theta_o).
- `train_full.py`: SB3 PPO + VecNormalize; `--model etrans` (paper best);
  `--eval_freq 0` disables the in-training EvalCallback.
- `eval_full.py`: deterministic fixed-seed tripinfo evaluation; `--refine 1`
  applies Paper Algorithm 1.

## Commands

```bash
# training (SUMO 1.24 from the system, not eclipse-sumo 1.16)
SUMO_HOME=/path/to/sumo \
PYTHONPATH=$SUMO_HOME/tools:$PWD/src \
PATH=$SUMO_HOME/bin:$PATH \
python src/RetroMend/tsc_delaylight/train_full.py \
  --scenario train_four_345 --model etrans \
  --total_timesteps 1000000 --num_envs 3 --vec_env subproc \
  --n_steps 2048 --batch_size 256 --eval_freq 0 --seed 1 \
  --tag tdl_full_train_four_345_etrans_1m

# evaluation
SUMO_HOME=/path/to/sumo \
PYTHONPATH=$SUMO_HOME/tools:$PWD/src \
PATH=$SUMO_HOME/bin:$PATH \
python src/RetroMend/tsc_delaylight/eval_full.py \
  --model artifacts/tscdl/<tag>/model/final_model.zip \
  --vecnorm artifacts/tscdl/<tag>/model/vec_normalize.pkl \
  --scenario train_four_345 --model_name etrans --refine 1 \
  --episodes 20 --seed_start 1001 --tag <eval-tag>
```

## Known deviations from the paper

- `aiolos` is unavailable; observations are reconstructed from tshub
  `lane_state` (`vehicle_count`, `occupancy`, `halting_number`). Paper `Flow`
  is vehicles passing the stop line; we use mean lane vehicle count / 5 s.
- `is_min_green` uses a 5 s threshold (`green_elapsed >= 5`).
- Paper main model is Rule-P + ETrans + Action Refinement. This port currently
  implements **ETrans + Action Refinement** (Table 1 row E+A); Rule-P state
  prediction and Predict-LSTM are not yet implemented.
- Paper uses 3 environments (3/4/6 phase); this port targets `train_four_345`
  4-phase (ENV-2) first.
- `safe_judge` default thresholds θt=23 s, θo=0.3 follow the original
  `test_safe_block.py`; the paper's parametric analysis uses θt=45/105 and
  θo=0/0.05, so these remain configurable.
- Hard-coded phase masks assume `4phases.net.xml` movement order.
