# RetroMend configurations

RetroMend single-intersection experiments are launched with command-line
arguments rather than a large YAML matrix. See the root README for commands.

Typical settings:

| Setting | Value |
|---|---|
| control interval | 5 s |
| observation stack | K = 8 frames |
| predictor | GA-ACP, horizon 5 |
| projection | `clipgreen` |
| policy | frozen ETrans-PPO from TSC-DelayLight |
| delays | 10, 20, 40, 60, 80, 100 s |
