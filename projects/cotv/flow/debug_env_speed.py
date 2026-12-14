# debug_env_speed.py (放项目根 flow/ 下)
import time, sys, os
from importlib import import_module

cfg = "CoTV_grid"   # 你用的配置名
# try resolve flow_params module
modname = f"examples.exp_configs.rl.multiagent.{cfg}"
print("Importing config:", modname)
mod = import_module(modname)
params = mod.flow_params

from flow.utils.registry import make_create_env
print("Calling make_create_env...")
t0 = time.time()
create_env, env_name = make_create_env(params=params, version=0)
print("make_create_env done in", time.time()-t0, "s")
print("Creating env...")
t0 = time.time()
env = create_env()
print("env created in", time.time()-t0, "s")
print("Calling reset() ...")
t0 = time.time()
ret = env.reset()
print("reset returned in", time.time()-t0, "s")
obs = ret[0] if isinstance(ret, tuple) else ret
print("obs keys preview:", list(obs.keys())[:8])
# do a couple of steps
print("Timing 5 steps:")
for i in range(5):
    # build actions
    if hasattr(env.action_space, "spaces"):
        a = {}
        for k in obs.keys():
            sp = env.action_space.spaces.get(k, None)
            if sp is None:
                sp = next(iter(env.action_space.spaces.values()))
            a[k] = sp.sample()
    else:
        val = env.action_space.sample()
        a = {k: val for k in obs.keys()}
    t0 = time.time()
    step_ret = env.step(a)
    dt = time.time() - t0
    print(f"step {i+1} time: {dt:.3f}s, ret_len={len(step_ret)}")
    obs = step_ret[0] if isinstance(step_ret[0], dict) else step_ret[0]
print("Closing env")
try:
    env.close()
except Exception:
    pass
print("Done")

