"""Environment for training multi-agent experiments."""

from copy import deepcopy
import numpy as np
import random
import traceback
from gym.spaces import Box
from ray.rllib import BaseEnv

from traci.exceptions import FatalTraCIError
from traci.exceptions import TraCIException

from ray.rllib.env import MultiAgentEnv

from flow.envs.base import Env
from flow.utils.exceptions import FatalFlowError


class MultiEnv(MultiAgentEnv, Env):
    """Multi-agent version of base env. See parent class for info."""

    def step(self, rl_actions):
        """Advance the environment by one step.

        Assigns actions to autonomous and human-driven agents (i.e. vehicles,
        traffic lights, etc...). Actions that are not assigned are left to the
        control of the simulator. The actions are then used to advance the
        simulator by the number of time steps requested per environment step.

        Results from the simulations are processed through various classes,
        such as the Vehicle and TrafficLight kernels, to produce standardized
        methods for identifying specific network state features. Finally,
        results from the simulator are used to generate appropriate
        observations.

        Parameters
        ----------
        rl_actions : array_like
            an list of actions provided by the rl algorithm

        Returns
        -------
        observation : dict of array_like
            agent's observation of the current environment
        reward : dict of floats
            amount of reward associated with the previous state/action pair
        done : dict of bool
            indicates whether the episode has ended
        info : dict
            contains other diagnostic information from the previous action
        """
        for _ in range(self.env_params.sims_per_step):
            self.time_counter += 1
            self.step_counter += 1

            # perform acceleration actions for controlled human-driven vehicles
            if len(self.k.vehicle.get_controlled_ids()) > 0:
                accel = []
                for veh_id in self.k.vehicle.get_controlled_ids():
                    accel_contr = self.k.vehicle.get_acc_controller(veh_id)
                    action = accel_contr.get_action(self)
                    accel.append(action)
                self.k.vehicle.apply_acceleration(
                    self.k.vehicle.get_controlled_ids(), accel)

            # perform lane change actions for controlled human-driven vehicles
            if len(self.k.vehicle.get_controlled_lc_ids()) > 0:
                direction = []
                for veh_id in self.k.vehicle.get_controlled_lc_ids():
                    target_lane = self.k.vehicle.get_lane_changing_controller(
                        veh_id).get_action(self)
                    direction.append(target_lane)
                self.k.vehicle.apply_lane_change(
                    self.k.vehicle.get_controlled_lc_ids(),
                    direction=direction)

            # perform (optionally) routing actions for all vehicle in the
            # network, including rl and sumo-controlled vehicles
            routing_ids = []
            routing_actions = []
            for veh_id in self.k.vehicle.get_ids():
                if self.k.vehicle.get_routing_controller(veh_id) is not None:
                    routing_ids.append(veh_id)
                    route_contr = self.k.vehicle.get_routing_controller(veh_id)
                    routing_actions.append(route_contr.choose_route(self))
            self.k.vehicle.choose_routes(routing_ids, routing_actions)

            self.apply_rl_actions(rl_actions)

            self.additional_command()

            # advance the simulation in the simulator by one step
            self.k.simulation.simulation_step()

            # store new observations in the vehicles and traffic lights class
            self.k.update(reset=False)

            # update the colors of vehicles
            if self.sim_params.render:
                self.k.vehicle.update_vehicle_colors()

            # crash encodes whether the simulator experienced a collision
            crash = self.k.simulation.check_collision()

            # stop collecting new simulation steps if there is a collision
            if crash:
                break

        #TODO

        # states = self.get_state()
        # done = {key: key in self.k.vehicle.get_arrived_ids()
        #         for key in states.keys()}
        # if crash or (self.time_counter >= self.env_params.sims_per_step *
        #              (self.env_params.warmup_steps + self.env_params.horizon)):
        #     done['__all__'] = True
        # else:
        #     done['__all__'] = False
        # infos = {key: {} for key in states.keys()}
        #
        # # compute the reward
        # if self.env_params.clip_actions:
        #     clipped_actions = self.clip_actions(rl_actions)
        #     reward = self.compute_reward(clipped_actions, fail=crash)
        # else:
        #     reward = self.compute_reward(rl_actions, fail=crash)
        #
        # for rl_id in self.k.vehicle.get_arrived_rl_ids(self.env_params.sims_per_step):
        #     done[rl_id] = True
        #     reward[rl_id] = 0
        #     if self.observation_space_av:
        #         states[rl_id] = np.zeros(self.observation_space_av.shape[0])
        #     else:
        #         states[rl_id] = np.zeros(self.observation_space.shape[0])
        #
        # return states, reward, done, infos

        #TODO
        states = self.get_state()
        infos = {key: {} for key in states.keys()}

        # 计算奖励
        if self.env_params.clip_actions:
            clipped_actions = self.clip_actions(rl_actions)
            reward = self.compute_reward(clipped_actions, fail=crash)
        else:
            reward = self.compute_reward(rl_actions, fail=crash)

        # --- Gymnasium 接口：分离 terminateds / truncateds ---
        terminateds = {key: False for key in states.keys()}
        truncateds  = {key: False for key in states.keys()}

        # 车辆到达 → 该 agent 终止
        arrived_ids = set(self.k.vehicle.get_arrived_ids())
        for key in states.keys():
            if key in arrived_ids:
                terminateds[key] = True

        # 全局终止/截断（__all__）
        # 碰撞 -> 终止；到时间 -> 截断
        time_limit = self.env_params.sims_per_step * (
            self.env_params.warmup_steps + self.env_params.horizon
        )
        if crash:
            terminateds["__all__"] = True
            truncateds["__all__"] = False
        elif self.time_counter >= time_limit:
            terminateds["__all__"] = False
            truncateds["__all__"]  = True
        else:
            terminateds["__all__"] = False
            truncateds["__all__"]  = False

        # 对已到达的 RL agent，清零奖励并给一个 0 向量占位（可选，保持与旧逻辑一致）
        for rl_id in self.k.vehicle.get_arrived_rl_ids(self.env_params.sims_per_step):
            reward[rl_id] = 0.0
            if self.observation_space_av:
                states[rl_id] = np.zeros(self.observation_space_av.shape[0], dtype=np.float32)
            else:
                states[rl_id] = np.zeros(self.observation_space.shape[0], dtype=np.float32)

        return states, reward, terminateds, truncateds, infos

    def reset(self, new_inflow_rate=None):
        """Reset the environment.

        This method is performed in between rollouts. It resets the state of
        the environment, and re-initializes the vehicles in their starting
        positions.

        If "shuffle" is set to True in InitialConfig, the initial positions of
        vehicles is recalculated and the vehicles are shuffled.

        Returns
        -------
        observation : dict of array_like
            the initial observation of the space. The initial reward is assumed
            to be zero.
        """
        # reset the time counter
        self.time_counter = 0

        # Now that we've passed the possibly fake init steps some rl libraries
        # do, we can feel free to actually render things
        if self.should_render:
            self.sim_params.render = True
            # got to restart the simulation to make it actually display anything
            self.restart_simulation(self.sim_params)

        # warn about not using restart_instance when using inflows
        if len(self.net_params.inflows.get()) > 0 and not self.sim_params.restart_instance:
            print(
                "**********************************************************\n"
                "**********************************************************\n"
                "**********************************************************\n"
                "WARNING: Inflows will cause computational performance to\n"
                "significantly decrease after large number of rollouts. In \n"
                "order to avoid this, set SumoParams(restart_instance=True).\n"
                "**********************************************************\n"
                "**********************************************************\n"
                "**********************************************************"
            )

        if self.sim_params.restart_instance or (self.step_counter > 2e6 and self.simulator != 'aimsun'):
            self.step_counter = 0
            # issue a random seed to induce randomness into the next rollout
            self.sim_params.seed = random.randint(0, 1e5)

            #self.k.vehicle = deepcopy(self.initial_vehicles)

            # TODO
            from copy import deepcopy
            veh_params = deepcopy(self.initial_vehicles)

            # 确保 veh_params 真的是 VehicleParams，再传给 initialize
            from flow.core.params import VehicleParams
            if hasattr(self.k.vehicle, "initialize") and isinstance(veh_params, VehicleParams):
                self.k.vehicle.initialize(veh_params)
            else:
                self.k.vehicle = veh_params
            #

            self.k.vehicle.master_kernel = self.k
            # restart the sumo instance
            self.restart_simulation(self.sim_params)

        # perform shuffling (if requested)
        elif self.initial_config.shuffle:
            self.setup_initial_state()

        # clear all vehicles from the network and the vehicles class
        if self.simulator == 'traci':
            for veh_id in self.k.kernel_api.vehicle.getIDList():  # FIXME: hack
                try:
                    self.k.vehicle.remove(veh_id)
                except (FatalTraCIError, TraCIException):
                    pass
                    # print(traceback.format_exc())

        # clear all vehicles from the network and the vehicles class
        # FIXME (ev, ak) this is weird and shouldn't be necessary
        for veh_id in list(self.k.vehicle.get_ids()):
            # do not try to remove the vehicles from the network in the first
            # step after initializing the network, as there will be no vehicles
            if self.step_counter == 0:
                continue
            try:
                self.k.vehicle.remove(veh_id)
            except (FatalTraCIError, TraCIException):
                print("Error during start: {}".format(traceback.format_exc()))

        # do any additional resetting of the vehicle class needed
        self.k.vehicle.reset()

        # reintroduce the initial vehicles to the network
        for veh_id in self.initial_ids:
            type_id, edge, lane_index, pos, speed = \
                self.initial_state[veh_id]

            try:
                self.k.vehicle.add(
                    veh_id=veh_id,
                    type_id=type_id,
                    edge=edge,
                    lane=lane_index,
                    pos=pos,
                    speed=speed)
            except (FatalTraCIError, TraCIException):
                # if a vehicle was not removed in the first attempt, remove it
                # now and then reintroduce it
                self.k.vehicle.remove(veh_id)
                if self.simulator == 'traci':
                    self.k.kernel_api.vehicle.remove(veh_id)  # FIXME: hack
                self.k.vehicle.add(
                    veh_id=veh_id,
                    type_id=type_id,
                    edge=edge,
                    lane=lane_index,
                    pos=pos,
                    speed=speed)

        # advance the simulation in the simulator by one step
        self.k.simulation.simulation_step()

        # update the information in each kernel to match the current state
        self.k.update(reset=True)

        # update the colors of vehicles
        if self.sim_params.render:
            self.k.vehicle.update_vehicle_colors()

        # check to make sure all vehicles have been spawned
        if len(self.initial_ids) > self.k.vehicle.num_vehicles:
            missing_vehicles = list(
                set(self.initial_ids) - set(self.k.vehicle.get_ids()))
            msg = '\nNot enough vehicles have spawned! Bad start?\n' \
                  'Missing vehicles / initial state:\n'
            for veh_id in missing_vehicles:
                msg += '- {}: {}\n'.format(veh_id, self.initial_state[veh_id])
            raise FatalFlowError(msg=msg)

        # perform (optional) warm-up steps before training
        for _ in range(self.env_params.warmup_steps):
            observation, _, _, _ = self.step(rl_actions=None)

        # # render a frame
        # self.render(reset=True)
        #
        # return self.get_state()

        # 新增 TODO
        # render a frame
        # self.render(reset=True)
        self.render()

        # Gymnasium / RLlib (env_runner_v2) 期望 reset 返回 (obs_dict, infos_dict)
        obs = self.get_state()
        infos = {aid: {} for aid in obs.keys()}
        return obs, infos

    def clip_actions(self, rl_actions=None):
        """Clip the actions passed from the RL agent.

        If no actions are provided at any given step, the rl agents default to
        performing actions specified by sumo.

        Parameters
        ----------
        rl_actions : array_like
            list of actions provided by the RL algorithm

        Returns
        -------
        rl_clipped : array_like
            The rl_actions clipped according to the box
        """
        # ignore if no actions are issued
        if rl_actions is None:
            return None

        # clip according to the action space requirements
        if isinstance(self.action_space, Box):
            for key, action in rl_actions.items():
                rl_actions[key] = np.clip(
                    action,
                    a_min=self.action_space.low,
                    a_max=self.action_space.high)
        return rl_actions

    def apply_rl_actions(self, rl_actions=None):
        """Specify the actions to be performed by the rl agent(s).

        If no actions are provided at any given step, the rl agents default to
        performing actions specified by sumo.

        Parameters
        ----------
        rl_actions : dict of array_like
            dict of list of actions provided by the RL algorithm
        """
        # ignore if no actions are issued
        if rl_actions is None:
            return

        # clip according to the action space requirements
        clipped_actions = self.clip_actions(rl_actions)
        self._apply_rl_actions(clipped_actions)


# TODO 为Dublin场景新增
# ======= 安全重启 + 观测清洗：MultiEnvSafe（仅对继承它的场景生效） =======
import numpy as np
import os


def _ensure_kernel_ready(env):
    """确保 SUMO/TraCI 已经启动（有 vehicle 接口）。"""
    k = getattr(env, "k", None)
    if k is None:
        raise RuntimeError("Env has no kernel object 'k'.")

    def _has_vehicle_api(x):
        return hasattr(x, "kernel_api") and hasattr(x.kernel_api, "vehicle")

    # 已经就绪
    if _has_vehicle_api(k):
        return

    # —— 启动前检查（给人读的错误信息）——
    _preflight_sumo(env)

    # 先尝试关闭遗留连接
    if hasattr(k, "close"):
        try:
            k.close()
        except Exception:
            pass

    # **首选**：通过 env.restart_simulation(sim_params)
    if hasattr(env, "restart_simulation") and hasattr(env, "sim_params"):
        env.restart_simulation(env.sim_params)
        if _has_vehicle_api(k):
            return

    # **加强兜底**：分别拉 network 和 simulation（兼容老 Flow）
    # (A) 先 network.start(...)
    try:
        if hasattr(k, "network") and hasattr(k.network, "start"):
            # 有的版本需要 (sim_params, network)，有的用关键字…
            started_net = False
            for args, kwargs in [
                ((env.sim_params, env.network), {}),
                ((), {"sim_params": env.sim_params, "network": env.network}),
                ((env.network, env.sim_params), {}),
            ]:
                try:
                    k.network.start(*args, **kwargs)
                    started_net = True
                    break
                except TypeError:
                    continue
            # 可选：如果 network.start 还提供了 build/generate 等，尝试一下
            for attr in ("build", "generate", "create_network"):
                if hasattr(k.network, attr) and callable(getattr(k.network, attr)):
                    try:
                        getattr(k.network, attr)()
                    except Exception:
                        pass
    except Exception:
        pass

    # (B) 再 simulation.start(...)
    try:
        if hasattr(k, "simulation") and hasattr(k.simulation, "start"):
            # 常见签名：start(sim_params) 或 start(sim_params, network=?)
            started_sim = False
            for args, kwargs in [
                ((env.sim_params,), {}),
                ((env.sim_params, ), {"network": getattr(env, "network", None)}),
                ((), {"sim_params": env.sim_params}),
            ]:
                try:
                    k.simulation.start(*args, **kwargs)
                    started_sim = True
                    break
                except TypeError:
                    continue
            # 如果拿到了 traci 句柄，补回 k.kernel_api
            real_api = getattr(k.simulation, "kernel_api", None)
            if real_api is not None:
                k.kernel_api = real_api
    except Exception:
        pass

    # (C) 还有些版本提供 k.start_simulation(...)
    if not _has_vehicle_api(k) and hasattr(k, "start_simulation"):
        for args, kwargs in [
            ((env.sim_params, env.network), {}),
            ((env.sim_params, env.network, getattr(env, "simulator", "traci")), {}),
            ((), {"sim_params": env.sim_params, "network": env.network}),
        ]:
            try:
                k.start_simulation(*args, **kwargs)
                break
            except TypeError:
                continue

        real_api = getattr(getattr(k, "simulation", None), "kernel_api", None)
        if real_api is not None:
            k.kernel_api = real_api

    # 最终判定
    if _has_vehicle_api(k):
        return

    # 打印更具体的诊断信息
    hints = []
    for name in ("cfg_path", "netfn", "roufn", "addfn"):
        v = getattr(getattr(k, "network", None), name, None)
        if v:
            hints.append(f"{name}={v}")
    bin_path = getattr(getattr(env, "sim_params", None), "sumo_binary", None) or getattr(getattr(env, "sim_params", None), "sumo_gui", None)
    if bin_path:
        hints.append(f"binary={bin_path}")

    raise RuntimeError(
        "Kernel not started: 已尝试 Env.restart_simulation / Kernel.network.start / Kernel.simulation.start / "
        "Kernel.start_simulation，但 'k.kernel_api.vehicle' 仍不可用。\n"
        "请检查：\n"
        f"- SUMO_HOME={os.environ.get('SUMO_HOME','')} 是否正确且包含 bin/ tools/\n"
        f"- sim_params.sumo_binary/sumo_gui 是否有效（当前: {bin_path}）\n"
        f"- 网络/配置文件路径（{', '.join(hints) if hints else '无可用路径信息'}）"
    )

def _preflight_sumo(env):
    """在真正拉起 SUMO 前做硬性检查，报出清晰错误信息。"""
    # 1) SUMO_HOME
    sumo_home = os.environ.get("SUMO_HOME", "")
    if not sumo_home or not os.path.isdir(sumo_home):
        raise RuntimeError(
            "SUMO_HOME 未设置或无效。请先: export SUMO_HOME=/path/to/sumo (需包含 tools/ bin/)。"
        )

    # 2) 二进制路径（Flow 常把它挂在 sim_params.sumo_binary）
    sim_params = getattr(env, "sim_params", None)
    bin_path = getattr(sim_params, "sumo_binary", None) or getattr(sim_params, "sumo_gui", None)
    if not bin_path:
        # 有的版本用 'sumo'/'sumo-gui' 字符串让系统 PATH 里找，这里仅提示
        pass
    else:
        if not (os.path.isabs(bin_path) or bin_path in ("sumo", "sumo-gui")) and not os.path.exists(bin_path):
            raise RuntimeError(f"sumo_binary 路径无效: {bin_path}")

    # 3) 核心 network 文件是否可用（不同 Flow 版本字段可能不同，尽量宽松检查）
    net = getattr(env, "network", None)
    if net is None:
        raise RuntimeError("env.network 为空。需要构造好的网络对象。")

    # 常见字段：net.net_path / net.cfg_path 或 kernel.network.{netfn, roufn, addfn}
    candidates = []
    for name in ("cfg_path", "net_path", "sumocfg", "netfn", "roufn", "addfn"):
        v = getattr(net, name, None)
        if v:
            candidates.append(v)
    k_net = getattr(getattr(env, "k", None), "network", None)
    if k_net is not None:
        for name in ("cfg_path", "netfn", "roufn", "addfn"):
            v = getattr(k_net, name, None)
            if v:
                candidates.append(v)

    # 只做存在性提示，不强制要求全部存在（有些是内存构图）
    if not candidates:
        # 极简提示：如果你走 template 需要 .sumocfg，请确保路径传入 SimParams 或 Network
        pass

def _sanitize_states_dict(states, space_av=None, space_single=None):
    """将多智能体观测统一为 float32，并按空间范围 clip。
    - space_av: 你项目里用于 AV 的 Box 空间（可为 None）
    - space_single: 你项目里用于普通 agent 的 Box 空间（可为 None）
    """
    if not isinstance(states, dict):
        return states
    out = {}
    for k, v in states.items():
        arr = np.asarray(v, dtype=np.float32)
        # 优先使用 av 空间，其次单空间；都没有就仅做 astype
        space = space_av if space_av is not None else space_single
        if space is not None and hasattr(space, "low") and hasattr(space, "high"):
            try:
                arr = np.clip(arr, space.low, space.high)
            except Exception:
                # 形状或边界不匹配时，跳过 clip 但保留 float32
                pass
        out[k] = arr
    return out

class MultiEnvSafe(MultiEnv):
    """安全分支：
       1) reset 前保证 TraCI/Kernel 就绪（避免 _NoopKernelAPI）
       2) 对返回的 obs 做 float32 + clip 观测清洗（减少 Gymnasium 警告）
       3) 不改变你原有 MultiEnv 的其它行为
    """

    def reset(self, new_inflow_rate=None):
        # 关键：在父类 reset 使用 kernel_api 前确保已就绪
        _ensure_kernel_ready(self)

        obs, infos = super().reset(new_inflow_rate=new_inflow_rate)

        # 观测清洗（按你的两个可能的空间变量处理）
        try:
            obs = _sanitize_states_dict(
                obs,
                getattr(self, "observation_space_av", None),
                getattr(self, "observation_space", None)
            )
        except Exception:
            pass
        return obs, infos

    def step(self, rl_actions):
        # 运行一步
        obs, reward, terminateds, truncateds, infos = super().step(rl_actions)
        # 观测清洗
        try:
            obs = _sanitize_states_dict(
                obs,
                getattr(self, "observation_space_av", None),
                getattr(self, "observation_space", None)
            )
        except Exception:
            pass
        return obs, reward, terminateds, truncateds, infos



