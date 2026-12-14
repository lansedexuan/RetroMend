"""Utility method for registering environments with OpenAI gym."""

#import gym
#import gymnasium as gym #新增
#from gym.envs.registration import register

from copy import deepcopy

import importlib
import flow.envs
from flow.core.params import InitialConfig
from flow.core.params import TrafficLightParams

#新增
def _resolve_by_name(name: str, candidates):
    """在 candidates 模块列表里按短名查找类（不含点号时使用）。"""
    for mod in candidates:
        m = importlib.import_module(mod)
        if hasattr(m, name):
            return getattr(m, name)
    raise AttributeError(f"Cannot find {name} in {candidates}")

#新增
def _resolve_env_class(env_name):
    """env_name 可为类对象、短名('CoTV')、或完整路径('flow.envs.multiagent.traffic_light_grid.CoTV')。"""
    if not isinstance(env_name, str):
        return env_name
    if "." in env_name:
        mod, cls = env_name.rsplit(".", 1)
        return getattr(importlib.import_module(mod), cls)
    # 短名时，先找单智能体，再找多智能体
    return _resolve_by_name(env_name, ["flow.envs", "flow.envs.multiagent"])

#新增
def _resolve_network_class(network):
    """network 可为类对象、短名('TrafficLightGridNetwork')、或完整路径('flow.networks.traffic_light_grid.TrafficLightGridNetwork')。"""
    if not isinstance(network, str):
        return network
    if "." in network:
        mod, cls = network.rsplit(".", 1)
        return getattr(importlib.import_module(mod), cls)
    return _resolve_by_name(network, ["flow.networks"])

def make_create_env(params, version=0, render=None):
    """
    返回一个 create_env(env_config=None) 可直接构造并返回 Flow 环境实例，
    不再通过 gym.register 和 gym.envs.make。
    """
    exp_tag = params["exp_tag"]

    # 解析 env、network 类
    env_cls = _resolve_env_class(params["env_name"])
    network_class = _resolve_network_class(params["network"])

    # 这些对象可直接复用
    env_params = params["env"]
    net_params = params["net"]
    initial_config = params.get("initial", InitialConfig())
    traffic_lights = params.get("tls", TrafficLightParams())
    simulator = params.get("simulator", "traci")

    # 仅用于向外暴露名字，实际不会注册到 gym
    base_env_name = env_cls.__name__ if not isinstance(params["env_name"], str) else params["env_name"]
    env_name = "{}-v{}".format(base_env_name, version)

    def create_env(env_config=None):
        """
        直接构造网络和环境并返回实例。
        env_config 可含 key 'flow_params'（json 字符串或 dict），若提供则优先使用。
        """
        import json

        # 1) 解析 flow_params
        _fp = params

        # 2) 深拷贝运行期易变参数
        sim_params = deepcopy(_fp["sim"])
        vehicles = deepcopy(_fp["veh"])

        # 覆盖渲染开关
        if render is not None:
            sim_params.render = render

        # 3) 构造网络
        net_cls = _resolve_network_class(_fp["network"])
        network = net_cls(
            name=_fp.get("exp_tag", exp_tag),
            vehicles=vehicles,
            net_params=_fp["net"],
            initial_config=_fp.get("initial", initial_config),
            traffic_lights=_fp.get("tls", traffic_lights),
        )

        # 4) 构造环境并返回
        env_class = _resolve_env_class(_fp["env_name"])
        env = env_class(
            env_params=_fp["env"],
            sim_params=sim_params,
            network=network,
            simulator=_fp.get("simulator", simulator),
        )
        return env

    return create_env, env_name

# def make_create_env(params, version=0, render=None):
#     """Create a parametrized flow environment compatible with OpenAI gym.
#
#     This environment creation method allows for the specification of several
#     key parameters when creating any flow environment, including the requested
#     environment and network classes, and the inputs needed to make these
#     classes generalizable to networks of varying sizes and shapes, and well as
#     varying forms of control (e.g. AVs, automated traffic lights, etc...).
#
#     This method can also be used to recreate the environment a policy was
#     trained on and assess it performance, or a modified form of the previous
#     environment may be used to profile the performance of the policy on other
#     types of networks.
#
#     Parameters
#     ----------
#     params : dict
#         flow-related parameters, consisting of the following keys:
#
#          - exp_tag: name of the experiment
#          - env_name: environment class of the flow environment the experiment
#            is running on. (note: must be in an importable module.)
#          - network: network class the experiment uses.
#          - simulator: simulator that is used by the experiment (e.g. aimsun)
#          - sim: simulation-related parameters (see flow.core.params.SimParams)
#          - env: environment related parameters (see flow.core.params.EnvParams)
#          - net: network-related parameters (see flow.core.params.NetParams and
#            the network's documentation or ADDITIONAL_NET_PARAMS component)
#          - veh: vehicles to be placed in the network at the start of a rollout
#            (see flow.core.params.VehicleParams)
#          - initial (optional): parameters affecting the positioning of vehicles
#            upon initialization/reset (see flow.core.params.InitialConfig)
#          - tls (optional): traffic lights to be introduced to specific nodes
#            (see flow.core.params.TrafficLightParams)
#
#     version : int, optional
#         environment version number
#     render : bool, optional
#         specifies whether to use the gui during execution. This overrides
#         the render attribute in SumoParams
#
#     Returns
#     -------
#     function
#         method that calls OpenAI gym's register method and make method
#     str
#         name of the created gym environment
#     """
#     exp_tag = params["exp_tag"]
#
#     if isinstance(params["env_name"], str):
#         print("""Passing of strings for env_name will be deprecated.
#         Please pass the Env instance instead.""")
#         base_env_name = params["env_name"]
#     else:
#         base_env_name = params["env_name"].__name__
#
#     # deal with multiple environments being created under the same name
#     #all_envs = gym.envs.registry.all()
#     #env_ids = [env_spec.id for env_spec in all_envs]
#
#     #修改
#     _registry = gym.envs.registry
#     try:
#         # 老 gym (0.25 及以前)
#         env_ids = [spec.id for spec in _registry.all()]
#     except Exception:
#         # 新 gym/gymnasium：registry 是 dict[str, EnvSpec]
#         try:
#             env_ids = [getattr(spec, "id", k) for k, spec in _registry.items()]
#         except Exception:
#             env_ids = list(_registry.keys())
#
#     while "{}-v{}".format(base_env_name, version) in env_ids:
#         version += 1
#     env_name = "{}-v{}".format(base_env_name, version)
#
#     if isinstance(params["network"], str):
#         print("""Passing of strings for network will be deprecated.
#         Please pass the Network instance instead.""")
#         module = __import__("flow.networks", fromlist=[params["network"]])
#         network_class = getattr(module, params["network"])
#     else:
#         network_class = params["network"]
#
#     env_params = params['env']
#     net_params = params['net']
#     initial_config = params.get('initial', InitialConfig())
#     traffic_lights = params.get("tls", TrafficLightParams())
#
#     def create_env(*_):
#         sim_params = deepcopy(params['sim'])
#         vehicles = deepcopy(params['veh'])
#
#         network = network_class(
#             name=exp_tag,
#             vehicles=vehicles,
#             net_params=net_params,
#             initial_config=initial_config,
#             traffic_lights=traffic_lights,
#         )
#
#         # accept new render type if not set to None
#         sim_params.render = render or sim_params.render
#
#         # check if the environment is a single or multiagent environment, and
#         # get the right address accordingly
#         single_agent_envs = [env for env in dir(flow.envs)
#                              if not env.startswith('__')]
#
#         if isinstance(params["env_name"], str):
#             if params['env_name'] in single_agent_envs:
#                 env_loc = 'flow.envs'
#             else:
#                 env_loc = 'flow.envs.multiagent'
#             entry_point = env_loc + ':{}'.format(params["env_name"])
#         else:
#             entry_point = params["env_name"].__module__ + ':' + params["env_name"].__name__
#
#         # register the environment with OpenAI gym
#         register(
#             id=env_name,
#             entry_point=entry_point,
#             kwargs={
#                 "env_params": env_params,
#                 "sim_params": sim_params,
#                 "network": network,
#                 "simulator": params['simulator']
#             })
#
#         return gym.envs.make(env_name)
#
#     return create_env, env_name


def env_constructor(params, version=0, render=None):
    """Return a constructor from make_create_env."""
    create_env, env_name = make_create_env(params, version, render)
    return create_env
