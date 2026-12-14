"""Unit tests for A1 graph observations and the graph/CTDE policy."""
from types import SimpleNamespace

import numpy as np
import torch
from gymnasium.spaces import Box, Discrete

from cotvts.control.graph_ctde import GraphCTDEWrapper
from cotvts.policies.graph_ctde_model import GraphCTDEModel


class _Network:
    def get_edge_list(self):
        return list("abcdefghijkl")

    def edge_length(self, edge):
        return 100.0


class _Vehicle:
    _by_edge = {"a": ["v0", "v1"], "e": ["v2"], "i": ["v3"]}

    def get_ids_by_edge(self, edge):
        return list(self._by_edge.get(edge, []))

    def get_position(self, vid):
        return 50.0

    def get_speed(self, vid):
        return 0.0 if vid == "v0" else 5.0


class _TrafficLight:
    def get_ids(self):
        return ["tl0", "tl1", "tl2"]

    def get_state(self, aid):
        return "GrGr"


class _FakeEnv:
    num_local_edges = 4
    num_observed = 1

    def __init__(self):
        self.mapping_inc = {
            "tl0": ["a", "b", "c", "d"],
            "tl1": ["e", "f", "g", "h"],
            "tl2": ["i", "j", "k", "l"],
        }
        # Chain: tl0 -> tl1 -> tl2 via shared edge names.
        self.mapping_out = {"tl0": ["e"], "tl1": ["i"], "tl2": []}
        self.direction = np.array([0.0, 1.0, 0.0], np.float32)
        self.currently_yellow = np.zeros(3, np.float32)
        self._green_elapsed = [5.0, 10.0, 15.0]
        self.env_params = SimpleNamespace(
            additional_params={"target_velocity": 15.0}
        )
        self.k = SimpleNamespace(
            network=_Network(),
            vehicle=_Vehicle(),
            traffic_light=_TrafficLight(),
        )
        self.observation_space_tl = Box(
            low=-np.inf, high=np.inf, shape=(27,), dtype=np.float32
        )
        self.action_space_tl = Discrete(2)

    def _obs(self):
        obs = {
            "tl0": np.zeros(27, np.float32),
            "tl1": np.ones(27, np.float32),
            "tl2": np.full(27, 2.0, np.float32),
            "rl_0": np.full(27, 3.0, np.float32),
        }
        return obs

    def reset(self, **kwargs):
        return self._obs()

    def step(self, action_dict):
        obs = self._obs()
        rewards = {"tl0": 0.0, "tl1": 0.0, "tl2": 0.0, "rl_0": 0.0}
        terminateds = {"__all__": False}
        truncateds = {"__all__": False}
        infos = {}
        return obs, rewards, terminateds, truncateds, infos


def _parse(obs, node_dim=25, k=4, global_dim=70):
    end_self = node_dim
    end_nbr = end_self + k * node_dim
    end_mask = end_nbr + k
    return {
        "self": obs[:end_self],
        "nbr": obs[end_self:end_nbr].reshape(k, node_dim),
        "mask": obs[end_nbr:end_mask],
        "global": obs[end_mask:end_mask + global_dim],
    }


def test_wrapper_shapes_masks_and_global():
    env = _FakeEnv()
    wrapped = GraphCTDEWrapper(env, max_tl=10, k_neighbors=4)
    obs = wrapped.reset()

    assert set(obs) == {"tl0", "tl1", "tl2", "rl_0"}
    assert obs["rl_0"].shape == (27,)
    assert obs["tl0"].shape == (199,)
    assert tuple(wrapped.observation_space_tl.shape) == (199,)
    assert wrapped.action_space_tl is env.action_space_tl

    p0 = _parse(obs["tl0"])
    p1 = _parse(obs["tl1"])
    p2 = _parse(obs["tl2"])
    assert p0["mask"].tolist() == [1.0, 0.0, 0.0, 0.0]
    assert p1["mask"].tolist() == [1.0, 1.0, 0.0, 0.0]
    assert p2["mask"].tolist() == [1.0, 0.0, 0.0, 0.0]
    # Global slots 0/1/2 are present; unused slots are masked out.
    g = p0["global"]
    assert g[6] == 1.0 and g[13] == 1.0 and g[20] == 1.0
    assert np.all(g[27:] == 0.0)
    assert np.isfinite(obs["tl0"]).all()

    # Neighbour token 0 of tl0 is tl1's self feature vector.
    np.testing.assert_allclose(p0["nbr"][0], p1["self"])
    # Neighbour token 0 of tl1 is tl0's self feature vector.
    np.testing.assert_allclose(p1["nbr"][0], p0["self"])

    stepped = wrapped.step(
        {"tl0": 0, "tl1": 1, "tl2": 0, "rl_0": np.zeros(9, np.float32)}
    )
    obs2 = stepped[0]
    assert obs2["tl0"].shape == (199,)
    assert obs2["rl_0"].shape == (27,)


def _parse_base(obs, node_dim=54, k=4, global_dim=70):
    end_self = node_dim
    end_nbr = end_self + k * node_dim
    end_mask = end_nbr + k
    return {
        "self": obs[:end_self],
        "nbr": obs[end_self:end_nbr].reshape(k, node_dim),
        "mask": obs[end_nbr:end_mask],
        "global": obs[end_mask:end_mask + global_dim],
    }


def test_wrapper_base_obs_layout():
    env = _FakeEnv()
    wrapped = GraphCTDEWrapper(
        env, max_tl=10, k_neighbors=4, use_base_obs=True, base_dim=29
    )
    ret = wrapped.reset()
    obs = ret[0] if isinstance(ret, tuple) else ret
    assert obs["tl0"].shape == (344,)
    assert tuple(wrapped.observation_space_tl.shape) == (344,)

    p0 = _parse_base(obs["tl0"])
    p1 = _parse_base(obs["tl1"])
    p2 = _parse_base(obs["tl2"])
    # Base slice: CoTV raw obs (27) + two padded zeros.
    np.testing.assert_allclose(p0["self"][25:52], np.zeros(27, np.float32))
    np.testing.assert_allclose(p1["self"][25:52], np.ones(27, np.float32))
    np.testing.assert_allclose(
        p2["self"][25:52], np.full(27, 2.0, np.float32)
    )
    assert np.all(p0["self"][52:54] == 0.0)
    # Neighbour token 0 is the neighbour's complete 54-d node feature.
    np.testing.assert_allclose(p0["nbr"][0], p1["self"])
    np.testing.assert_allclose(p1["nbr"][1], p2["self"])
    assert p0["mask"].tolist() == [1.0, 0.0, 0.0, 0.0]


def _model():
    cfg = {
        "custom_model_config": {
            "node_dim": 25,
            "k_neighbors": 4,
            "global_dim": 70,
            "hidden": 64,
            "heads": 4,
            "layers": 2,
        }
    }
    return GraphCTDEModel(
        Box(low=-np.inf, high=np.inf, shape=(199,), dtype=np.float32),
        Discrete(2),
        2,
        cfg,
        "graph_ctde_tl",
    )


def _call(model, x):
    # TorchModelV2.__call__ expects "obs"; RLlib also supplies "obs_flat".
    return model({"obs": x, "obs_flat": x}, [], None)


def test_model_forward_finite_and_actor_ignores_global():
    model = _model()
    x = torch.randn(5, 199)
    logits, _ = _call(model, x)
    value = model.value_function()
    assert logits.shape == (5, 2)
    assert value.shape == (5,)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(value).all()

    # The actor is local/neighbour-only: changing the global block must not
    # change the logits (decentralized execution).
    x2 = x.clone()
    x2[:, 129:] = torch.randn(5, 70)
    logits2, _ = _call(model, x2)
    assert torch.allclose(logits, logits2, atol=1e-6)
    value2 = model.value_function()
    assert not torch.allclose(value, value2, atol=1e-6)


def test_model_base_obs_forward_finite_and_actor_ignores_global():
    cfg = {
        "custom_model_config": {
            "node_dim": 54,
            "k_neighbors": 4,
            "global_dim": 70,
            "hidden": 64,
            "heads": 4,
            "layers": 2,
        }
    }
    model = GraphCTDEModel(
        Box(low=-np.inf, high=np.inf, shape=(344,), dtype=np.float32),
        Discrete(2),
        2,
        cfg,
        "graph_ctde_tl",
    )
    x = torch.randn(4, 344)
    logits, _ = _call(model, x)
    value = model.value_function()
    assert logits.shape == (4, 2)
    assert torch.isfinite(logits).all() and torch.isfinite(value).all()
    # Global block starts at 54 + 4*54 + 4 = 274.
    x2 = x.clone()
    x2[:, 274:] = torch.randn(4, 70)
    logits2, _ = _call(model, x2)
    assert torch.allclose(logits, logits2, atol=1e-6)


def test_model_all_neighbours_masked_is_finite():
    model = _model()
    x = torch.randn(3, 199)
    x[:, 125:129] = 0.0
    logits, _ = _call(model, x)
    value = model.value_function()
    assert torch.isfinite(logits).all()
    assert torch.isfinite(value).all()


def test_model_rejects_wrong_obs_dim():
    model = _model()
    x = torch.randn(2, 198)
    try:
        _call(model, x)
    except ValueError:
        return
    raise AssertionError("expected ValueError for wrong obs dimension")
