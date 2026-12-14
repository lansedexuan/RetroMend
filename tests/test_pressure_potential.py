"""Pressure potential must equal CoTV's TL reward semantics.

CoTV's TL reward is ``out_traffic - in_traffic`` with vehicle counts
normalized by ``w_max = max(short, long, inner) / 7.5``.  PFCC's earlier
queue proxy was not the same quantity (see docs/22_CONTROL_CODE_ANALYSIS.md);
these tests pin the aligned pressure potential.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from cotvts.control.features import build_tl_edge_map, build_tl_out_edge_map
from cotvts.control.pfcc_wrapper import PFCCWrapper

IN_EDGES = ["bot0_0", "right0_0", "top0_1", "left1_0"]
OUT_EDGES = ["bot0_1", "right1_0", "top0_0", "left0_0"]


class _Vehicle:
    def __init__(self, counts):
        self.counts = counts

    def get_ids_by_edge(self, edge):
        return [f"{edge}_{i}" for i in range(self.counts.get(edge, 0))]


def _fake_env(counts):
    env = SimpleNamespace()
    env.k = SimpleNamespace(vehicle=_Vehicle(counts))
    env.net_params = SimpleNamespace(
        additional_params={
            "grid_array": {
                "short_length": 300.0,
                "long_length": 300.0,
                "inner_length": 300.0,
            }
        }
    )
    return env


def _wrapper(env):
    w = PFCCWrapper.__new__(PFCCWrapper)
    w.env = env
    w._aids = ["center0"]
    w._edge_map = {"center0": list(IN_EDGES)}
    w._edge_map_out = build_tl_out_edge_map(env, w._aids, w._edge_map)
    w.phi_scale = 1.0
    w.phi_variable = "pressure"
    w.controller = SimpleNamespace(
        config=SimpleNamespace(potential_agg="mean")
    )
    return w


class _Net:
    def get_edge_list(self):
        return IN_EDGES + OUT_EDGES


def test_edge_map_preserves_cotv_node_mapping_order():
    # GridNetwork.node_mapping is a sorted list of (node, edges) pairs with
    # edges in [bot, right, top, left] order; build_tl_edge_map must keep it.
    env = SimpleNamespace(
        network=SimpleNamespace(
            node_mapping=[("center0", list(IN_EDGES))]
        ),
        k=SimpleNamespace(network=_Net()),
    )
    assert build_tl_edge_map(env, ["center0"]) == {"center0": IN_EDGES}


def test_out_edge_map_matches_cotv_reward_naming():
    env = _fake_env({})
    out = build_tl_out_edge_map(env, ["center0"], {"center0": IN_EDGES})
    assert out == {"center0": OUT_EDGES}


def test_pressure_equals_normalized_out_minus_in():
    counts = {e: 2 for e in IN_EDGES}
    counts.update({e: 1 for e in OUT_EDGES})
    w = _wrapper(_fake_env(counts))
    # (4*1 - 4*2) / (300 / 7.5) = -4 / 40
    np.testing.assert_allclose(w._current_pressure(), [-0.1], rtol=0, atol=1e-6)


def test_pressure_positive_when_outflow_exceeds_inflow():
    counts = {e: 1 for e in IN_EDGES}
    counts.update({e: 3 for e in OUT_EDGES})
    w = _wrapper(_fake_env(counts))
    # (4*3 - 4*1) / 40 = +0.2
    np.testing.assert_allclose(w._current_pressure(), [0.2], rtol=0, atol=1e-6)


def test_potential_uses_pressure_not_history():
    counts = {e: 1 for e in IN_EDGES}
    counts.update({e: 3 for e in OUT_EDGES})
    w = _wrapper(_fake_env(counts))
    w.phi_scale = 2.0
    phi = w._potentials(np.zeros(24, dtype=np.float32))
    np.testing.assert_allclose(phi, [0.4], rtol=0, atol=1e-6)


def test_pressure_requires_grid_array_params():
    env = _fake_env({})
    env.net_params = SimpleNamespace(additional_params={})
    w = _wrapper(env)
    with pytest.raises(RuntimeError, match="grid_array"):
        w._current_pressure()
