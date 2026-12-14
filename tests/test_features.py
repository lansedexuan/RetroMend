"""Tests for the phase-aware PFCC feature layout."""
from types import SimpleNamespace

import numpy as np

from cotvts.control.features import get_real_features


class _Network:
    def edge_length(self, edge):
        return 100.0


class _Vehicle:
    def get_ids_by_edge(self, edge):
        return []

    def get_position(self, vid):
        return 0.0

    def get_speed(self, vid):
        return 0.0


class _TL:
    def get_phase(self, aid):
        return 3


class _Env:
    num_observed = 1

    def __init__(self):
        self.k = SimpleNamespace(
            network=_Network(), vehicle=_Vehicle(),
            traffic_light=_TL(),
        )


def test_phase_feature_is_appended_to_each_tl():
    env = _Env()
    edges = {"tl0": ["e0", "e1"]}
    out = get_real_features(env, ["tl0"], edges, 2, c_per_agent=9)
    assert out.shape == (9,)
    assert np.isclose(out[-1], 0.3)  # phase 3 / 10 fallback
    # old 8-feature layout remains unchanged
    old = get_real_features(env, ["tl0"], edges, 2, c_per_agent=8)
    assert old.shape == (8,)


def test_build_tl_edge_map_deduplicates_edges():
    from cotvts.control.features import build_tl_edge_map

    env = _Env()
    env.mapping_inc = {"tl0": ["e0", "e0", "e1", "e0"]}
    out = build_tl_edge_map(env, ["tl0"])
    assert out["tl0"] == ["e0", "e1"]


def test_phase_feature_parses_cotv_state_strings():
    from cotvts.control.features import signal_phase_value

    class _TLState:
        def __init__(self, state):
            self.state = state

        def get_state(self, aid):
            return self.state

    env = _Env()
    edges = {"tl0": ["e0", "e1"]}
    expected = {
        "GrGr": 0.0,        # direction 0 green
        "yryr": 1.0 / 3.0,  # direction 0 yellow
        "rGrG": 2.0 / 3.0,  # direction 1 green
        "ryry": 1.0,        # direction 1 yellow
    }
    for state, value in expected.items():
        env.k.traffic_light = _TLState(state)
        assert np.isclose(signal_phase_value(env, "tl0"), value)
        out = get_real_features(env, ["tl0"], edges, 2, c_per_agent=9)
        assert np.isclose(out[-1], value)
