"""TSC-DelayLight full baseline environment on tshub (choose-next-phase).

The original TSC-DelayLight code depends on the retired ``aiolos`` simulator.
This module re-implements the *original* observation/reward interface on top
of tshub's ``TshubEnvironment`` with ``tls_action_type='choose_next_phase'``:

    obs movement features = [flow, mean_occupancy, max_occupancy, is_s,
                             num_lane, min_green, is_now_phase, is_next_phase]
    reward                = 2 - mean(lane halting number)

The observation layout follows ``TSC-DelayLight/env/obs_reward_wrapper.py``;
values are reconstructed from tshub lane_state (vehicle_count / occupancy /
halting_number) because aiolos is unavailable.  See docs/27 for the caveat.
"""
from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from tshub.tshub_env.tshub_env import TshubEnvironment

ROOT = Path(__file__).resolve().parents[3]
SUMO_NETS = ROOT / "projects" / "TSC-DelayLight" / "SumoNets"

SCENARIOS: Dict[str, dict] = {
    "train_four_345": dict(
        folder="train_four_345",
        sumo_cfg="env/train_four_345.sumocfg",
        nets=["4phases.net.xml", "4phases_s.net.xml", "6phases.net.xml"],
        default_net="4phases.net.xml",
        routes=["0.rou.xml", "1.rou.xml", "2.rou.xml", "3.rou.xml", "4.rou.xml"],
        tls_id="J1",
        num_phases=4,
        num_seconds=3600,
    ),
    "train_three_3": dict(
        folder="train_three_3",
        sumo_cfg="env/train_three_3.sumocfg",
        nets=["3phases.net.xml", "3phases_s.net.xml"],
        default_net="3phases.net.xml",
        routes=["0.rou.xml", "1.rou.xml", "2.rou.xml", "3.rou.xml", "4.rou.xml"],
        tls_id="J1",
        num_phases=3,
        num_seconds=3600,
    ),
    "train_four_3": dict(
        folder="train_four_3",
        sumo_cfg="env/train_four_3.sumocfg",
        nets=["2phases.net.xml", "4phases.net.xml", "4phases_s.net.xml"],
        default_net="4phases.net.xml",
        routes=["0.rou.xml", "1.rou.xml", "2.rou.xml", "3.rou.xml", "4.rou.xml"],
        tls_id="J1",
        num_phases=4,
        num_seconds=3600,
    ),
    # Paper ENV-3: six-phase intersection.  Same network/routes folder as
    # ENV-2, but the 6phases net has 12 <phase> entries (6 green + 6 yellow),
    # so the choose_next_phase action space is 6.
    "train_six_345": dict(
        folder="train_four_345",
        sumo_cfg="env/train_four_345.sumocfg",
        nets=["6phases.net.xml"],
        default_net="6phases.net.xml",
        routes=["0.rou.xml", "1.rou.xml", "2.rou.xml", "3.rou.xml", "4.rou.xml"],
        tls_id="J1",
        num_phases=6,
        num_seconds=3600,
    ),
    # Real single-intersection scenarios shipped with TSC-DelayLight.
    # cologne1: 4 green phases (+4 yellow); ingolstadt1: 3 green (+3 yellow).
    # The env pads the movement list to its fixed 8x7 observation layout.
    "cologne1": dict(
        folder="cologne1",
        sumo_cfg="env/cologne1.sumocfg",
        nets=["cologne1.net.xml"],
        default_net="cologne1.net.xml",
        routes=["cologne1.rou.xml"],
        tls_id="cluster_357187_359543",
        num_phases=4,
        # sumocfg window is 25200-28800; tshub's sim_max_time is absolute.
        num_seconds=28800,
    ),
    "ingolstadt1": dict(
        folder="ingolstadt1",
        sumo_cfg="env/ingolstadt1.sumocfg",
        nets=["ingolstadt1.net.xml"],
        default_net="ingolstadt1.net.xml",
        routes=["ingolstadt1.rou.xml"],
        tls_id="cluster_274083968_cluster_1200364014_1200364088",
        num_phases=3,
        # sumocfg window is 57600-61200; tshub's sim_max_time is absolute.
        num_seconds=61200,
    ),
}


def _movement_list(tls: dict) -> List[str]:
    """Original obs_reward_wrapper movement ordering: sorted, no r/None/turn."""
    movements = set()
    for phase_movements in tls["phase2movements"].values():
        for movement in phase_movements:
            direction = movement.split("--")[1] if "--" in movement else "None"
            if direction not in ("None", "r", "t"):
                movements.add(movement)
    return sorted(movements)


class TSCDelayLightEnv(gym.Env):
    """Single-intersection TSC-DelayLight-style env on tshub."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        scenario: str = "train_four_345",
        net: Optional[str] = None,
        route: Optional[str] = None,
        num_seconds: Optional[int] = None,
        delta_time: int = 5,
        use_gui: bool = False,
        seed: Optional[int] = None,
        trip_info: Optional[str] = None,
        statistic_output: Optional[str] = None,
        fast_substep: bool = True,
    ) -> None:
        super().__init__()
        if scenario not in SCENARIOS:
            raise ValueError(f"unknown scenario {scenario!r}; choose from {sorted(SCENARIOS)}")
        self.cfg = SCENARIOS[scenario]
        self.scenario = scenario
        self.folder = SUMO_NETS / self.cfg["folder"]
        self.net_candidates = [self.folder / "env" / n for n in self.cfg["nets"]]
        self.route_candidates = [self.folder / "routes" / r for r in self.cfg["routes"]]
        self.net = None
        self.route = None
        if net:
            p = Path(net)
            self.net = p if p.is_absolute() else self.folder / "env" / p
        if route:
            p = Path(route)
            self.route = p if p.is_absolute() else self.folder / "routes" / p
        self.delta_time = int(delta_time)
        self.num_seconds = int(num_seconds or self.cfg["num_seconds"])
        self.use_gui = bool(use_gui)
        self.seed = seed
        self.trip_info = trip_info
        self.statistic_output = statistic_output
        self.fast_substep = bool(fast_substep)
        self.tls_id = self.cfg["tls_id"]
        self.num_phases = int(self.cfg["num_phases"])

        self._base = None
        self._movements: List[str] = []
        self._movement_index: Dict[str, int] = {}
        self._movement_lanes: Dict[str, List[str]] = {}
        self._movement_lane_numbers: Dict[str, int] = {}
        self._phase_masks: List[np.ndarray] = []
        self._min_green = 5.0
        self._sim_time = 0.0
        self._phase_start_time = 0.0
        self._last_phase = 0

        self.action_space = spaces.Discrete(self.num_phases)
        # Paper state is 7 features per movement (no is_next_phase).
        self.observation_space = spaces.Box(
            low=0.0, high=3.0, shape=(8, 7), dtype=np.float32
        )

    # ------------------------------------------------------------------
    # tshub setup
    # ------------------------------------------------------------------
    def _make_base(self) -> TshubEnvironment:
        net = self.net or self.net_candidates[0]
        route = self.route or self.route_candidates[0]
        return TshubEnvironment(
            sumo_cfg=str(self.folder / self.cfg["sumo_cfg"]),
            net_file=str(net),
            route_file=str(route),
            is_map_builder_initialized=True,
            # The TSC-DelayLight observation/reward only use tls + lane_state;
            # the vehicle builder would enumerate every vehicle every step.
            is_vehicle_builder_initialized=False,
            is_aircraft_builder_initialized=False,
            is_traffic_light_builder_initialized=True,
            is_person_builder_initialized=False,
            is_lane_builder_initialized=True,
            is_edge_builder_initialized=False,
            tls_ids=[self.tls_id],
            tls_action_type="choose_next_phase",
            delta_time=self.delta_time,
            num_seconds=self.num_seconds,
            use_gui=self.use_gui,
            is_libsumo=False,  # libsumo conflicts with the system libffi
            trip_info=self.trip_info,
            statistic_output=self.statistic_output,
            sumo_seed=str(self.seed) if self.seed is not None else "random",
        )

    def _ensure_base(self) -> TshubEnvironment:
        if self._base is None:
            self._base = self._make_base()
        return self._base

    def _pick_episode_files(self, rng: np.random.Generator) -> Tuple[Path, Path]:
        # The authors' training fixes the junction net (ENV-2 = 4phases.net.xml)
        # and augments only the route; the extra nets are for cross-net tests.
        # Randomizing nets here broke the 4-phase action space (a 6-phase net
        # was sampled with 4 actions), invalidating the 2026-12-11 100k pilot.
        net = self.net or self.folder / "env" / self.cfg["default_net"]
        route = self.route or self.route_candidates[int(rng.integers(len(self.route_candidates)))]
        return net, route

    # ------------------------------------------------------------------
    # gym API
    # ------------------------------------------------------------------
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        rng = self.np_random if seed is None else np.random.default_rng(seed)
        base = self._ensure_base()
        net, route = self._pick_episode_files(rng)
        base._sumo_cfg = str(self.folder / self.cfg["sumo_cfg"])
        base._net = str(net)
        base._route = str(route)
        if seed is not None:
            base.sumo_seed = str(seed)
        state = base.reset()
        self._init_metadata(state)
        tls = state["tls"][self.tls_id]
        # Real nets (cologne1/ingolstadt1) start at an absolute SUMO time
        # (25200/57600) from their sumocfg.  Anchoring the clock to the actual
        # sim step keeps is_min_green / phase timing correct there; synthetic
        # nets start at 0, so this is a no-op for them.
        self._sim_time = float(getattr(base, "sim_step", 0.0))
        self._last_phase = int(tls["this_phase_index"])
        self._phase_start_time = self._sim_time
        return self._obs(state), {}

    def step(self, action):
        base = self._ensure_base()
        # Paper control interval is 5 s, but tshub's choose_next_phase needs
        # control_objects() on every simulated second: can_perform_action
        # gates the action at the 5 s boundary and update() advances the 3 s
        # yellow. Passing an empty dict for the intermediate seconds skips
        # control_objects entirely and breaks phase switching (alignment check
        # 2026-12-11: after the first switch all later actions were ignored).
        # Hold the chosen action across the whole control interval.
        tls_action = {"tls": {self.tls_id: int(action)}}
        if self.fast_substep:
            state, info, done = self._fast_advance(base, tls_action)
        else:
            state, _reward, info, done = base.step(tls_action)
            for _ in range(max(self.delta_time - 1, 0)):
                if done:
                    break
                state, _reward, info, done = base.step(tls_action)
        self._sim_time = float(info.get("step_time", self._sim_time + self.delta_time))
        tls = state["tls"][self.tls_id]
        phase = int(tls["this_phase_index"])
        if phase != self._last_phase:
            self._last_phase = phase
            self._phase_start_time = self._sim_time
        obs = self._obs(state)
        reward = self._reward(state)
        terminated = bool(done)
        truncated = False
        return obs, float(reward), terminated, truncated, info

    def _fast_advance(self, base, tls_action):
        """Advance delta_time seconds with one full observation.

        tshub requires control_objects() + simulationStep() every second (the
        choose_next_phase yellow timer), but the lane/vehicle observations are
        only consumed at the 5 s control boundary.  Intermediate seconds only
        refresh the controlled TLS phase/can_perform_action flags.  The final
        ``base.step`` still produces the full observation used for obs/reward,
        so control-boundary states match the slow path (verified 2026-12-11).
        """
        tls_builder = base.scene_objects["tls"]
        tls_info = tls_builder.traffic_lights[self.tls_id]
        for _ in range(max(self.delta_time - 1, 0)):
            tls_builder.control_objects(tls_action["tls"])
            base.sumo.simulationStep()
            tls_info.update_features({})
            if base.sim_step > base.sim_max_time:
                # Terminal step: build the observation once, no extra step.
                state = {
                    key: builder.get_objects_infos()
                    for key, builder in base.scene_objects.items()
                    if builder is not None
                }
                if getattr(base, "is_map_builder_initialized", False):
                    state.update(base.map_infos)
                return state, {"step_time": base.sim_step}, True
        state, _reward, info, done = base.step(tls_action)
        return state, info, done

    def close(self) -> None:
        if self._base is not None:
            self._base._close_simulation()
            self._base = None

    # ------------------------------------------------------------------
    # observation / reward
    # ------------------------------------------------------------------
    def _init_metadata(self, state: dict) -> None:
        tls = state["tls"][self.tls_id]
        movements = _movement_list(tls)
        if len(movements) < 8:
            movements = movements + [""] * (8 - len(movements))
        self._movements = movements[:8]
        self._movement_index = {m: i for i, m in enumerate(self._movements) if m}
        self._movement_lanes = {
            m: list(tls["movement_lane_ids"].get(m, [])) for m in self._movements if m
        }
        self._movement_lane_numbers = {
            m: int(tls["movement_lane_numbers"].get(m, 0)) for m in self._movements if m
        }
        # phase -> movement mask (8 dims), used only for diagnostics
        self._phase_masks = []
        movement_pos = {m: i for i, m in enumerate(self._movements) if m}
        for phase in range(self.num_phases):
            mask = np.zeros(8, dtype=np.float32)
            for m in tls["phase2movements"].get(phase, []):
                if m in movement_pos:
                    mask[movement_pos[m]] = 1.0
            self._phase_masks.append(mask)

    def _obs(self, state: dict) -> np.ndarray:
        tls = state["tls"][self.tls_id]
        lane_state = state.get("lane_state", {})
        movement_ids = tls["movement_ids"]
        obs = np.zeros((8, 7), dtype=np.float32)
        green_elapsed = max(0.0, self._sim_time - self._phase_start_time)
        for row, movement in enumerate(self._movements):
            if not movement:
                continue
            midx = movement_ids.index(movement)
            lanes = self._movement_lanes.get(movement, [])
            veh = [lane_state[l]["vehicle_count"] for l in lanes if l in lane_state]
            occ = [lane_state[l]["occupancy"] for l in lanes if l in lane_state]
            flow = float(np.mean(veh)) / self.delta_time if veh else 0.0
            mean_occ = float(np.mean(occ)) if occ else 0.0
            max_occ = float(np.max(occ)) if occ else 0.0
            direction = movement.split("--")[1] if "--" in movement else "None"
            is_s = 1.0 if direction == "s" else 0.0
            num_lane = self._movement_lane_numbers.get(movement, 0) / 5.0
            is_green = 1.0 if bool(tls["this_phase"][midx]) else 0.0
            # SV6: green duration exceeds the user-defined minimum.
            is_min_green = 1.0 if (is_green and green_elapsed >= self._min_green) else 0.0
            obs[row] = [
                np.clip(flow, 0.0, 3.0),
                np.clip(mean_occ, 0.0, 3.0),
                np.clip(max_occ, 0.0, 3.0),
                is_s,
                num_lane,
                is_min_green,
                is_green,
            ]
        return obs

    def _reward(self, state: dict) -> float:
        """Paper Eq. (3): negative sum of queue lengths over all lanes."""
        lane_state = state.get("lane_state", {})
        total_queue = 0.0
        for movement in self._movements:
            if not movement:
                continue
            for lane in self._movement_lanes.get(movement, []):
                if lane in lane_state:
                    total_queue += float(lane_state[lane]["halting_number"])
        return -total_queue


class FrameStackDelay(gym.ObservationWrapper):
    """Stack the last ``num_stack`` frames; ``num_delayed`` simulates delay."""

    def __init__(self, env: gym.Env, num_stack: int = 6, num_delayed: int = 0):
        super().__init__(env)
        self.num_stack = int(num_stack)
        self.num_delayed = int(num_delayed)
        self.frames = deque(maxlen=self.num_stack + self.num_delayed)
        base_shape = env.observation_space.shape
        self.observation_space = spaces.Box(
            low=0.0,
            high=3.0,
            shape=(self.num_stack, *base_shape),
            dtype=np.float32,
        )

    def observation(self, observation):
        return np.stack(list(self.frames)[: self.num_stack]).astype(np.float32)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.frames.clear()
        for _ in range(self.num_stack + self.num_delayed):
            self.frames.append(obs)
        return self.observation(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.frames.append(obs)
        return self.observation(obs), reward, terminated, truncated, info
