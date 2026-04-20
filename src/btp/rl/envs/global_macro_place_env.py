from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np

from btp.bookshelf.load import load_bookshelf_benchmark
from btp.bookshelf.scl import compute_core_bbox
from btp.bookshelf.write_pl import write_pl
from btp.graph.to_pyg import MacroSelection, detect_macros, bookshelf_to_pyg_data
from btp.metrics.hpwl import hpwl
from btp.metrics.overlap import macro_overlap_area
from btp.models.gnn_encoder import GnnEncoder


@dataclass(frozen=True)
class RewardWeights:
    hpwl: float = 1.0
    overlap: float = 1.0


class GlobalMacroPlaceEnv(gym.Env[np.ndarray, np.ndarray]):
    metadata = {"render_modes": []}

    def __init__(self, env_config: dict):
        raw_root = Path(env_config["raw_root"])  # type: ignore[arg-type]
        circuits = list(env_config["circuits"])  # type: ignore[arg-type]
        self._raw_root = raw_root
        self._circuits = circuits
        self._seed = int(env_config.get("seed", 0))
        self._macro_cfg = MacroSelection(
            min_height_in_rows=int(env_config.get("min_height_in_rows", 10)),
            min_width_in_sites=int(env_config.get("min_width_in_sites", 10)),
        )
        self._reward_w = RewardWeights(
            hpwl=float(env_config.get("w_hpwl", 1.0)),
            overlap=float(env_config.get("w_overlap", 10.0)),
        )
        self._embed_dim = int(env_config.get("embed_dim", 64))
        self._device = str(env_config.get("device", "cpu"))

        self._rng = random.Random(self._seed)

        self._gnn = GnnEncoder(in_dim=5, hidden_dim=64, out_dim=self._embed_dim, num_layers=3, dropout=0.1)

        self._bs = None
        self._circuit = None
        self._macro_order: list[str] = []
        self._macro_idx = 0
        self._placements_xy: dict[str, tuple[float, float]] = {}
        self._last_hpwl = 0.0
        self._last_ov = 0.0
        self._emb: np.ndarray | None = None
        self._node_name_to_idx: dict[str, int] = {}

        obs_dim = self._embed_dim + 8
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

    def _load_circuit(self, circuit: str) -> None:
        bench_dir = (self._raw_root / circuit).resolve()
        bs = load_bookshelf_benchmark(bench_dir)
        macros = detect_macros(bs, cfg=self._macro_cfg)
        macro_nodes = [n for n in bs.nodes if n.name in macros]
        macro_nodes.sort(key=lambda n: (n.width * n.height), reverse=True)
        self._macro_order = [n.name for n in macro_nodes]
        self._macro_idx = 0

        self._placements_xy = {name: (float(pl.x), float(pl.y)) for name, pl in bs.placements.items()}

        pyg = bookshelf_to_pyg_data(bs, macro_cfg=self._macro_cfg)
        self._node_name_to_idx = {name: i for i, name in enumerate(pyg.node_names)}
        emb_t = self._gnn.embed(pyg, device=self._device).detach().cpu().numpy()
        self._emb = emb_t.astype(np.float32)

        self._last_hpwl = hpwl(bs, placements_xy=self._placements_xy)
        self._last_ov = macro_overlap_area(bs, placements_xy=self._placements_xy)

        self._bs = bs
        self._circuit = circuit

    def _current_macro(self) -> str:
        return self._macro_order[self._macro_idx]

    def _macro_wh(self, name: str) -> tuple[float, float]:
        assert self._bs is not None
        for n in self._bs.nodes:
            if n.name == name:
                return float(n.width), float(n.height)
        return 0.0, 0.0

    def _get_obs(self) -> np.ndarray:
        assert self._bs is not None
        assert self._emb is not None
        macro = self._current_macro()
        idx = self._node_name_to_idx.get(macro, 0)
        e = self._emb[idx]

        x0, y0, x1, y1 = compute_core_bbox(self._bs.rows)
        w = max(1.0, float(x1 - x0))
        h = max(1.0, float(y1 - y0))
        mx, my = self._placements_xy.get(macro, (0.0, 0.0))
        mw, mh = self._macro_wh(macro)
        mxn = (mx - x0) / w
        myn = (my - y0) / h
        s = float(self._macro_idx) / float(max(1, len(self._macro_order)))
        hpwl_n = self._last_hpwl / (w + h)
        ov_n = self._last_ov / (w * h)

        extras = np.array(
            [
                mw / w,
                mh / h,
                (mw * mh) / (w * h),
                mxn,
                myn,
                s,
                hpwl_n,
                ov_n,
            ],
            dtype=np.float32,
        )
        return np.concatenate([e, extras], axis=0).astype(np.float32)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng.seed(seed)
        forced = (options or {}).get("circuit") if options else None
        circuit = forced if isinstance(forced, str) else self._rng.choice(self._circuits)
        self._load_circuit(circuit)
        obs = self._get_obs()
        return obs, {"circuit": circuit}

    def step(self, action: np.ndarray):
        assert self._bs is not None
        macro = self._current_macro()
        mw, mh = self._macro_wh(macro)
        x0, y0, x1, y1 = compute_core_bbox(self._bs.rows)
        core_w = max(1.0, float(x1 - x0))
        core_h = max(1.0, float(y1 - y0))
        max_x = float(x1) - mw
        max_y = float(y1) - mh
        ax = float(np.clip(action[0], -1.0, 1.0))
        ay = float(np.clip(action[1], -1.0, 1.0))
        nx = float(x0) + (ax + 1.0) * 0.5 * max(1.0, (max_x - float(x0)))
        ny = float(y0) + (ay + 1.0) * 0.5 * max(1.0, (max_y - float(y0)))
        self._placements_xy[macro] = (nx, ny)

        new_hpwl = hpwl(self._bs, placements_xy=self._placements_xy)
        new_ov = macro_overlap_area(self._bs, placements_xy=self._placements_xy)

        dh = new_hpwl - self._last_hpwl
        dov = new_ov - self._last_ov

        reward = -self._reward_w.hpwl * dh - self._reward_w.overlap * dov
        self._last_hpwl = new_hpwl
        self._last_ov = new_ov

        self._macro_idx += 1
        terminated = self._macro_idx >= len(self._macro_order)
        truncated = False
        if terminated:
            obs = self._get_terminal_obs()
        else:
            obs = self._get_obs()
        info = {
            "circuit": self._circuit,
            "hpwl": new_hpwl,
            "overlap": new_ov,
            "macro": macro,
            "step": self._macro_idx,
            "core_bbox": (x0, y0, x1, y1),
            "core_w": core_w,
            "core_h": core_h,
        }
        return obs, float(reward), terminated, truncated, info

    def _get_terminal_obs(self) -> np.ndarray:
        assert self._emb is not None
        e = np.zeros((self._embed_dim,), dtype=np.float32)
        extras = np.zeros((8,), dtype=np.float32)
        return np.concatenate([e, extras], axis=0)

    def export_stage2_pl(self, out_path: Path) -> None:
        if self._bs is None:
            raise RuntimeError("Call reset/rollout before exporting")
        write_pl(self._bs, out_path, updated_xy=self._placements_xy)
from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np

from btp.bookshelf.load import load_bookshelf_benchmark
from btp.bookshelf.scl import compute_core_bbox
from btp.bookshelf.write_pl import write_pl
from btp.graph.to_pyg import MacroSelection, detect_macros, bookshelf_to_pyg_data
from btp.metrics.hpwl import hpwl
from btp.metrics.overlap import macro_overlap_area
from btp.models.gnn_encoder import GnnEncoder


@dataclass(frozen=True)
class RewardWeights:
    hpwl: float = 1.0
    overlap: float = 1.0


class GlobalMacroPlaceEnv(gym.Env[np.ndarray, np.ndarray]):
    metadata = {"render_modes": []}

    def __init__(self, env_config: dict):
        raw_root = Path(env_config["raw_root"])  # type: ignore[arg-type]
        circuits = list(env_config["circuits"])  # type: ignore[arg-type]
        self._raw_root = raw_root
        self._circuits = circuits
        self._seed = int(env_config.get("seed", 0))
        self._macro_cfg = MacroSelection(
            min_height_in_rows=int(env_config.get("min_height_in_rows", 10)),
            min_width_in_sites=int(env_config.get("min_width_in_sites", 10)),
        )
        self._reward_w = RewardWeights(
            hpwl=float(env_config.get("w_hpwl", 1.0)),
            overlap=float(env_config.get("w_overlap", 10.0)),
        )
        self._embed_dim = int(env_config.get("embed_dim", 64))
        self._device = str(env_config.get("device", "cpu"))

        self._rng = random.Random(self._seed)

        self._gnn = GnnEncoder(in_dim=5, hidden_dim=64, out_dim=self._embed_dim, num_layers=3, dropout=0.1)

        self._bs = None
        self._circuit = None
        self._macro_order: list[str] = []
        self._macro_idx = 0
        self._placements_xy: dict[str, tuple[float, float]] = {}
        self._last_hpwl = 0.0
        self._last_ov = 0.0
        self._emb: np.ndarray | None = None
        self._node_name_to_idx: dict[str, int] = {}

        obs_dim = self._embed_dim + 8
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

    def _load_circuit(self, circuit: str) -> None:
        bench_dir = (self._raw_root / circuit).resolve()
        bs = load_bookshelf_benchmark(bench_dir)
        macros = detect_macros(bs, cfg=self._macro_cfg)
        macro_nodes = [n for n in bs.nodes if n.name in macros]
        macro_nodes.sort(key=lambda n: (n.width * n.height), reverse=True)
        self._macro_order = [n.name for n in macro_nodes]
        self._macro_idx = 0

        self._placements_xy = {name: (float(pl.x), float(pl.y)) for name, pl in bs.placements.items()}

        pyg = bookshelf_to_pyg_data(bs, macro_cfg=self._macro_cfg)
        self._node_name_to_idx = {name: i for i, name in enumerate(pyg.node_names)}
        emb_t = self._gnn.embed(pyg, device=self._device).detach().cpu().numpy()
        self._emb = emb_t.astype(np.float32)

        self._last_hpwl = hpwl(bs, placements_xy=self._placements_xy)
        self._last_ov = macro_overlap_area(bs, placements_xy=self._placements_xy)

        self._bs = bs
        self._circuit = circuit

    def _current_macro(self) -> str:
        return self._macro_order[self._macro_idx]

    def _macro_wh(self, name: str) -> tuple[float, float]:
        assert self._bs is not None
        for n in self._bs.nodes:
            if n.name == name:
                return float(n.width), float(n.height)
        return 0.0, 0.0

    def _get_obs(self) -> np.ndarray:
        assert self._bs is not None
        assert self._emb is not None
        macro = self._current_macro()
        idx = self._node_name_to_idx.get(macro, 0)
        e = self._emb[idx]

        x0, y0, x1, y1 = compute_core_bbox(self._bs.rows)
        w = max(1.0, float(x1 - x0))
        h = max(1.0, float(y1 - y0))
        mx, my = self._placements_xy.get(macro, (0.0, 0.0))
        mw, mh = self._macro_wh(macro)
        mxn = (mx - x0) / w
        myn = (my - y0) / h
        s = float(self._macro_idx) / float(max(1, len(self._macro_order)))
        hpwl_n = self._last_hpwl / (w + h)
        ov_n = self._last_ov / (w * h)

        extras = np.array(
            [
                mw / w,
                mh / h,
                (mw * mh) / (w * h),
                mxn,
                myn,
                s,
                hpwl_n,
                ov_n,
            ],
            dtype=np.float32,
        )
        return np.concatenate([e, extras], axis=0).astype(np.float32)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng.seed(seed)
        forced = (options or {}).get("circuit") if options else None
        circuit = forced if isinstance(forced, str) else self._rng.choice(self._circuits)
        self._load_circuit(circuit)
        obs = self._get_obs()
        return obs, {"circuit": circuit}

    def step(self, action: np.ndarray):
        assert self._bs is not None
        macro = self._current_macro()
        mw, mh = self._macro_wh(macro)
        x0, y0, x1, y1 = compute_core_bbox(self._bs.rows)
        core_w = max(1.0, float(x1 - x0))
        core_h = max(1.0, float(y1 - y0))
        max_x = float(x1) - mw
        max_y = float(y1) - mh
        ax = float(np.clip(action[0], -1.0, 1.0))
        ay = float(np.clip(action[1], -1.0, 1.0))
        nx = float(x0) + (ax + 1.0) * 0.5 * max(1.0, (max_x - float(x0)))
        ny = float(y0) + (ay + 1.0) * 0.5 * max(1.0, (max_y - float(y0)))
        self._placements_xy[macro] = (nx, ny)

        new_hpwl = hpwl(self._bs, placements_xy=self._placements_xy)
        new_ov = macro_overlap_area(self._bs, placements_xy=self._placements_xy)

        dh = new_hpwl - self._last_hpwl
        dov = new_ov - self._last_ov

        reward = -self._reward_w.hpwl * dh - self._reward_w.overlap * dov
        self._last_hpwl = new_hpwl
        self._last_ov = new_ov

        self._macro_idx += 1
        terminated = self._macro_idx >= len(self._macro_order)
        truncated = False
        if terminated:
            obs = self._get_terminal_obs()
        else:
            obs = self._get_obs()
        info = {
            "circuit": self._circuit,
            "hpwl": new_hpwl,
            "overlap": new_ov,
            "macro": macro,
            "step": self._macro_idx,
            "core_bbox": (x0, y0, x1, y1),
            "core_w": core_w,
            "core_h": core_h,
        }
        return obs, float(reward), terminated, truncated, info

    def _get_terminal_obs(self) -> np.ndarray:
        assert self._emb is not None
        e = np.zeros((self._embed_dim,), dtype=np.float32)
        extras = np.zeros((8,), dtype=np.float32)
        return np.concatenate([e, extras], axis=0)

    def export_stage2_pl(self, out_path: Path) -> None:
        if self._bs is None:
            raise RuntimeError("Call reset/rollout before exporting")
        write_pl(self._bs, out_path, updated_xy=self._placements_xy)
