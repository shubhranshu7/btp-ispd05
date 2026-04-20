from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import ray
import torch
from ray.rllib.algorithms.ppo import PPOConfig
from ray.tune.registry import register_env

from btp.rl.envs.global_macro_place_env import GlobalMacroPlaceEnv


def make_env(env_config: dict):
    return GlobalMacroPlaceEnv(env_config)


def rollout_and_write(
    circuit: str,
    raw_root: Path,
    runs_root: Path,
    device: str,
    num_gpus: float,
    checkpoint_path: str | None = None,
) -> Path:
    env = GlobalMacroPlaceEnv(
        {
            "raw_root": str(raw_root),
            "circuits": [circuit],
            "device": device,
        }
    )
    algo = (
        PPOConfig()
        .environment(
            env="btp_global_macro",
            env_config={"raw_root": str(raw_root), "circuits": [circuit], "device": device},
        )
        .framework("torch")
        .api_stack(enable_rl_module_and_learner=False, enable_env_runner_and_connector_v2=False)
        .env_runners(num_env_runners=0)
        .resources(num_gpus=num_gpus)
        .training(model={"fcnet_hiddens": [256, 256]})
        .build()
    )
    if checkpoint_path:
        algo.restore(checkpoint_path)

    obs, _ = env.reset(options={"circuit": circuit})
    terminated = False
    truncated = False
    while not (terminated or truncated):
        action = algo.compute_single_action(obs, explore=False)
        obs, _, terminated, truncated, _ = env.step(np.asarray(action, dtype=np.float32))

    out_dir = runs_root / circuit
    out_path = out_dir / "stage2_rough.pl"
    env.export_stage2_pl(out_path)
    algo.stop()
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train-circuits",
        nargs="+",
        default=["adaptec1", "adaptec2", "bigblue1"],
    )
    parser.add_argument(
        "--eval-circuits",
        nargs="+",
        default=["adaptec1", "adaptec2", "bigblue1", "adaptec4", "bigblue3"],
    )
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw/ispd2005"))
    parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    default_device = "cuda" if torch.cuda.is_available() else "cpu"
    parser.add_argument(
        "--device",
        type=str,
        default=default_device,
        help="Torch device for GNN embedding inside the env (e.g., 'cpu', 'cuda', 'cuda:0').",
    )
    parser.add_argument(
        "--num-gpus",
        type=float,
        default=None,
        help="RLlib PPOConfig resources.num_gpus (defaults to 1 if --device starts with 'cuda', else 0).",
    )
    args = parser.parse_args()

    if args.num_gpus is None:
        args.num_gpus = 1.0 if str(args.device).startswith("cuda") else 0.0

    args.runs_root.mkdir(parents=True, exist_ok=True)

    ray.init(ignore_reinit_error=True, include_dashboard=False)
    register_env("btp_global_macro", make_env)

    checkpoint_path: str | None = None
    for circuit in args.train_circuits:
        config = (
            PPOConfig()
            .environment(
                env="btp_global_macro",
                env_config={
                    "raw_root": str(args.raw_root),
                    "circuits": [circuit],
                    "seed": args.seed,
                    "device": args.device,
                    "w_hpwl": 1.0,
                    "w_overlap": 10.0,
                },
            )
            .framework("torch")
            .api_stack(enable_rl_module_and_learner=False, enable_env_runner_and_connector_v2=False)
            .env_runners(num_env_runners=0)
            .resources(num_gpus=args.num_gpus)
            .training(
                gamma=0.99,
                lr=3e-4,
                model={"fcnet_hiddens": [256, 256]},
                train_batch_size=2048,
            )
        )
        algo = config.build()
        if checkpoint_path is not None:
            algo.restore(checkpoint_path)

        for _ in range(args.iters):
            result = algo.train()
            print({k: result[k] for k in ["episode_reward_mean", "timesteps_total"] if k in result})

        ckpt_dir = args.runs_root / "checkpoints" / "stage2" / circuit
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = algo.save(str(ckpt_dir))
        algo.stop()

    for circuit in args.eval_circuits:
        out_path = rollout_and_write(
            circuit=circuit,
            raw_root=args.raw_root,
            runs_root=args.runs_root,
            device=args.device,
            num_gpus=float(args.num_gpus),
            checkpoint_path=checkpoint_path,
        )
        print(f"Wrote {out_path}")

    ray.shutdown()


if __name__ == "__main__":
    main()
