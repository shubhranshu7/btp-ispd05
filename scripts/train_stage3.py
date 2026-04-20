from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import ray
import torch
from ray.rllib.algorithms.ppo import PPOConfig
from ray.tune.registry import register_env

from btp.rl.envs.local_refine_env import LocalRefineEnv


def make_env(env_config: dict):
    return LocalRefineEnv(env_config)


def rollout_and_write(
    circuit: str,
    raw_root: Path,
    runs_root: Path,
    stage2_pl: Path,
    device: str,
    num_gpus: float,
    w_hpwl: float,
    w_overlap: float,
    checkpoint_path: str | None,
) -> Path:
    env = LocalRefineEnv(
        {
            "raw_root": str(raw_root),
            "circuit": circuit,
            "stage2_pl": str(stage2_pl),
            "device": device,
            "w_hpwl": w_hpwl,
            "w_overlap": w_overlap,
        }
    )
    algo = (
        PPOConfig()
        .environment(
            env="btp_local_refine",
            env_config={
                "raw_root": str(raw_root),
                "circuit": circuit,
                "stage2_pl": str(stage2_pl),
                "device": device,
                "w_hpwl": w_hpwl,
                "w_overlap": w_overlap,
            },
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

    obs, _ = env.reset()
    terminated = False
    truncated = False
    while not (terminated or truncated):
        action = algo.compute_single_action(obs, explore=False)
        obs, _, terminated, truncated, _ = env.step(np.asarray(action, dtype=np.float32))

    out_dir = runs_root / circuit
    out_path = out_dir / "stage3_output.pl"
    env.export_stage3_pl(out_path)
    algo.stop()
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--circuits",
        nargs="+",
        default=["adaptec1", "adaptec2", "bigblue1", "adaptec4", "bigblue3"],
    )
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw/ispd2005"))
    parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    parser.add_argument("--iters", type=int, default=3)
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
    parser.add_argument("--w-hpwl", type=float, default=1.0, help="Stage3 HPWL delta reward weight.")
    parser.add_argument("--w-overlap", type=float, default=25.0, help="Stage3 overlap delta reward weight.")
    args = parser.parse_args()

    if args.num_gpus is None:
        args.num_gpus = 1.0 if str(args.device).startswith("cuda") else 0.0

    ray.init(ignore_reinit_error=True, include_dashboard=False)
    register_env("btp_local_refine", make_env)

    for circuit in args.circuits:
        stage2_pl = args.runs_root / circuit / "stage2_rough.pl"
        if not stage2_pl.exists():
            raise FileNotFoundError(f"Missing stage2 output for {circuit}: {stage2_pl}")

        config = (
            PPOConfig()
            .environment(
                env="btp_local_refine",
                env_config={
                    "raw_root": str(args.raw_root),
                    "circuit": circuit,
                    "stage2_pl": str(stage2_pl),
                    "seed": args.seed,
                    "device": args.device,
                    "w_hpwl": args.w_hpwl,
                    "w_overlap": args.w_overlap,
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
                train_batch_size=1024,
            )
        )
        algo = config.build()

        checkpoint_path = None
        for _ in range(args.iters):
            result = algo.train()
            print({k: result[k] for k in ["episode_reward_mean", "timesteps_total"] if k in result})

        ckpt_dir = args.runs_root / "checkpoints" / "stage3" / circuit
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = algo.save(str(ckpt_dir))
        algo.stop()

        out = rollout_and_write(
            circuit=circuit,
            raw_root=args.raw_root,
            runs_root=args.runs_root,
            stage2_pl=stage2_pl,
            device=args.device,
            num_gpus=float(args.num_gpus),
            w_hpwl=float(args.w_hpwl),
            w_overlap=float(args.w_overlap),
            checkpoint_path=checkpoint_path,
        )
        print(f"Wrote {out}")

    ray.shutdown()


if __name__ == "__main__":
    main()
