"""Evaluate the hand-coded cascaded controller on its own (no learning).

Usage:
    python scripts/run_controller.py --stage stage2_fixed_azimuth --episodes 1000
    python scripts/run_controller.py --stage stage3_full_catch --episodes 1000

The controller lives in rocketcatch/controller.py. For a number that is
directly comparable with a residual policy (same episode seeds, Wilson
interval), use `scripts/evaluate.py --model <ckpt> --zero-policy` instead.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rocketcatch.controller import controller_action  # noqa: E402
from rocketcatch.env import RocketCatchEnv  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate the hand-coded controller.")
    ap.add_argument("--stage", default="stage1_hover")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--seed", type=int, default=12345)
    args = ap.parse_args()

    env = RocketCatchEnv(args.stage, gamma=0.995, warn_on_bad_weights=False)
    kinds: dict[str, int] = {}
    clauses: dict[str, int] = {}
    for ep in range(args.episodes):
        env.reset(seed=args.seed + ep)
        while True:
            _, _, term, trunc, info = env.step(controller_action(env))
            if term or trunc:
                k = info.get("terminal_kind", "")
                kinds[k] = kinds.get(k, 0) + 1
                for c in (info.get("catch") or {}).get("failed_clauses", []):
                    clauses[c] = clauses.get(c, 0) + 1
                break
    n = args.episodes
    k = kinds.get("catch", 0)
    p, z = k / n, 1.96
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    print(f"Scripted controller on {args.stage}: {k}/{n} = {p:.1%} catches "
          f"(95% Wilson CI {centre - half:.1%} to {centre + half:.1%})")
    print(f"  outcomes: {kinds}")
    print(f"  failed clauses: {clauses}")


if __name__ == "__main__":
    main()
