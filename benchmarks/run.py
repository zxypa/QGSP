"""Evaluate one QGSP scenario from precomputed forecast residuals."""

import argparse
from pathlib import Path

import numpy as np
import torch

from qgsp import QGSP
from .rescp import SCENARIOS, load_scenario


BURN_IN = 200


def evaluate(spec, errors, valid, score):
    """Fit on the initial block, calibrate, then score in residual coordinates."""
    warm = spec["warm"]
    first = max(warm, spec["test_start"] - BURN_IN)
    model = QGSP(history=spec["history"], extra_lags=spec["extra_lags"])
    model.fit(errors[:warm], valid[:warm])
    model.extend_history(errors[warm:first])

    # Subtracting the point forecast from both bounds and the target preserves
    # coverage, width and Winkler loss. The target here is the signed error.
    zero = np.zeros(errors.shape[1], dtype=errors.dtype)
    count = hits = 0
    total_width = total_score = 0.0
    for t in range(first, len(errors)):
        lo, hi = model.predict(zero)
        y, mask = errors[t], valid[t]
        if score[t]:
            width = (hi - lo)[mask]
            penalty = np.maximum(lo - y, 0.0) + np.maximum(y - hi, 0.0)
            winkler = width + (2.0 / model.target_alpha) * penalty[mask]
            if not np.isfinite(winkler).all() or np.any(width < 0):
                raise FloatingPointError(f"Invalid interval at step {t}.")
            count += len(width)
            hits += int(np.count_nonzero((lo <= y) & (y <= hi) & mask))
            total_width += width.sum()
            total_score += winkler.sum()
        model.update(y, mask)
    if count == 0:
        raise ValueError("The test window has no valid observations.")
    return {"n": count, "coverage": hits / count, "width": total_width / count,
            "winkler": total_score / count}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", required=True, choices=SCENARIOS)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--download", action="store_true",
                        help="Read the two pinned public files into memory.")
    source.add_argument("--rescp-root", type=Path, help="Root of a local ResCP checkout.")
    parser.add_argument("--check-only", action="store_true",
                        help="Check file hashes, alignment and split sizes without fitting.")
    args = parser.parse_args()
    spec = SCENARIOS[args.scenario]
    print(f"QGSP | {args.scenario} | {spec['dataset']} | {spec['forecaster']}")
    try:
        errors, valid, score = load_scenario(spec, args.rescp_root)
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(f"Warm steps: {spec['warm']} | Test steps: {score.sum()} | "
          f"Valid test observations: {valid[score].sum()}")
    if args.check_only:
        return
    torch.set_num_threads(4)
    metrics = evaluate(spec, errors, valid, score)
    print(f"Target coverage:     {1 - QGSP.target_alpha:.2%}")
    print(f"Empirical coverage:  {metrics['coverage']:.6%}")
    print(f"Mean interval width: {metrics['width']:.8f}")
    print(f"Winkler score:       {metrics['winkler']:.8f}")


if __name__ == "__main__":
    main()
