#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

from lag_analysis import (
    DataValidationError,
    StudyConfig,
    all_directed_pairs,
    auto_select_leaders,
    compute_returns,
    leader_pairs,
    load_prices,
    run_study,
)
from plots import write_plots


def parse_args(
    argv: list[str] | None = None,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run exploratory lead-lag analysis "
            "with discovery FDR correction and "
            "chronological out-of-sample "
            "confirmation."
        )
    )

    parser.add_argument(
        "--files",
        nargs="+",
        default=None,
        help=("Prosperity price CSV files. Defaults to prices_round_*.csv."),
    )

    mode = parser.add_mutually_exclusive_group()

    mode.add_argument(
        "--leader",
        type=str,
        default=None,
    )

    mode.add_argument(
        "--auto-leaders",
        "--auto_leaders",
        dest="auto_leaders",
        type=int,
        default=0,
        help=("Select N high-variance leaders using discovery rows only."),
    )

    mode.add_argument(
        "--full-matrix",
        "--full_matrix",
        dest="full_matrix",
        action="store_true",
        help=("Test all ordered asset pairs."),
    )

    parser.add_argument(
        "--max-lag",
        "--max_lag",
        dest="max_lag",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
    )

    parser.add_argument(
        "--test-fraction",
        "--test_fraction",
        dest="test_fraction",
        type=float,
        default=0.30,
        help=("Chronological holdout fraction. Must be in [0.1, 0.5]."),
    )

    parser.add_argument(
        "--min-samples",
        "--min_samples",
        dest="min_samples",
        type=int,
        default=150,
        help=("Minimum pairwise aligned return observations."),
    )

    parser.add_argument(
        "--top-n",
        "--top_n",
        dest="top_n",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--out-dir",
        "--out_dir",
        dest="out_dir",
        type=str,
        default=("output/lag_analysis"),
    )

    return parser.parse_args(argv)


def _resolve_files(
    file_args: list[str] | None,
) -> list[str]:
    if file_args:
        return file_args

    return sorted(glob.glob("prices_round_*.csv"))


def run(
    args: argparse.Namespace,
) -> int:
    if args.top_n < 1:
        print(
            "error: --top-n must be at least 1",
            file=sys.stderr,
        )

        return 2

    if args.auto_leaders < 0:
        print(
            "error: --auto-leaders must be non-negative",
            file=sys.stderr,
        )

        return 2

    config = StudyConfig(
        max_lag=args.max_lag,
        alpha=args.alpha,
        test_fraction=(args.test_fraction),
        min_samples=(args.min_samples),
    )

    try:
        config.validate()
    except ValueError as exc:
        print(
            f"error: {exc}",
            file=sys.stderr,
        )

        return 2

    files = _resolve_files(args.files)

    if not files:
        print(
            "error: no price CSV files found",
            file=sys.stderr,
        )

        return 2

    try:
        wide = load_prices(files)

        returns = compute_returns(wide)

        if len(returns.columns) < 2:
            raise DataValidationError("at least two assets are required")

        if args.full_matrix:
            leaders: list[str] = []

            pairs = all_directed_pairs(returns.columns.tolist())

            mode = "full_matrix"

        elif args.leader:
            leaders = [args.leader]

            pairs = leader_pairs(
                returns.columns.tolist(),
                leaders,
            )

            mode = "leader"

        else:
            count = args.auto_leaders if args.auto_leaders > 0 else 1

            leaders = auto_select_leaders(
                returns,
                count,
                config.test_fraction,
            )

            pairs = leader_pairs(
                returns.columns.tolist(),
                leaders,
            )

            mode = "auto_leaders"

        result = run_study(
            returns,
            pairs,
            config,
        )

    except (
        DataValidationError,
        ValueError,
    ) as exc:
        print(
            f"error: {exc}",
            file=sys.stderr,
        )

        return 2

    out_dir = Path(args.out_dir).expanduser()

    try:
        out_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        result.hypotheses.to_csv(
            out_dir / "discovery_hypotheses.csv",
            index=False,
        )

        result.pairs.to_csv(
            out_dir / "pair_results.csv",
            index=False,
        )

        result.confirmed.to_csv(
            out_dir / "confirmed_edges.csv",
            index=False,
        )

        result.skipped_pairs.to_csv(
            out_dir / "skipped_pairs.csv",
            index=False,
        )

        metadata = {
            "methodology": ("discovery-fdr-holdout-fdr-v1"),
            "mode": mode,
            "files": [str(Path(file)) for file in files],
            "assets": (returns.columns.tolist()),
            "leaders": leaders,
            "max_lag": (config.max_lag),
            "alpha": (config.alpha),
            "test_fraction": (config.test_fraction),
            "min_samples": (config.min_samples),
            "n_return_rows": (len(returns)),
            "n_requested_pairs": (len(pairs)),
            "n_eligible_pairs": (len(result.pairs)),
            "n_skipped_pairs": (len(result.skipped_pairs)),
            "n_discovery_hypotheses": (len(result.hypotheses)),
            "n_discovery_significant_pairs": int(
                result.pairs["discovery_significant"].sum() if not result.pairs.empty else 0
            ),
            "n_confirmed_pairs": (len(result.confirmed)),
        }

        (out_dir / "run_metadata.json").write_text(
            json.dumps(
                metadata,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        plot_paths = write_plots(
            result.pairs,
            result.confirmed,
            out_dir,
            args.top_n,
        )

    except OSError as exc:
        print(
            f"error: failed to write output: {exc}",
            file=sys.stderr,
        )

        return 2

    print(f"Loaded {len(files)} file(s) with {len(returns.columns)} assets.")

    print(f"Requested directed pairs: {len(pairs)}")

    print(f"Eligible pairs: {len(result.pairs)}")

    print(f"Skipped pairs: {len(result.skipped_pairs)}")

    print(f"Discovery hypotheses after pair eligibility: {len(result.hypotheses)}")

    print(
        "Discovery-significant "
        "selected pairs: "
        f"{int(result.pairs['discovery_significant'].sum()) if not result.pairs.empty else 0}"
    )

    print(f"Out-of-sample confirmed pairs: {len(result.confirmed)}")

    print(f"Plots written: {len(plot_paths)}")

    print(f"Output directory: {out_dir}")

    if result.pairs.empty:
        print(
            "error: no pair had enough aligned samples for the requested split and max lag",
            file=sys.stderr,
        )

        return 2

    if result.confirmed.empty:
        print(
            "No lead-lag relationship passed "
            "both discovery and holdout "
            "criteria. This is a valid "
            "analysis result."
        )

        return 0

    print("\n=== OUT-OF-SAMPLE CONFIRMED RELATIONSHIPS ===")

    columns = [
        "leader",
        "follower",
        "selected_lag",
        "discovery_corr",
        "discovery_q_value",
        "holdout_corr",
        "holdout_q_value",
    ]

    print(result.confirmed[columns].head(args.top_n).to_string(index=False))

    return 0


def main(
    argv: list[str] | None = None,
) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
