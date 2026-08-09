from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def write_synthetic_prices(
    path: Path,
    n: int = 700,
    lag: int = 3,
) -> None:
    rng = np.random.default_rng(42)

    leader_returns = rng.normal(
        0.0,
        0.002,
        n,
    )

    follower_returns = np.zeros(n)

    follower_returns[:lag] = rng.normal(
        0.0,
        0.002,
        lag,
    )

    follower_returns[lag:] = leader_returns[:-lag] + rng.normal(
        0.0,
        0.0002,
        n - lag,
    )

    leader_prices = 100.0 * np.exp(np.cumsum(leader_returns))

    follower_prices = 200.0 * np.exp(np.cumsum(follower_returns))

    rows: list[dict[str, object]] = []

    for timestamp in range(n):
        rows.append(
            {
                "day": 0,
                "timestamp": timestamp,
                "product": "LEADER",
                "mid_price": leader_prices[timestamp],
            }
        )

        rows.append(
            {
                "day": 0,
                "timestamp": timestamp,
                "product": "FOLLOWER",
                "mid_price": follower_prices[timestamp],
            }
        )

    pd.DataFrame(rows).to_csv(
        path,
        sep=";",
        index=False,
    )


def test_cli_returns_nonzero_without_input_files(
    tmp_path: Path,
) -> None:
    repo = Path(__file__).resolve().parents[1]

    script = repo / "prosperity_lag_analyzer.py"

    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--out-dir",
            str(tmp_path / "out"),
        ],
        capture_output=True,
        text=True,
        check=False,
        cwd=tmp_path,
    )

    assert result.returncode != 0

    assert "no price CSV files found" in result.stderr


def test_cli_end_to_end_writes_methodological_outputs(
    tmp_path: Path,
) -> None:
    repo = Path(__file__).resolve().parents[1]

    price_file = tmp_path / "prices_round_5_day_0.csv"

    write_synthetic_prices(price_file)

    out_dir = tmp_path / "out"

    result = subprocess.run(
        [
            sys.executable,
            "prosperity_lag_analyzer.py",
            "--files",
            str(price_file),
            "--leader",
            "LEADER",
            "--max-lag",
            "8",
            "--min-samples",
            "300",
            "--out-dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
        cwd=repo,
        env={
            **os.environ,
            "MPLBACKEND": "Agg",
        },
    )

    assert result.returncode == 0, result.stderr

    assert (out_dir / "discovery_hypotheses.csv").exists()

    assert (out_dir / "pair_results.csv").exists()

    assert (out_dir / "confirmed_edges.csv").exists()

    assert (out_dir / "skipped_pairs.csv").exists()

    assert (out_dir / "run_metadata.json").exists()

    assert (out_dir / "pair_summary.png").exists()

    assert (out_dir / "confirmed_graph.png").exists()

    confirmed = pd.read_csv(out_dir / "confirmed_edges.csv")

    assert len(confirmed) == 1

    assert confirmed.iloc[0]["selected_lag"] == 3
