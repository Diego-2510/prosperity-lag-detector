from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lag_analysis import (
    DataValidationError,
    StudyConfig,
    all_directed_pairs,
    auto_select_leaders,
    benjamini_hochberg,
    compute_returns,
    lag_correlation,
    leader_pairs,
    load_prices,
    run_study,
)


def write_prices(
    path: Path,
    rows: list[
        dict[
            str,
            object,
        ]
    ],
) -> None:
    pd.DataFrame(rows).to_csv(
        path,
        sep=";",
        index=False,
    )


def make_returns(
    *,
    n: int = 600,
    lag: int = 3,
    relation_in_holdout: bool = True,
    seed: int = 7,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    leader = rng.normal(
        0.0,
        1.0,
        n,
    )

    follower = rng.normal(
        0.0,
        1.0,
        n,
    )

    split = int(n * 0.7)

    follower[lag:split] = leader[: split - lag] + rng.normal(
        0.0,
        0.15,
        split - lag,
    )

    if relation_in_holdout:
        follower[split:] = leader[split - lag : n - lag] + rng.normal(
            0.0,
            0.15,
            n - split,
        )

    noise = rng.normal(
        0.0,
        1.0,
        n,
    )

    return pd.DataFrame(
        {
            "LEADER": leader,
            "FOLLOWER": follower,
            "NOISE": noise,
        }
    )


def test_load_prices_builds_wide_matrix(
    tmp_path: Path,
) -> None:
    path = tmp_path / "prices_round_1_day_0.csv"

    write_prices(
        path,
        [
            {
                "day": 0,
                "timestamp": 0,
                "product": "A",
                "mid_price": 100.0,
            },
            {
                "day": 0,
                "timestamp": 0,
                "product": "B",
                "mid_price": 200.0,
            },
            {
                "day": 0,
                "timestamp": 1,
                "product": "A",
                "mid_price": 101.0,
            },
            {
                "day": 0,
                "timestamp": 1,
                "product": "B",
                "mid_price": 201.0,
            },
        ],
    )

    wide = load_prices([path])

    assert list(wide.columns) == [
        "A",
        "B",
    ]

    assert (
        wide.loc[
            (
                0,
                1,
            ),
            "A",
        ]
        == 101.0
    )


def test_load_prices_rejects_missing_columns(
    tmp_path: Path,
) -> None:
    path = tmp_path / "prices.csv"

    pd.DataFrame(
        [
            {
                "day": 0,
                "timestamp": 0,
                "product": "A",
            }
        ]
    ).to_csv(
        path,
        sep=";",
        index=False,
    )

    with pytest.raises(
        DataValidationError,
        match="mid_price",
    ):
        load_prices([path])


def test_load_prices_rejects_duplicate_observations(
    tmp_path: Path,
) -> None:
    path = tmp_path / "prices.csv"

    row = {
        "day": 0,
        "timestamp": 0,
        "product": "A",
        "mid_price": 100.0,
    }

    write_prices(
        path,
        [
            row,
            row,
        ],
    )

    with pytest.raises(
        DataValidationError,
        match="duplicate",
    ):
        load_prices([path])


def test_load_prices_rejects_non_positive_mid_price(
    tmp_path: Path,
) -> None:
    path = tmp_path / "prices.csv"

    write_prices(
        path,
        [
            {
                "day": 0,
                "timestamp": 0,
                "product": "A",
                "mid_price": 0.0,
            }
        ],
    )

    with pytest.raises(
        DataValidationError,
        match="non-positive",
    ):
        load_prices([path])


def test_compute_returns_does_not_cross_day_boundary() -> None:
    index = pd.MultiIndex.from_tuples(
        [
            (
                0,
                0,
            ),
            (
                0,
                1,
            ),
            (
                1,
                0,
            ),
            (
                1,
                1,
            ),
        ],
        names=[
            "day",
            "timestamp",
        ],
    )

    wide = pd.DataFrame(
        {
            "A": [
                100.0,
                110.0,
                1000.0,
                1100.0,
            ]
        },
        index=index,
    )

    returns = compute_returns(wide)

    assert list(returns.index) == [
        (
            0,
            1,
        ),
        (
            1,
            1,
        ),
    ]

    assert returns.loc[
        (
            0,
            1,
        ),
        "A",
    ] == pytest.approx(np.log(1.1))

    assert returns.loc[
        (
            1,
            1,
        ),
        "A",
    ] == pytest.approx(np.log(1.1))


def test_benjamini_hochberg_matches_known_example() -> None:
    q = benjamini_hochberg(
        [
            0.01,
            0.04,
            0.03,
            0.002,
        ]
    )

    assert q == pytest.approx(
        [
            0.02,
            0.04,
            0.04,
            0.008,
        ]
    )


def test_benjamini_hochberg_rejects_invalid_p_value() -> None:
    with pytest.raises(
        ValueError,
        match="p-values",
    ):
        benjamini_hochberg(
            [
                0.1,
                1.1,
            ]
        )


def test_lag_correlation_finds_constructed_relation() -> None:
    returns = make_returns(
        n=500,
        lag=4,
    )

    pair = returns[
        [
            "LEADER",
            "FOLLOWER",
        ]
    ].copy()

    pair.columns = [
        "leader",
        "follower",
    ]

    (
        corr,
        p_value,
        n_effective,
    ) = lag_correlation(
        pair,
        4,
    )

    assert corr > 0.8
    assert p_value < 1e-20
    assert n_effective == 496


def test_lag_correlation_rejects_lag_not_smaller_than_sample() -> None:
    pair = pd.DataFrame(
        {
            "leader": np.arange(30),
            "follower": np.arange(30),
        }
    )

    with pytest.raises(
        ValueError,
        match=("smaller than sample size"),
    ):
        lag_correlation(
            pair,
            30,
        )


def test_run_study_confirms_persistent_relation_out_of_sample() -> None:
    returns = make_returns(
        n=700,
        lag=3,
        relation_in_holdout=True,
    )

    config = StudyConfig(
        max_lag=8,
        alpha=0.05,
        test_fraction=0.30,
        min_samples=300,
    )

    result = run_study(
        returns,
        [
            (
                "LEADER",
                "FOLLOWER",
            )
        ],
        config,
    )

    assert len(result.pairs) == 1

    row = result.pairs.iloc[0]

    assert row["selected_lag"] == 3

    assert bool(row["discovery_significant"])

    assert bool(row["holdout_significant"])

    assert bool(row["sign_stable"])

    assert bool(row["confirmed"])


def test_run_study_does_not_confirm_relation_that_disappears_in_holdout() -> None:
    returns = make_returns(
        n=700,
        lag=3,
        relation_in_holdout=False,
    )

    config = StudyConfig(
        max_lag=8,
        alpha=0.05,
        test_fraction=0.30,
        min_samples=300,
    )

    result = run_study(
        returns,
        [
            (
                "LEADER",
                "FOLLOWER",
            )
        ],
        config,
    )

    assert len(result.pairs) == 1

    row = result.pairs.iloc[0]

    assert bool(row["discovery_significant"])

    assert not bool(row["confirmed"])


def test_run_study_applies_discovery_fdr_across_all_pair_lag_tests() -> None:
    returns = make_returns(
        n=700,
        lag=2,
    )

    config = StudyConfig(
        max_lag=5,
        alpha=0.05,
        test_fraction=0.30,
        min_samples=300,
    )

    pairs = [
        (
            "LEADER",
            "FOLLOWER",
        ),
        (
            "LEADER",
            "NOISE",
        ),
    ]

    result = run_study(
        returns,
        pairs,
        config,
    )

    assert len(result.hypotheses) == 10

    assert (result.hypotheses["discovery_q_value"] >= result.hypotheses["discovery_p_value"]).all()


def test_run_study_records_insufficient_pairs_instead_of_crashing() -> None:
    returns = make_returns(
        n=80,
        lag=2,
    )

    config = StudyConfig(
        max_lag=5,
        alpha=0.05,
        test_fraction=0.30,
        min_samples=100,
    )

    result = run_study(
        returns,
        [
            (
                "LEADER",
                "FOLLOWER",
            )
        ],
        config,
    )

    assert result.pairs.empty

    assert len(result.skipped_pairs) == 1

    assert "insufficient aligned samples" in result.skipped_pairs.iloc[0]["reason"]


def test_pair_generation_is_directed_and_excludes_self_pairs() -> None:
    assert all_directed_pairs(
        [
            "A",
            "B",
            "C",
        ]
    ) == [
        (
            "A",
            "B",
        ),
        (
            "A",
            "C",
        ),
        (
            "B",
            "A",
        ),
        (
            "B",
            "C",
        ),
        (
            "C",
            "A",
        ),
        (
            "C",
            "B",
        ),
    ]

    assert leader_pairs(
        [
            "A",
            "B",
            "C",
        ],
        [
            "B",
        ],
    ) == [
        (
            "B",
            "A",
        ),
        (
            "B",
            "C",
        ),
    ]


def test_auto_select_leaders_uses_discovery_rows_only() -> None:
    returns = pd.DataFrame(
        {
            "A": np.concatenate(
                [
                    np.arange(
                        70,
                        dtype=float,
                    ),
                    np.zeros(30),
                ]
            ),
            "B": np.concatenate(
                [
                    np.zeros(70),
                    np.arange(
                        30,
                        dtype=float,
                    )
                    * 1000,
                ]
            ),
        }
    )

    assert auto_select_leaders(
        returns,
        1,
        0.30,
    ) == ["A"]


def test_study_config_rejects_invalid_values() -> None:
    with pytest.raises(
        ValueError,
        match="max_lag",
    ):
        StudyConfig(max_lag=0).validate()

    with pytest.raises(
        ValueError,
        match="alpha",
    ):
        StudyConfig(alpha=1.0).validate()

    with pytest.raises(
        ValueError,
        match="test_fraction",
    ):
        StudyConfig(test_fraction=0.05).validate()
