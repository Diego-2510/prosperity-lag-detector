from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REQUIRED_PRICE_COLUMNS = {"day", "timestamp", "product", "mid_price"}
MIN_EFFECTIVE_OBSERVATIONS = 20


class LagAnalysisError(RuntimeError):
    """Base class for expected analysis failures."""


class DataValidationError(LagAnalysisError):
    """Raised when an input file violates the expected data contract."""


@dataclass(frozen=True)
class StudyConfig:
    max_lag: int = 20
    alpha: float = 0.05
    test_fraction: float = 0.30
    min_samples: int = 150

    def validate(self) -> None:
        if self.max_lag < 1:
            raise ValueError("max_lag must be at least 1")

        if not 0 < self.alpha < 1:
            raise ValueError("alpha must be in (0, 1)")

        if not 0.1 <= self.test_fraction <= 0.5:
            raise ValueError("test_fraction must be in [0.1, 0.5]")

        if self.min_samples < 2 * MIN_EFFECTIVE_OBSERVATIONS:
            raise ValueError(f"min_samples must be at least {2 * MIN_EFFECTIVE_OBSERVATIONS}")


@dataclass(frozen=True)
class StudyResult:
    hypotheses: pd.DataFrame
    pairs: pd.DataFrame
    skipped_pairs: pd.DataFrame

    @property
    def confirmed(self) -> pd.DataFrame:
        if self.pairs.empty:
            return self.pairs.copy()

        return self.pairs[self.pairs["confirmed"]].copy()


def _validate_file_columns(
    frame: pd.DataFrame,
    path: Path,
) -> None:
    missing = sorted(REQUIRED_PRICE_COLUMNS.difference(frame.columns))

    if missing:
        raise DataValidationError(
            f"{path.name} is missing required column(s): {', '.join(missing)}"
        )


def _coerce_numeric(
    frame: pd.DataFrame,
    columns: Iterable[str],
    path: Path,
) -> None:
    for column in columns:
        try:
            frame[column] = pd.to_numeric(
                frame[column],
                errors="raise",
            )
        except (
            TypeError,
            ValueError,
        ) as exc:
            raise DataValidationError(
                f"{path.name} contains non-numeric values in '{column}'"
            ) from exc

        values = frame[column].to_numpy(
            dtype=float,
            na_value=np.nan,
        )

        if not np.isfinite(values).all():
            raise DataValidationError(f"{path.name} contains non-finite values in '{column}'")


def load_prices(
    files: Sequence[str | Path],
) -> pd.DataFrame:
    """Load Prosperity price CSVs into a time x product matrix."""
    paths = [Path(file).expanduser() for file in files]

    if not paths:
        raise DataValidationError("no price CSV files were provided")

    frames: list[pd.DataFrame] = []

    for path in sorted(paths):
        if not path.exists() or not path.is_file():
            raise DataValidationError(f"price file does not exist: {path}")

        try:
            frame = pd.read_csv(
                path,
                sep=";",
            )
        except (
            OSError,
            pd.errors.ParserError,
            pd.errors.EmptyDataError,
        ) as exc:
            raise DataValidationError(f"failed to read {path}: {exc}") from exc

        _validate_file_columns(
            frame,
            path,
        )

        frame = frame[
            [
                "day",
                "timestamp",
                "product",
                "mid_price",
            ]
        ].copy()

        _coerce_numeric(
            frame,
            (
                "day",
                "timestamp",
                "mid_price",
            ),
            path,
        )

        if frame.empty:
            continue

        if (frame["mid_price"] <= 0).any():
            raise DataValidationError(f"{path.name} contains non-positive mid_price values")

        if frame["product"].isna().any() or (frame["product"].astype(str).str.len() == 0).any():
            raise DataValidationError(f"{path.name} contains empty product values")

        frame["product"] = frame["product"].astype(str)

        frames.append(frame)

    if not frames:
        raise DataValidationError("price CSV files contain no rows")

    raw = pd.concat(
        frames,
        ignore_index=True,
    )

    duplicate_mask = raw.duplicated(
        subset=[
            "day",
            "timestamp",
            "product",
        ],
        keep=False,
    )

    if duplicate_mask.any():
        sample = raw.loc[
            duplicate_mask,
            [
                "day",
                "timestamp",
                "product",
            ],
        ].iloc[0]

        raise DataValidationError(
            "duplicate (day, timestamp, product) "
            "observation: "
            f"day={sample['day']}, "
            f"timestamp={sample['timestamp']}, "
            f"product={sample['product']}"
        )

    raw = raw.sort_values(
        [
            "day",
            "timestamp",
            "product",
        ],
        kind="stable",
    )

    wide = raw.pivot(
        index=[
            "day",
            "timestamp",
        ],
        columns="product",
        values="mid_price",
    )

    return wide.sort_index()


def compute_returns(
    wide: pd.DataFrame,
) -> pd.DataFrame:
    """Compute within-day log returns."""
    if wide.empty:
        raise DataValidationError("price matrix is empty")

    if not isinstance(
        wide.index,
        pd.MultiIndex,
    ) or list(wide.index.names)[:2] != [
        "day",
        "timestamp",
    ]:
        raise DataValidationError("price matrix index must be MultiIndex ['day', 'timestamp']")

    numeric = wide.astype(float)

    if (numeric <= 0).any(axis=None):
        raise DataValidationError("mid prices must be strictly positive before log returns")

    log_prices = np.log(numeric)

    returns = log_prices.groupby(
        level="day",
        group_keys=False,
    ).diff()

    returns = returns.replace(
        [
            np.inf,
            -np.inf,
        ],
        np.nan,
    )

    return returns.dropna(how="all")


def benjamini_hochberg(
    p_values: Sequence[float],
) -> np.ndarray:
    """Return Benjamini-Hochberg adjusted q-values."""
    p = np.asarray(
        p_values,
        dtype=float,
    )

    q = np.full_like(
        p,
        np.nan,
        dtype=float,
    )

    finite = np.isfinite(p)

    if not finite.any():
        return q

    finite_p = p[finite]

    if ((finite_p < 0) | (finite_p > 1)).any():
        raise ValueError("p-values must be in [0, 1]")

    order = np.argsort(
        finite_p,
        kind="stable",
    )

    ranked = finite_p[order]
    m = len(ranked)

    adjusted = (
        ranked
        * m
        / np.arange(
            1,
            m + 1,
        )
    )

    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]

    adjusted = np.clip(
        adjusted,
        0.0,
        1.0,
    )

    restored = np.empty_like(adjusted)

    restored[order] = adjusted

    q[finite] = restored

    return q


def _align_pair(
    returns: pd.DataFrame,
    leader: str,
    follower: str,
) -> pd.DataFrame:
    if leader not in returns.columns:
        raise ValueError(f"unknown leader: {leader}")

    if follower not in returns.columns:
        raise ValueError(f"unknown follower: {follower}")

    if leader == follower:
        raise ValueError("leader and follower must differ")

    pair = (
        returns[
            [
                leader,
                follower,
            ]
        ]
        .dropna()
        .copy()
    )

    pair.columns = [
        "leader",
        "follower",
    ]

    return pair.sort_index(kind="stable")


def _split_pair(
    returns: pd.DataFrame,
    leader: str,
    follower: str,
    config: StudyConfig,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    int,
]:
    split_index = int(np.floor(len(returns) * (1.0 - config.test_fraction)))

    discovery = _align_pair(
        returns.iloc[:split_index],
        leader,
        follower,
    )

    holdout = _align_pair(
        returns.iloc[split_index:],
        leader,
        follower,
    )

    aligned_samples = len(discovery) + len(holdout)

    if aligned_samples < config.min_samples:
        raise ValueError(f"insufficient aligned samples: {aligned_samples} < {config.min_samples}")

    minimum_split_size = config.max_lag + MIN_EFFECTIVE_OBSERVATIONS

    if len(discovery) < minimum_split_size:
        raise ValueError(
            "discovery split too small for "
            "requested max_lag: "
            f"{len(discovery)} "
            f"< {minimum_split_size}"
        )

    if len(holdout) < minimum_split_size:
        raise ValueError(
            f"holdout split too small for requested max_lag: {len(holdout)} < {minimum_split_size}"
        )

    return (
        discovery,
        holdout,
        aligned_samples,
    )


def lag_correlation(
    pair: pd.DataFrame,
    lag: int,
) -> tuple[
    float,
    float,
    int,
]:
    """Test corr(leader[t], follower[t + lag])."""
    if lag < 1:
        raise ValueError("lag must be at least 1")

    if lag >= len(pair):
        raise ValueError(f"lag must be smaller than sample size: {lag} >= {len(pair)}")

    x = pair["leader"].to_numpy(dtype=float)[:-lag]

    y = pair["follower"].to_numpy(dtype=float)[lag:]

    n_effective = len(x)

    if n_effective < MIN_EFFECTIVE_OBSERVATIONS:
        raise ValueError(
            "not enough effective observations "
            "after applying lag: "
            f"{n_effective} "
            f"< {MIN_EFFECTIVE_OBSERVATIONS}"
        )

    if np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
        return (
            0.0,
            1.0,
            n_effective,
        )

    result = stats.pearsonr(
        x,
        y,
    )

    return (
        float(result.statistic),
        float(result.pvalue),
        n_effective,
    )


def _empty_hypotheses() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "leader",
            "follower",
            "lag",
            "discovery_corr",
            "discovery_p_value",
            "discovery_q_value",
            "discovery_significant",
            "discovery_n_effective",
        ]
    )


def _empty_pairs() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "leader",
            "follower",
            "selected_lag",
            "discovery_corr",
            "discovery_p_value",
            "discovery_q_value",
            "discovery_significant",
            "holdout_corr",
            "holdout_p_value",
            "holdout_q_value",
            "holdout_significant",
            "sign_stable",
            "confirmed",
            "aligned_samples",
            "discovery_samples",
            "holdout_samples",
        ]
    )


def run_study(
    returns: pd.DataFrame,
    pairs: Sequence[
        tuple[
            str,
            str,
        ]
    ],
    config: StudyConfig,
) -> StudyResult:
    """Run discovery FDR and fixed-lag OOS confirmation."""
    config.validate()

    if not pairs:
        return StudyResult(
            _empty_hypotheses(),
            _empty_pairs(),
            pd.DataFrame(),
        )

    hypotheses_records: list[
        dict[
            str,
            object,
        ]
    ] = []

    split_cache: dict[
        tuple[
            str,
            str,
        ],
        tuple[
            pd.DataFrame,
            pd.DataFrame,
            int,
        ],
    ] = {}

    skipped_records: list[
        dict[
            str,
            str,
        ]
    ] = []

    for (
        leader,
        follower,
    ) in pairs:
        try:
            (
                discovery,
                holdout,
                aligned_samples,
            ) = _split_pair(
                returns,
                leader,
                follower,
                config,
            )
        except ValueError as exc:
            skipped_records.append(
                {
                    "leader": leader,
                    "follower": follower,
                    "reason": str(exc),
                }
            )

            continue

        split_cache[
            (
                leader,
                follower,
            )
        ] = (
            discovery,
            holdout,
            aligned_samples,
        )

        for lag in range(
            1,
            config.max_lag + 1,
        ):
            (
                corr,
                p_value,
                n_effective,
            ) = lag_correlation(
                discovery,
                lag,
            )

            hypotheses_records.append(
                {
                    "leader": leader,
                    "follower": follower,
                    "lag": lag,
                    "discovery_corr": corr,
                    "discovery_p_value": p_value,
                    "discovery_n_effective": (n_effective),
                }
            )

    if not hypotheses_records:
        return StudyResult(
            _empty_hypotheses(),
            _empty_pairs(),
            pd.DataFrame(skipped_records),
        )

    hypotheses = pd.DataFrame(hypotheses_records)

    hypotheses["discovery_q_value"] = benjamini_hochberg(hypotheses["discovery_p_value"].to_numpy())

    hypotheses["discovery_significant"] = hypotheses["discovery_q_value"] <= config.alpha

    candidate_rows: list[
        dict[
            str,
            object,
        ]
    ] = []

    for (
        leader,
        follower,
    ), group in hypotheses.groupby(
        [
            "leader",
            "follower",
        ],
        sort=True,
    ):
        selected_index = group["discovery_corr"].abs().idxmax()

        selected = hypotheses.loc[selected_index]

        (
            discovery,
            holdout,
            aligned_samples,
        ) = split_cache[
            (
                leader,
                follower,
            )
        ]

        candidate_rows.append(
            {
                "leader": leader,
                "follower": follower,
                "selected_lag": int(selected["lag"]),
                "discovery_corr": float(selected["discovery_corr"]),
                "discovery_p_value": float(selected["discovery_p_value"]),
                "discovery_q_value": float(selected["discovery_q_value"]),
                "discovery_significant": bool(selected["discovery_significant"]),
                "holdout_corr": np.nan,
                "holdout_p_value": np.nan,
                "holdout_q_value": np.nan,
                "holdout_significant": False,
                "sign_stable": False,
                "confirmed": False,
                "aligned_samples": (aligned_samples),
                "discovery_samples": len(discovery),
                "holdout_samples": len(holdout),
            }
        )

    pair_results = pd.DataFrame(candidate_rows)

    discovery_candidates = pair_results["discovery_significant"]

    confirmation_indices: list[int] = []

    confirmation_p_values: list[float] = []

    for index in discovery_candidates.index:
        row = pair_results.loc[index]

        (
            discovery,
            holdout,
            _,
        ) = split_cache[
            (
                row["leader"],
                row["follower"],
            )
        ]

        del discovery

        (
            corr,
            p_value,
            _,
        ) = lag_correlation(
            holdout,
            int(row["selected_lag"]),
        )

        pair_results.loc[
            index,
            "holdout_corr",
        ] = corr

        pair_results.loc[
            index,
            "holdout_p_value",
        ] = p_value

        confirmation_indices.append(index)

        confirmation_p_values.append(p_value)

    if confirmation_indices:
        q_values = benjamini_hochberg(confirmation_p_values)

        for (
            index,
            q_value,
        ) in zip(
            confirmation_indices,
            q_values,
            strict=True,
        ):
            pair_results.loc[
                index,
                "holdout_q_value",
            ] = q_value

            holdout_significant = bool(q_value <= config.alpha)

            pair_results.loc[
                index,
                "holdout_significant",
            ] = holdout_significant

            discovery_corr = float(
                pair_results.loc[
                    index,
                    "discovery_corr",
                ]
            )

            holdout_corr = float(
                pair_results.loc[
                    index,
                    "holdout_corr",
                ]
            )

            sign_stable = bool(
                discovery_corr != 0
                and holdout_corr != 0
                and np.sign(discovery_corr) == np.sign(holdout_corr)
            )

            pair_results.loc[
                index,
                "sign_stable",
            ] = sign_stable

            pair_results.loc[
                index,
                "confirmed",
            ] = holdout_significant and sign_stable

    pair_results = pair_results.sort_values(
        [
            "confirmed",
            "discovery_q_value",
            "leader",
            "follower",
        ],
        ascending=[
            False,
            True,
            True,
            True,
        ],
        kind="stable",
    ).reset_index(drop=True)

    hypotheses = hypotheses.sort_values(
        [
            "discovery_q_value",
            "leader",
            "follower",
            "lag",
        ],
        kind="stable",
    ).reset_index(drop=True)

    skipped = pd.DataFrame(
        skipped_records,
        columns=[
            "leader",
            "follower",
            "reason",
        ],
    )

    return StudyResult(
        hypotheses,
        pair_results,
        skipped,
    )


def all_directed_pairs(
    columns: Sequence[str],
) -> list[
    tuple[
        str,
        str,
    ]
]:
    assets = list(columns)

    return [
        (
            leader,
            follower,
        )
        for leader in assets
        for follower in assets
        if leader != follower
    ]


def leader_pairs(
    columns: Sequence[str],
    leaders: Sequence[str],
) -> list[
    tuple[
        str,
        str,
    ]
]:
    assets = list(columns)

    unknown = sorted(set(leaders).difference(assets))

    if unknown:
        raise ValueError("unknown leader(s): " + ", ".join(unknown))

    return [
        (
            leader,
            follower,
        )
        for leader in leaders
        for follower in assets
        if leader != follower
    ]


def auto_select_leaders(
    returns: pd.DataFrame,
    count: int,
    test_fraction: float,
) -> list[str]:
    """Select high-variance leaders using discovery rows only."""
    if count < 1:
        raise ValueError("count must be at least 1")

    if count > len(returns.columns):
        raise ValueError("count cannot exceed number of assets")

    if not (0.1 <= test_fraction <= 0.5):
        raise ValueError("test_fraction must be in [0.1, 0.5]")

    split_index = int(np.floor(len(returns) * (1.0 - test_fraction)))

    discovery = returns.iloc[:split_index]

    variances = discovery.var(skipna=True).sort_values(ascending=False)

    return variances.head(count).index.tolist()
