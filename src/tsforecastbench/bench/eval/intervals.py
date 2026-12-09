"""Bootstrap intervals for the matrix scores, recomputed from the forecast snapshots.

Each cell's score pools the errors of every forecast start. Neighbouring starts share
part of their forecast window, so their errors are correlated. A circular block bootstrap
resamples runs of consecutive starts together, which keeps that correlation inside each
resample. A block covers at least one horizon of time, so starts whose windows overlap
always travel together.

The interval is the score plus or minus a t-quantile times the bootstrap standard
deviation. The t-quantile has one degree of freedom fewer than the number of blocks the
test span holds. A test span of few blocks gives few independent pieces of evidence, and
plain bootstrap percentiles came out too narrow there: on synthetic AR(1) errors they
covered the true value 70-90% of the time where 95% was asked for. The t-quantile brings
coverage to 87-96% in the same setups. It still falls short, at about 75%, when the
errors stay correlated for several horizons and the test span holds few of them.

Every cell of a case is resampled with the same draws. The difference between two cells is
taken resample by resample, which gives an interval on that difference. Two cells whose
difference interval contains 0 cannot be told apart. Each cell lists every other cell of its
case it is tied with, so the app can compare any cell with whichever cell is best in the
current view.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

from tsforecastbench.bench.eval.metrics import POOLED_METRICS, pooled_metrics

N_BOOT = 1000
LEVEL = 0.95
CELL_KEY = ["case_id", "method", "used_extended_history"]


def block_length(origin_ds: pd.Series, horizon: pd.Timedelta) -> int:
    """Consecutive starts per block: enough to span one horizon, and at least the usual
    n^(1/3) for a block bootstrap, capped at the number of starts."""
    n = len(origin_ds)
    if n < 2:
        return 1
    spacing = pd.Series(origin_ds).sort_values().diff().dropna().median()
    overlap = math.ceil(horizon / spacing) if spacing > pd.Timedelta(0) else n
    return int(min(n, max(overlap, math.ceil(n ** (1 / 3)))))


def resample_indices(n: int, block: int, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """`(n_boot, n)` start positions: each row joins blocks of `block` consecutive starts,
    beginning at random places and wrapping from the last start to the first, and cuts
    the result to `n`."""
    n_blocks = math.ceil(n / block)
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    rows = (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)
    return rows[:, :n] % n


def _per_origin(cell: pd.DataFrame, origins: tuple) -> list[tuple[np.ndarray, ...]]:
    """Each start's observed points as (y, y_hat, y_persistence, y_mean)."""
    by_origin = dict(tuple(cell.groupby("origin_ds", sort=False)))
    cols = ["y", "y_hat", "y_persistence", "y_mean"]
    return [tuple(by_origin[o][c].to_numpy(dtype=float) for c in cols) for o in origins]


def _scores(parts: list[tuple[np.ndarray, ...]], mase_scale: float) -> np.ndarray:
    pooled = [np.concatenate(arrays) for arrays in zip(*parts, strict=True)]
    metrics = pooled_metrics(*pooled, mase_scale=mase_scale)
    return np.array([metrics[m] for m in POOLED_METRICS])


def _interval(point: float, samples: np.ndarray, t_quantile: float) -> tuple[float, float]:
    spread = t_quantile * float(np.nanstd(samples, ddof=1))
    return point - spread, point + spread


def cell_name(method: str, used_extended_history: bool) -> str:
    """How a cell is named in `tied_with` and `incomparable_with`: the method, plus
    `|extended` for its extended-history fit."""
    return f"{method}|extended" if used_extended_history else method


def case_intervals(
    snaps: pd.DataFrame,
    mase_scale: float,
    horizon: pd.Timedelta,
    n_boot: int = N_BOOT,
    level: float = LEVEL,
    seed: int = 0,
) -> pd.DataFrame:
    """Interval for every cell of one case, and the cells it cannot be told apart from.

    `snaps` holds one case's snapshots.

    Columns: the cell key, `metric`, `value` (the point score), `ci_low`, `ci_high`,
    `tied_with` and `incomparable_with`. `tied_with` names (see `cell_name`) every other
    cell whose difference interval from this one contains 0. `incomparable_with` names the
    cells forecast from other starts than this one, which cannot be resampled together.
    The interval is NaN, and both lists are empty, when the test span holds fewer than 2
    blocks.
    """
    observed = snaps[snaps["y"].notna()]
    cells = {key: cell for key, cell in observed.groupby(CELL_KEY, sort=True)}
    origin_sets = {key: tuple(sorted(cell["origin_ds"].unique())) for key, cell in cells.items()}

    # Cells forecast from the same starts share one set of draws.
    draws: dict[tuple, np.ndarray] = {}
    t_quantiles: dict[tuple, float] = {}
    for origins in set(origin_sets.values()):
        block = block_length(pd.Series(origins), horizon)
        n_blocks = len(origins) // block
        draws[origins] = resample_indices(len(origins), block, n_boot, np.random.default_rng(seed))
        t_quantiles[origins] = (
            float(stats.t.ppf(0.5 + level / 2.0, n_blocks - 1)) if n_blocks >= 2 else math.nan
        )

    point: dict[tuple, np.ndarray] = {}
    boot: dict[tuple, np.ndarray] = {}
    for key, cell in cells.items():
        origins = origin_sets[key]
        parts = _per_origin(cell, origins)
        point[key] = _scores(parts, mase_scale)
        boot[key] = np.array(
            [_scores([parts[i] for i in row], mase_scale) for row in draws[origins]]
        )

    keys = list(cells)
    names = {key: cell_name(key[1], key[2]) for key in keys}
    rows = []
    for j, metric in enumerate(POOLED_METRICS):
        for key in keys:
            q = t_quantiles[origin_sets[key]]
            low, high = _interval(point[key][j], boot[key][:, j], q)
            tied, incomparable = [], []
            for other in keys:
                if other == key:
                    continue
                if origin_sets[other] != origin_sets[key]:
                    incomparable.append(names[other])
                    continue
                diff_low, diff_high = _interval(
                    point[key][j] - point[other][j], boot[key][:, j] - boot[other][:, j], q
                )
                if diff_low <= 0 <= diff_high:
                    tied.append(names[other])
            rows.append(
                {
                    **dict(zip(CELL_KEY, key, strict=True)),
                    "metric": metric,
                    "value": float(point[key][j]),
                    "ci_low": low,
                    "ci_high": high,
                    "tied_with": tied,
                    "incomparable_with": incomparable,
                }
            )
    return pd.DataFrame(rows)


INTERVAL_COLUMNS = ["ci_low", "ci_high", "tied_with", "incomparable_with"]


def matrix_intervals(
    results: pd.DataFrame,
    snapshots: pd.DataFrame,
    n_boot: int = N_BOOT,
) -> pd.DataFrame:
    """`results` with `INTERVAL_COLUMNS` added from the bootstrap of each case's snapshots.

    Each case's MASE scale is read off its rows (MAE over MASE) and its horizon from the
    `horizon` column, so the intervals use the same denominators as the scores. A cell
    with no snapshots, such as a failed run, keeps NaN intervals and no tie lists.
    """
    frames = []
    for case_id, case_snaps in snapshots.groupby("case_id", sort=True):
        rows = results[(results["case_id"] == case_id) & ~results["used_extended_history"]]
        mae = rows[rows["metric"] == "MAE"].set_index("method")["value"]
        mase = rows[rows["metric"] == "MASE"].set_index("method")["value"]
        ratio = (mae / mase).dropna()
        if ratio.empty:
            continue
        horizon = pd.Timedelta(rows["horizon"].iloc[0])
        print(f"[intervals] {case_id}: {case_snaps['method'].nunique()} method(s)")
        frames.append(
            case_intervals(
                case_snaps,
                mase_scale=float(ratio.iloc[0]),
                horizon=horizon,
                n_boot=n_boot,
            )
        )
    if not frames:
        return results.assign(ci_low=np.nan, ci_high=np.nan, tied_with=None, incomparable_with=None)
    intervals = pd.concat(frames, ignore_index=True)
    key = [*CELL_KEY, "metric"]
    merged = results.merge(intervals[[*key, *INTERVAL_COLUMNS]], on=key, how="left")
    return merged
