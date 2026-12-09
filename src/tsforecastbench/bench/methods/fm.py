"""Time-series foundation models (zero-shot).

Wraps pretrained TSFMs behind the common Forecaster interface. These answer the KER5
question directly: does a model pretrained on huge corpora, with *no* case-specific
training, compete with the tuned baselines?

Each model's dependency is optional and imported lazily, so the rest of the benchmark
runs without any of them; a method whose library is absent is skipped (status=error) by
the eval loop rather than breaking the run. Pretrained weights are loaded once and cached
across every case and origin. Each wrapper conditions only on the target's recent history
by default. Chronos-2, TimesFM-2.5, Moirai-2.0 and t0-gamma also ship a `+exo` variant
(`use_exogenous=True`) that additionally feeds the case's declared covariates to the
model's native covariate mechanism, mirroring the windowed-ML `+exo` pair in `ml.py` —
future covariate values are a perfect-forecast proxy supplied by the eval loop, not a real
forecast of those covariates. Chronos-Bolt has no covariate mechanism, so it stays
univariate-only.

  - Chronos-Bolt / Chronos-2 (Amazon) — `chronos-forecasting`.
  - TimesFM 2.5 (Google) — `timesfm`.
  - Moirai-2.0 (Salesforce) — `uni2ts`.
  - t0-gamma (The Forecasting Company) — `tfc-t0`.

All four libraries install together via the single `fm` extra (`uv sync --extra fm`); see
`pyproject.toml` for why that extra caps the project at Python < 3.13. All five models are
CPU-capable; all but Chronos-Bolt are slow on CPU, so pair them with a small `--origins` when
running without a GPU.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tsforecastbench.bench.methods.base import Forecaster
from tsforecastbench.bench.methods.ml import _exo_cols, _fit_len, _naive_ds
from tsforecastbench.bench.methods.scorecard import (
    Capabilities,
    ForecastStrategy,
    GrowthShape,
    Level,
    RunningCost,
    Scorecard,
)
from tsforecastbench.data.schema import Case

_PIPELINE_CACHE: dict = {}
_TIMESFM_CACHE: dict = {}
_MOIRAI_CACHE: dict = {}


def _future_covariate(
    col: str, hist_series: pd.Series, horizon: int, future_exog: pd.DataFrame | None
) -> np.ndarray:
    """Perfect-forecast-proxy future values for one declared covariate.

    Same convention `_WindowedMLBase._future_X` uses: `future_exog` (supplied by the eval
    loop) stands in for a real forecast of the covariate, falling back to the last
    observed value when the column is absent or too short.
    """
    numeric = pd.to_numeric(hist_series, errors="coerce")
    fallback = float(numeric.ffill().iloc[-1]) if numeric.notna().any() else 0.0
    if future_exog is not None and col in future_exog.columns:
        vals = _fit_len(
            pd.to_numeric(future_exog[col], errors="coerce").to_numpy(), horizon, fallback
        )
    else:
        vals = np.full(horizon, fallback)
    return np.where(np.isfinite(vals), vals, fallback)


def _load_pipeline(model_name: str):
    if model_name not in _PIPELINE_CACHE:
        import torch
        from chronos import BaseChronosPipeline

        _PIPELINE_CACHE[model_name] = BaseChronosPipeline.from_pretrained(
            model_name,
            device_map="cpu",
            torch_dtype=torch.float32,
        )
    return _PIPELINE_CACHE[model_name]


def _load_chronos2_pipeline(model_name: str):
    if model_name not in _PIPELINE_CACHE:
        import torch
        from chronos import Chronos2Pipeline

        _PIPELINE_CACHE[model_name] = Chronos2Pipeline.from_pretrained(
            model_name,
            device_map="cpu",
            torch_dtype=torch.float32,
        )
    return _PIPELINE_CACHE[model_name]


_T0_CACHE: dict = {}

# t0-gamma's checkpoint records no context limit and tfc-t0 sets none: its position
# encodings are computed on the fly, so any length runs. 8,192 is the context its authors
# feed it in their own GIFT-Eval notebooks, the only published figure, and the same cap
# Chronos-2 carries.
T0_CONTEXT_LENGTH = 8192


def _load_t0(model_name: str):
    if model_name not in _T0_CACHE:
        from t0 import T0Forecaster

        _T0_CACHE[model_name] = T0Forecaster.from_pretrained(model_name).to("cpu").eval()
    return _T0_CACHE[model_name]


_TIMESFM_MODEL_CACHE: dict = {}


def _load_timesfm_model(model_name: str):
    # The expensive step: reads the checkpoint's weights. Kept separate from .compile()
    # below so a new per-case context length never forces a reload.
    if model_name not in _TIMESFM_MODEL_CACHE:
        import timesfm

        _TIMESFM_MODEL_CACHE[model_name] = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
            model_name
        )
    return _TIMESFM_MODEL_CACHE[model_name]


def _round_to_patch(n: int, patch: int, cap: int) -> int:
    """Round `n` up to a whole multiple of `patch` -- compile() does this internally and
    silently (verified: requesting max_context=336 with patch=32 compiles a shape of
    352), so rounding here keeps the array sliced for `inputs` in sync with the exact
    shape compile() actually bakes in. Rounds down instead if rounding up would exceed
    `cap` (compile() requires max_context + max_horizon <= context_limit).
    """
    rounded_up = -(-n // patch) * patch
    return rounded_up if rounded_up <= cap else (cap // patch) * patch


def _timesfm_context_len(model, n_available: int, max_horizon: int) -> int:
    # Full available history, capped at the model's real limit (compile() requires
    # max_context + max_horizon <= context_limit). Rounding up can overshoot the available
    # length by at most patch-1 steps -- well under the full-patch (32-step) shortfall that
    # makes compile()'s baked-in shape return all-NaN, so it stays safe.
    cap = model.model.config.context_limit - max_horizon
    target = min(n_available, cap)
    return _round_to_patch(target, model.model.config.input_patch_len, cap)


def _load_timesfm(
    model_name: str, max_context: int, max_horizon: int, return_backcast: bool = False
):
    # Compilation bakes in the context/horizon caps, so a new context length needs a new
    # compile.
    # `return_backcast` is a separate bucket dimension: `forecast_with_covariates` requires
    # it True to fit the xreg regressor, but turning it on changes what plain `forecast()`
    # returns (backcast prepended to the horizon, not just the horizon) — so the
    # covariate-fitting model must never be reused for a univariate call, and vice versa.
    # Each bucket miss is a `copy.copy` of the shared loaded model (weights stay shared,
    # verified empirically: two copies compiled at different shapes coexist and produce
    # correct, non-cross-contaminating results) plus a fresh `.compile()`, not a checkpoint
    # reload. The context grows with the origin, so only the latest shape per key is kept:
    # origins run in time order and an earlier, shorter shape is never asked for again.
    key = (model_name, max_horizon, return_backcast)
    cached = _TIMESFM_CACHE.get(key)
    if cached is None or cached[0] != max_context:
        import copy

        import timesfm

        variant = copy.copy(_load_timesfm_model(model_name))
        variant.compile(
            timesfm.ForecastConfig(
                max_context=max_context,
                max_horizon=max_horizon,
                normalize_inputs=True,
                use_continuous_quantile_head=True,
                force_flip_invariance=True,
                infer_is_positive=True,
                fix_quantile_crossing=True,
                return_backcast=return_backcast,
            )
        )
        _TIMESFM_CACHE[key] = (max_context, variant)
    return _TIMESFM_CACHE[key][1]


def _load_moirai_module(model_name: str):
    # Only the pretrained weights are cached; the Moirai2Forecast wrapper bakes in the
    # prediction length, so it is rebuilt per predict call (cheap next to the weights).
    if model_name not in _MOIRAI_CACHE:
        from uni2ts.model.moirai2 import Moirai2Module

        _MOIRAI_CACHE[model_name] = Moirai2Module.from_pretrained(model_name)
    return _MOIRAI_CACHE[model_name]


class ChronosForecaster(Forecaster):
    """Zero-shot Chronos-Bolt point forecast (predictive median).

    Univariate: the model conditions only on the target's recent context. Requires the
    optional `chronos-forecasting` dependency; methods are skipped (status=error) by the
    eval loop if it is not installed, so this never breaks a default run.
    """

    name = "Chronos-Bolt"
    family = "fm"
    is_probabilistic = True
    library = "chronos-forecasting (Amazon Chronos-Bolt) + torch"
    compute_profile = (
        "CPU-capable; zero-shot, so there's no per-case training — one forward "
        "pass per prediction. The pretrained model is loaded once and cached "
        "across every case and origin."
    )
    limitations = (
        "Zero-shot: never learns anything case-specific, only what it picked up "
        "from pretraining on other series. "
        "Its running cost is inference alone, but standing it up means pulling "
        "the pretrained weights down and holding them in memory. "
        "Univariate — ignores exogenous inputs. "
        "Conditions on a fixed window sized to the case's pre-test history, capped at the "
        "most recent 2,048 points (context_length). Labeled Direct below because this "
        "benchmark issues one predict_quantiles() call for the full horizon — that "
        "describes this calling interface only, not whether the pretrained decoder "
        "generates internally autoregressively, which isn't verified against the pinned "
        "chronos-forecasting version."
    )
    code_snippet = (
        "from chronos import BaseChronosPipeline\n\n"
        'pipe = BaseChronosPipeline.from_pretrained("amazon/chronos-bolt-small", device_map="cpu")\n'
        "quantiles, _mean = pipe.predict_quantiles(\n"
        "    inputs=context,                  # last 2048 observed values\n"
        "    prediction_length=horizon,\n"
        "    quantile_levels=[0.1, 0.5, 0.9],\n"
        ")\n"
        "y_hat = quantiles[..., 1]            # median"
    )

    # No covariate mechanism at all, unlike the other three — Chronos-Bolt stays univariate.
    capabilities = Capabilities(
        trend=True, seasonality=True, multiple_seasonality=True, exogenous=False
    )
    # See the limitations note: this describes this benchmark's one-call interface only.
    forecast_strategy = ForecastStrategy.DIRECT
    # Zero-shot, so there is no fit to pay for, and at ~55ms per forecast a thousand of them
    # still come in under a minute -- the cheapest foundation model here to actually run.
    # Flat: one forward pass over a fixed context, so record length barely enters.
    scorecard = Scorecard(
        history_requirements=Level.LOW,
        interpretability=Level.LOW,
        running_cost=RunningCost(level=Level.LOW, growth=GrowthShape.FLAT),
        tuning_effort=Level.LOW,
    )

    def __init__(self, model_name: str = "amazon/chronos-bolt-small", context_length: int = 2048):
        self.model_name = model_name
        # Chronos-Bolt's real context_length -- unlike Chronos-2/TimesFM/Moirai it isn't read
        # from the library since 2048 already matches the checkpoint.
        self.context_length = context_length

    def fit(self, case: Case, train: pd.DataFrame, val: pd.DataFrame) -> None:
        # Zero-shot: no case-specific training. Each forecast reads the history up to its
        # origin, as far back as the model's context limit (gh #120).
        pass

    def predict(
        self,
        case: Case,
        history: pd.DataFrame,
        horizon: int,
        future_exog: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        import torch

        y = pd.to_numeric(history["y"], errors="coerce").ffill().bfill().to_numpy(dtype=float)
        ctx_len = min(len(y), self.context_length)
        context = y[-ctx_len:]
        pipe = _load_pipeline(self.model_name)
        ctx = torch.tensor(context, dtype=torch.float32)
        # predict_quantiles -> (quantiles [B, H, Q], mean [B, H]); take the median quantile
        quantiles, _mean = pipe.predict_quantiles(
            inputs=ctx,
            prediction_length=horizon,
            quantile_levels=[0.1, 0.5, 0.9],
        )
        y_hat = quantiles[0, :, 1].cpu().numpy().astype(np.float64)
        future = self._future_index(case, history["ds"].max(), horizon)
        return pd.DataFrame({"ds": future, "y_hat": y_hat})


class Chronos2Forecaster(Forecaster):
    """Zero-shot Chronos-2 point forecast (predictive median).

    The successor to Chronos-Bolt: a single encoder-only model that natively handles
    univariate, multivariate and covariate-informed forecasting. Here it runs univariate,
    conditioning only on the target's recent context. Requires the optional
    `chronos-forecasting` dependency (same `fm` extra as Chronos-Bolt); methods are
    skipped (status=error) by the eval loop if it is not installed.
    """

    name = "Chronos-2"
    family = "fm"
    is_probabilistic = True
    library = "chronos-forecasting (Amazon Chronos-2) + torch"
    compute_profile = (
        "CPU-capable but slower than Chronos-Bolt (120M params); zero-shot, so there's "
        "no per-case training — one forward pass per prediction via the DataFrame API. "
        "The pretrained model is loaded once and cached across every case and origin."
    )
    limitations = (
        "Zero-shot: never learns anything case-specific, only what it picked up from "
        "pretraining on other series. "
        "Its running cost is inference alone, but standing it up means pulling "
        "120M pretrained parameters down and holding them in memory. "
        "Univariate by default — Chronos-2 supports "
        "covariates natively, and the +exo variant feeds the case's declared covariates "
        "to `predict_df` as past+future covariate columns, using a perfect-forecast "
        "proxy (not a real forecast of those covariates) for the future values. "
        "Conditions on a fixed window sized to the case's pre-test history, capped at "
        "`context_length` points. Labeled Direct below because this benchmark issues one "
        "predict_df() call for the full horizon — that describes this calling interface "
        "only, not whether the pretrained decoder generates internally autoregressively, "
        "which isn't verified against the pinned chronos-forecasting version."
    )
    code_snippet = (
        "from chronos import Chronos2Pipeline\n\n"
        'pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cpu")\n'
        "pred = pipe.predict_df(\n"
        "    context_df,                      # id / timestamp / target (+ covariate) columns\n"
        "    future_df=future_df,             # +exo: future covariate values (id/timestamp/cols)\n"
        "    prediction_length=horizon,\n"
        "    quantile_levels=[0.1, 0.5, 0.9],\n"
        '    id_column="id",\n'
        '    timestamp_column="timestamp",\n'
        '    target="target",\n'
        ")\n"
        'y_hat = pred["predictions"]          # median'
    )

    # Supports covariates natively; the +exo variant switches them on.
    capabilities = Capabilities(
        trend=True, seasonality=True, multiple_seasonality=True, exogenous=True
    )
    # See the limitations note: this describes this benchmark's one-call interface only.
    forecast_strategy = ForecastStrategy.DIRECT
    # Zero-shot fit, but ~0.65s per forecast at 120M parameters, so a thousand forecasts cost
    # ~11 minutes. All of the cost is inference, which is where a foundation model's bill
    # lands.
    scorecard = Scorecard(
        history_requirements=Level.LOW,
        interpretability=Level.LOW,
        running_cost=RunningCost(level=Level.MEDIUM, growth=GrowthShape.FLAT),
        tuning_effort=Level.LOW,
    )

    use_exogenous: bool = False

    def __init__(self, model_name: str = "amazon/chronos-2", context_length: int | None = None):
        self.model_name = model_name
        # None resolves to the loaded checkpoint's real context_length (predict()),
        # rather than guessing a number that may go stale across checkpoint releases.
        self.context_length = context_length
        self.uses_exogenous = self.use_exogenous

    def fit(self, case: Case, train: pd.DataFrame, val: pd.DataFrame) -> None:
        # Zero-shot; see ChronosForecaster.fit.
        pass

    def predict(
        self,
        case: Case,
        history: pd.DataFrame,
        horizon: int,
        future_exog: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        pipe = _load_chronos2_pipeline(self.model_name)
        cap = self.context_length or pipe.model_context_length
        ctx_len = min(len(history), cap)
        y = pd.to_numeric(history["y"], errors="coerce").ffill().bfill().to_numpy(dtype=float)
        # chronos-forecasting >= 2.3 reads timestamps as int64 and rejects tz-aware ones.
        ds = pd.DatetimeIndex(pd.to_datetime(history["ds"], utc=True)).tz_convert(None)
        context_df = pd.DataFrame(
            {
                "id": 0,
                "timestamp": ds[-ctx_len:],
                "target": y[-ctx_len:],
            }
        )
        exo = [c for c in _exo_cols(case) if c in history.columns] if self.use_exogenous else []
        future = self._future_index(case, history["ds"].max(), horizon)
        future_df = None
        if exo:
            tail = history.iloc[-ctx_len:]
            for c in exo:
                context_df[c] = pd.to_numeric(tail[c], errors="coerce").to_numpy()
            future_df = pd.DataFrame({"id": 0, "timestamp": future.tz_convert(None)})
            for c in exo:
                future_df[c] = _future_covariate(c, history[c], horizon, future_exog)
        pred = pipe.predict_df(
            context_df,
            future_df=future_df,
            prediction_length=horizon,
            quantile_levels=[0.1, 0.5, 0.9],
            id_column="id",
            timestamp_column="timestamp",
            target="target",
        )
        y_hat = pred["predictions"].to_numpy(dtype=np.float64)[:horizon]
        return pd.DataFrame({"ds": future, "y_hat": y_hat})


class TimesFMForecaster(Forecaster):
    """Zero-shot TimesFM 2.5 point forecast.

    Google's patch-based decoder foundation model (200M params). Univariate — conditions
    on the target's recent context only. Requires the optional `timesfm` dependency (the
    `timesfm` extra); skipped (status=error) by the eval loop if it is not installed.
    """

    name = "TimesFM-2.5"
    family = "fm"
    is_probabilistic = True
    library = "timesfm (Google TimesFM 2.5, torch backend)"
    compute_profile = (
        "CPU-capable but slow (200M params); zero-shot, so there's no per-case training — "
        "one forward pass per prediction. The pretrained weights are loaded once per "
        "process; each distinct per-case context length gets its own cheap compiled "
        "variant (a shallow copy of the loaded model, not a reload), cached across every "
        "origin of that case."
    )
    limitations = (
        "Zero-shot: never learns anything case-specific, only what it picked up from "
        "pretraining. "
        "Its running cost is inference alone, but standing it up means pulling "
        "200M pretrained parameters down and holding them in memory. "
        "Univariate by default — the +exo variant feeds the case's declared "
        "covariates to `forecast_with_covariates` as an xreg regressor fit alongside the "
        "TimesFM forecast, using a perfect-forecast proxy (not a real forecast of those "
        "covariates) for the future values. Conditions on a fixed window sized to the case's "
        "pre-test history, capped at the checkpoint's `context_limit`; horizons beyond "
        "`max_horizon` are not supported. Labeled Direct below because this benchmark "
        "requests the full horizon from one forecast() call — that describes this calling "
        "interface only, not whether the pretrained decoder generates internally "
        "autoregressively, which isn't verified against the pinned timesfm version."
    )
    code_snippet = (
        "import timesfm\n\n"
        'model = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")\n'
        "model.compile(timesfm.ForecastConfig(max_context=1024, max_horizon=256,\n"
        "    normalize_inputs=True, use_continuous_quantile_head=True))\n"
        "point_forecast, _quantiles = model.forecast(\n"
        "    horizon=horizon,\n"
        "    inputs=[context],                # list of 1D arrays, one per series\n"
        ")\n"
        "y_hat = point_forecast[0]\n"
        "# +exo: model.forecast_with_covariates(inputs=[context],\n"
        "#     dynamic_numerical_covariates={name: [context_and_horizon_values]})"
    )

    # Supports covariates natively; the +exo variant switches them on.
    capabilities = Capabilities(
        trend=True, seasonality=True, multiple_seasonality=True, exogenous=True
    )
    # See the limitations note: this describes this benchmark's one-call interface only.
    forecast_strategy = ForecastStrategy.DIRECT
    # Zero-shot fit, but the slowest inference in the foundation-model family at 200M
    # parameters: ~1.1s per forecast, so a thousand of them run to ~18 minutes.
    scorecard = Scorecard(
        history_requirements=Level.LOW,
        interpretability=Level.LOW,
        running_cost=RunningCost(level=Level.HIGH, growth=GrowthShape.LINEAR),
        tuning_effort=Level.LOW,
    )

    use_exogenous: bool = False

    def __init__(
        self,
        model_name: str = "google/timesfm-2.5-200m-pytorch",
        max_context: int | None = None,
    ):
        self.model_name = model_name
        # None resolves per-origin in predict() to the available history, capped at the
        # checkpoint's real context_limit (see _timesfm_context_len); set explicitly to
        # force a fixed value.
        self.max_context = max_context
        self.uses_exogenous = self.use_exogenous

    def fit(self, case: Case, train: pd.DataFrame, val: pd.DataFrame) -> None:
        # Zero-shot; see ChronosForecaster.fit.
        pass

    def predict(
        self,
        case: Case,
        history: pd.DataFrame,
        horizon: int,
        future_exog: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        y = pd.to_numeric(history["y"], errors="coerce").ffill().bfill().to_numpy(dtype=float)
        # max_horizon must cover the horizon; bucket to a stable value so the compiled
        # model is reused across origins rather than recompiled each call.
        max_horizon = max(256, horizon)
        base_model = _load_timesfm_model(self.model_name)
        # The history up to this origin, capped at the model's limit. The compiled shape
        # follows it, so a case whose history is under the limit recompiles each time its
        # history crosses a patch boundary (every 32 steps); see `_load_timesfm`.
        ctx_len = self.max_context or _timesfm_context_len(base_model, len(y), max_horizon)
        exo = [c for c in _exo_cols(case) if c in history.columns] if self.use_exogenous else []
        if exo:
            # forecast_with_covariates needs return_backcast=True to fit the xreg
            # regressor; that changes what plain forecast() returns, so this must be a
            # separately cached compiled model, never the univariate one.
            model = _load_timesfm(self.model_name, ctx_len, max_horizon, return_backcast=True)
            context = y[-ctx_len:]
            n = len(context)
            covariates = {
                c: [
                    np.concatenate(
                        [
                            pd.to_numeric(history[c], errors="coerce")
                            .ffill()
                            .bfill()
                            .to_numpy(dtype=float)[-n:],
                            _future_covariate(c, history[c], horizon, future_exog),
                        ]
                    ).tolist()
                ]
                for c in exo
            }
            outputs, _xreg = model.forecast_with_covariates(
                inputs=[context], dynamic_numerical_covariates=covariates
            )
            y_hat = np.asarray(outputs[0], dtype=np.float64)[-horizon:]
        else:
            model = _load_timesfm(self.model_name, ctx_len, max_horizon)
            context = y[-ctx_len:]
            point_forecast, _quantiles = model.forecast(horizon=horizon, inputs=[context])
            y_hat = np.asarray(point_forecast[0], dtype=np.float64)[:horizon]
        future = self._future_index(case, history["ds"].max(), horizon)
        return pd.DataFrame({"ds": future, "y_hat": y_hat})


class Moirai2Forecaster(Forecaster):
    """Zero-shot Moirai-2.0 point forecast (predictive median).

    Salesforce's decoder-only, quantile foundation model, run through its GluonTS
    predictor. Univariate — conditions on the target's recent context only. Requires the
    optional `uni2ts` dependency (the `moirai` extra); skipped (status=error) by the eval
    loop if it is not installed.
    """

    name = "Moirai-2.0"
    family = "fm"
    is_probabilistic = True
    library = "uni2ts (Salesforce Moirai-2.0) + gluonts + torch"
    compute_profile = (
        "CPU-capable but slow; zero-shot, so there's no per-case training — one forward "
        "pass per prediction through the GluonTS predictor. The pretrained weights are "
        "loaded once and cached across every case and origin."
    )
    limitations = (
        "Zero-shot: never learns anything case-specific, only what it picked up from "
        "pretraining on other series. "
        "Its running cost is inference alone, but standing it up means pulling "
        "the pretrained weights down and holding them in memory. "
        "Univariate by default — Moirai supports covariates "
        "natively, and the +exo variant feeds the case's declared covariates in as "
        "`feat_dynamic_real`, using a perfect-forecast proxy (not a real forecast of those "
        "covariates) for the future values. Conditions on a fixed window sized to the "
        "case's pre-test history, capped at the model's position-embedding cache size "
        "(max_seq_len * patch_size) — Salesforce hasn't published a trained max context "
        "length for this model. Labeled Direct below because this benchmark requests the "
        "full horizon from one predictor.predict() call — that describes this calling "
        "interface only, not whether the pretrained decoder generates internally "
        "autoregressively, which isn't verified against the pinned uni2ts version."
    )
    code_snippet = (
        "from gluonts.dataset.pandas import PandasDataset\n"
        "from uni2ts.model.moirai2 import Moirai2Forecast, Moirai2Module\n\n"
        "forecaster = Moirai2Forecast(\n"
        '    module=Moirai2Module.from_pretrained("Salesforce/moirai-2.0-R-small"),\n'
        "    prediction_length=horizon, context_length=ctx_len,\n"
        "    target_dim=1, feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0,\n"
        "    # +exo: feat_dynamic_real_dim=len(exo_cols); dataset built with\n"
        "    # PandasDataset(df, feat_dynamic_real=exo_cols, future_length=horizon)\n"
        ")\n"
        "predictor = forecaster.create_predictor(batch_size=1)\n"
        "forecast = next(iter(predictor.predict(dataset)))\n"
        "y_hat = forecast.median"
    )

    # Supports covariates natively; the +exo variant switches them on.
    capabilities = Capabilities(
        trend=True, seasonality=True, multiple_seasonality=True, exogenous=True
    )
    # See the limitations note: this describes this benchmark's one-call interface only.
    forecast_strategy = ForecastStrategy.DIRECT
    # The cheapest foundation model to run: zero-shot fit and ~47ms per forecast, faster even
    # than Chronos-Bolt, so a thousand forecasts stay under a minute.
    scorecard = Scorecard(
        history_requirements=Level.LOW,
        interpretability=Level.LOW,
        running_cost=RunningCost(level=Level.LOW, growth=GrowthShape.FLAT),
        tuning_effort=Level.LOW,
    )

    use_exogenous: bool = False

    def __init__(
        self,
        model_name: str = "Salesforce/moirai-2.0-R-small",
        context_length: int | None = None,
    ):
        self.model_name = model_name
        # None resolves in predict() to the full available history, capped at the
        # loaded module's position-embedding cache size — Salesforce has never
        # published a trained max context length for this model to read instead.
        self.context_length = context_length
        self.uses_exogenous = self.use_exogenous

    def fit(self, case: Case, train: pd.DataFrame, val: pd.DataFrame) -> None:
        # Zero-shot; see ChronosForecaster.fit.
        pass

    def predict(
        self,
        case: Case,
        history: pd.DataFrame,
        horizon: int,
        future_exog: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        from gluonts.dataset.pandas import PandasDataset
        from uni2ts.model.moirai2 import Moirai2Forecast

        y = pd.to_numeric(history["y"], errors="coerce").ffill().bfill().to_numpy(dtype=float)
        module = _load_moirai_module(self.model_name)
        # Position-embedding cache size: the point past which the module has to
        # dynamically resize its rotary cache rather than use what it was built with.
        cache_cap = module.max_seq_len * module.patch_size
        cap = min(self.context_length or cache_cap, cache_cap)
        ctx_len = min(len(y), cap)
        exo = [c for c in _exo_cols(case) if c in history.columns] if self.use_exogenous else []
        forecaster = Moirai2Forecast(
            module=module,
            prediction_length=horizon,
            context_length=ctx_len,
            target_dim=1,
            feat_dynamic_real_dim=len(exo),
            past_feat_dynamic_real_dim=0,
        )
        predictor = forecaster.create_predictor(batch_size=1)
        future = self._future_index(case, history["ds"].max(), horizon)
        # gluonts converts the index to a PeriodArray at case.freq internally, which warns
        # and drops tz info if given tz-aware timestamps -- strip it ourselves first, same
        # as every other method family's library boundary (ml.py/classical.py/nf_models.py).
        hist_ds = pd.DatetimeIndex(_naive_ds(history["ds"]))
        if exo:
            future_ds = pd.DatetimeIndex(_naive_ds(pd.Series(future)))
            data = {"target": np.concatenate([y, np.zeros(horizon)])}
            for c in exo:
                hist_vals = (
                    pd.to_numeric(history[c], errors="coerce").ffill().bfill().to_numpy(dtype=float)
                )
                future_vals = _future_covariate(c, history[c], horizon, future_exog)
                data[c] = np.concatenate([hist_vals, future_vals])
            full_df = pd.DataFrame(data, index=hist_ds.append(future_ds))
            dataset = PandasDataset(
                full_df,
                target="target",
                feat_dynamic_real=exo,
                freq=case.freq,
                future_length=horizon,
            )
        else:
            hist = pd.DataFrame({"target": y}, index=hist_ds)
            dataset = PandasDataset(hist, target="target", freq=case.freq)
        forecast = next(iter(predictor.predict(dataset)))
        y_hat = np.asarray(forecast.median, dtype=np.float64)[:horizon]
        return pd.DataFrame({"ds": future, "y_hat": y_hat})


class T0GammaForecaster(Forecaster):
    """Zero-shot t0-gamma point forecast (predictive median).

    The Forecasting Company's 256M-parameter foundation model, whose attention alternates
    between the time axis and the series axis. Univariate by default — conditions on the
    target's recent context only. Requires the optional `tfc-t0` dependency (the `fm`
    extra); skipped (status=error) by the eval loop if it is not installed.
    """

    name = "T0-gamma"
    family = "fm"
    is_probabilistic = True
    library = "tfc-t0 (The Forecasting Company t0-gamma) + torch"
    compute_profile = (
        "CPU-capable (256M params); zero-shot, so there's no per-case training — one "
        "forward pass per prediction. The pretrained model is loaded once and cached "
        "across every case and origin."
    )
    limitations = (
        "Zero-shot: never learns anything case-specific, only what it picked up from "
        "pretraining on other series. "
        "Univariate by default — the +exo variant feeds the case's declared covariates "
        "to `predict` as `future_covariates` over the context and horizon, using a "
        "perfect-forecast proxy (not a real forecast of those covariates) for the future "
        "values. "
        f"Conditions on the case's pre-test history, capped at {T0_CONTEXT_LENGTH} points: "
        "the checkpoint publishes no trained context length, and this is the one its "
        "authors use in their own evaluation. Runs on `predict`'s defaults, so the four "
        "optional inference adjustments the authors recommend (symmetric averaging, "
        "clipping at zero, snapping to integers, trimming leading gaps) are off."
    )
    code_snippet = (
        "from t0 import T0Forecaster\n\n"
        'model = T0Forecaster.from_pretrained("theforecastingcompany/t0-gamma").eval()\n'
        "out = model.predict(\n"
        "    context[None, :],                # [1, T]: last 8192 observed values\n"
        "    horizon=horizon,\n"
        "    quantile_levels=[0.1, 0.5, 0.9],\n"
        "    # +exo: future_covariates=covs,  # [1, F, T + horizon]\n"
        "    #       drop_constant_covariates=False,\n"
        ")\n"
        "y_hat = out.median[0]"
    )

    # Supports covariates natively; the +exo variant switches them on.
    capabilities = Capabilities(
        trend=True, seasonality=True, multiple_seasonality=True, exogenous=True
    )
    # This benchmark issues one predict() call for the full horizon; t0 decodes horizons up
    # to 1,024 in one pass.
    forecast_strategy = ForecastStrategy.DIRECT
    # Measured on CPU: about the same total time as Chronos-2 (10 s vs 9 s of predict per
    # origin summed over the 12 cases), all of it in prediction, growing linearly with the
    # context it reads.
    scorecard = Scorecard(
        history_requirements=Level.LOW,
        interpretability=Level.LOW,
        running_cost=RunningCost(level=Level.HIGH, growth=GrowthShape.LINEAR),
        tuning_effort=Level.LOW,
    )

    use_exogenous: bool = False

    def __init__(self, model_name: str = "theforecastingcompany/t0-gamma"):
        self.model_name = model_name
        self.uses_exogenous = self.use_exogenous

    def fit(self, case: Case, train: pd.DataFrame, val: pd.DataFrame) -> None:
        # Zero-shot; see ChronosForecaster.fit.
        pass

    def predict(
        self,
        case: Case,
        history: pd.DataFrame,
        horizon: int,
        future_exog: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        import torch

        model = _load_t0(self.model_name)
        ctx_len = min(len(history), T0_CONTEXT_LENGTH)
        y = pd.to_numeric(history["y"], errors="coerce").ffill().bfill().to_numpy(dtype=float)
        context = torch.tensor(y[-ctx_len:], dtype=torch.float32)[None, :]
        exo = [c for c in _exo_cols(case) if c in history.columns] if self.use_exogenous else []
        kwargs = {}
        if exo:
            covs = np.stack(
                [
                    np.concatenate(
                        [
                            pd.to_numeric(history[c], errors="coerce")
                            .ffill()
                            .bfill()
                            .to_numpy(dtype=float)[-ctx_len:],
                            _future_covariate(c, history[c], horizon, future_exog),
                        ]
                    )
                    for c in exo
                ]
            )
            kwargs["future_covariates"] = torch.tensor(covs, dtype=torch.float32)[None, :, :]
            # By default t0 ignores a covariate that is constant over the context, which
            # would quietly turn +exo into the univariate column for those forecasts (e.g.
            # rainfall through a dry spell).
            kwargs["drop_constant_covariates"] = False
        with torch.no_grad():
            out = model.predict(context, horizon=horizon, quantile_levels=[0.1, 0.5, 0.9], **kwargs)
        y_hat = out.median[0].cpu().numpy().astype(np.float64)[:horizon]
        future = self._future_index(case, history["ds"].max(), horizon)
        return pd.DataFrame({"ds": future, "y_hat": y_hat})


class Chronos2ExoForecaster(Chronos2Forecaster):
    name = "Chronos-2+exo"
    use_exogenous = True


class TimesFMExoForecaster(TimesFMForecaster):
    name = "TimesFM-2.5+exo"
    use_exogenous = True


class Moirai2ExoForecaster(Moirai2Forecaster):
    name = "Moirai-2.0+exo"
    use_exogenous = True


class T0GammaExoForecaster(T0GammaForecaster):
    name = "T0-gamma+exo"
    use_exogenous = True
