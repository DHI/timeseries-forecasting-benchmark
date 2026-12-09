"""Neuralforecast-backed deep-learning models — the broader zoo (Linux/WSL only).

N-HiTS and PatchTST are implemented portably in `torchdl.py` (no ray). This module wraps
**Nixtla neuralforecast** to add the models that aren't worth re-implementing by hand —
**TFT**, **iTransformer**, **TimesNet** — and to use GPU automatically when present.

neuralforecast depends on `ray`, which has no Windows / Python-3.13 wheels, so it is the
marker-gated `nf` extra (Linux + py<3.13, i.e. WSL). Everything here imports lazily, so on
a platform without neuralforecast these classes import fine and only fail (cleanly) if you
actually try to fit one. See `scripts/bootstrap_wsl.sh`.
"""

from __future__ import annotations

import inspect
from typing import ClassVar

import numpy as np
import pandas as pd

from tsforecastbench.bench.eval.budget import (
    DL_PATIENCE_CHECKS,
    DL_PATIENCE_PASSES,
    DL_VAL_CHECK_STEPS,
    dl_patience_checks,
    dl_step_ceiling,
)
from tsforecastbench.bench.methods.base import (
    Forecaster,
    _exo_cols,
    future_exo_block,
    last_observed_exo,
    lookback_for,
)
from tsforecastbench.bench.methods.scorecard import (
    Capabilities,
    ForecastStrategy,
    GrowthShape,
    Level,
    RunningCost,
    Scorecard,
)
from tsforecastbench.data.schema import Case

_TRAINER_KW = {"accelerator": "auto", "enable_progress_bar": False, "logger": False}


def _naive_ds(ds) -> pd.Series:
    ds = pd.to_datetime(pd.Series(ds) if not isinstance(ds, pd.Series) else ds, utc=True)
    return ds.dt.tz_convert("UTC").dt.tz_localize(None)


def _restore_best_weights_callback():
    """A Lightning callback that puts the best-validation weights back when training ends.

    neuralforecast stops on Lightning's `EarlyStopping` with checkpointing turned off, and
    `EarlyStopping` never restores anything, so the fitted model would otherwise keep the
    weights from the whole patience past its best -- the point where held-out loss
    has been getting worse. `torchdl` has always restored its best state; this gives the
    neuralforecast zoo the same rule.

    Built inside a function so `pytorch_lightning` is only imported when an nf model fits,
    like every other neuralforecast import in this module.
    """
    import pytorch_lightning as pl

    class RestoreBestWeights(pl.Callback):
        def __init__(self) -> None:
            self.best_loss = float("inf")
            self.best_state: dict | None = None
            self.best_step: int | None = None

        # `on_validation_end` runs after the module's `on_validation_epoch_end`, which is
        # where neuralforecast appends the check's `(global_step, val_loss)` to
        # `valid_trajectories`.
        def on_validation_end(self, trainer, pl_module) -> None:
            if trainer.sanity_checking or not pl_module.valid_trajectories:
                return
            step, loss = pl_module.valid_trajectories[-1]
            if loss < self.best_loss:
                self.best_loss, self.best_step = loss, int(step)
                self.best_state = {k: v.detach().clone() for k, v in pl_module.state_dict().items()}

        def on_fit_end(self, trainer, pl_module) -> None:
            if self.best_state is not None:
                pl_module.load_state_dict(self.best_state)

    return RestoreBestWeights()


class _NFBase(Forecaster):
    """Shared neuralforecast wrapper; subclasses name the model class + extra kwargs."""

    name = "NF"
    family = "dl"
    pools_segments = True
    # Weight init, the window sampler and dropout are all drawn from the seeded global RNG,
    # so a different seed is a different fit.
    is_stochastic = True
    stops_on_val = True
    model_name = "NHITS"  # neuralforecast.models class name
    use_exogenous: bool = False
    extra_kwargs: ClassVar[dict] = {}
    library = "neuralforecast + pytorch_lightning"
    compute_profile = (
        "Uses a GPU automatically if one is available (accelerator='auto'), "
        "otherwise falls back to CPU; a heavier training loop (full pytorch_lightning "
        "trainer overhead, run until held-out loss stops improving rather than for a "
        "fixed number of steps) than the custom torch models in torchdl.py. It then trains a "
        "fresh model for that many steps on train and val together, so each cell pays for "
        "two fits. Only "
        "available on Linux with Python <3.13 (the `nf` extra), since neuralforecast "
        "depends on `ray`."
    )
    # The two parts are kept apart so ITransformerForecaster, which has no +exo variant,
    # can reuse the second without the first.
    exo_limitations = (
        "The univariate variant ignores exogenous inputs. The +exo variant feeds the case's "
        "covariates through neuralforecast's `futr_exog_list`, which hands the model those "
        "columns over the lookback window as well as the horizon -- so unlike this "
        "benchmark's other +exo columns, which see a covariate only at the step being "
        "predicted, these two also see its recent history. The library offers no "
        "horizon-only mode, so that is a property of the covariate mechanism rather than a "
        "choice; the three foundation-model +exo columns deviate the same way for the same "
        "reason."
    )
    training_limitations = (
        "Trains a fresh model per case with no hyperparameter tuning, using the same "
        "architecture defaults regardless of the series' scale or frequency. On an "
        "extended-history fit, where the record is a panel of gap-separated segments, "
        "neuralforecast can only hold out an equal-length tail from every segment, so a "
        "segment too short to give up the case's full validation split and still train is "
        "left out of the fit."
    )
    limitations = f"{exo_limitations} {training_limitations}"
    # Shared by all three: window models that learn trend and several interacting periods
    # from the lookback. `exogenous` describes the architecture rather than a given column:
    # neuralforecast takes future covariates for N-HiTS, PatchTST, TFT and TimesNet, and
    # `use_exogenous` is all their +exo variants switch. iTransformer overrides it.
    capabilities = Capabilities(
        trend=True, seasonality=True, multiple_seasonality=True, exogenous=True
    )
    # A full pytorch_lightning training loop per case, run to convergence, against one forward
    # pass at predict. The three land on the same rating from different directions: TFT's 159s
    # fit outweighs its forecasts, while iTransformer's 7s fit is dwarfed by a thousand of
    # them. All three read flat -- they train to a step ceiling, so a 3,000-point record costs
    # about what a 150,000-point one does. Tuning effort is High as the cost of doing it
    # properly: they run on architecture defaults regardless of the series' scale or
    # frequency, which is a limitation rather than an absence of knobs.
    scorecard = Scorecard(
        history_requirements=Level.HIGH,
        interpretability=Level.LOW,
        running_cost=RunningCost(level=Level.MEDIUM, growth=GrowthShape.FLAT),
        tuning_effort=Level.HIGH,
    )

    def __init__(self) -> None:
        self.uses_exogenous = self.use_exogenous
        self._exo: list[str] = []
        self._last_exo: dict[str, float] = {}

    def _numeric_exo(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Coerce the covariate columns in place, filling anything non-finite.

        neuralforecast raises on a NaN in a `futr_exog` column rather than imputing, and the
        curated frame is already gap-filled inside the span, so this only covers the edges.
        """
        for c in self._exo:
            vals = pd.to_numeric(frame.get(c), errors="coerce")
            frame[c] = vals.fillna(self._last_exo.get(c, 0.0))
        return frame

    def fit(self, case: Case, train: pd.DataFrame, val: pd.DataFrame) -> None:
        import neuralforecast.models as nfm
        import pytorch_lightning as pl
        from neuralforecast import NeuralForecast
        from neuralforecast.losses.pytorch import MSE

        pl.seed_everything(self.seed)
        df = self._panel(case, train)
        h = self._h
        lookback = lookback_for(case, h)
        # Early stopping runs on the declared val split (gh #99). neuralforecast holds out
        # the last `val_size` steps of every series in the panel, so the target series is
        # handed its train rows plus that many val rows: the cut then lands exactly on val
        # and the series keeps every training window it has. The other series are whole
        # history segments of train data, and each gives up its last `val_size` steps.
        #
        # The cut is the whole declared val split, so a segment too short to give that up
        # and still hold a training window is left out (gh #154). Shrinking the cut to keep
        # such segments let one short segment set it for the whole panel: 441 of 5,623
        # points on `sewerlevel_bellinge`, 104 of 1,744 on `waves_massachusetts`, and early
        # stopping on so short a stretch picked noisy steps. No cut between the two helps:
        # on every current case the segments it would keep need a cut under 75% of val.
        val_target = val[val["unique_id"] == self._target_uid]
        val_size = len(val_target)
        lens = df.groupby("unique_id", sort=False).size()
        target_train = int(lens[self._target_uid])
        keep = [
            uid
            for uid, n in lens.items()
            if uid == self._target_uid or n >= lookback + h + val_size
        ]
        if len(keep) < len(lens):
            dropped = lens.drop(keep)
            print(
                f"  [note] {self.name}: {len(dropped)} of {len(lens)} segments are shorter "
                f"than the {val_size:,}-point val split plus a training window, so "
                f"{int(dropped.sum()):,} of {int(lens.sum()):,} train points go unused."
            )
        df = df[df["unique_id"].isin(keep)]
        val_head = val_target.iloc[:val_size][["unique_id", "ds", "y", *self._exo]].copy()
        val_head["ds"] = _naive_ds(val_head["ds"]).to_numpy()
        val_head["y"] = pd.to_numeric(val_head["y"], errors="coerce")
        val_head = self._numeric_exo(val_head)
        # Sorted explicitly rather than relying on the frame arriving in order: the val rows
        # are appended after every segment, and `val_size` counts back from each series' last
        # row, so a panel left in append order would put another segment's rows there.
        df = pd.concat([df, val_head], ignore_index=True).sort_values(
            ["unique_id", "ds"], kind="stable", ignore_index=True
        )

        model_cls = getattr(nfm, self.model_name)
        # Windows the panel trains on, after the cut: the target series keeps every window it
        # has, and each surviving history segment gives up its last `val_size` steps.
        train_windows = max(0, target_train - lookback - h + 1) + sum(
            max(0, int(lens[uid]) - val_size - lookback - h + 1)
            for uid in keep
            if uid != self._target_uid
        )
        # One neuralforecast step consumes `windows_batch_size` windows: the library's own
        # value per architecture (32 for iTransformer, 64 for TimesNet), or the one a class
        # passes in `extra_kwargs` (256 for TFT). A pass has to be measured against the value
        # the model trains with, or patience and the ceiling scale with the wrong batch.
        windows_per_step = self.extra_kwargs.get(
            "windows_batch_size",
            inspect.signature(model_cls).parameters["windows_batch_size"].default,
        )
        # Only passed when there are covariates: an architecture without a `futr_exog_list`
        # slot must keep working as the univariate column it already is.
        exo_kwargs = {"futr_exog_list": list(self._exo)} if self._exo else {}
        model = model_cls(
            h=h,
            input_size=lookback,
            # Convergence, not a fixed step count: a fixed count made a large case see each
            # training window far less often than a small one (research log entry 89), which
            # is why the ceiling is `DL_MAX_EPOCHS` passes over this panel rather than a
            # constant (gh #101). It is the safety net for a fit that never converges.
            max_steps=dl_step_ceiling(train_windows, windows_per_step),
            val_check_steps=DL_VAL_CHECK_STEPS,
            # Counted in checks, like `val_check_steps` above: two passes over the panel's
            # windows without a new best (gh #153).
            early_stop_patience_steps=dl_patience_checks(
                train_windows,
                windows_per_step,
                check_every=DL_VAL_CHECK_STEPS,
                min_checks=DL_PATIENCE_CHECKS,
                passes=DL_PATIENCE_PASSES,
            ),
            scaler_type="standard",
            # MSE for training and early stopping alike, as in `torchdl`. The library default
            # is MAE, which left the DL family split across two losses -- and two targets,
            # since MAE fits the median and MSE the mean.
            loss=MSE(),
            valid_loss=MSE(),
            # neuralforecast reseeds torch from its own `random_seed` when the model is
            # built, which would undo the `seed_everything` above if left at its default.
            random_seed=self.seed,
            **exo_kwargs,
            **self.extra_kwargs,
            **_TRAINER_KW,
            # A fresh list per fit: neuralforecast appends its own EarlyStopping to it.
            callbacks=[_restore_best_weights_callback()],
        )
        self._nf = NeuralForecast(models=[model], freq=case.freq)
        self._nf.fit(df, val_size=val_size)
        self._col = self.model_name
        self._record_steps()

    def refit(self, case: Case, train_val: pd.DataFrame) -> None:
        """Train a fresh model on `train_val` for the step count `fit` kept, with no
        holdout and no early stopping.

        `last_fit_steps` and `last_best_step` keep describing the stopping run.
        """
        import neuralforecast.models as nfm
        import pytorch_lightning as pl
        from neuralforecast import NeuralForecast
        from neuralforecast.losses.pytorch import MSE

        n_steps = self.last_best_step or self.last_fit_steps
        if n_steps is None:
            return
        pl.seed_everything(self.seed)
        df = self._panel(case, train_val)
        h = self._h
        lookback = lookback_for(case, h)
        lens = df.groupby("unique_id", sort=False).size()
        keep = [uid for uid, n in lens.items() if uid == self._target_uid or n >= lookback + h]
        df = df[df["unique_id"].isin(keep)].sort_values(
            ["unique_id", "ds"], kind="stable", ignore_index=True
        )
        exo_kwargs = {"futr_exog_list": list(self._exo)} if self._exo else {}
        model = getattr(nfm, self.model_name)(
            h=h,
            input_size=lookback,
            max_steps=n_steps,
            scaler_type="standard",
            loss=MSE(),
            valid_loss=MSE(),
            random_seed=self.seed,
            **exo_kwargs,
            **self.extra_kwargs,
            **_TRAINER_KW,
        )
        self._nf = NeuralForecast(models=[model], freq=case.freq)
        self._nf.fit(df, val_size=0)

    def _panel(self, case: Case, frame: pd.DataFrame) -> pd.DataFrame:
        """`frame` as a neuralforecast panel, setting the horizon, covariates and target
        series the fit and predict share."""
        from tsforecastbench.bench.eval.loop import _horizon_to_steps

        self._h = _horizon_to_steps(case.horizon_primary, case.freq)
        self._exo = _exo_cols(case) if self.use_exogenous else []
        self._last_exo = last_observed_exo(frame, self._exo)
        df = frame[["unique_id", "ds", "y", *self._exo]].copy()
        # The extended-history frame carries one unique_id per contiguous segment;
        # neuralforecast fits them as a panel, so no window spans a gap. The tail segment
        # (latest ds, always the last row) is the series we forecast at predict.
        self._target_uid = df["unique_id"].iloc[-1]
        # No truncation: the whole record is trained on (issue #95).
        df["ds"] = _naive_ds(df["ds"]).to_numpy()
        df["y"] = pd.to_numeric(df["y"], errors="coerce")
        return self._numeric_exo(df)

    def _record_steps(self) -> None:
        # `model` is the pre-fit copy (NeuralForecast deep-copies models_init at construction
        # time and detaches the trainer from the fitted copy once fit() returns), so the
        # step count has to come from the fitted model's own recorded trajectory rather than
        # a live trainer, which reflects where early stopping landed rather than the ceiling
        # above.
        fitted = self._nf.models[0]
        trajectory = getattr(fitted, "train_trajectories", None)
        self.last_fit_steps = int(trajectory[-1][0]) + 1 if trajectory else None
        # The callback ran on that same copy, so its record is read from there too.
        restore = next(
            cb
            for cb in fitted.trainer_kwargs["callbacks"]
            if type(cb).__name__ == "RestoreBestWeights"
        )
        self.last_best_step = restore.best_step

    def predict(
        self,
        case: Case,
        history: pd.DataFrame,
        horizon: int,
        future_exog: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        # Inference-only: condition the trained network on the tail segment's history as
        # handed in at this origin (neuralforecast's `df=`), never the frame captured at
        # fit — so one fit serves every rolling origin.
        sub = history[history["unique_id"] == self._target_uid]
        new_df = sub[["unique_id", "ds", "y", *self._exo]].copy()
        new_df["ds"] = _naive_ds(new_df["ds"]).to_numpy()
        new_df["y"] = pd.to_numeric(new_df["y"], errors="coerce")
        new_df = self._numeric_exo(new_df)
        if self._exo:
            # Exactly `self._h` rows per series, the horizon the model was built for -- which
            # is not necessarily the `horizon` asked for here, and neuralforecast rejects a
            # `futr_df` of any other length.
            block = future_exo_block(self._exo, history, self._h, future_exog, self._last_exo)
            futr = pd.DataFrame(
                {
                    "unique_id": self._target_uid,
                    "ds": _naive_ds(
                        pd.Series(self._future_index(case, history["ds"].max(), self._h))
                    ).to_numpy(),
                }
            )
            for j, c in enumerate(self._exo):
                futr[c] = block[:, j]
            preds = self._nf.predict(df=new_df, futr_df=futr)
        else:
            preds = self._nf.predict(df=new_df)
        if "unique_id" not in preds.columns:
            preds = preds.reset_index()  # some nf versions return unique_id as the index
        preds = preds[preds["unique_id"] == self._target_uid]
        y_hat = preds[self._col].to_numpy().astype(np.float64)
        if len(y_hat) < horizon:
            y_hat = np.concatenate([y_hat, np.full(horizon - len(y_hat), y_hat[-1])])
        future = self._future_index(case, history["ds"].max(), horizon)
        return pd.DataFrame({"ds": future, "y_hat": y_hat[:horizon]})


class TFTForecaster(_NFBase):
    """Temporal Fusion Transformer: an LSTM encoder-decoder combined with multi-head
    attention over the lookback window."""

    name = "TFT"
    model_name = "TFT"
    # The library default of 1,024 windows a step runs out of the L4's 24 GB on the daily
    # cases, whose 395-step windows (lookback 365) need ~21 MB each in training, ~22 GB at
    # 1,024 (gh #109). 256 needs ~5 GB there and matches the torch models' batch.
    extra_kwargs: ClassVar[dict] = {"windows_batch_size": 256}
    code_snippet = (
        "from neuralforecast import NeuralForecast\n"
        "from neuralforecast.losses.pytorch import MSE\n"
        "from neuralforecast.models import TFT\n\n"
        "# patience: two passes over the training windows, in 50-step checks, at least 5\n"
        "model = TFT(h=horizon, input_size=lookback, loss=MSE(), valid_loss=MSE(),\n"
        "            windows_batch_size=256, early_stop_patience_steps=patience)\n"
        "nf = NeuralForecast(models=[model], freq=case.freq)\n"
        "nf.fit(train_df, val_size=val_size)  # train_df: unique_id, ds, y\n"
        "# then a fresh model, max_steps=best_step, fit on train + val with val_size=0\n"
        'y_hat = nf.predict()["TFT"]'
    )
    # A single neuralforecast predict() call returns the full horizon at once — TFT's
    # decoder produces multi-horizon predictions in parallel, not step-by-step.
    forecast_strategy = ForecastStrategy.DIRECT


class ITransformerForecaster(_NFBase):
    """Inverted transformer: embeds each variate's whole series as one token and attends
    across variates rather than across time steps."""

    name = "iTransformer"
    model_name = "iTransformer"
    code_snippet = (
        "from neuralforecast import NeuralForecast\n"
        "from neuralforecast.losses.pytorch import MSE\n"
        "from neuralforecast.models import iTransformer\n\n"
        "# patience: two passes over the training windows, in 50-step checks, at least 5\n"
        "model = iTransformer(h=horizon, input_size=lookback, n_series=1,\n"
        "                     loss=MSE(), valid_loss=MSE(), early_stop_patience_steps=patience)\n"
        "nf = NeuralForecast(models=[model], freq=case.freq)\n"
        "nf.fit(train_df, val_size=val_size)  # train_df: unique_id, ds, y\n"
        "# then a fresh model, max_steps=best_step, fit on train + val with val_size=0\n"
        'y_hat = nf.predict()["iTransformer"]'
    )
    # iTransformer is multivariate and fixed to n_series=1 here, so it cannot absorb the
    # extra segments of an extended-history fit -- keep it on the local span only.
    pools_segments = False
    extra_kwargs: ClassVar[dict] = {"n_series": 1}
    # neuralforecast's iTransformer takes no exogenous inputs (EXOGENOUS_FUTR, _HIST and
    # _STAT are all False): its variates are all forecast targets, so it has no covariate
    # pathway and no +exo column.
    capabilities = _NFBase.capabilities.model_copy(update={"exogenous": False})
    limitations = (
        _NFBase.training_limitations
        + " Architecturally multivariate but fixed to a single series here (n_series=1), "
        "so unlike its siblings it can't pool the extra segments of an extended-history "
        "fit. neuralforecast's iTransformer accepts no exogenous inputs, so it is the one "
        "architecture in this module with no +exo column."
    )
    # Same one-call, full-horizon-at-once prediction as its siblings — see TFTForecaster.
    forecast_strategy = ForecastStrategy.DIRECT


class TimesNetForecaster(_NFBase):
    """Reshapes the series into 2D tensors by its dominant periods and applies
    convolutional blocks to capture both within-period and across-period patterns."""

    name = "TimesNet"
    model_name = "TimesNet"
    code_snippet = (
        "from neuralforecast import NeuralForecast\n"
        "from neuralforecast.losses.pytorch import MSE\n"
        "from neuralforecast.models import TimesNet\n\n"
        "# patience: two passes over the training windows, in 50-step checks, at least 5\n"
        "model = TimesNet(h=horizon, input_size=lookback, loss=MSE(), valid_loss=MSE(),\n"
        "                 early_stop_patience_steps=patience)\n"
        "nf = NeuralForecast(models=[model], freq=case.freq)\n"
        "nf.fit(train_df, val_size=val_size)  # train_df: unique_id, ds, y\n"
        "# then a fresh model, max_steps=best_step, fit on train + val with val_size=0\n"
        'y_hat = nf.predict()["TimesNet"]'
    )
    # Same one-call, full-horizon-at-once prediction as its siblings — see TFTForecaster.
    forecast_strategy = ForecastStrategy.DIRECT


class TFTExoForecaster(TFTForecaster):
    """TFT with the case's declared covariates fed through neuralforecast's future-covariate
    slot, which the architecture is built around."""

    name = "TFT+exo"
    use_exogenous = True


class TimesNetExoForecaster(TimesNetForecaster):
    """TimesNet with the case's declared covariates fed through neuralforecast's
    future-covariate slot."""

    name = "TimesNet+exo"
    use_exogenous = True
