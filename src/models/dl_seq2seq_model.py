"""PyTorch Seq2Seq GRU with future calendar and weather covariates for 24h-ahead forecasting."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import SEED
from src.models.base import BaseForecaster

PAST_COLS = (
    "cnt_scaled",
    "actual_temp",
    "actual_hum",
    "actual_windspeed",
    "actual_weathersit_norm",
    "is_workingday",
    "is_holiday",
    "sin_hour",
    "cos_hour",
)

FUTURE_COLS = (
    "forecast_temp",
    "forecast_hum",
    "forecast_windspeed",
    "forecast_weathersit_norm",
    "temp_vs_7d_mean",
    "is_workingday",
    "is_holiday",
    "is_holiday_eve",
    "was_yesterday_holiday",
    "sin_hour",
    "cos_hour",
    "sin_doy",
    "cos_doy",
    "trend_norm",
)


class _Seq2SeqNet(nn.Module):
    """GRU encoder over past 168h paired with a covariate-conditioned 24h decoder."""

    def __init__(self, past_dim: int, future_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.encoder = nn.GRU(
            input_size=past_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            dropout=0.15,
            batch_first=True,
        )
        self.decoder_gru = nn.GRU(
            input_size=future_dim + hidden_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim + future_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, x_past: torch.Tensor, x_future: torch.Tensor) -> torch.Tensor:
        _, h_n = self.encoder(x_past)
        context = h_n[-1].unsqueeze(1).expand(-1, x_future.size(1), -1)
        dec_in = torch.cat([x_future, context], dim=-1)
        dec_out, _ = self.decoder_gru(dec_in)
        pred = self.head(torch.cat([dec_out, x_future], dim=-1)).squeeze(-1)
        return pred


class Seq2SeqGRUForecaster(BaseForecaster):
    """Deep sequence-to-sequence model warm-started across the rolling 28-day test."""

    name = "PyTorch Seq2Seq GRU (DL)"

    def __init__(
        self,
        lookback_hours: int = 168,
        hidden_dim: int = 64,
        init_epochs: int = 18,
        daily_finetune_epochs: int = 2,
        lr: float = 1.5e-3,
        batch_size: int = 64,
    ) -> None:
        self.lookback_hours = lookback_hours
        self.hidden_dim = hidden_dim
        self.init_epochs = init_epochs
        self.daily_finetune_epochs = daily_finetune_epochs
        self.lr = lr
        self.batch_size = batch_size

        self.net: _Seq2SeqNet | None = None
        self.optimizer: torch.optim.Optimizer | None = None
        self.cnt_scale: float = 1000.0
        self.last_train_end: pd.Timestamp | None = None
        self.history_cache: pd.DataFrame | None = None

    def _add_scaled_cols(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        # Fill missing historical cnt linearly only inside past encoder context so GRUs
        # never see NaN inputs; target evaluation mask still excludes unobserved hours.
        cnt_filled = out["cnt"].ffill().fillna(0.0)
        out["cnt_scaled"] = cnt_filled / self.cnt_scale
        out["actual_weathersit_norm"] = (out["actual_weathersit"].astype(float) - 1.0) / 3.0
        out["forecast_weathersit_norm"] = (out["forecast_weathersit"].astype(float) - 1.0) / 3.0
        out["trend_norm"] = out["days_since_start"].astype(float) / 731.0
        return out

    def _build_windows(
        self, df: pd.DataFrame, min_target_date: pd.Timestamp | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        scaled = self._add_scaled_cols(df)
        past_arr = scaled[list(PAST_COLS)].fillna(0.0).to_numpy(dtype=np.float32)
        fut_arr = scaled[list(FUTURE_COLS)].fillna(0.0).to_numpy(dtype=np.float32)
        y_arr = (scaled["cnt"].fillna(0.0) / self.cnt_scale).to_numpy(dtype=np.float32)
        obs_arr = scaled["is_observed"].to_numpy(dtype=np.float32)

        # Sample one 24h window per calendar day starting at 00:00.
        midnight_locs = np.where(scaled.index.hour == 0)[0]
        x_past_list, x_fut_list, y_list, mask_list = [], [], [], []
        for idx in midnight_locs:
            if idx < self.lookback_hours or idx + 24 > len(scaled):
                continue
            day_ts = scaled.index[idx]
            if min_target_date is not None and day_ts < min_target_date:
                continue
            if obs_arr[idx : idx + 24].sum() < 12:
                continue
            x_past_list.append(past_arr[idx - self.lookback_hours : idx])
            x_fut_list.append(fut_arr[idx : idx + 24])
            y_list.append(y_arr[idx : idx + 24])
            mask_list.append(obs_arr[idx : idx + 24])

        return (
            np.asarray(x_past_list, dtype=np.float32),
            np.asarray(x_fut_list, dtype=np.float32),
            np.asarray(y_list, dtype=np.float32),
            np.asarray(mask_list, dtype=np.float32),
        )

    def _train_epochs(
        self,
        x_past: np.ndarray,
        x_fut: np.ndarray,
        y: np.ndarray,
        mask: np.ndarray,
        epochs: int,
    ) -> None:
        if len(x_past) == 0 or self.net is None or self.optimizer is None:
            return
        ds = TensorDataset(
            torch.from_numpy(x_past),
            torch.from_numpy(x_fut),
            torch.from_numpy(y),
            torch.from_numpy(mask),
        )
        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=True)
        loss_fn = nn.SmoothL1Loss(beta=0.05, reduction="none")

        self.net.train()
        for _ in range(epochs):
            for bp, bf, by, bm in loader:
                self.optimizer.zero_grad()
                pred = self.net(bp, bf)
                loss = (loss_fn(pred, by) * bm).sum() / bm.sum().clamp(min=1.0)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                self.optimizer.step()

    def fit(self, train_df: pd.DataFrame) -> None:
        # Keep the full contiguous hourly index up to cutoff so lookback windows align cleanly.
        self.history_cache = train_df.copy()

        if self.net is None:
            torch.manual_seed(SEED)
            np.random.seed(SEED)
            obs_cnt = train_df.loc[train_df["is_observed"], "cnt"]
            self.cnt_scale = max(float(obs_cnt.max()), 1.0)
            self.net = _Seq2SeqNet(len(PAST_COLS), len(FUTURE_COLS), self.hidden_dim)
            self.optimizer = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)

            xp, xf, y, m = self._build_windows(train_df)
            self._train_epochs(xp, xf, y, m, self.init_epochs)
            self.last_train_end = train_df.index.max()
            return

        # Warm-start fine-tuning on the newly observed recent days only (fast daily update).
        if self.last_train_end is not None and train_df.index.max() > self.last_train_end:
            recent_start = train_df.index.max().normalize() - pd.Timedelta(days=14)
            xp, xf, y, m = self._build_windows(train_df, min_target_date=recent_start)
            self._train_epochs(xp, xf, y, m, self.daily_finetune_epochs)
            self.last_train_end = train_df.index.max()

    def predict_day(self, day_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        if self.net is None or self.history_cache is None:
            raise RuntimeError("Seq2Seq GRU must be fitted before predict_day.")

        # Past encoder input comes strictly from history_cache (< D 00:00); future decoder
        # input comes from day_df's known calendar and 24h weather forecast.
        past_slice = self.history_cache.iloc[-self.lookback_hours :]
        past_scaled = self._add_scaled_cols(past_slice)
        fut_scaled = self._add_scaled_cols(day_df)

        x_past = past_scaled[list(PAST_COLS)].fillna(0.0).to_numpy(dtype=np.float32)[None, :, :]
        x_fut = fut_scaled[list(FUTURE_COLS)].fillna(0.0).to_numpy(dtype=np.float32)[None, :, :]

        self.net.eval()
        with torch.no_grad():
            pred_scaled = self.net(torch.from_numpy(x_past), torch.from_numpy(x_fut)).squeeze(0)
        raw = pred_scaled.numpy().astype(float) * self.cnt_scale
        return raw, np.maximum(0.0, raw)
