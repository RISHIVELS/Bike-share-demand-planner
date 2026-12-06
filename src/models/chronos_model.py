"""Pretrained zero-shot deep learning foundation model (Amazon Chronos-Bolt-Tiny)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import requests
import torch

from src.config import DATA_RAW_DIR
from src.models.base import BaseForecaster

try:
    from chronos import BaseChronosPipeline

    HAS_CHRONOS = True
except ImportError:  # pragma: no cover - optional dependency
    BaseChronosPipeline = None
    HAS_CHRONOS = False


def _ensure_local_chronos_dir(local_dir: Path) -> Path:
    """Download model weights directly via requests to bypass httpx2 decoder issues."""
    local_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("config.json", "model.safetensors"):
        fpath = local_dir / fname
        if not fpath.exists():
            url = f"https://huggingface.co/amazon/chronos-bolt-tiny/resolve/main/{fname}"
            resp = requests.get(url, timeout=60)
            resp.raise_for_status()
            fpath.write_bytes(resp.content)
    return local_dir


class ChronosBoltForecaster(BaseForecaster):
    """Zero-shot univariate foundation model forecasting 24h ahead from past demand."""

    name = "Chronos-Bolt-Tiny (Pretrained DL)"

    def __init__(
        self,
        model_id: str = "amazon/chronos-bolt-tiny",
        context_length: int = 512,
    ) -> None:
        if not HAS_CHRONOS:
            raise ImportError("chronos-forecasting is not installed.")
        self.model_id = model_id
        self.context_length = context_length
        self.pipeline = None
        self.context_series: np.ndarray | None = None

    def fit(self, train_df: pd.DataFrame) -> None:
        if self.pipeline is None:
            local_dir = _ensure_local_chronos_dir(DATA_RAW_DIR / "chronos-bolt-tiny")
            self.pipeline = BaseChronosPipeline.from_pretrained(
                str(local_dir),
                device_map="cpu",
            )
        # Keep causal hourly order up to D-1 23:00; fill only missing historical gaps inside
        # the univariate context window.
        tail = train_df["cnt"].iloc[-self.context_length :].interpolate(method="linear").ffill().bfill()
        self.context_series = tail.to_numpy(dtype=np.float32)

    def predict_day(self, day_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        if self.pipeline is None or self.context_series is None:
            raise RuntimeError("Chronos pipeline must be prepared via fit() before predict_day.")
        ctx_tensor = torch.tensor(self.context_series, dtype=torch.float32)
        quantiles, _ = self.pipeline.predict_quantiles(
            inputs=ctx_tensor,
            prediction_length=len(day_df),
            quantile_levels=[0.5],
        )
        raw = quantiles[0, :, 0].detach().cpu().numpy().astype(float)
        return raw, np.maximum(0.0, raw)
