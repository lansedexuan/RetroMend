"""Common forecasting interfaces."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch


@dataclass
class ForecastOutput:
    """Output of a forecaster.

    mean : Tensor [B, H, C]
    quantiles : Tensor [B, H, C, Q] (sorted along the last dim)
    aux : optional extra tensors for analysis (e.g. attention weights)
    """

    mean: torch.Tensor
    quantiles: Optional[torch.Tensor] = None
    aux: Optional[Dict[str, Any]] = None
