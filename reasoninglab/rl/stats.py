from dataclasses import dataclass, asdict
import tqdm
import json

from ..eval.gradedsample import GradedSample

@dataclass
class StepStats:
    """Data report per stat with detached and CPU datatypes
    Used for recording data, and recording additional metrics
    """
    step: int = None
    epoch: int = None
    grad_norm: float = None
    loss: float = 0
    pg_loss: float = 0
    reward_mean: float = None
    len_mean: float = None
    frac_truncated: float = None
    step_time: float = None
    frac_zero_std: float = None
    mps_alloc_gb: float = None
    mps_driver_gb: float = None
