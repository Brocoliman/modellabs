from dataclasses import dataclass, asdict
import tqdm
import json

from ..eval.gradedsample import GradedSample

@dataclass
class StepStats:
    """Data report per stat with detached and CPU datatypes
    Used for recording data, and recording additional metrics
    """
    step: int 
    epoch: int 
    grad_norm: float = 0
    loss: float = 0
    pg_loss: float = 0
