from dataclasses import dataclass, asdict
import tqdm
import json

from ..eval.gradedsample import GradedSample

@dataclass
class StepStats:
    """Data report per rollout BATCH with detached and CPU datatypes
    Used for recording data, and recording additional metrics
    
    Attributes:
        step: index of the step
        epoch: index of the epoch
        grad_norm: norm of gradient pre clipping (last iteration only)
        loss: total loss from this step
        pg_loss: policy gradient loss (last iteration only)
        reward_mean: of this batch
        len_mean: of this batch
        frac_truncated: fraction of this batch that exceeded max_new_tokens
        step_time: total time for this rollout batch
        frac_zero_std: fraction of groups of this batch with zero std
        rho_mean: masked mean of importance ratios (last iteration only)
        clip_frac: masked mean of clipped or not (last iteration only)
        approx_kl: how far policy moved from rollout (last iteration only)
        mps_alloc_gb: memory allocated by torch
        mps_driver_gb: memory reserved by driver and overhead
    """
    step: int = None
    epoch: int = None
    grad_norm: float = None
    loss: float = None
    pg_loss: float = None
    reward_mean: float = None
    len_mean: float = None
    frac_truncated: float = None
    step_time: float = None
    frac_zero_std: float = None
    rho_mean: float = None
    clip_frac: float = None
    approx_kl: float = None
    mps_alloc_gb: float = None
    mps_driver_gb: float = None
