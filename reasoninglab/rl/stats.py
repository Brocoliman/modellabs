from dataclasses import dataclass
import tqdm

from ..eval.gradedsample import GradedSample

@dataclass
class StepStats:
    """Data report per stat with detached and CPU datatypes
    Used for recording data, and recording additional metrics
    """
    step: int 
    epoch: int 
    rewards: list[list[float]]
    advantages: list[list[float]]
    graded_samples: list[GradedSample]
    grad_norm: float = 0
    loss: float = 0
    pg_loss: float = 0


class RunStats:
    """List of StepStats
    Used to save data, and also display status in the run
    """
    def __init__(self):
        self.statslist = []
    
    def add(self, stepstats: StepStats):
        # need tqdm / tensorboard stuff here
        
        self.statslist.append(stepstats)
    
    def save(self):
        pass