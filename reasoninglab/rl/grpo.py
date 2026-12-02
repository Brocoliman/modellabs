import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import *
from ..infer import ChatModel
from ..eval.manifest import TaskManifest
from ..eval.runner import Runner
from .stats import *


class GRPOTrainer:
    """Trainer class for RLVR
        
    Requires:
        chatmodel: ChatModel
            Recommend to use a smaller `max_new_tokens` for chatmodel.sampling
        tasks: TaskManifest
            Ensure that you set the corresponding training split for tasks
            use for generate prompt (chat_prompt) and get reward (score)
            must be loaded before GRPOTrainer.train() is run
        runner: Runner (optional)
            useful for periodic eval, if nothing is passed, periodic eval does not happen
    
    Defines:
        train:
            train the model, including initialization, which will reset fields
            all training configuration is in the RLConfig
    """
    def __init__(self, chatmodel: ChatModel, *, tasks: TaskManifest, training: RLConfig, runner: Runner = None):
        self.chatmodel = chatmodel
        self.model = self.chatmodel.model
        self.tasks = tasks
        self.training = training
        self.runner = runner
        
        assert self.tasks.loaded
    
    def train(self, training: RLConfig | None = None):
        raise NotImplementedError
        
    

"""
in addition to what is in grpo.ipynb, add
- include task slice and step information in StepStats
- create container class, RunStats, that handles saving
- handle periodic evals & checkpoint saving
"""   


# sequence level _logprobs，takes logprobs: masks to only output tokens, and sums
# (B, T-1), (B, ) -> (B, )
def seq_logprobs(logprobs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return torch.sum(mask*logprobs, dim=1)

