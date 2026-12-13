from dataclasses import dataclass

@dataclass
class GradedSample:
    """Handle graded rollouts (in strings, as opposed to SampleBatch, and also with scores and feedback)
    Only contains one rollout, from one prompt and no repeats 
    """
    extracted: str = None
    score: int = None
    feedback: str = None
    output: str = None  # Rollout-only
    finish_reason: str = None  # Rollout-only
    n_tokens: int = None  # Rollout-only
    choice_logprobs: list[float] = None  # Logit-only
    