from dataclasses import dataclass

@dataclass
class GradedSample:
    """Handle graded rollouts (in strings, as opposed to SampleBatch, and also with scores and feedback)
    Only contains one rollout, from one prompt and no repeats 
    """
    output: str = None
    finish_reason: str = None
    extracted: str = None
    score: int = None
    feedback: str = None
    n_tokens: str = None
    