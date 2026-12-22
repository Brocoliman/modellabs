from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
HERE = Path(__file__).resolve().parent

import torch


# ===== Benchmark paths

PATH_DATA = HERE / 'data'

# ===== Configurations

@dataclass
class LORAConfig:
    """Parameters for low rank adapters
    
    Attributes:
        rank: of adapters: B (d_out x r) and A (r x d_in)
        alpha: scaling factor 
        targets: which layers of the transformer to apply on. Choose from fcn1, fcn2, fcn3, Wq, Wk, Wv, Wo
    """
    rank: int = 16
    alpha: float = 32.
    targets: tuple[str] = ('fcn1', 'fcn2', 'fcn3', 'Wq', 'Wk', 'Wv', 'Wo')

@dataclass
class GRPOConfig:
    """Parameters for training RLVR
    
    Attributes:
        out_dir: directory to save the post training runs. Each run is stored in a subfolder
        n_rollouts: group size G for GRPO, or number of times each prompt is repeated
        n_prompts_max: maximum number of prompts (P) to use per optimizer step
        n_rollouts_microbatch: number of rollouts (within P * G) to backprop at a time
        n_iterations: number of times to perform policy update per batch
        seed: used for RNG for both task shuffling and sampling
        run_name: override the default name
        lora: whether to use LoRA or not, and the config
        clip_eps: clip(rho, 1 - eps, 1 + eps) for importance sampling
        eps: for advantage calculation
        lr: used for each optimizer step
        optim_name: name of optimizer used for policy updates
        save_interval: number of steps between each checkpoint save
        steps: number of total rollout batches to perform
        dtype_name: precision used for sampling and backprop
        dtype: precision used for sampling and backprop
    """
    out_dir: Path 
        
    n_rollouts: int
    n_prompts_max: int
    n_rollouts_microbatch: int
    n_iterations: int
    
    seed: int  # used for both task shuffling and sampling
    run_name: str | None = None
    lora: LORAConfig | None = None
    clip_eps: float = 0.2
    eps: float = 1e-4
    lr: float = 1e-6
    optim_name: str = 'adamw'
    save_interval: int = 50
    steps: int = None
    dtype_name: str = 'bf16'
    
    def __post_init__(self):
        assert self.n_rollouts >= 2, "Group size must be at least 2 for GRPO"
        assert self.n_iterations >= 1
        self.dtype = torch.bfloat16 if self.dtype_name == 'bf16' else torch.float32

@dataclass
class EvalConfig:
    """Parameters for benchmark evaluation
    These are directly used by Runner
    
    Attributes:
        out_dir: directory to save evaluation runs. Each run is stored in a subfolder
        n_prompts_max: number of prompts (P) used in each eval batch
        seed: used for RNG for eval sampling
        consistency_k: maj@k for benchmarks (G), note that this is multiplied on P, which may blow past supported batch sizes
        task_range: indices to select the task suite from the task source
        dtype_name: precision used for sampling
        dtype: precision used for sampling
    """
    out_dir: Path
    
    n_prompts_max: int 
    
    seed: int  # sampling
    consistency_k: int = 1
    task_range: Iterable = None
    dtype_name: str = 'bf16'
    
    def __post_init__(self):
        self.dtype = torch.bfloat16 if self.dtype_name == 'bf16' else torch.float32

@dataclass
class CheckpointConfig:
    """Description of the checkpoint (model) you are loading
    Protocol for loading checkpoints, from and to
    
    Attributes:
        hf_name: name of the model on HF, following HF repository convention
        root_dir: directory with model, tokens json
        tokenizer_dir: path to tokenizer within root_dir
        local_weights_path: if loading custom weights, use this instead to select the checkpoint path
        local_adapter_path: if loading custom adapters, use this instead to select the checkpoint path
        eos_token_id: required for generation
        device_name: device to run this model on
    """
    hf_name: str
    root_dir: Path
    tokenizer_dir: Path
    local_weights_path: Path | None = None  # if set to none, it defaults to the checkpoint config root dir
    local_adapter_path: Path | None = None
    
    eos_token_id: int = None
    device_name: str = 'mps'
    
@dataclass
class SamplingConfig:
    """How to sample
    Affects ChatModel.generate (ChatModel.samples)
    
    Attributes:
        temperature: sampling temperature 
        nucleus_top_p: nucleus sampling
        max_new_tokens: required for generation, 
        cached: whether to use KV cache or not, otherwise full prefill is used on all steps
    """
    temperature: float = 0.6
    nucleus_top_p: float = 0.9
    max_new_tokens: int = 5000
    cached: bool = True

@dataclass
class ModelSpec:
    """The model architecture
    
    Attributes:
        vocab_size: number of unique tokens
        max_tokens: strict limit fixed by the trained model, used for RoPE
        d_model: embedding dimension
        n_heads: number of heads to use in each block
        n_layers: number of layers to use
        n_groups: number of groups to use in each block
        group_size: there are n_heads / n_groups heads per group
        d_linear: dimension of FFN in each block
        d_head: dimension of each head
        rope_base: determines frequency for RoPE
        dtype_name: precision used to store weights
        dtype: precision used to store weights
    """
    vocab_size: int
    max_tokens: int
    d_model: int
    n_heads: int
    n_layers: int
    n_groups: int
    d_linear: int
    d_head: int
    rope_base: float
    dtype_name: str = 'float32'
        
    def __post_init__(self):
        # Validate parameters
        assert self.n_heads % self.n_groups == 0, \
            f"Number of groups must divide number of heads"
        assert self.d_head % 2 == 0, \
            f"For RoPE, d_head must be divisible by 2"
            
        self.group_size = self.n_heads // self.n_groups
        self.dtype = torch.bfloat16 if self.dtype_name == 'bf16' else torch.float32


# ===== Predefined configs

QWEN06_BASE = CheckpointConfig(
    hf_name = "Qwen/Qwen3-0.6B-Base",
    root_dir = HERE / "qwen3" / "hf-0.6B-base",
    tokenizer_dir = HERE / "qwen3" / "hf-0.6B-base" / 'tokenizer.json',
    eos_token_id=151643
)

QWEN06 = CheckpointConfig(
    hf_name = "Qwen/Qwen3-0.6B",
    root_dir = HERE / "qwen3" / "hf-0.6B",
    tokenizer_dir = HERE / "qwen3" / "hf-0.6B" / 'tokenizer.json',
    eos_token_id=151645
)

SPEC_QWEN06 = ModelSpec(
    vocab_size = 151936,
    max_tokens = 40960,
    d_model = 1024,
    n_heads = 16,
    n_layers = 28,
    n_groups = 8,
    d_linear = 3072,
    d_head = 128,
    rope_base = 1000000.,
    dtype_name = 'float32'
)

SAMPLER_QWEN06 = SamplingConfig()

EVALUATOR_QWEN06 = EvalConfig(
    out_dir = HERE / 'out' / 'eval',
    n_prompts_max = 24,
    seed = 0
)

LORA = LORAConfig()

GRPO_FULL = GRPOConfig(
    out_dir = HERE / 'out' / 'grpo',
    n_rollouts = 8,
    n_prompts_max = 2,
    n_rollouts_microbatch = 1,
    n_iterations = 4,
    seed = 0,
    lr = 1e-6,
    steps = 50,
    dtype_name = 'bf16'
)

GRPO_LORA = GRPOConfig(
    out_dir = HERE / 'out' / 'grpo',
    n_rollouts = 8,
    n_prompts_max = 2,
    n_rollouts_microbatch = 1,
    n_iterations = 1,
    seed = 0,
    lora = LORA,
    lr = 1e-5,
    steps = 50,
    dtype_name = 'bf16'
)