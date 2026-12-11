from dotenv import load_dotenv
load_dotenv()

from dataclasses import replace

from ..config import *
from ..infer import ChatModel
from ..eval.math500 import Math500Manifest
from ..rl.grpo import GRPOTrainer

use_lora = True

spec = replace(SPEC_QWEN06, dtype_name='bf16') if use_lora else SPEC_QWEN06

sampling = replace(SAMPLER_QWEN06, max_new_tokens=512, temperature=0.8)
chatmodel = ChatModel(spec, sampling, QWEN06_BASE)
tasks = Math500Manifest(split='train')
tasks.load(indices=range(0, 11500, 23))

trainer = GRPOTrainer(chatmodel, tasks=tasks, training=GRPO_LORA if use_lora else GRPO_FULL)
trainer.train()