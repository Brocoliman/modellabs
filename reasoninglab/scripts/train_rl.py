from dotenv import load_dotenv
load_dotenv()

import argparse
from dataclasses import replace

from ..config import *
from ..infer import ChatModel
from ..eval.math500 import Math500Manifest
from ..rl.grpo import GRPOTrainer

parser = argparse.ArgumentParser()
parser.add_argument('--name', required=True)
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--lora', action='store_true')
parser.add_argument('--bf16', action='store_true')
parser.add_argument('--lr', type=float, required=True)
parser.add_argument('--steps', type=int, default=50)
args = parser.parse_args()

spec = replace(SPEC_QWEN06, dtype_name='bf16') if args.lora or args.bf16 else SPEC_QWEN06
training = replace(GRPO_LORA if args.lora else GRPO_FULL, run_name=args.name,
                   seed=args.seed, lr=args.lr, steps=args.steps, n_iterations=1)

sampling = replace(SAMPLER_QWEN06, max_new_tokens=512, temperature=0.8)
chatmodel = ChatModel(spec, sampling, QWEN06_BASE)
tasks = Math500Manifest(split='train')
tasks.load(indices=range(0, 11500, 23))

trainer = GRPOTrainer(chatmodel, tasks=tasks, training=training)
trainer.train()