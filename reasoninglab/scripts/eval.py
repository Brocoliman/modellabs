import argparse
from dataclasses import replace
import json
from pathlib import Path

from ..config import *
from ..infer import ChatModel
from ..lora import inject
from ..eval.runner import Runner
from ..eval.math500 import *
from ..eval.mmlu import *

parser = argparse.ArgumentParser()
parser.add_argument('--bench', '--benchmark', choices=['math500', 'mmlu'], default='math500')
parser.add_argument('--split', type=str, default='test')
parser.add_argument('--template', type=str, required=True)
parser.add_argument('--max-tokens', '--max-new-tokens', type=int, default=SAMPLER_QWEN06.max_new_tokens)
parser.add_argument('--temp', '--temperature', type=float, default=SAMPLER_QWEN06.temperature)
parser.add_argument('--p', '--nucleus-top-p', type=float, default=SAMPLER_QWEN06.nucleus_top_p)
parser.add_argument('--k', '--consistency-k', type=int, default=EVALUATOR_QWEN06.consistency_k)
parser.add_argument("--task-range", nargs='+', type=int, default=EVALUATOR_QWEN06.task_range)
parser.add_argument("--ckpt", '--ckpt-path', type=Path, default=None)
parser.add_argument("--output-dir", type=Path, default=EVALUATOR_QWEN06.out_dir)
parser.add_argument("--seed", type=int, default=EVALUATOR_QWEN06.seed)
args = parser.parse_args()


# ===== construct

if args.bench == 'math500':
    templates = {'cot': MATH500_TEMP_COT, 'vanilla': MATH500_TEMP_VANILLA, 'answer-only': MATH500_TEMP_ANSWER_ONLY}
    tasks = Math500Manifest(template=templates[args.template], split=args.split)
elif args.bench == 'mmlu':
    templates = {'cot': MMLU_TEMP_COT, 'vanilla': MMLU_TEMP_VANILLA, 'answer-only': MMLU_TEMP_ANSWER_ONLY, 'standard': MMLU_STANDARD}
    tasks = MMLUManifest(template=templates[args.template], split=args.split,
                        logit_scoring=args.template == 'standard')
else:
    raise ValueError

sampling = replace(SAMPLER_QWEN06, temperature=args.temp, nucleus_top_p=args.p, max_new_tokens=args.max_tokens)

# search for the matching configs: ckpt, spec, lora
if args.ckpt:
    with open(args.ckpt.parent.parent / 'config.json') as cfg:
        dcfg = json.load(cfg)
        spec = ModelSpec(**dcfg['model_spec'])
        ckpt = CheckpointConfig(**dcfg['model_ckpt'])
        lora = LORAConfig(**dcfg['grpo'].get('lora')) if dcfg['grpo'].get('lora') else None
else:
    spec = SPEC_QWEN06
    ckpt = QWEN06_BASE
    lora = None

if lora:
    ckpt = replace(ckpt, local_adapter_path=args.ckpt)
    chatmodel = ChatModel(spec, sampling, ckpt)
    inject(chatmodel.model, lora)
    missing_keys, unexpected_keys = chatmodel.model.load_state_dict(torch.load(args.ckpt, map_location='cpu'), strict=False)
    assert not [k for k in missing_keys if 'lora_' in k]
    assert not unexpected_keys
else:
    if args.ckpt: ckpt = replace(ckpt, local_weights_path=args.ckpt)
    chatmodel = ChatModel(spec, sampling, ckpt)

evaluate = replace(EVALUATOR_QWEN06, seed=args.seed, consistency_k=args.k, task_range=args.task_range)

runner = Runner(chatmodel, tasks=tasks, evaluate=evaluate, load_tasks=True)
runner.run()


