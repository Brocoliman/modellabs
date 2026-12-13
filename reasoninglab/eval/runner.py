import torch
import torch.nn as nn

from dataclasses import asdict
import json
import math
import time
from tqdm import tqdm

from ..config import *
from ..infer import ChatModel, SampleBatch
from .manifest import TaskManifest
from .gradedsample import GradedSample


# =======================================

class Runner:
    def __init__(self, chatmodel: ChatModel, *, tasks: TaskManifest, evaluate: EvalConfig, load_tasks=False):
        self.chatmodel = chatmodel
        self.tasks = tasks
        self.evaluate = evaluate
        
        # Load tasks
        if load_tasks: 
            self.tasks.load(
                indices=range(*self.evaluate.task_range) if self.evaluate.task_range else None, 
                download=True)
            
        # Logit scoring?
        self.ls = self.tasks.logit_scoring
        if self.ls:
            self.answer_choices = self.tasks.answer_choices
            # Ensure that the tokenizer classifies the response label as a single token
            ids = [self.chatmodel.tokenizer.encode(' ' + c) for c in self.answer_choices]
            assert all(len(x) == 1 for x in ids)
            self.answer_choice_ids = [x[0] for x in ids]
    
    def run(self, evaluate: EvalConfig | None = None):
        assert self.chatmodel.loaded
        assert self.tasks.loaded
        n_tasks = len(self.tasks)
        
        # Eval parameters
        evaluate = evaluate or self.evaluate
        out_dir = evaluate.out_dir
        n_prompts_max = evaluate.n_prompts_max
        seed = evaluate.seed
        consistency_k = evaluate.consistency_k
        dtype = evaluate.dtype
        if self.ls: assert consistency_k == 1
        
        # Sampling
        torch.manual_seed(seed)
        
        # Data records
        out_dir = out_dir / f"{time.strftime('%Y%m%d_%H%M%S')}_{self.tasks.bench_name}_{self.tasks.template_name}"
        out_dir.mkdir(parents=True, exist_ok=True)
        self.write_config(out_dir, evaluate)
        
        # Progress bar
        num_correct = 0
        steps = math.ceil(n_tasks / n_prompts_max) # unlike training, we are given list of tasks & batch num prompts instead of num steps
        progress_bar = tqdm(range(steps))
        
        # Mixed precision
        amp = torch.autocast(device_type='mps', dtype=dtype, enabled=dtype != torch.float32)
        
        ##### Eval loop
        with open(out_dir / 'records.jsonl', 'a') as f:
            for step in progress_bar:
                step_start = time.perf_counter()
                # Retrieve the batch and format it
                task_idx = step * n_prompts_max
                task_batch = self.tasks[task_idx:min(n_tasks,task_idx+n_prompts_max)]
                n_prompts = len(task_batch) 
                input_ids = [self.chatmodel.tokenizer.encode(self.tasks.chat_prompt(task)) for task in task_batch]
                
                # Logit-based scoring
                if self.ls:
                    with amp: samples = self.chatmodel.next_token(input_ids)  # (P, V)
                    samples = samples[:, self.answer_choice_ids].tolist()  # (P, answer_choices)
                # Rollout-based scoring
                else: 
                    with amp: samples = self.chatmodel.samples(input_ids, repeats=consistency_k)  # (P*G, ...)
                
                # Grade result
                all_graded_samples = []
                final_samples = []
                for i_prompt in range(n_prompts):
                    batch_slice = slice(i_prompt*consistency_k,(i_prompt+1)*consistency_k)
                    graded_samples, final_sample = self.grade(task_batch[i_prompt], samples[batch_slice])
                    all_graded_samples.append(graded_samples)
                    final_samples.append(final_sample)
                num_correct += sum(final_sample.score for final_sample in final_samples)
                
                # Record results
                for i_prompt in range(n_prompts):
                    task = task_batch[i_prompt]
                    record = {
                        'task_id': str(task.id),
                        'problem': task.query,
                        'correct_answer': task.answer,
                        'samples': [asdict(s) for s in all_graded_samples[i_prompt]],
                        'final_answer': final_samples[i_prompt].extracted, 
                        'score': final_samples[i_prompt].score,
                        'feedback': final_samples[i_prompt].feedback,
                        'elapsed': time.perf_counter() - step_start
                    }
                    f.write(json.dumps(record, ensure_ascii=False) + '\n')
                f.flush()
                
                progress_bar.set_postfix(progress=f'{task_idx + n_prompts}/{n_tasks}', correct=f'{num_correct}', elapsed=f'{(time.perf_counter() - step_start):.3f}')
        
        accuracy = num_correct/n_tasks*100
        print(f"Accuracy: {num_correct}/{n_tasks} = {accuracy:.1f}%")
    
    def write_config(self, out_dir: Path, evaluate: EvalConfig):
        with open(out_dir / 'config.json', 'w') as f:
            config_dict = {
                'model_spec': asdict(self.chatmodel.spec),  # model spec description
                'model_sampling': asdict(self.chatmodel.sampling),  # model sampler description
                'model_ckpt': asdict(self.chatmodel.ckpt),  # model checkpoint description
                
                'task_manifest': self.tasks.describe(),  # task manifest description
                'eval': asdict(evaluate), # eval configuration description
            }
            f.write(json.dumps(config_dict, default=str, indent=2))
        return config_dict

    def grade(self, task, samples: SampleBatch | list[list[float]]) -> tuple[list[GradedSample], GradedSample]:
        # Note: a lot of the plumbing here is just to handle k-sampling 
        #   Otherwise, only the extract_normalized_answer and grade_answer line are needed
        graded_samples: list[GradedSample] = []
        answer_counts: dict[str, int] = dict()
        final_answer: str = None
        
        # Find max answer first
        if self.ls: outputs = samples
        else: outputs = [sample.decode() for sample in samples]
        for i, output in enumerate(outputs):
            if self.ls:
                # Turn logprobs into answer
                choice = max(range(len(self.answer_choices)), key=lambda i: output[i])
                extracted = self.answer_choices[choice]
            else:
                # Text extraction
                extracted = self.tasks.extract_normalized_answer(output)
            if extracted != '':  # exclude answers that are likely not valid from the vote 
                answer_counts[extracted] = answer_counts.get(extracted, 0) + 1
                if answer_counts[extracted] > answer_counts.get(final_answer, 0):
                    final_answer = extracted
            sample = GradedSample(output=None if self.ls else output, 
                                  finish_reason=None if self.ls else samples.finish_reasons[i], 
                                  extracted=extracted,
                                  choice_logprobs=output if self.ls else None)
            graded_samples.append(sample)

        # Then grade each
        for sample in graded_samples: 
            sample.score, sample.feedback = self.tasks.grade_answer(sample.extracted, task)
            
        # Regrade final answer: this also helps avoid selection bias if the grader is not deterministic
        final_score, final_feedback = self.tasks.grade_answer(final_answer, task)
        final_sample = GradedSample(extracted=final_answer, score=final_score, feedback=final_feedback)
        
        return graded_samples, final_sample