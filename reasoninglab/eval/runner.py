import torch
import torch.nn as nn

from dataclasses import asdict
import time
import json
from tqdm import tqdm

from ..config import *
from ..infer import ChatModel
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
    
    def run(self, evaluate: EvalConfig | None = None):
        # Eval parameters
        evaluate = evaluate or self.evaluate
        out_dir = evaluate.out_dir
        seed = evaluate.seed
        consistency_k = evaluate.consistency_k
        dtype = evaluate.dtype
        
        # Sampling
        torch.manual_seed(seed)
        
        # Data records
        out_dir = out_dir / f"{time.strftime('%Y%m%d_%H%M%S')}_{self.tasks.bench_name}_{self.tasks.template_name}"
        out_dir.mkdir(parents=True, exist_ok=True)
        self.write_config(out_dir, evaluate)
        
        num_tasks = len(self.tasks)
        num_correct = 0
        start_time = time.perf_counter()
        
        with open(out_dir / 'records.jsonl', 'a') as f:
            for i, task in enumerate(tqdm(self.tasks), start=1):
                # Encode prompt
                prompt = self.tasks.chat_prompt(task)
                input_ids = [self.chatmodel.tokenizer.encode(prompt)]
                # Pass in prompt and get output
                with torch.autocast(device_type='mps', dtype=dtype, enabled=dtype != torch.float32):
                    output_sample = self.chatmodel.samples(input_ids, repeats=consistency_k)
                outputs = output_sample.decode_output()
                # Grade output
                graded_samples, final_sample = self.grade(task, outputs, output_sample.finish_reasons)
                num_correct += final_sample.score
                
                # Record results
                record = {
                    'task_id': str(task.id),
                    'problem': task.query,
                    'correct_answer': task.answer,
                    'samples': [asdict(s) for s in graded_samples],
                    'final_answer': final_sample.extracted, 
                    'score': final_sample.score,
                    'feedback': final_sample.feedback
                }
                f.write(json.dumps(record, ensure_ascii=False) + '\n')
                
                if i % 10 == 0:
                    elapsed = time.perf_counter() - start_time
                    tqdm.write(f"Progress: {i}/{num_tasks} |  Correct: {num_correct} | Elapsed: {elapsed:0.3f}")
        accuracy = num_correct/num_tasks*100
        print(f"Accuracy: {num_correct}/{num_tasks} = {accuracy:.1f}%")
    
    def write_config(self, out_dir, evaluate):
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

    def grade(self, task, outputs: list[str], finish_reasons: list[str]) -> tuple[list[GradedSample], GradedSample]:
        # Note: a lot of the plumbing here is just to handle k-sampling 
        #   Otherwise, only the extract_normalized_answer and grade_answer line are needed
        graded_samples: list[GradedSample] = []
        answer_counts: dict[str, int] = dict()
        final_answer: str = None
        
        # Find max answer first
        for i, (output, finish_reason) in enumerate(zip(outputs, finish_reasons)):
            extracted = self.tasks.extract_normalized_answer(output)
            if extracted != '':  # exclude answers that are likely not valid from the vote 
                answer_counts[extracted] = answer_counts.get(extracted, 0) + 1
                if answer_counts[extracted] > answer_counts.get(final_answer, 0):
                    final_answer = extracted
            sample = GradedSample(output=output, finish_reason=finish_reason, extracted=extracted)
            graded_samples.append(sample)

        # Then grade each
        for sample in graded_samples: 
            sample.score, sample.feedback = self.tasks.grade_answer(sample.extracted, task)
            
        # Regrade final answer: this also helps avoid selection bias if the grader is not deterministic
        final_score, final_feedback = self.tasks.grade_answer(final_answer, task)
        final_sample = GradedSample(extracted=final_answer, score=final_score, feedback=final_feedback)
        
        return graded_samples, final_sample