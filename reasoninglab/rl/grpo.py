import torch
import torch.nn as nn
import torch.nn.functional as F

from dataclasses import asdict
import json
import math
import random
import time
import tqdm
import wandb

from ..config import *
from ..infer import ChatModel
from ..lora import inject
from ..eval.manifest import TaskManifest
from ..eval.runner import Runner
from ..eval.gradedsample import GradedSample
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
            all training configuration is in the config
            checkpoints will be saved according to GRPOConfig
            if lora is on, only adapters will be saved
    """
    def __init__(self, chatmodel: ChatModel, *, tasks: TaskManifest, training: GRPOConfig, runner: Runner = None):
        self.chatmodel = chatmodel
        self.model = self.chatmodel.model
        self.tasks = tasks
        self.training = training
        self.runner = runner
    
    def train(self, training: GRPOConfig | None = None):
        assert self.chatmodel.loaded
        assert self.tasks.loaded
        n_tasks = len(self.tasks)  # remember that this only includes the tasks that were loaded from the entire manifest
        
        # training parameters
        training = training or self.training
        out_dir = training.out_dir
        n_rollouts = training.n_rollouts
        n_prompts_max = training.n_prompts_max
        n_rollouts_microbatch = training.n_rollouts_microbatch
        n_iterations = training.n_iterations
        seed = training.seed
        lora = training.lora
        clip_eps = training.clip_eps
        eps = training.eps
        lr = training.lr
        optim_name = training.optim_name
        save_interval = training.save_interval
        steps = training.steps or math.ceil(n_tasks / n_prompts_max)
        dtype = training.dtype
        
        ##### Setup
        # Data records
        out_dir = out_dir / (training.run_name or time.strftime('%Y%m%d_%H%M%S'))
        (out_dir / 'ckpt').mkdir(parents=True, exist_ok=False)
        config_dict = self.write_config(out_dir, training=training)
        progress_bar = tqdm.tqdm(range(steps))
        # Wandb just copies the metrics file
        run = wandb.init(project='modellabs-grpo', config=config_dict, dir=out_dir, mode='online')
        
        # Sampling
        torch.manual_seed(seed)
        
        # Task shuffling every epoch
        rng = random.Random(seed)
        perm_task_indices = [i for i in range(n_tasks)]  
        
        # LoRA
        if lora: inject(self.model, lora)
        
        # Optimizer
        parameters = [p for p in self.model.parameters() if p.requires_grad]  # only add learnable
        if optim_name == 'adamw':
            optimizer = torch.optim.AdamW(parameters, lr=lr)
        elif optim_name == 'adam':
            optimizer = torch.optim.Adam(parameters, lr=lr)
        else:
            raise ValueError("optim_name is unknown")
        
        # Mixed precision
        amp = torch.autocast(device_type='mps', dtype=dtype, enabled=dtype != torch.float32)
        
        ##### Training loop
        task_idx = 0
        epoch = 0
        self.model.train()
        with (open(out_dir / 'rollouts.jsonl', 'a') as f_rollouts, 
            open(out_dir / 'metrics.jsonl', 'a') as f_metrics):
            for step in progress_bar:
                # Check if this step begines a new epoch (note: always triggers on the first step)
                if task_idx == 0:
                    epoch += 1
                    rng.shuffle(perm_task_indices)
                
                ################
                ##### GRPO #####
                
                step_start = time.monotonic()
                
                # 1. Rollout on batch
                task_indices = perm_task_indices[task_idx:min(n_tasks,task_idx+n_prompts_max)]
                task_batch = [self.tasks[i] for i in task_indices]
                n_prompts = len(task_batch) 
                input_ids = [self.chatmodel.tokenizer.encode(self.tasks.chat_prompt(task)) for task in task_batch]
                with amp: samples = self.chatmodel.samples(input_ids, repeats=n_rollouts)
                
                # 2. Calculate scores
                B = n_prompts * n_rollouts
                rewards = torch.empty([B], device=self.chatmodel.device)
                outputs = samples.decode_output()
                graded_samples = []                     # for record
                for i, output in enumerate(outputs):
                    extracted, score, feedback = self.tasks.score(output, task_batch[i // n_rollouts])
                    rewards[i] = score
                    graded_samples.append(
                        GradedSample(output=outputs[i], finish_reason=samples.finish_reasons[i], extracted=extracted, 
                                     score=score, feedback=feedback, n_tokens=samples.T_out[i].item()))
                rewards = rewards.reshape([n_prompts, n_rollouts])  # (P, G)
                
                # 3. Calculate advantages: (P, G) -> (P*G, )
                advantages = ((rewards - rewards.mean(dim=1, keepdim=True))/(rewards.std(dim=1, keepdim=True)+eps)).detach().reshape(-1)
                
                # 4. Microbatch the logprobs
                stepstat = StepStats(step=step, epoch=epoch, 
                                     reward_mean=rewards.mean().item(),
                                     len_mean=samples.T_out.float().mean().item(), 
                                     frac_truncated=samples.finish_reasons.count('EXCEEDED MAX TOKENS')/B,
                                     frac_zero_std=(rewards.std(dim=1)==0).float().mean().item(),
                                     mps_alloc_gb = torch.mps.current_allocated_memory() / 1e9,
                                     mps_driver_gb = torch.mps.driver_allocated_memory() / 1e9)
                if stepstat.frac_zero_std != 1:
                    old_logps = []  # old policy dist per microbatch
                    for it in range(n_iterations):
                        valid_tokens = 0
                        rho_sum = 0
                        clip_total = 0
                        pg_loss = 0
                        kl_sum = 0
                        optimizer.zero_grad()
                        for mb_idx, start_idx in enumerate(range(0, B, n_rollouts_microbatch)):
                            # 4.1 slice samples corresponding to microbatch
                            mb_slice = slice(start_idx,min(B, start_idx+n_rollouts_microbatch))
                            
                            # 4.2 Calculate logprobabilities (mb, T_right)
                            with amp: logp = self.chatmodel.logprobs(samples.full_ids[mb_slice], samples.T_pad[mb_slice], samples.T_left)
                            
                            # 4.3 record the old policy distribution
                            if it == 0: old_logps.append(logp.detach())  # (mb, T_right)
                            
                            # 4.4 Importance ratio (mb, T_right)
                            valid = samples.response_mask[mb_slice].bool()  # boolean index 
                            log_rho = logp[valid] - old_logps[mb_idx][valid]  # turns 1d
                            rho = torch.exp(log_rho)
                            valid_tokens += valid.sum().item()
                            rho_sum += rho.sum().item()
                            kl_sum += ((rho - 1) - log_rho).sum().item()
                            
                            # 4.5 GRPO clipping
                            mb_advantages = advantages[mb_slice][:, None].repeat(1, valid.shape[1])[valid]  # (mb, T_right)
                            obj = torch.min(rho * mb_advantages, torch.clamp(rho, 1-clip_eps, 1+clip_eps) * mb_advantages)
                            clip_total += (((mb_advantages > 0) & (rho.detach() > 1 + clip_eps)) | 
                                           ((mb_advantages < 0) & (rho.detach() < 1 - clip_eps))).sum().item()
                            
                            # 4.6 Loss step
                            mb_loss = -obj.sum() / B
                            mb_loss.backward()
                            pg_loss += mb_loss.item()  # stats
                        
                        # Clip large gradient norms for training stability, and store it
                        stepstat.grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0).item()
                        
                        # 5. Update weights
                        optimizer.step()
                    
                        # Will only take final iteration's values
                        stepstat.rho_mean = rho_sum / valid_tokens
                        stepstat.clip_frac = clip_total / valid_tokens
                        stepstat.approx_kl = kl_sum / valid_tokens
                        stepstat.pg_loss = pg_loss
                    
                    optimizer.zero_grad()
                
                # Finalize stats
                stepstat.step_time = time.monotonic()-step_start
                stepstat.loss = stepstat.pg_loss
                
                ##### End of GRPO #####
                #######################
                
                # Display
                progress_bar.set_postfix(
                    reward="skip" if stepstat.reward_mean is None else f'{stepstat.reward_mean:.2f}', 
                    loss="skip" if stepstat.loss is None else f'{stepstat.loss:.3f}')
                
                # Roll task index forward
                task_idx += n_prompts_max
                if task_idx >= n_tasks: task_idx = 0
                
                # Rollouts & Stats & Checkpoints
                for i in range(n_prompts):
                    task = self.tasks[task_indices[i]]
                    f_rollouts.write(json.dumps({
                        'step': step,
                        'epoch': epoch,
                        'task_id': task.id,
                        'problem': None, # save space
                        'correct_answer': task.answer,
                        'rewards': rewards[i].tolist(),
                        'advantages': advantages.view(n_prompts, n_rollouts)[i].tolist(),
                        'samples': [asdict(sample) for sample in graded_samples[i*n_rollouts:(i+1)*n_rollouts]]
                         }) + '\n')
                f_metrics.write(json.dumps(asdict(stepstat)) + '\n')
                f_metrics.flush()
                f_rollouts.flush()
                wandb.log(asdict(stepstat), step=step)
                
                if step > 0 and step % save_interval == 0:
                    if lora:
                        torch.save({k: v for k, v in self.model.state_dict().items() if 'lora_' in k}, out_dir / 'ckpt' / f'lora_ckpt_step{step}.pth')
                    else:
                        torch.save(self.model.state_dict(), out_dir / 'ckpt' / f'full_ckpt_step{step}.pth')

                # Release MPS cache
                torch.mps.empty_cache()
        # After-loop save
        if lora:
            torch.save({k: v for k, v in self.model.state_dict().items() if 'lora_' in k}, out_dir / 'ckpt' / f'lora_ckpt_step{step}.pth')
        else:
            torch.save(self.model.state_dict(), out_dir / 'ckpt' / f'full_ckpt_step{step}.pth')
    
    def write_config(self, out_dir: Path, training: GRPOConfig):
        with open(out_dir / 'config.json', 'w') as f:
            config_dict = {
                'model_spec': asdict(self.chatmodel.spec),  # model spec description
                'model_sampling': asdict(self.chatmodel.sampling),  # model sampler description
                'model_ckpt': asdict(self.chatmodel.ckpt),  # model checkpoint description
                
                'task_manifest': self.tasks.describe(),  # task manifest description
                'grpo': asdict(training), # training configuration description
            }
            f.write(json.dumps(config_dict, default=str, indent=2))
        return config_dict

