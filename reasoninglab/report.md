# Reasoninglab findings, analysis, concluding thoughts

The goal of this project was to:
- build the basics of LLMs
- get better at PyTorch: debugging manually
- implement earlier LLM innovations (caches, LoRA, GRPO)
- understand design philosophy

With some readings and lectures along the way, I learned a bit of RL theory (policy gradients, clipped IS) and motivation for LLM infrastructure optimizations (which I won't do here, but these include continuous batching, async RL).

A key takeaway was that many newer methods in RL were designed not to increase capability cap directly but to make theoretical expectations tractable, and decrease time to convergence via reducing the variance of estimator. So you can call a lot of it an engineering problem rather than theory. My understanding is that the *data* you feed is the ceiling of your capability, whereas your algorithm is how effectively and stably you can converge on that capability.
## Contributions
The backbone was on Sebastian Raschka's reasoning series. I utilized his tokenizer and verifier (value extraction from string) but I implemented everything else, starting with his hyperparameters. Essentially his course served more as a series of launchpad topics for me to learn, build, extend on rather than the groundtruth curriculum.

Functionally, I added LoRA on top of the existing framework. I also modularized and abstracted the code (which I found sometimes a bit tiring, as I'd preferred building functionality) and built data recording both locally and on wandb.
## Setup
- Base model: Qwen3-0.6B-Base
- Hardware: all on metal, M3 Max (36GB)
- Training
	- GRPO from base model without SFT
	- 512 token limit during training
	- 100 problems per run, 2 per step from the MATH problems outside MATH-500
	- Used 16 rollouts/step and 50 steps
## Findings and Analysis
**Disclaimer of limitations:**
The experiments were secondary to building the code in the first place. I used three seeds for the main comparison (between full vs LoRA) and one seed for everything else. So, this is a toy experiment.
- For all trained arms, we used P=2 prompts and G=8 rollouts, yielding 16 rollouts/step.
- Answered means the model provided a formatted answer within the token limit.
- Seed on (3) and (8) are new training + eval pairs, not new evals on same checkpoint

| #   |      Run       |       Weights        |  lr  |      MATH-500 (mean $\pm$ SD)       | $\Delta$ v base | Answered | Acc. when answered |
| :-- | :------------: | :------------------: | :--: | :---------------------------------: | :-------------: | :------: | -----------------: |
| (1) |      Base      |         bf16         |  -   |                27.6                 |        -        |  77.8%   |               35.5 |
| (2) |      Base      |         fp32         |  -   |                29.2                 |        -        |  77.4%   |               37.7 |
| (3) |      Full      |         fp32         | 1e-6 | 42.07 $\pm$ 1.89 (40.6, 41.4, 44.2) |      +12.9      |  89.4%   |               47.0 |
| (4) |      Full      |         fp32         | 1e-5 |                19.0                 |      -10.2      |  85.2%   |               22.3 |
| (5) |      Full      |         bf16         | 1e-5 |                42.8                 |      +15.2      |  91.6%   |               46.7 |
| (6) | Full ($\mu$=2) |         fp32         | 1e-6 |                37.6                 |      +8.4       |  91.6%   |               41.0 |
| (7) | Full ($\mu$=4) |         fp32         | 1e-6 |                37.4                 |      +8.2       |  90.2%   |               41.5 |
| (8) |  LoRA (r=16)   | bf16 + fp32 adapters | 1e-5 | 40.80 $\pm$ 1.78 (42.2, 38.8, 41.4) |      +13.2      |  90.3%   |               45.2 |
### Improvement from GRPO
Full fine-tuning (3) reached avg 42.07 over 3 seeds vs 29.2 for base. 
**Why 50 steps:** One of our runs went up to 150 steps but 50->100 and 50->150 was not significant so I matched at 50 steps.
### Dtypes
I played around with the dtypes since I noticed that steps at `lr=1e-5` could be rounded out if we used `bf16` weights.
- Running at `bf16` and `lr=1e-5` (5), rounding led to only 9.43% of our weights changing. This improved score from 27.6 to 42.8, +15.2.
- Running it `fp32` and `lr=1e-5` (4), we see 99.97% of weights change. This decreased score from 29.2 to 19.0, -10.2
Evidently, the high learning rate broke the model. We used `1e-6` for later `fp32` runs, which worked. This then raises the question, why did the `bf16` run work so well? Precision was the only intended difference, so was only letting near zero weights update beneficial? Perhaps acting as a smaller step or regularizer?
### Rollout reuse
Increasing $\mu$ to 2 or 4 did not help, as indicated by rows (3) vs rows (6) and (7). Both $\mu=2$ and $4$ were below the $\mu=1$ seeds, suggesting that reuse might have hurt but this is not significant at one seed.
I noticed that the clip almost never activated; at $\mu=4$, `clip_frac` average at 0.2% and peaked at 1%.
Effectively, as the policy did not change significantly per step, clipping rarely happened, and an increased $\mu$ behaved similarly to a larger learning rate per step without providing new information. Reuse may be more helpful with larger batches where gradient is less noisy and larger updates are warranted.
### LoRA
Shown in rows (3) compared to (8), there is so far no significant difference between LoRA (40.8 $\pm$ 1.78) vs full fine tune (42.07 $\pm$ 1.89). It only trained 1.7% as many parameters.

### Forgetting check

| #   | Run 			| MMLU 								  | Answers flipped v base|
| :-- | :-------------: | :---------------------------------: | --------------------: |
| (2) | Base fp32		| 53.2								  | 					- |
| (3) | Full fp32, 1e-6 | 53.04 $\pm$ 0.30 (52.7, 53.3, 53.0) |			   60, 40, 44 |
| (4) | Full fp32, 1e-5 | 53.3								  |               **184** |
| (5) | Full bf16, 1e-5 | 52.8								  |                    84 |
| (8) | LoRA			| 52.89 $\pm$ 0.18 (53.0, 52.7, 52.9) |            46, 57, 48 |

We also conducted eval on 2006 MMLU questions. The base model (2) got 53.2, full FT (3) averaged 53.0, LoRA (8) 52.9, so there was no measurable loss of generably knowledge as measured by MMLU. In the Qwen3 technical report, base received 52.81, which corroborates the validity of our eval setup. 

We also ran the damaged checkpoint, (4), which performed poorly on MATH-500. This scored **53.3** on MMLU, close to the normal score. However, 184 of its 2006 answers flipped between right or wrong compared to the base, whereas (3) and (8) only flipped 40-60. This suggests that the damaged model did change on MMLU but these changes were cancelled out, and may point at the limitations of a raw MMLU score.
