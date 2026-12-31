# ModelLabs

Long-term playground for building models that I like across domains~~ end to end, sweep through areas, or focus specifically.

## Completed Showcases

**`reasoninglab/`**: LLM post-training and inference from scratch on Qwen3-0.6B-Base
- KV-cache, batched sampling, GRPO w/ clipping, LoRA
- Evals: MATH-500 (as benchmark), few-shot MMLU (as forgetting check)
- GRPO took MATH-500 from 29.2 to 42.1 ± 1.9 (3 seeds); LoRA matched at 40.8 ± 1.8, with no measurable MMLU loss
- Full write-up: [`reasoninglab/report.md`](reasoninglab/report.md)
- Everything in reasoninglab was fully handwritten

**`toy-diffusion/`**: diffusion and flow matching trained on toy curves on a 2D plane
- Includes classifier free guidance, score field visualization
- Brief write-up: [`toy-diffusion/report.md`](toy-diffusion/report.md)

## Directions

Cool areas:

- **Generative models**: diffusion, score matching, flow matching
- **Representation learning**: self-supervised vision (like DINO, JEPA)
- **Robot learning / world models**: imitation learning, action-conditioned and latent world models, 2D physics sims. Tactile/force data (sim2real, sample efficiency, teleop)
- **Reinforcement learning**: beyond LLM post-training (model-based, offline)
- **Continual learning**: plasticity, forgetting, merging

Later: architecture building blocks (like SSMs, MoE, MLA), GPU kernels and local serving. So this is more on the infra and scaling side.

## Open questions
- From reasoninglab: bf16 GRPO changed only 9.4% of weights, yet as good as fp32 runs, if not better. Why?

## Principles
- The component under study is hand-written; scaffolding (data, logging, evals, plotting) may be agent-written
- Core components are implemented from scratch at the layer of abstraction I'm focusing on; other stuff can be imported
- Hypothesis -> experiment; changes -> ablation
- Each project results in an artifact
