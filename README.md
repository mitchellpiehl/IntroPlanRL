# IntroPlanRL
Applying Reinforcement Learning trained memory to Robot Planning

Step 1 is a minimal reproduction of the direct-prediction results of
[Introspective Planning: Aligning Robots' Uncertainty with Inherent Task Ambiguity](https://arxiv.org/abs/2402.06529)
(Liang, Zhang and Fisac, NeurIPS 2024) and its KnowNo "Prompt Set" baseline
([Robots That Ask For Help](https://arxiv.org/abs/2307.01928), Ren et al. 2023), with Qwen3-8B as the planner.

**Code, results and how to run it: [`qwen3/`](qwen3/).**

The rest of the repository is the subset of the authors' code
([kevinliang888/IntroPlan](https://github.com/kevinliang888/IntroPlan)) that `qwen3/` uses, unchanged:

| File | Used for |
|---|---|
| `Llama_IntroPlan_Mobile.ipynb` | the source of the prompt text in `qwen3/prompts.py` (not run) |
| `utils.py` | turning model output into options A–E and their ground-truth labels |
| `process_results.py`, `metrics.py` | the metrics |
| `llm.py`, `cp_utils.py` | not called; imported by `utils.py` and `metrics.py` |
| `data/` | Mobile Manipulation and Safe Mobile Manipulation scenarios and knowledge sets |

The authors' code is MIT-licensed; see [`LICENSE`](LICENSE).
