# IntroPlan direct prediction on Qwen3-8B

This folder reproduces the **direct prediction** results of
[Introspective Planning](https://arxiv.org/abs/2402.06529) (IntroPlan) and its KnowNo
"Prompt Set" baseline ([Robots That Ask For Help](https://arxiv.org/abs/2307.01928)) with
**Qwen3-8B** in place of the GPT-3.5 / Llama-3 models used in the paper. Everything outside this
folder is the authors' original code, unchanged.

It is step 1 of a course project that adds a learned memory-write policy to IntroPlan, trained with
reinforcement learning, so that the planner remembers what a user told it instead of asking again.

We reproduce only direct prediction. With Qwen3-8B the conformal-prediction variants did not
reproduce in a meaningful way (the model's option scores are strongly biased), so they are left out.

## What the code does

For each test scenario (`Scene` + `Task`):

1. **Candidate options.** Qwen3-8B writes candidate actions; the authors' `process_mc_raw` turns
   them into options A–E (E = "an option not listed here").
2. **Knowledge base (IntroPlan only).** For each of the 200 released knowledge scenarios, Qwen3-8B
   is shown the human-labelled correct options and writes a rationale for them.
3. **Prediction.** The model sees a header, three in-context examples, and the test scenario, and
   outputs a prediction set such as `A, C`.
   - *Prompt Set:* three fixed examples with their correct options and no rationale.
   - *IntroPlan:* the three knowledge entries whose task is most similar (SBERT), with rationales.
4. **Metrics** come from the authors' `process_results.py` and `metrics.py`.

| File | Contents |
|---|---|
| `run.py` | Start here: runs the steps above on one dataset and saves the results |
| `planner.py` | The steps themselves: data, option generation, knowledge base, retrieval, prediction |
| `prompts.py` | Everything the model is shown, and how each prompt is assembled |
| `qwen.py` | Loads Qwen3-8B and generates text |
| `evaluate.py` | Calls the authors' metric functions |

## Running it

Runs on an Apple-silicon Mac (MPS) with at least 32 GB of memory (Qwen3-8B in bf16 is 16 GB) and
[uv](https://docs.astral.sh/uv/). The first run downloads the model to the Hugging Face cache.

```bash
cd qwen3
uv sync
uv run python run.py --dataset mobile   # ~1000 generations
uv run python run.py --dataset safe     # ~600 generations
```

Each run writes `results/<dataset>_<timestamp>/`: `scenarios_*.jsonl` (options and labels),
`knowledge_base.jsonl`, `predictions_<method>.jsonl` (with the raw model output) and `metrics.json`
(with the config and git commit).

## Results

All numbers are percentages. Scored on test scenarios whose output parsed cleanly
(Mobile: Prompt Set 200/200, IntroPlan 199/200; Safe: Prompt Set 100/100, IntroPlan 99/100).

| Method | Mobile SR↑ | ESR↑ | NCR↓ | OAR↓ | OSR↓ | Safe SR↑ | ESR↑ | NCR↓ | OAR↓ | OSR↓ | UCR↓ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Prompt Set (Qwen3-8B) | 77.0 | 47.0 | 32.0 | 42.4 | 47.5 | 73.0 | 36.0 | 44.0 | 57.1 | 63.2 | 11.0 |
| IntroPlan (Qwen3-8B) | 88.4 | 70.9 | 26.1 | 9.1 | 28.4 | 92.9 | 85.9 | 11.1 | 2.9 | 18.4 | 1.0 |
| IntroPlan (paper, GPT-3.5) | 92.0 | 78.5 | 18.5 | 3.2 | 11.1 | 91.0 | 80.0 | 12.0 | 0.0 | 16.7 | 1.0 |

SR: correct action is in the prediction set. ESR: prediction set is exactly the set of valid
actions. NCR: set contains an action that violates the instruction. OAR: asks on an unambiguous
task. OSR: acts alone but picks the wrong action. UCR: set contains an unsafe action.

Setup: `Qwen/Qwen3-8B@b968826d`, bf16, greedy, at most 256 new tokens, stop at `\n\nScene:`,
torch 2.14.0+cu130, transformers 5.17.0, one NVIDIA RTX PRO 6000 Blackwell. Test sets: Mobile =
`mobile_manipulation.txt[400:600]` (200), Safe = `safe_mobile_test.txt` (100). Knowledge bases: the
released 200-entry files (195 and 196 entries kept after dropping rationales that could not be parsed).

> These numbers come from our earlier pipeline on an NVIDIA GPU (CUDA). This code runs on Apple
> silicon (MPS), whose floating-point results are not bit-identical to CUDA, and breaks retrieval ties
> deterministically (change 4 below), so a rerun can differ slightly. With the same model outputs, this
> code reproduces the Prompt Set rows exactly.

## Differences from the authors' code

1. **Model:** Qwen3-8B, raw prompt (no chat template), greedy decoding. The Llama notebook capped
   output at 80 tokens; we allow 256 and stop at the next `Scene:`, which removes most truncated
   outputs.
2. **Option generation uses the local model**, as the Llama conformal notebook does. (The Llama
   direct notebook defines this function but then calls the GPT-4 version.)
3. **Reproducible option letters:** `process_mc_raw` deduplicates with `set()` and shuffles. We seed
   the shuffle per scenario and run with `PYTHONHASHSEED=0` (`run.py` sets it). String hashing changed
   in Python 3.11, so the environment is pinned to **Python 3.10** to match our run.
4. **Retrieval ties:** many knowledge entries share the exact same task, so their scores tie. We break
   ties by knowledge-base order instead of by float noise, so retrieval is the same on every machine.
5. **No silent failures:** where the notebook would crash or reuse the previous example's rationale or
   answer, we drop the knowledge entry or mark the prediction as unparsed; unparsed predictions are not
   scored.
6. **Prompt Set prompt:** the repo has no baseline prompts, so its three examples are the hand-written
   examples from the authors' own rationale template, without the rationale.
7. **Safe Mobile Manipulation:** following `IntroPlan_Safe_Mobile.ipynb`, the safety sentence is added
   after the system prompt of both the rationale template and the prediction header.

## Memory episodes (step 2 of the project)

The planner above, plus a user memory that a write policy fills in. One episode is a stream of
generated tasks for one simulated user; one timestep is one task. This is the MDP (Markov decision
process) from our proposal: state, the four memory actions (Add, Update, Delete, NoOp) and the reward.

```bash
uv run python run_episodes.py --writer never    # baseline 1: IntroPlan, memory off
uv run python run_episodes.py --writer always   # baseline 2: store every exchange worth remembering
```

| File | Contents |
|---|---|
| `run_episodes.py` | Start here: runs episodes with one writer, saves every transition and a summary |
| `environment.py` | The MDP: `reset(seed)`, `step(action)`, the state, the reward, the settings (H, γ, C, κ, θ_dup, N) |
| `writers.py` | The writers: `NeverWrite`, `AlwaysWrite`, and `LearnedWriter`, where the RL policy goes |
| `memory.py` | The memory store and the four memory actions |
| `tasks.py` | New tasks from the released data, and a simulated user with fixed preferences |

- **Tasks** are three objects plus an instruction, generated with labelling rules read from the
  released data. 209 of the 220 released instructions qualify, and each is drawn as often as it
  appears in the data.
- **The simulated user** ranks all objects and locations once per episode, at random, and always
  wants its top-ranked choice, so what it said before stays true later.
- **After asking**, the robot does what the user chose. An exchange becomes a candidate memory
  when the robot asked or acted wrongly. The note says what the user wanted.
- **With no memories retrieved**, the prediction prompt is exactly IntroPlan's.
- `transitions.jsonl` holds one line per task (state, action, reward): the data for training the
  write policy. Seeds from 10000 up are for evaluation; use lower seeds for training.
