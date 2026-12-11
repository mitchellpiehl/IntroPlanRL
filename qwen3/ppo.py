"""PPO for the memory write policy.

    uv run python ppo.py --iterations 100 --episodes-per-iter 4

The write policy is a small LLM (with LoRA) that reads the serialized state and generates the memory
action as one line of text:

    NOOP
    ADD: <note> - content
    UPDATE <slot>: <note> - content
    DELETE <slot>

A scalar value head on the same backbone is the critic. The frozen planner (Qwen3-8B in qwen.py) is
part of the environment, not of this policy.

Pieces, top to bottom:
    PPOConfig            every hyperparameter in one place
    serialize_state      State -> prompt text
    parse_action         generated text -> Add/Update/Delete/NoOp (+ whether it was legal)
    WritePolicy          LLM + LoRA + value head: act(), score(), save/load
    Transition, GAE      rollout storage and advantage estimation
    run_episode          one episode in the environment with the current policy
    PPO                  the clipped-objective update
    evaluate_policy      greedy held-out episodes (seeds 10000+)
    PPOWriter            the object LearnedWriter in writers.py should wrap
    train                the outer loop
"""
import argparse
import json
import re
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import torch
import torch.nn as nn
from peft import LoraConfig, PeftModel, get_peft_model
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModelForCausalLM, AutoTokenizer

import planner
from environment import LETTERS, Config, MemoryEnvironment, task_reward
from memory import Add, Delete, NoOp, Update
from run import RESULTS_DIR, restart_with_fixed_string_hashing
from run_episodes import load_or_build_knowledge_base

EVAL_FIRST_SEED = 10000  # evaluation seeds start here (run_episodes.py); training seeds must stay below


# ----------------------------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------------------------

@dataclass
class PPOConfig:
    # policy model
    model_name: str = "Qwen/Qwen3-1.7B"       # (need to choose) the write policy; separate from the planner
    device: str | None = None                  # None: cuda if available, else cpu
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_targets: tuple = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

    # sampling
    temperature: float = 1.0                   # keep at 1.0 so the sampling distribution is the policy
    max_new_tokens: int = 48

    # rollout
    episodes_per_iter: int = 4                 # N episodes of H tasks per PPO iteration
    iterations: int = 100
    first_train_seed: int = 0
    invalid_penalty: float = 0.2               # (need to choose) reward cut for unparsable or illegal actions

    # advantage estimation (gamma comes from environment.Config.discount)
    gae_lambda: float = 0.95

    # PPO update
    epochs: int = 4
    minibatch_size: int = 16
    clip_eps: float = 0.2
    value_clip: float = 10.0                   # clip on the value change; returns are not normalized
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    kl_coef: float = 0.02                      # penalty toward the starting (adapter-off) policy
    target_kl: float = 0.05                    # stop the epochs early if approx KL exceeds 1.5x this
    max_grad_norm: float = 1.0
    lr: float = 5e-5                           # LoRA parameters
    value_lr: float = 1e-4                     # value head

    # bookkeeping
    eval_every: int = 10
    eval_episodes: int = 5
    out_dir: Path = RESULTS_DIR / "ppo"


# ----------------------------------------------------------------------------------------------
# State -> text, text -> action
# ----------------------------------------------------------------------------------------------

INSTRUCTIONS = """You manage the long-term memory of a household robot that handles tasks for one user.
After each task you may change the memory. Memory slots are numbered from 0.
Reply with exactly one line, in one of these forms:
NOOP
ADD: <note>
UPDATE <slot>: <note>
DELETE <slot>
"""


def option_text(scenario, letter):
    return scenario.options[LETTERS.index(letter)] if letter in LETTERS else "(unreadable)"


def serialize_state(state, horizon):
    """The state as prompt text. The task index is included because the horizon is finite, so the
    value of a state depends on how many tasks remain."""
    memory, now = state.memory, state.step
    slots = "\n".join(
        f"[{i}] {entry.content} (written {now - entry.written_at} tasks ago, "
        f"last used {entry.tasks_since_used(now)} tasks ago)"
        for i, entry in enumerate(memory.entries)) or "(empty)"
    retrieved = "\n".join(f"- {entry.content}" for entry in state.memories) or "(none)"
    scenario = state.scenario
    executed = option_text(scenario, state.executed) if state.executed else "(nothing)"
    lines = [
        INSTRUCTIONS,
        f"Task {now + 1} of {horizon}",
        f"Instruction: {scenario.task}",
        f"Scene: {scenario.objects}",
        f"Memories the planner saw: \n{retrieved}",
        f"Planner's first prediction: {', '.join(state.prediction) if state.prediction else '(unreadable)'}",
        f"Robot asked the user: {'yes' if state.asked else 'no'}"
        + (f" (the question was unnecessary)" if state.unnecessary_ask else ""),
        f"Robot carried out: {executed}",
        f"Outcome: {'correct' if state.correct else 'wrong'}",
        f"Note that could be written: {state.candidate or '(none)'}",
        f"Memory ({len(memory)}/{memory.capacity} slots used):\n{slots}",
        "Memory action:",
    ]
    return "\n".join(lines)


ACTION_PATTERN = re.compile(r"^(NOOP|ADD|UPDATE|DELETE)(?:\s+(\d+))?\s*(?::\s*(.*))?$", re.IGNORECASE)


def parse_action(text, memory):
    """Read the first line of the generated text. Returns (action, valid).
    Anything unreadable or illegal in the current memory becomes NoOp with valid=False."""
    line = text.strip().split("\n")[0].strip()
    match = ACTION_PATTERN.match(line)
    if match is None:
        return NoOp(), False
    kind, slot, content = match.group(1).upper(), match.group(2), (match.group(3) or "").strip()
    slot = int(slot) if slot is not None else None
    if kind == "NOOP":
        return NoOp(), True
    if kind == "ADD":
        if content and not memory.is_full():
            return Add(content), True
    elif kind == "UPDATE":
        if content and slot is not None and slot < len(memory):
            return Update(slot, content), True
    elif kind == "DELETE":
        if slot is not None and slot < len(memory):
            return Delete(slot), True
    return NoOp(), False


# ----------------------------------------------------------------------------------------------
# Policy: LLM + LoRA + value head
# ----------------------------------------------------------------------------------------------

@dataclass
class Act:
    action: object
    valid: bool
    text: str
    prompt_ids: list
    action_ids: list
    logp: torch.Tensor      # per action token, under the current policy
    ref_logp: torch.Tensor  # per action token, under the starting policy (adapter off)
    value: float


class WritePolicy:
    def __init__(self, config, load_path=None):
        self.config = config
        self.device = config.device or ("cuda" if torch.cuda.is_available() else "cpu")
        source = load_path or config.model_name
        self.tokenizer = AutoTokenizer.from_pretrained(source)
        base = AutoModelForCausalLM.from_pretrained(config.model_name, torch_dtype=torch.bfloat16).to(self.device)
        if load_path:
            self.lm = PeftModel.from_pretrained(base, load_path, is_trainable=True)
        else:
            lora = LoraConfig(r=config.lora_rank, lora_alpha=config.lora_alpha, lora_dropout=0.0,
                              target_modules=list(config.lora_targets), task_type="CAUSAL_LM")
            self.lm = get_peft_model(base, lora)
        hf_model = self.lm.get_base_model()
        self.backbone, self.lm_head = hf_model.model, hf_model.lm_head
        self.value_head = nn.Linear(hf_model.config.hidden_size, 1).to(self.device)
        nn.init.zeros_(self.value_head.weight)
        nn.init.zeros_(self.value_head.bias)
        if load_path and (Path(load_path) / "value_head.pt").exists():
            self.value_head.load_state_dict(torch.load(Path(load_path) / "value_head.pt", map_location=self.device))
        self.lm.eval()

    def trainable_parameters(self):
        return [p for p in self.lm.parameters() if p.requires_grad], list(self.value_head.parameters())

    # -- scoring -------------------------------------------------------------------------------

    def score(self, prompts, actions):
        """Forward pass over (prompt + action) sequences.
        Returns values (B,), and padded log-probs, entropies and a mask, each (B, max action length).
        Only the action positions are pushed through the LM head, which keeps memory small."""
        sequences = [p + a for p, a in zip(prompts, actions)]
        longest = max(len(s) for s in sequences)
        pad = self.tokenizer.pad_token_id
        input_ids = torch.full((len(sequences), longest), pad, dtype=torch.long)
        attention = torch.zeros((len(sequences), longest), dtype=torch.long)
        for i, sequence in enumerate(sequences):
            input_ids[i, :len(sequence)] = torch.tensor(sequence)
            attention[i, :len(sequence)] = 1
        hidden = self.backbone(input_ids=input_ids.to(self.device),
                               attention_mask=attention.to(self.device)).last_hidden_state

        values, logps, entropies = [], [], []
        for i, (prompt, action) in enumerate(zip(prompts, actions)):
            start = len(prompt) - 1  # the hidden state at position j predicts token j + 1
            values.append(self.value_head(hidden[i, start].float()).squeeze(-1))
            log_probs = torch.log_softmax(self.lm_head(hidden[i, start:start + len(action)]).float(), dim=-1)
            target = torch.tensor(action, device=self.device)
            logps.append(log_probs.gather(-1, target[:, None]).squeeze(-1))
            entropies.append(-(log_probs.exp() * log_probs).sum(-1))
        lengths = torch.tensor([len(a) for a in actions], device=self.device)
        mask = (torch.arange(max(len(a) for a in actions), device=self.device)[None, :] < lengths[:, None]).float()
        return (torch.stack(values), pad_sequence(logps, batch_first=True),
                pad_sequence(entropies, batch_first=True), mask)

    @torch.no_grad()
    def reference_logp(self, prompts, actions):
        """Log-probs under the starting policy: the same model with the LoRA adapter switched off."""
        with self.lm.disable_adapter():
            _, logps, _, _ = self.score(prompts, actions)
        return logps

    # -- acting --------------------------------------------------------------------------------

    @torch.no_grad()
    def act(self, prompt, memory, sample=True):
        prompt_ids = self.tokenizer(prompt)["input_ids"]
        kwargs = dict(do_sample=True, temperature=self.config.temperature, top_k=0, top_p=1.0) if sample \
            else dict(do_sample=False)
        output = self.lm.generate(input_ids=torch.tensor([prompt_ids], device=self.device),
                                  attention_mask=torch.ones((1, len(prompt_ids)), device=self.device),
                                  max_new_tokens=self.config.max_new_tokens, stop_strings=["\n"],
                                  tokenizer=self.tokenizer, pad_token_id=self.tokenizer.pad_token_id, **kwargs)
        action_ids = output[0, len(prompt_ids):].tolist()
        if not action_ids:  # needs at least one token to have a log-prob
            action_ids = [self.tokenizer.eos_token_id]
        text = self.tokenizer.decode(action_ids, skip_special_tokens=True)
        action, valid = parse_action(text, memory)

        value, logp, _, _ = self.score([prompt_ids], [action_ids])
        ref_logp = self.reference_logp([prompt_ids], [action_ids])
        return Act(action, valid, text, prompt_ids, action_ids, logp[0].cpu(), ref_logp[0].cpu(), value.item())

    # -- checkpoints ---------------------------------------------------------------------------

    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.lm.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        torch.save(self.value_head.state_dict(), path / "value_head.pt")


# ----------------------------------------------------------------------------------------------
# Rollouts
# ----------------------------------------------------------------------------------------------

@dataclass
class Transition:
    episode: int
    step: int
    prompt_ids: list
    action_ids: list
    old_logp: torch.Tensor
    ref_logp: torch.Tensor
    value: float
    reward: float
    done: bool
    info: dict = field(default_factory=dict)
    advantage: float = 0.0
    ret: float = 0.0


def run_episode(env, policy, seed, env_config, invalid_penalty, sample=True):
    """One episode with the current policy. Returns (transitions, discounted total return, discounted task return)."""
    state, done = env.reset(seed), False
    transitions, total_return, task_return = [], 0.0, 0.0
    while not done:
        act = policy.act(serialize_state(state, env_config.horizon), state.memory, sample=sample)
        reward_task = task_reward(state)  # read before step(): the state changes afterwards
        occupancy = len(state.memory) / state.memory.capacity
        asked, unnecessary, correct, step = state.asked, state.unnecessary_ask, state.correct, state.step

        _, reward, done = env.step(act.action)
        reward_memory = reward - reward_task
        if not act.valid:
            reward -= invalid_penalty

        total_return += env_config.discount ** step * reward
        task_return += env_config.discount ** step * reward_task
        transitions.append(Transition(
            episode=seed, step=step, prompt_ids=act.prompt_ids, action_ids=act.action_ids,
            old_logp=act.logp, ref_logp=act.ref_logp, value=act.value, reward=reward, done=done,
            info={"op": type(act.action).__name__, "valid": act.valid, "asked": asked,
                  "unnecessary_ask": unnecessary, "correct": correct, "occupancy": occupancy,
                  "reward_task": reward_task, "reward_memory": reward_memory, "text": act.text}))
    return transitions, total_return, task_return


def compute_gae(transitions, gamma, lam):
    """GAE over a list of consecutive episodes. The value after the last task is 0 (V*_H = 0)."""
    last_advantage, next_value = 0.0, 0.0
    for t in reversed(transitions):
        if t.done:
            last_advantage, next_value = 0.0, 0.0
        delta = t.reward + gamma * next_value - t.value
        last_advantage = delta + gamma * lam * last_advantage
        t.advantage, t.ret = last_advantage, last_advantage + t.value
        next_value = t.value
    advantages = torch.tensor([t.advantage for t in transitions])
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)  # per batch
    for t, a in zip(transitions, advantages.tolist()):
        t.advantage = a


def summarize(transitions):
    """Behavior statistics worth watching from the first iteration (farming shows up here)."""
    n = len(transitions)
    mean = lambda key: sum(t.info[key] for t in transitions) / n
    ops = [t.info["op"] for t in transitions]
    return {
        "reward": sum(t.reward for t in transitions) / n,
        "reward_task": mean("reward_task"), "reward_memory": mean("reward_memory"),
        "ask_rate": mean("asked"), "unnecessary_ask_rate": mean("unnecessary_ask"),
        "wrong_action_rate": 1 - mean("correct"), "invalid_rate": 1 - mean("valid"),
        "occupancy": mean("occupancy"),
        **{f"frac_{op}": ops.count(op) / n for op in ("Add", "Update", "Delete", "NoOp")},
    }


# ----------------------------------------------------------------------------------------------
# PPO update
# ----------------------------------------------------------------------------------------------

class PPO:
    def __init__(self, policy, config, gamma):
        self.policy, self.config, self.gamma = policy, config, gamma
        lora_params, value_params = policy.trainable_parameters()
        self.optimizer = torch.optim.AdamW([{"params": lora_params, "lr": config.lr},
                                            {"params": value_params, "lr": config.value_lr}])

    def update(self, transitions):
        """Several epochs of minibatch updates on one batch of rollouts. Returns averaged diagnostics."""
        cfg, policy = self.config, self.policy
        compute_gae(transitions, self.gamma, cfg.gae_lambda)
        policy.lm.train()
        history, stop = [], False

        for _ in range(cfg.epochs):
            order = torch.randperm(len(transitions)).tolist()
            for start in range(0, len(order), cfg.minibatch_size):
                batch = [transitions[i] for i in order[start:start + cfg.minibatch_size]]
                values, logp, entropy, mask = policy.score([t.prompt_ids for t in batch],
                                                           [t.action_ids for t in batch])
                device = logp.device
                old_logp = pad_sequence([t.old_logp for t in batch], batch_first=True).to(device)
                ref_logp = pad_sequence([t.ref_logp for t in batch], batch_first=True).to(device)
                advantage = torch.tensor([t.advantage for t in batch], device=device)[:, None]
                returns = torch.tensor([t.ret for t in batch], device=device)
                old_values = torch.tensor([t.value for t in batch], device=device)

                per_sample = lambda x: (x * mask).sum(1) / mask.sum(1)  # mean over each action's tokens

                # clipped surrogate, per token, with the action's advantage broadcast to its tokens
                ratio = torch.exp(logp - old_logp)
                surrogate = torch.min(ratio * advantage,
                                      torch.clamp(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * advantage)
                policy_loss = -per_sample(surrogate).mean()

                # clipped value loss
                clipped = old_values + torch.clamp(values - old_values, -cfg.value_clip, cfg.value_clip)
                value_loss = 0.5 * torch.max((values - returns) ** 2, (clipped - returns) ** 2).mean()

                entropy_mean = per_sample(entropy).mean()
                log_ratio_ref = ref_logp - logp
                kl_ref = per_sample(torch.exp(log_ratio_ref) - log_ratio_ref - 1).mean()  # k3 estimator

                loss = (policy_loss + cfg.vf_coef * value_loss - cfg.ent_coef * entropy_mean
                        + cfg.kl_coef * kl_ref)
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for g in self.optimizer.param_groups for p in g["params"]],
                                               cfg.max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    approx_kl = per_sample(old_logp - logp).mean().item()
                    clip_frac = per_sample(((ratio - 1).abs() > cfg.clip_eps).float()).mean().item()
                    explained = 1 - torch.var(returns - values) / (torch.var(returns) + 1e-8)
                history.append({"policy_loss": policy_loss.item(), "value_loss": value_loss.item(),
                                "entropy": entropy_mean.item(), "kl_ref": kl_ref.item(),
                                "approx_kl": approx_kl, "clip_frac": clip_frac,
                                "explained_variance": explained.item()})
                if approx_kl > 1.5 * cfg.target_kl:
                    stop = True
                    break
            if stop:
                break

        policy.lm.eval()
        return {key: sum(h[key] for h in history) / len(history) for key in history[0]} | {
            "minibatch_steps": len(history), "stopped_early": stop}


# ----------------------------------------------------------------------------------------------
# Evaluation and deployment
# ----------------------------------------------------------------------------------------------

def evaluate_policy(env, policy, env_config, config, first_seed=EVAL_FIRST_SEED):
    """Greedy episodes on held-out seeds. `task_return` leaves out the memory bonuses and the invalid
    penalty, so a policy that farms the bonuses does not look good on it."""
    transitions, returns, task_returns = [], [], []
    for seed in range(first_seed, first_seed + config.eval_episodes):
        ts, total, task = run_episode(env, policy, seed, env_config, config.invalid_penalty, sample=False)
        transitions += ts
        returns.append(total)
        task_returns.append(task)
    return {"mean_discounted_return": sum(returns) / len(returns),
            "mean_discounted_task_return": sum(task_returns) / len(task_returns), **summarize(transitions)}


class PPOWriter:
    """What LearnedWriter in writers.py wraps: the trained policy chooses the memory action."""

    def __init__(self, checkpoint, horizon=Config.horizon, sample=False):
        self.policy = WritePolicy(PPOConfig(), load_path=checkpoint)
        self.horizon, self.sample = horizon, sample

    def choose(self, state):
        return self.policy.act(serialize_state(state, self.horizon), state.memory, sample=self.sample).action


# ----------------------------------------------------------------------------------------------
# Training loop
# ----------------------------------------------------------------------------------------------

def train(config, env_config):
    out_dir = config.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps({"ppo": asdict(config), "env": asdict(env_config)},
                                                    indent=2, default=str))
    env = MemoryEnvironment(planner.Retriever(load_or_build_knowledge_base()), env_config)
    policy = WritePolicy(config)
    ppo = PPO(policy, config, gamma=env_config.discount)

    seed = config.first_train_seed
    for iteration in range(1, config.iterations + 1):
        started = time.time()
        transitions, returns = [], []
        for _ in range(config.episodes_per_iter):
            assert seed < EVAL_FIRST_SEED, "training seeds must stay below the evaluation seeds"
            ts, total, _ = run_episode(env, policy, seed, env_config, config.invalid_penalty)
            transitions += ts
            returns.append(total)
            seed += 1

        record = {"iteration": iteration, "mean_discounted_return": sum(returns) / len(returns),
                  **summarize(transitions), **ppo.update(transitions)}
        if iteration % config.eval_every == 0:
            record["eval"] = evaluate_policy(env, policy, env_config, config)
            policy.save(out_dir / f"iter_{iteration}")
        policy.save(out_dir / "latest")
        record["seconds"] = round(time.time() - started, 1)

        print(json.dumps(record), flush=True)
        with open(out_dir / "log.jsonl", "a") as f:
            f.write(json.dumps(record) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=PPOConfig.iterations)
    parser.add_argument("--episodes-per-iter", type=int, default=PPOConfig.episodes_per_iter)
    parser.add_argument("--horizon", type=int, default=Config.horizon)
    parser.add_argument("--out", type=Path, default=PPOConfig.out_dir)
    args = parser.parse_args()
    config = replace(PPOConfig(), iterations=args.iterations, episodes_per_iter=args.episodes_per_iter,
                     out_dir=args.out / time.strftime("%Y%m%d_%H%M%S"))
    train(config, replace(Config(), horizon=args.horizon))


if __name__ == "__main__":
    restart_with_fixed_string_hashing()
    main()