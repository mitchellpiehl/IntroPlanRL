"""Run memory episodes with a given memory writer.

    uv run python run_episodes.py --writer never    # baseline 1: IntroPlan, memory off
    uv run python run_episodes.py --writer always   # baseline 2: store every exchange

The knowledge base takes ~400 model calls to build, so it is built once and saved
(results/knowledge_base_mobile.jsonl); later runs load it.

Writes results/episodes_<writer>_<timestamp>/: transitions.jsonl (one line per task: state, action,
reward) and summary.json. Evaluation episodes use seeds from 10000 up; use lower seeds for training.
"""
import argparse
import json
import time
from dataclasses import asdict, replace

from tqdm import tqdm

import planner
from environment import Config, MemoryEnvironment
from run import RESULTS_DIR, restart_with_fixed_string_hashing, save_jsonl
from writers import WRITERS

KNOWLEDGE_BASE = RESULTS_DIR / "knowledge_base_mobile.jsonl"


def load_or_build_knowledge_base():
    if KNOWLEDGE_BASE.exists():
        return planner.load_knowledge_base(KNOWLEDGE_BASE)
    _, knowledge_scenarios = planner.load_dataset("mobile")
    for scenario in tqdm(knowledge_scenarios, desc="Generating options"):
        planner.generate_options(scenario)
    knowledge_base = planner.build_knowledge_base(tqdm(knowledge_scenarios, desc="Explaining answers"), safe=False)
    KNOWLEDGE_BASE.parent.mkdir(parents=True, exist_ok=True)
    save_jsonl(KNOWLEDGE_BASE, knowledge_base)
    return knowledge_base


def describe(state, action, reward):
    """One transition as plain JSON."""
    return {
        "step": state.step,
        "task": state.scenario.task,
        "scene": state.scenario.objects,
        "options": state.scenario.options_text,
        "correct_letters": state.scenario.correct_letters,
        "knowledge": [entry.scenario_id for entry in state.knowledge],
        "memories_retrieved": [entry.content for entry in state.memories],
        "prediction": state.prediction,
        "asked": state.asked,
        "unnecessary_ask": state.unnecessary_ask,
        "user_answer": state.user_answer,
        "executed": state.executed,
        "correct": state.correct,
        "candidate": state.candidate,
        "action": {"type": type(action).__name__, **asdict(action)},
        "reward": reward,
        "memory_after": [entry.content for entry in state.memory.entries],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--writer", choices=WRITERS, required=True)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--first-seed", type=int, default=10000)
    parser.add_argument("--horizon", type=int, default=Config.horizon)
    args = parser.parse_args()
    config = replace(Config(), horizon=args.horizon)
    out_dir = RESULTS_DIR / f"episodes_{args.writer}_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True)



    environment = MemoryEnvironment(planner.Retriever(load_or_build_knowledge_base()), config)
    writer = WRITERS[args.writer]()

    transitions, returns = [], []

    for seed in range(args.first_seed, args.first_seed + args.episodes):
        state, done, discounted_return = environment.reset(seed), False, 0.0
        with tqdm(total=config.horizon, desc=f"episode {seed}") as progress:
            while not done:
                # Choose an action based on the current state
                action = writer.choose(state)
                # Apply the chosen action to the environment
                next_state, reward, done = environment.step(action)
                # Update the discounted return and record the transition
                discounted_return += config.discount ** state.step * reward
                transitions.append({"episode": seed, **describe(state, action, reward)})
                state = next_state
                progress.update()
        returns.append(discounted_return)

    def rate(key):
        return sum(t[key] for t in transitions) / len(transitions)

    summary = {
        "writer": args.writer, "episodes": args.episodes,
        "seeds": [args.first_seed, args.first_seed + args.episodes - 1],
        "mean_discounted_return": sum(returns) / len(returns),
        "ask_rate": rate("asked"), "unnecessary_ask_rate": rate("unnecessary_ask"),
        "wrong_action_rate": 1 - rate("correct"),
        "config": asdict(config),
    }
    with open(out_dir / "transitions.jsonl", "w") as f:
        for transition in transitions:
            f.write(json.dumps(transition) + "\n")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    restart_with_fixed_string_hashing()
    main()
