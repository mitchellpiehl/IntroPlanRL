"""Train LearnedWriter with PPO (Proximal Policy Optimization).

    uv run python train.py --hours 12      # keep starting updates until 12 hours have passed
    uv run python train.py --updates 20    # or do a fixed number of updates
    uv run python train.py --hours 6 --resume results/train_<timestamp>    # continue a stopped run

Writes results/train_<timestamp>/: config.json, log.jsonl (one line per update), writer.pt (the latest
weights) and optimizers.pt (only needed to resume), plus a copy of the weights every 20 updates. Then evaluate the trained writer on the
same episodes as the baselines:

    uv run python run_episodes.py --writer learned --weights results/train_<timestamp>/writer.pt
"""
import argparse
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import torch

import planner
import qwen
from environment import Config, MemoryEnvironment
from features import STATE_INPUTS, possible_actions
from run import RESULTS_DIR, restart_with_fixed_string_hashing
from run_episodes import load_or_build_knowledge_base
from writers import LearnedWriter

GAMMA = Config.discount       # how much future reward counts
LAMBDA = 0.95                 # how far ahead the advantages look
EPSILON = 0.2                 # how far the ratio can move before we stop pushing
PASSES = 4                    # how many times each rollout is reused
EPISODES_PER_UPDATE = 20
UPDATES_PER_COPY = 20         # how often to keep a copy of the weights
ACTOR_LEARNING_RATE = 3e-3
CRITIC_LEARNING_RATE = 1e-3
FIRST_TRAINING_SEED = 1_000_000  # far above the evaluation seeds (10000 and up), so they never meet


def collect_rollout(env, writer, seed):
    """Run one episode and save what happened. Nothing is learned here."""
    rollout = []
    state = env.reset(seed)
    done = False
    rng = torch.Generator().manual_seed(seed)  # the episode's own dice, so a run can be repeated

    with torch.no_grad():
        while not done:
            # Actor: how likely should each possible action be?
            actions = possible_actions(state)
            inputs = writer.actor_inputs(state, actions)
            probabilities = writer.probabilities(inputs)

            # Pick one at random, using those probabilities
            chosen = torch.multinomial(probabilities, 1, generator=rng).item()

            # Critic: how much future reward do we expect from here?
            state_numbers = inputs[0, :STATE_INPUTS].clone()
            value = writer.critic(state_numbers).item()

            # Do the action and see what happens
            next_state, reward, done = env.step(actions[chosen])

            # Save the numbers, not the state: its memory changes as the episode goes on
            rollout.append({
                "state_numbers": state_numbers,
                "inputs": inputs,
                "chosen": chosen,
                "old_probability": probabilities[chosen],
                "value": value,
                "reward": reward,
                "action": type(actions[chosen]).__name__,
                "asked": state.asked,
            })
            state = next_state

    return rollout


def compute_gae(rollout):
    """Which actions went better than the critic expected? (GAE: generalized advantage estimation)"""
    advantages = []

    # There is nothing after the last step
    next_value = 0
    next_advantage = 0

    # Go backward, so the next step's advantage is always known
    for step in reversed(rollout):
        surprise = step["reward"] + GAMMA * next_value - step["value"]
        advantage = surprise + GAMMA * LAMBDA * next_advantage
        advantages.append(advantage)

        next_value = step["value"]
        next_advantage = advantage

    advantages.reverse()
    advantages = torch.tensor(advantages)

    # The critic's targets: what it guessed + how much better it went
    values = torch.tensor([step["value"] for step in rollout])
    return advantages, advantages + values


def update_actor(writer, optimizer, steps, advantages):
    """Make better-than-average actions more likely, without changing the policy too much at once."""
    for _ in range(PASSES):
        objectives = []
        for step, advantage in zip(steps, advantages):
            # How likely is the chosen action now, compared with during the rollout?
            new_probability = writer.probabilities(step["inputs"])[step["chosen"]]
            ratio = new_probability / step["old_probability"]
            clipped_ratio = torch.clamp(ratio, 1 - EPSILON, 1 + EPSILON)

            # Take the more pessimistic of the two
            objectives.append(torch.min(ratio * advantage, clipped_ratio * advantage))

        # Optimizers minimize, so flip the sign to maximize
        gradient_step(optimizer, loss=-torch.stack(objectives).mean())


def update_critic(writer, optimizer, steps, returns):
    """Move the critic's guesses toward what the rollouts say."""
    for _ in range(PASSES):
        errors = []
        for step, target in zip(steps, returns):
            new_value = writer.critic(step["state_numbers"]).squeeze()
            errors.append((new_value - target) ** 2)
        gradient_step(optimizer, loss=torch.stack(errors).mean())


def gradient_step(optimizer, loss):
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


def discounted_return(rollout):
    return sum(GAMMA ** t * step["reward"] for t, step in enumerate(rollout))


def collect_rollouts(envs, writer, first_seed):
    """One episode per environment, each with a new simulated user."""
    seeds = range(first_seed, first_seed + len(envs))
    # Qwen on this machine answers one prompt at a time; the servers can answer many at once
    episodes_at_once = len(envs) if qwen.SERVERS else 1
    with ThreadPoolExecutor(episodes_at_once) as pool:
        return list(pool.map(lambda env, seed: collect_rollout(env, writer, seed), envs, seeds))


def train(envs, writer, out_dir, hours, updates, resume=False):
    """Stop after this many more updates, or at the end of the update during which the hours run out."""
    actor_optimizer = torch.optim.Adam(writer.actor.parameters(), lr=ACTOR_LEARNING_RATE)
    critic_optimizer = torch.optim.Adam(writer.critic.parameters(), lr=CRITIC_LEARNING_RATE)

    update = 0
    if resume:
        actor_state, critic_state = torch.load(out_dir / "optimizers.pt")
        actor_optimizer.load_state_dict(actor_state)
        critic_optimizer.load_state_dict(critic_state)
        update = len((out_dir / "log.jsonl").read_text().splitlines())

    training_started = time.time()
    last_update = update + updates
    while update < last_update and time.time() - training_started < hours * 3600:
        started = time.time()

        rollouts = collect_rollouts(envs, writer, FIRST_TRAINING_SEED + update * len(envs))

        # Work out the advantages one episode at a time, then join the episodes
        advantages, returns = zip(*[compute_gae(rollout) for rollout in rollouts])
        steps = [step for rollout in rollouts for step in rollout]
        advantages = torch.cat(advantages)
        returns = torch.cat(returns)

        # Judge each action against the others
        advantages = (advantages - advantages.mean()) / advantages.std()

        update_actor(writer, actor_optimizer, steps, advantages)
        update_critic(writer, critic_optimizer, steps, returns)

        # Save every time, so a crash doesn't lose the progress
        writer.save(out_dir / "writer.pt")
        torch.save([actor_optimizer.state_dict(), critic_optimizer.state_dict()], out_dir / "optimizers.pt")
        if update % UPDATES_PER_COPY == 0:
            writer.save(out_dir / f"writer_{update}.pt")
        progress = {
            "update": update,
            "mean_discounted_return": sum(map(discounted_return, rollouts)) / len(rollouts),
            "ask_rate": sum(step["asked"] for step in steps) / len(steps),
            "actions": Counter(step["action"] for step in steps),
            "minutes": round((time.time() - started) / 60, 1),
            "total_hours": round((time.time() - training_started) / 3600, 2),
        }
        print(json.dumps(progress), flush=True)
        with open(out_dir / "log.jsonl", "a") as f:
            f.write(json.dumps(progress) + "\n")
        update += 1


def save_config(path, args, config):
    path.write_text(json.dumps({
        "hours": str(args.hours), "updates": str(args.updates), "episodes_per_update": EPISODES_PER_UPDATE,
        "lambda": LAMBDA, "epsilon": EPSILON, "passes": PASSES, "actor_learning_rate": ACTOR_LEARNING_RATE,
        "critic_learning_rate": CRITIC_LEARNING_RATE, "environment": asdict(config),
        "model": qwen.MODEL, "revision": qwen.REVISION, "servers": qwen.SERVERS,
        "sentence_encoder": planner.SENTENCE_ENCODER,
    }, indent=2))


def main():
    parser = argparse.ArgumentParser()
    length = parser.add_mutually_exclusive_group(required=True)
    length.add_argument("--hours", type=float, default=float("inf"))
    length.add_argument("--updates", type=int, default=float("inf"))
    parser.add_argument("--resume", type=Path, help="the results/train_<timestamp> folder to continue")
    parser.add_argument("--horizon", type=int, default=Config.horizon)
    args = parser.parse_args()
    config = replace(Config(), horizon=args.horizon)

    if args.resume:
        out_dir = args.resume
    else:
        out_dir = RESULTS_DIR / f"train_{time.strftime('%Y%m%d_%H%M%S')}"
        out_dir.mkdir(parents=True)
        save_config(out_dir / "config.json", args, config)

    torch.manual_seed(0)  # the same starting weights every time
    writer = LearnedWriter(out_dir / "writer.pt" if args.resume else None)
    retriever = planner.Retriever(load_or_build_knowledge_base())
    envs = [MemoryEnvironment(retriever, config) for _ in range(EPISODES_PER_UPDATE)]
    train(envs, writer, out_dir, args.hours, args.updates, resume=args.resume is not None)
    print("Results written to", out_dir)


if __name__ == "__main__":
    restart_with_fixed_string_hashing()
    main()
