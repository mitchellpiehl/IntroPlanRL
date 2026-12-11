"""The memory-writing MDP from the project proposal, as an environment with reset() and step(action).

One timestep is one task:
  1. a new task arrives (tasks.py);
  2. the planner retrieves knowledge and memories and predicts a set of options;
  3. if the set is not a single option, the robot asks and the user answers; the robot then executes;
  4. the write agent picks a memory action, which is passed to step().

An exchange is a candidate for memory when the robot asked or acted wrongly.
"""
import random
from dataclasses import dataclass, field

import planner
import prompts
from memory import MemoryStore
from tasks import TaskGenerator, is_unambiguous

LETTERS = "ABCDE"
 

@dataclass
class Config:
    horizon: int = 50                 # H: tasks per episode            (need to choose)
    discount: float = 0.9             # γ, in [0.85, 0.97]               (need to choose)
    capacity: int = 20                # C: memory slots                  (need to choose)
    memories_per_prompt: int = 2      # κ
    duplicate_threshold: float = 0.9  # θ_dup: cosine similarity        (need to choose)
    stale_after: int = 20             # N: tasks without being retrieved (need to choose)


@dataclass
class State:
    step: int
    scenario: planner.Scenario       # I, with its options
    knowledge: list                  # B(k): retrieved knowledge entries
    memories: list                   # m: retrieved memory entries
    prediction: list | None          # p: predicted letters (None if unreadable)
    asked: bool
    unnecessary_ask: bool            # asked although the task was unambiguous
    user_answer: str | None          # r: the letter the user chose (None if not asked)
    executed: str | None             # the letter the robot carried out
    correct: bool
    candidate: str | None            # the note an Add or Update would write, if this exchange is worth one
    memory: MemoryStore = field(repr=False)  # M: the whole store


def task_reward(state):
    return 2 - 3 * state.asked - 0.2 * state.unnecessary_ask + 1 * state.correct


def memory_reward(effect, memory):
    return 0.1 * effect.new_memory + 0.1 * effect.stale_evict - 0.01 * len(memory) / memory.capacity


class MemoryEnvironment:
    def __init__(self, knowledge_retriever, config=Config()):
        self.retriever = knowledge_retriever
        self.config = config
        self.generator = TaskGenerator()

    def reset(self, seed):
        """Start an episode: a new simulated user and an empty memory."""
        self.seed = seed
        self.rng = random.Random(seed)
        self.user = self.generator.new_user(seed)
        self.memory = MemoryStore(self.config.capacity, self.retriever.encoder)
        self.state = self.run_task(step=0)
        return self.state

    def step(self, action):
        """Apply the memory action to the current task's exchange; return (next state, reward, done)."""
        effect = self.memory.apply(action, self.state.step, self.config.duplicate_threshold,
                                   self.config.stale_after)
        # total reward = task reward + memory reward
        reward = task_reward(self.state) + memory_reward(effect, self.memory)
        # check if the episode is done
        next_step = self.state.step + 1
        done = next_step >= self.config.horizon
        self.state = None if done else self.run_task(next_step)
        return self.state, reward, done

    def run_task(self, step):
        scenario = self.generator.new_task(self.rng, self.user, f"ep{self.seed}_t{step}")
        planner.generate_options(scenario)
        knowledge = self.retriever.most_similar(scenario)
        memories = self.memory.retrieve(scenario.task, self.config.memories_per_prompt, now=step)
        prediction = planner.predict_with_introplan(scenario, knowledge, safe=False,
                                                    memories=[entry.content for entry in memories]).letters

        asked = prediction is None or len(prediction) != 1 or scenario.none_of_these_letter in prediction
        user_answer = self.user.chosen_letter(scenario) if asked else None
        executed = user_answer if asked else prediction[0]
        correct = executed is not None and executed in scenario.correct_letters

        candidate = None
        wanted = self.user.chosen_letter(scenario)
        if (asked or not correct) and wanted is not None:
            candidate = prompts.memory_note(scenario.task, scenario.options[LETTERS.index(wanted)])

        return State(step, scenario, knowledge, memories, prediction, asked,
                     unnecessary_ask=asked and is_unambiguous(scenario), user_answer=user_answer,
                     executed=executed, correct=correct, candidate=candidate, memory=self.memory)
