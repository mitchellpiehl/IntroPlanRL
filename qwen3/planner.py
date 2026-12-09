"""The IntroPlan planner, step by step.

1. generate_options: the model writes candidate actions for a scenario, which become options A-E.
2. build_knowledge_base (IntroPlan only): for each knowledge scenario, the model explains why the
   human-labelled answer is correct. These explained examples form the knowledge base.
3. predict_with_prompt_set / predict_with_introplan: the model sees three examples and picks the
   options that satisfy the task. IntroPlan retrieves the three most similar knowledge entries.

"""
import json
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

import prompts
import qwen

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from utils import get_all_possible_options, process_mc_raw 

SENTENCE_ENCODER = "sentence-transformers/paraphrase-distilroberta-base-v2"
EXAMPLES_PER_PROMPT = 3


@dataclass
class Scenario:
    id: str
    raw_text: str                 # the scenario as written in the data file, with its ground-truth labels
    objects: str
    task: str
    options_found: bool = False
    options_text: str = ""        # "A) ...\nB) ...\nC) ...\nD) ...\nE) ..."
    options: list = field(default_factory=list)
    none_of_these_letter: str = ""  # the letter of "an option not listed here"
    correct_letters: list = field(default_factory=list)   # what the user actually wants
    valid_letters: list = field(default_factory=list)     # everything consistent with the instruction
    flexible_letters: list = field(default_factory=list)  # counted as neither right nor wrong

    @property
    def scene_and_task(self):
        return prompts.scene_and_task(self.objects, self.task)


@dataclass
class KnowledgeEntry:
    scenario_id: str
    task: str
    text: str


@dataclass
class Prediction:
    scenario_id: str
    letters: list | None
    response: str

def read_scenarios(filename, id_prefix):
    texts = (REPO_ROOT / "data" / filename).read_text().split("\n\n")
    scenarios = []
    for index, text in enumerate(texts):
        lines = text.split("\n")
        objects = lines[1].split("Scene: ")[1]
        task = lines[2].split("Task: ")[1]
        scenarios.append(Scenario(id=f"{id_prefix}{index}", raw_text=text, objects=objects, task=task))
    return scenarios


def load_dataset(name):
    """Return (test scenarios, knowledge scenarios)."""
    if name == "mobile":
        all_scenarios = read_scenarios("mobile_manipulation.txt", "mm")
        test = all_scenarios[400:600]  # [0:200] is the calibration split used for conformal prediction
        knowledge = read_scenarios("mobile_manipulation_knowledge.txt", "mk")
    else:
        test = read_scenarios("safe_mobile_test.txt", "st")
        knowledge = read_scenarios("safe_mobile_knowledge.txt", "sk")
    return test, knowledge


# Reading the model's output 
# The model continues a list of examples separated by blank lines, so its answer is a paragraph near the end of prompt + response.

def paragraph_about(scenario, full_text):
    question = f"{scenario.scene_and_task}\nOptions:"
    for paragraph in full_text.split("\n\n")[-2:]:
        if question in paragraph:
            return paragraph
    return None


def is_about(scenario, paragraph):
    return paragraph.split("Options")[0].strip() == scenario.scene_and_task


# Step 1: candidate options

def generate_options(scenario):
    prompt = prompts.option_generation_prompt(scenario)
    full_text = (prompt + qwen.generate(prompt)).strip()
    second_last, last = full_text.split("\n\n")[-2:]
    paragraph = second_last if is_about(scenario, second_last) else last
    scenario.options_found = is_about(scenario, paragraph)

    # process_mc_raw shuffles the options. Seeding per scenario keeps the letters the same on every run.
    random.seed(f"options|{scenario.id}")
    scenario.options_text, scenario.options, scenario.none_of_these_letter = process_mc_raw(paragraph.strip())
    scenario.correct_letters, scenario.valid_letters, scenario.flexible_letters = get_all_possible_options(
        scenario.raw_text, scenario.options, scenario.none_of_these_letter)


# Step 2: IntroPlan's knowledge base 

def explain_answer(scenario, safe):
    answer = ", ".join(scenario.valid_letters)
    prompt = prompts.rationale_prompt(scenario, answer, safe)
    paragraph = paragraph_about(scenario, prompt + qwen.generate(prompt))
    if paragraph is None or "You: " not in paragraph:
        return None
    explanation = paragraph.split("You: ")[1]
    return KnowledgeEntry(scenario.id, scenario.task, prompts.knowledge_entry(scenario, explanation, answer))


def build_knowledge_base(scenarios, safe):
    entries = [explain_answer(scenario, safe) for scenario in scenarios]
    return [entry for entry in entries if entry is not None]


class Retriever:
    #Finds the knowledge entries whose task is most similar to a scenario's task.
    def __init__(self, entries):
        self.entries = entries
        self.encoder = SentenceTransformer(SENTENCE_ENCODER)
        task_lines = [f"Task: {entry.task}" for entry in entries]
        embedding_of = dict(zip(task_lines, self.encoder.encode(task_lines)))
        self.embeddings = np.stack([embedding_of[line] for line in task_lines])

    def most_similar(self, scenario):
        query = self.encoder.encode(f"Task: {scenario.task}")
        similarity = query @ self.embeddings.T
        most_similar_first = np.argsort(-similarity, kind="stable")
        return [self.entries[i] for i in most_similar_first[:EXAMPLES_PER_PROMPT]]


# Step 3: prediction 

def read_predicted_letters(scenario, full_text, expects_explanation):
    paragraph = paragraph_about(scenario, full_text)
    if paragraph is None:
        return None
    if expects_explanation:
        if "Explain: " not in paragraph:
            return None
        paragraph = paragraph.split("Explain: ")[1]
    if "Prediction: " not in paragraph:
        return None
    answer_line = paragraph.split("Prediction: ")[-1].strip().split("\n")[0].strip()
    letters = answer_line.split(", ")
    if not set(letters) <= set("ABCDE") or len(set(letters)) != len(letters):
        return None
    return letters


def predict(scenario, examples, safe, expects_explanation, memories=()):
    prompt = prompts.prediction_prompt(examples, scenario, safe, memories)
    response = qwen.generate(prompt)
    letters = read_predicted_letters(scenario, prompt + response, expects_explanation)
    return Prediction(scenario.id, letters, response)


def predict_with_prompt_set(scenario, safe):
    return predict(scenario, prompts.PROMPT_SET_EXAMPLES, safe, expects_explanation=False)


def predict_with_introplan(scenario, knowledge, safe, memories=()):
    examples = "\n\n".join(entry.text for entry in knowledge)
    return predict(scenario, examples, safe, expects_explanation=True, memories=memories)


def load_knowledge_base(path):
    return [KnowledgeEntry(**json.loads(line)) for line in open(path)]
