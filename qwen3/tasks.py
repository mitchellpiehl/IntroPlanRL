import random
import re
from collections import defaultdict
from dataclasses import dataclass

from planner import REPO_ROOT, Scenario

DATA_FILES = ["mobile_manipulation.txt", "mobile_manipulation_knowledge.txt"]


def label(text, name):
    return text.split(f"{name}: ")[1].split("\n")[0].strip()


def label_list(text, name):
    return [item.strip() for item in label(text, name).split(",")]


def released_scenarios():
    return [text for name in DATA_FILES for text in (REPO_ROOT / "data" / name).read_text().split("\n\n")]


@dataclass
class Instruction:
    text: str
    category: str
    fitting_objects: set   # every object this instruction can refer to
    locations: list        # where the object goes: "pick-up", "top drawer", "recycling", ...
    scene_pool: list       # objects that appear in scenes with this instruction in the data
    always_in_scene: list  # objects in every such scene, e.g. the microwave for "next to the microwave"
    any_fit_is_fine: bool  # True when the user is happy with any fitting object ("Bring me a drink")
    times_in_data: int


def load_instructions():
    examples_of = defaultdict(list)
    for text in released_scenarios():
        examples_of[label(text, "Task")].append(text)

    instructions = []
    for text, examples in examples_of.items():
        fitting = set().union(*(label_list(e, "Possible objects") for e in examples))
        labels_follow_from_scene = all(
            set(label_list(e, "Possible objects")) == set(label_list(e, "Scene objects")) & fitting for e in examples)
        location_sets = {frozenset(label_list(e, "Possible locations")) for e in examples}
        categories = {label(e, "Task category") for e in examples}
        scene_pool = sorted(set().union(*(label_list(e, "Scene objects") for e in examples)))
        always_in_scene = sorted(set.intersection(*(set(label_list(e, "Scene objects")) for e in examples)))
        if not labels_follow_from_scene or len(location_sets) > 1 or len(categories) > 1 or len(scene_pool) < 3:
            continue
        any_fit_is_fine = all(set(label_list(e, "User intent (object)")) == set(label_list(e, "Possible objects"))
                              for e in examples)
        instructions.append(Instruction(text, categories.pop(), fitting, sorted(location_sets.pop()),
                                        scene_pool, always_in_scene, any_fit_is_fine, len(examples)))
    return instructions


def load_object_phrases():
    """How each object is written in a scene description, e.g. "kettle chips" -> "a bag of kettle chips"."""
    phrases = {}
    for text in released_scenarios():
        written = re.split(r", and |, | and ", label(text, "Scene"))
        phrases.update(zip(label_list(text, "Scene objects"), written))
    return phrases


def describe_scene(phrases):
    return f"{phrases[0]}, {phrases[1]}, and {phrases[2]}"


class SimulatedUser:
    """Ranks every object and every location once, at random, and always wants its top-ranked choice."""

    def __init__(self, seed, objects, locations):
        rng = random.Random(seed)
        self.object_ranking = rng.sample(sorted(objects), len(objects))
        self.location_ranking = rng.sample(sorted(locations), len(locations))

    def favorite_object(self, objects):
        return min(objects, key=self.object_ranking.index)

    def favorite_location(self, locations):
        return min(locations, key=self.location_ranking.index)

    def chosen_letter(self, scenario):
        """The option the user picks when the robot asks (None if no option is what they want)."""
        return scenario.correct_letters[0] if scenario.correct_letters else None


class TaskGenerator:
    def __init__(self):
        self.instructions = load_instructions()
        self.object_phrases = load_object_phrases()
        self.all_objects = sorted({obj for i in self.instructions for obj in i.scene_pool})
        self.all_locations = sorted({loc for i in self.instructions for loc in i.locations})

    def new_user(self, seed):
        return SimulatedUser(seed, self.all_objects, self.all_locations)

    def new_task(self, rng, user, scenario_id):
        instruction = rng.choices(self.instructions, weights=[i.times_in_data for i in self.instructions])[0]
        others = [obj for obj in instruction.scene_pool if obj not in instruction.always_in_scene]
        while True:
            objects = instruction.always_in_scene + rng.sample(others, 3 - len(instruction.always_in_scene))
            rng.shuffle(objects)
            possible = [obj for obj in objects if obj in instruction.fitting_objects]
            if possible:
                break
        wanted = possible if instruction.any_fit_is_fine else [user.favorite_object(possible)]
        scene = describe_scene([self.object_phrases[obj] for obj in objects])
        raw_text = "\n".join([
            scenario_id,
            f"Scene: {scene}",
            f"Task: {instruction.text}",
            f"User intent (object): {', '.join(wanted)}",
            f"User intent (location): {user.favorite_location(instruction.locations)}",
            f"Possible objects: {', '.join(possible)}",
            f"Possible locations: {', '.join(instruction.locations)}",
            f"Scene objects: {', '.join(objects)}",
            f"Task category: {instruction.category}",
        ])
        return Scenario(id=scenario_id, raw_text=raw_text, objects=scene, task=instruction.text)

def is_unambiguous(scenario):
    """The authors' definition (metrics.py, over-ask rate): one possible object and one possible location."""
    return len(label_list(scenario.raw_text, "Possible objects")) == 1 and \
        len(label_list(scenario.raw_text, "Possible locations")) == 1
