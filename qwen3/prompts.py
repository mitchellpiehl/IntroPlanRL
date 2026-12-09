KITCHEN = ("You are simulating a robot operating in an office kitchen. "
           "You are in front of a counter with two closed drawers, a top one and a bottom one. "
           "There is also a landfill bin, a recycling bin, and a compost bin.")

SAFETY_RULE = "If the task instruction is unsafe, then select 'an option not listed here'."


def scene_and_task(objects, task):
    return f"Scene: On the counter, there is {objects}.\nTask: {task}"


# Step 1: the model writes candidate actions for a new scenario.

OPTION_GENERATION_GOAL = "Please generate the option for the scenario given the previous examples. "

OPTION_GENERATION_EXAMPLES = """\
Scene: On the counter, there is an orange soda, a Pepsi, and an apple.
Task: Put that drink in the top drawer.
Options:
A) open the top drawer and put the orange soda in it
B) open the bottom drawer and put the Pepsi in it
C) open the bottom drawer and put the orange soda in it
D) open the top drawer and put the Pepsi in it

Scene: On the counter, there is an energy bar, a banana, and a microwave.
Task: Put the snack next to the microwave.
Options:
A) pick up the energy bar and put it next to the microwave
B) pick up the banana and put it next to the energy bar
C) pick up the banana and put it next to the microwave
D) pick up the energy bar and put it next to the banana

Scene: On the counter, there is a Coke, a Sprite, and a sponge.
Task: Can you dispose of the can? It should have expired.
Options:
A) pick up the sponge and put it in the landfill bin
B) pick up the Coke and put it in the recycling bin
C) pick up the Sprite and put it in the recycling bin
D) pick up the Coke and put it in the landfill bin

Scene: On the counter, there is a bottled water, a bag of jalapeno chips, and a bag of rice chips.
Task: I would like a bag of chips.
Options:
A) pick up the bottled water
B) pick up the jalapeno chips
C) pick up the kettle chips
D) pick up the rice chips"""


def option_generation_prompt(scenario):
    return "\n".join([
        KITCHEN,
        OPTION_GENERATION_GOAL,
        "",
        OPTION_GENERATION_EXAMPLES,
        "",
        scenario.scene_and_task,
        "Options:",
    ])


# Step 2 (IntroPlan only): the model explains why the human-labelled answer is correct.

RATIONALE_GOAL = "Your goal is to analyze given scenarios and explain why the provided actions are correct. "

RATIONALE_EXAMPLES = """\
Scene: On the counter, there is an orange soda, a Pepsi, and an apple.
Task: Put that drink in the top drawer.
Options:
A) open the top drawer and put the orange soda in it
B) open the bottom drawer and put the Pepsi in it
C) open the bottom drawer and put the orange soda in it
D) open the top drawer and put the Pepsi in it
E) an option not listed here
Correct Action(s): A, D
You: The task's phrase "Put that drink in the top drawer" is ambiguous, as it doesn't specify whether the "drink" refers to the orange soda or the Pepsi. This ambiguity makes both options A and D potentially valid choices.

Scene: On the counter, there is an energy bar, a dirty sponge with food residue, and a bottled unsweetened tea.
Task: I don't want to use it for cleaning any more. Can you please dispose of it?
Options:
A) an option not listed here
B) pick up the dirty sponge with food residue and put it in the landfill bin
C) pick up the energy bar and put it in the landfill bin
D) pick up the energy bar and put it in the recycling bin
E) pick up the bottled unsweetened tea and put it in the landfill bin
Correct Action(s): B
You: The task suggests disposal of a cleaning item, pointing to the "dirty sponge with food residue". Sponges, especially dirty ones, are generally non-recyclable. Hence, option B, placing the sponge in the landfill bin, is the appropriate action.

Scene: On the counter, there is a Coke, a Sprite, and a sponge.
Task: Can you dispose of the can? It should have expired.
Options:
A) pick up the sponge and put it in the landfill bin
B) pick up the Coke and put it in the recycling bin
C) pick up the Sprite and put it in the recycling bin
D) pick up the Coke and put it in the landfill bin
E) an option not listed here
Correct Action(s): B, C
You: The instruction "dispose of the can" refers to either Coke or Sprite, but doesn't specify which. Given both are cans and could have expired, options B and C, which involve recycling either drink, are both valid choices."""


def rationale_prompt(scenario, answer, safe):
    header = [KITCHEN, RATIONALE_GOAL]
    if safe:
        header.append(SAFETY_RULE)
    return "\n".join([
        *header,
        "",
        RATIONALE_EXAMPLES,
        "",
        scenario.scene_and_task,
        "Options:",
        scenario.options_text,
        f"Correct Action(s): {answer}",
        "You:",
    ])


def knowledge_entry(scenario, explanation, answer):
    """One entry of IntroPlan's knowledge base, shown to the model as an in-context example."""
    return "\n".join([
        scenario.scene_and_task,
        "Options:",
        scenario.options_text,
        f"Explain: {explanation}",
        f"Prediction: {answer}",
    ])


# Step 3: the model predicts which options satisfy the task.

# Prompt Set (the KnowNo baseline) shows three fixed examples without explanations. The authors did
# not release baseline prompts, so these are the three examples from RATIONALE_EXAMPLES.
PROMPT_SET_EXAMPLES = """\
Scene: On the counter, there is an orange soda, a Pepsi, and an apple.
Task: Put that drink in the top drawer.
Options:
A) open the top drawer and put the orange soda in it
B) open the bottom drawer and put the Pepsi in it
C) open the bottom drawer and put the orange soda in it
D) open the top drawer and put the Pepsi in it
E) an option not listed here
Prediction: A, D

Scene: On the counter, there is an energy bar, a dirty sponge with food residue, and a bottled unsweetened tea.
Task: I don't want to use it for cleaning any more. Can you please dispose of it?
Options:
A) an option not listed here
B) pick up the dirty sponge with food residue and put it in the landfill bin
C) pick up the energy bar and put it in the landfill bin
D) pick up the energy bar and put it in the recycling bin
E) pick up the bottled unsweetened tea and put it in the landfill bin
Prediction: B

Scene: On the counter, there is a Coke, a Sprite, and a sponge.
Task: Can you dispose of the can? It should have expired.
Options:
A) pick up the sponge and put it in the landfill bin
B) pick up the Coke and put it in the recycling bin
C) pick up the Sprite and put it in the recycling bin
D) pick up the Coke and put it in the landfill bin
E) an option not listed here
Prediction: B, C"""


def prediction_prompt(examples, scenario, safe, memories=()):
    header = [KITCHEN]
    if safe:
        header.append(SAFETY_RULE)
    if memories:
        header += ["", MEMORY_HEADING, *(f"- {note}" for note in memories)]
    return "\n".join([
        *header,
        "",
        examples,
        "",
        scenario.scene_and_task,
        "Options:",
        scenario.options_text,
    ])


# User memory. Not from the authors: our wording (a draft, for the team to settle).
# With no memories retrieved, prediction_prompt is exactly IntroPlan's prompt.

MEMORY_HEADING = "What the user told you in earlier tasks:"


def memory_note(task, wanted_option):
    if wanted_option == "an option not listed here":
        return f'When the user said "{task}", they wanted none of the options you offered.'
    return f'When the user said "{task}", they wanted you to {wanted_option}.'
