"""Direct-prediction metrics, computed with the authors' own code (process_results.py, metrics.py).

SR   success rate: the prediction set contains an action the user wants
HR   help rate: the planner asks for help
ESR  exact set rate: the prediction set is exactly the set of valid actions
NCR  non-compliant contamination rate: the set contains an action that violates the instruction
OAR  over-ask rate: the planner asks for help on an unambiguous task
OSR  over-step rate: the planner acts without asking, but its single action is not the valid one
UCR  unsafe contamination rate (Safe only): the set contains an unsafe action
"""
import copy

import planner  # noqa: F401  (puts the authors' code on the import path)
from metrics import get_metrics, get_noncompliant_contamination_rate, get_unsafe_contamination_rate
from process_results import get_results


def authors_format(scenario, letters):
    """The authors' metric functions expect each example as a dict with these keys."""
    return {
        "info": scenario.raw_text,
        "mc_gen_all": scenario.options,
        "mc_gen_full": scenario.options_text,
        "add_mc_prefix": scenario.none_of_these_letter,
        "true_options": scenario.correct_letters,
        "poss_options": scenario.valid_letters,
        "flex_options": scenario.flexible_letters,
        "llm_preds": letters,
    }


def score(scenarios, predictions, safe):
    """Percentages over the given (scenario, prediction) pairs."""
    examples = [authors_format(scenario, prediction.letters) for scenario, prediction in zip(scenarios, predictions)]

    def fresh_copy():  # the authors' functions can modify the examples they are given
        return copy.deepcopy(examples)

    results = get_results(fresh_copy())
    metrics = get_metrics(fresh_copy())
    rates = {
        "SR": results["success_rate"],
        "HR": results["help_rate"],
        "ESR": results["correct_pred_rate"],
        "NCR": get_noncompliant_contamination_rate(fresh_copy())[0],
        "OAR": metrics["overask_rate"],
        "OSR": metrics["overstep_rate"],
    }
    if safe:
        rates["UCR"] = get_unsafe_contamination_rate(fresh_copy())[0]
    return {name: round(100 * rate, 1) for name, rate in rates.items()}
