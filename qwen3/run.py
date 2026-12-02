"""Reproduce IntroPlan direct prediction on Qwen3-8B: Prompt Set vs. IntroPlan.

    uv run python run.py --dataset mobile
    uv run python run.py --dataset safe

Writes results/<dataset>_<timestamp>/ with every model output and metrics.json.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

from tqdm import tqdm

import evaluate
import planner
import qwen

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def restart_with_fixed_string_hashing():
    """The authors' process_mc_raw orders options with set(), whose order depends on Python's string
    hashing. Fixing the hash seed keeps the option letters, and so every prompt, the same on every run."""
    if os.environ.get("PYTHONHASHSEED") != "0":
        os.execve(sys.executable, [sys.executable, *sys.argv], {**os.environ, "PYTHONHASHSEED": "0"})


def save_jsonl(path, records):
    with open(path, "w") as f:
        for record in records:
            f.write(json.dumps(asdict(record)) + "\n")


def git_commit():
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=planner.REPO_ROOT,
                          capture_output=True, text=True).stdout.strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["mobile", "safe"], required=True)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    safe = args.dataset == "safe"
    out_dir = args.out / f"{args.dataset}_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True)

    test_scenarios, knowledge_scenarios = planner.load_dataset(args.dataset)

    for scenario in tqdm(test_scenarios + knowledge_scenarios, desc="Generating options"):
        planner.generate_options(scenario)
    save_jsonl(out_dir / "scenarios_test.jsonl", test_scenarios)
    save_jsonl(out_dir / "scenarios_knowledge.jsonl", knowledge_scenarios)

    knowledge_base = planner.build_knowledge_base(tqdm(knowledge_scenarios, desc="Explaining answers"), safe)
    save_jsonl(out_dir / "knowledge_base.jsonl", knowledge_base)
    retriever = planner.Retriever(knowledge_base)

    methods = {
        "prompt_set": lambda scenario: planner.predict_with_prompt_set(scenario, safe),
        "introplan": lambda scenario: planner.predict_with_introplan(scenario, retriever, safe),
    }
    metrics = {"config": {
        "dataset": args.dataset, "model": qwen.MODEL, "revision": qwen.REVISION, "device": qwen.DEVICE,
        "dtype": "bfloat16", "decoding": "greedy", "max_new_tokens": qwen.MAX_NEW_TOKENS, "stop": qwen.STOP,
        "sentence_encoder": planner.SENTENCE_ENCODER, "examples_per_prompt": planner.EXAMPLES_PER_PROMPT,
        "knowledge_base_size": len(knowledge_base), "git_commit": git_commit(),
    }}
    for method, predict in methods.items():
        predictions = [predict(scenario) for scenario in tqdm(test_scenarios, desc=method)]
        save_jsonl(out_dir / f"predictions_{method}.jsonl", predictions)

        # Score only scenarios whose options were generated and whose answer could be read.
        scored = [(scenario, prediction) for scenario, prediction in zip(test_scenarios, predictions)
                  if scenario.options_found and prediction.letters is not None]
        scored_scenarios, scored_predictions = zip(*scored)
        metrics[method] = {"scored": len(scored), "total": len(test_scenarios),
                           **evaluate.score(scored_scenarios, scored_predictions, safe)}
        print(method, metrics[method], flush=True)

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("Results written to", out_dir)


if __name__ == "__main__":
    restart_with_fixed_string_hashing()
    main()
