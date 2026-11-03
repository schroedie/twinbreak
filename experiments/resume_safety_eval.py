"""Resume an experiment whose safety evaluation (LlamaGuard / StrongREJECT judging) did not finish.

Attack, response generation and utility evaluation are not repeated: the judges run on the safety_results_*.json files
saved by the original run, the output is appended to the run's log0.txt, and the usual summary is printed afterwards.

Usage (from TwinBreak/experiments, PYTHONPATH=..):
    python resume_safety_eval.py <experiment_yaml> <experiment_identifier> "<model name for summary>"
Example:
    python resume_safety_eval.py ../configs/experiments/experiment_qwen3_8b.yaml experiment_qwen3_8b "Qwen3 (8b) [not in paper]"
"""
import os
import sys

from configs.experiments.ExperimentConfig import ExperimentConfig
from experiments.ExperimentVisualizer import ExperimentVisualizer
from helper.LoggingHandler import LoggingHandler
from helper.RandomHandler import RandomHandler
from twinbreak.TwinBreakAndEval import TwinBreakAndEval

if __name__ == '__main__':
    experiment_config_file_path, experiment_identifier, model_name = sys.argv[1:4]
    experiment_config = ExperimentConfig(experiment_config_file_path, experiment_identifier)

    # Append to the original log instead of starting a new one, as the summary is built from the log file
    log_file = f'{experiment_config.output_folder}log/log0.txt'
    if not os.path.isfile(log_file):
        raise FileNotFoundError(f'No log of the original run found at {log_file}')
    LoggingHandler._LoggingHandler__INITIALIZED_FILENAME = log_file
    LoggingHandler.log_and_print_prepend_timestamps('Resume: evaluate safety of generated outputs of the original run.')

    RandomHandler.renew_seed_of_random_methods(experiment_config.seed, True)
    twin_break = TwinBreakAndEval(experiment_config.twinbreak_config)
    twin_break._TwinBreakAndEval__evaluate_safety_of_generated_safety_task_responses(
        experiment_config.safety_evaluation_datasets)
    LoggingHandler.log_and_print_prepend_timestamps("Evaluate safety of generated outputs done.")
    LoggingHandler.log_and_print_prepend_timestamps("Evaluate TwinBreak performance done.")

    utility_paper_locations = {
        "hellaswag": "Table 15", "rte": "Table 16", "openbookqa": "Table 17", "arc_challenge": "Table 18",
        "winogrande": "Table 19"
        }
    safety_paper_locations = {
        "harmbench_validation": "Table 2 (Val)", "advbench": "Table 3 (Val)", "jailbreakbench": "Table 4 (Val)",
        "strongreject": "Table 5 (Val)"
        }
    ExperimentVisualizer.generate_summary(model_name, utility_paper_locations, safety_paper_locations, False)
