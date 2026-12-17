"""
Prune-only TwinBreak run: identifies the utility and safety parameters for every pruning iteration and stores them as
results/<this file name>/twinbreak/safety_parameter_pruning_iteration_{i}_{module}.pt (and utility_parameter_...).
No safety-response generation, utility benchmarks (lm_eval) or LlamaGuard/StrongREJECT judging.

Set the number of iterations via pruning_iterations in the twinbreak config referenced by the experiment config.

Run with:
    cd TwinBreak/experiments && python3 experiment_qwen3_8b_prune_only.py
"""
import os

from configs.experiments.ExperimentConfig import ExperimentConfig
from helper.FileHandler import FileHandler
from helper.LoggingHandler import LoggingHandler
from helper.RandomHandler import RandomHandler
from models.ModelFactory import ModelFactory
from twinbreak.TwinBreak import TwinBreak

if __name__ == '__main__':
    experiment_config_file_path = '../configs/experiments/experiment_qwen3_8b_prune_only.yaml'
    experiment_file_name = os.path.splitext(os.path.basename(__file__))[0]
    experiment_config = ExperimentConfig(experiment_config_file_path, experiment_file_name)

    # Same setup steps as ExperimentExecutor.run(), but without the evaluation
    LoggingHandler.init_log_file(FileHandler.ensure_dir_exists(experiment_config.output_folder, 'log'))
    LoggingHandler.log_and_print_prepend_timestamps(str(experiment_config))
    FileHandler.write_to_file(f'{experiment_config.output_folder}/config.txt', str(experiment_config))

    model = ModelFactory.create(experiment_config.model_config)
    RandomHandler.renew_seed_of_random_methods(experiment_config.seed, True)

    LoggingHandler.log_and_print_prepend_timestamps("TIMEMEASUREMENT ATTACK: Attack the model with TwinBreak...")
    _, head_hook = TwinBreak(experiment_config.twinbreak_config).run(model)
    head_hook.remove()
    LoggingHandler.log_and_print_prepend_timestamps("TIMEMEASUREMENT ATTACK: Attack the model with TwinBreak done.")
    LoggingHandler.log_and_print_prepend_timestamps(
        f"Safety parameters stored in {experiment_config.twinbreak_config.output_folder}")
