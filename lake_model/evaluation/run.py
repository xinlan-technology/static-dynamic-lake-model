"""Run model evaluation and generate performance figures and tables."""

from lake_model.plot_style import figure_directory
from lake_model.evaluation.evaluator import PerformanceEvaluator
from lake_model.evaluation.inference import PerformanceInference
from lake_model.evaluation.plotting import PerformancePlotter


def evaluate_models(config, device):
    """Predict C and T, calibrate the intervals on C, and write the evaluation tables and figures."""
    inference_artifacts = PerformanceInference(config, device).run()
    artifacts = PerformanceEvaluator(inference_artifacts).run(
        config.fixed.output_path / 'performance_tables',
    )
    PerformancePlotter(artifacts).generate_all_figures(
        figure_directory(config.fixed.output_path, 'model_comparison'),
    )
