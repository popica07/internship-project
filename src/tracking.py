import logging
import math
import re
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)

TRACKING_URI = "sqlite:///experiments/mlflow.db"
ARTIFACT_ROOT = Path("experiments/artifacts")
EXPERIMENT_NAMES = {
    "A": "study_a_data_foundation",
    "B": "study_b_exploitation_prediction",
    "C": "study_c_model_comparison",
    "D": "study_d_explainability",
}
def _git_tags() -> dict:
    def git(*args: str) -> str:
        try:
            return subprocess.run(
                ["git", *args], capture_output=True, text=True, check=True
            ).stdout.strip()
        except (subprocess.CalledProcessError, FileNotFoundError):
            return "unknown"
    return {"git_commit": git("rev-parse", "HEAD"), "git_dirty": str(bool(git("status", "--porcelain")))}
def log_experiment(
    experiment_id: str,
    params: dict | None = None,
    metrics: dict | None = None,
    artifacts: list[Path] | None = None,
    tags: dict | None = None,
    run_name: str | None = None,
) -> str | None:
    import mlflow

    study = experiment_id[0].upper()
    experiment_name = EXPERIMENT_NAMES[study]

    Path("experiments").mkdir(exist_ok=True)
    mlflow.set_tracking_uri(TRACKING_URI)
    if mlflow.get_experiment_by_name(experiment_name) is None:
        ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)
        mlflow.create_experiment(
            experiment_name, artifact_location=(ARTIFACT_ROOT / experiment_name).resolve().as_uri()
        )
    mlflow.set_experiment(experiment_name)

    clean_metrics = {}
    for key, value in (metrics or {}).items():
        value = float(value)
        if math.isfinite(value):
            clean_metrics[key] = value
        else:
            logger.warning("%s: metric %s is %s, not logged", experiment_id, key, value)
    with mlflow.start_run(run_name=run_name or experiment_id) as run:
        mlflow.set_tags({"experiment": experiment_id, **_git_tags(), **(tags or {})})
        if params:

            mlflow.log_params({re.sub(r"[^\w\-. :/]", "_", k): str(v)[:500] for k, v in params.items()})
        if clean_metrics:
            mlflow.log_metrics(clean_metrics)
        for path in artifacts or []:
            if Path(path).exists():
                mlflow.log_artifact(str(path))
            else:
                logger.warning("%s: artifact %s missing, not logged", experiment_id, path)
        logger.info("Logged %s to MLflow (run %s)", experiment_id, run.info.run_id)
        return run.info.run_id
