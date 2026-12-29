"""Record the scores in MLflow, one run per search method: python -m evals.track

Browse them with: mlflow ui --backend-store-uri sqlite:///mlflow.db
"""

import json
import os
import subprocess
from pathlib import Path
from typing import Any

# Keep everything on this machine. This must be set before mlflow is imported.
os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"

import mlflow

RESULTS = Path("results/retrieval_2021.json")
TRACKING = "sqlite:///mlflow.db"
EXPERIMENTS = {"topics2021.xml": "retrieval-2021-dev", "topics2022.xml": "retrieval-2022-test"}


def code_version() -> dict[str, str]:
    """Which commit produced the scores, and whether there were unsaved changes."""

    def git(*args: str) -> str:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout

    return {
        "commit": git("rev-parse", "--short", "HEAD").strip(),
        "uncommitted_changes": str(bool(git("status", "--porcelain").strip())),
    }


def log_report(report: dict[str, Any]) -> None:
    mlflow.set_tracking_uri(TRACKING)
    mlflow.set_experiment(EXPERIMENTS[report["topics_file"]])
    for name, metrics in report["metrics"].items():
        with mlflow.start_run(run_name=name):
            mlflow.set_tags(code_version())
            mlflow.log_params(
                {
                    "topics_file": report["topics_file"],
                    "trials": report["trials"],
                    "embedding_model": report["embeddings"]["model"],
                    "embedding_text": report["embeddings"]["text"],
                }
            )
            # MLflow does not allow "@" in a metric name.
            mlflow.log_metrics({key.replace("@", "_at_"): value for key, value in metrics.items()})


if __name__ == "__main__":
    log_report(json.loads(RESULTS.read_text()))
