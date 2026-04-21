from __future__ import annotations

from pathlib import Path

from app.models.evaluation import EvaluationCase


def load_evaluation_dataset(dataset_path: str | Path) -> list[EvaluationCase]:
    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {path}")

    cases: list[EvaluationCase] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            payload = line.strip()
            if not payload:
                continue
            cases.append(EvaluationCase.model_validate_json(payload))
    return cases
