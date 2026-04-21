from __future__ import annotations

import argparse
import json

from app.core.config import get_settings
from app.evaluation.runner import BenchmarkEvaluator
from app.services.query import build_query_service_with_store
from app.storage.observability import SQLiteObservabilityStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the benchmark evaluation dataset.")
    parser.add_argument(
        "--dataset-path",
        required=False,
        help="Path to the evaluation dataset JSONL file.",
    )
    parser.add_argument(
        "--fail-on-failures",
        action="store_true",
        help="Exit with status 1 if any benchmark cases fail.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    settings = get_settings()
    observability_store = SQLiteObservabilityStore(settings.observability_db_path)
    evaluator = BenchmarkEvaluator(
        query_service=build_query_service_with_store(settings, observability_store),
        observability_store=observability_store,
    )
    summary = evaluator.run(args.dataset_path or str(settings.eval_dataset_path))
    print(json.dumps(summary.model_dump(mode="json"), indent=2))
    if args.fail_on_failures and summary.failed_cases > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
