from __future__ import annotations

import argparse
import json

from app.core.config import get_settings
from app.services.ingestion import build_ingestion_service


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Ingest a local Python repository.")
    parser.add_argument("--repo-path", required=True, help="Path to the local repository.")
    parser.add_argument(
        "--repo-name",
        required=False,
        help="Optional logical repository name. Defaults to the folder name.",
    )
    parser.add_argument(
        "--skip-vector-store",
        action="store_true",
        help="Persist manifests only and skip vector store writes.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    settings = get_settings()
    service = build_ingestion_service(settings)
    summary = service.ingest_from_path(
        repo_path=args.repo_path,
        repo_name=args.repo_name,
        persist_vectors=not args.skip_vector_store,
    )
    print(json.dumps(summary.model_dump(mode="json"), indent=2))


if __name__ == "__main__":
    main()
