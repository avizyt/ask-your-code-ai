from __future__ import annotations

import argparse
import json

from app.core.config import get_settings
from app.models.query import QueryRequest
from app.services.query import build_query_service


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Query an indexed repository.")
    parser.add_argument("--repo-name", required=False, help="Logical repository name.")
    parser.add_argument("--repo-path", required=False, help="Absolute or relative repository path.")
    parser.add_argument("--query", required=True, help="Natural-language question.")
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Optional retrieval depth override.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not args.repo_name and not args.repo_path:
        raise SystemExit("Either --repo-name or --repo-path must be provided.")
    settings = get_settings()
    service = build_query_service(settings)
    response = service.query(
        QueryRequest(
            repo_name=args.repo_name,
            local_path=args.repo_path,
            query=args.query,
            top_k=args.top_k,
        )
    )
    print(json.dumps(response.model_dump(mode="json"), indent=2))


if __name__ == "__main__":
    main()
