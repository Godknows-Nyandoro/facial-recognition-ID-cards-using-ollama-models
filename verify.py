"""CLI wrapper around pipeline.verify."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import pipeline


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--id", required=True, type=Path)
    p.add_argument("--capture", "--selfie", required=True, type=Path,
                   dest="capture", help="image or video")
    p.add_argument("--model", default=None)
    p.add_argument("--ollama", default=None)
    p.add_argument("--require-liveness", action="store_true", default=None)
    args = p.parse_args()

    if args.ollama:
        pipeline.OLLAMA_URL = args.ollama

    r = pipeline.verify(args.id, args.capture, model=args.model,
                        require_liveness=args.require_liveness)
    print(json.dumps(asdict(r), indent=2, default=str))


if __name__ == "__main__":
    main()
