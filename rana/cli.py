"""Import receipt folders that live on the machine running Rana.

    python -m rana.cli import /path/to/receipts
    python -m rana.cli list
    python -m rana.cli resume 3

The running server does the work, so it must be up.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx

_ACTIVE = {"queued", "running"}


def _summary(batch: dict[str, Any]) -> str:
    counts = " ".join(f"{k}={v}" for k, v in batch["counts"].items() if v)
    return f"batch #{batch['id']} {batch['status']} {counts} {batch['folder_path']}"


def _data(response: httpx.Response) -> dict[str, Any]:
    if response.is_error:
        try:
            detail = response.json()["detail"]
        except (ValueError, KeyError):
            detail = f"HTTP {response.status_code}"
        raise SystemExit(f"error: {detail}")
    return response.json()


def _follow(client: httpx.Client, batch: dict[str, Any], poll_s: float) -> int:
    shown = ""
    while True:
        if (line := _summary(batch)) != shown:
            print(line, flush=True)
            shown = line
        if batch["status"] not in _ACTIVE:
            break
        time.sleep(poll_s)
        batch = _data(client.get(f"/api/batches/{batch['id']}"))
    for item in batch["items"]:
        if item["reason"]:
            print(f"  {item['status']}: {item['filename']}: {item['reason']}")
    return 1 if batch["counts"]["failed"] or batch["counts"]["pending"] else 0


def main(argv: Sequence[str] | None = None, client: httpx.Client | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m rana.cli", description=__doc__)
    parser.add_argument(
        "--url", default=os.getenv("RANA_URL", "http://127.0.0.1:8000"), help="server"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    importer = commands.add_parser("import", help="import a folder of receipts")
    importer.add_argument("folder", type=Path)
    importer.add_argument("--provider")
    commands.add_parser("list", help="list batch jobs")
    resumer = commands.add_parser("resume", help="resume an interrupted batch")
    resumer.add_argument("batch_id", type=int)
    args = parser.parse_args(argv)

    client = client or httpx.Client(base_url=args.url, timeout=30.0)
    try:
        if args.command == "list":
            for batch in _data(client.get("/api/batches"))["batches"]:
                print(_summary(batch))
            return 0
        if args.command == "resume":
            batch = _data(client.post(f"/api/batches/{args.batch_id}/resume"))
        else:
            # The server resolves paths from its own working directory, not ours.
            folder = str(args.folder.expanduser().resolve())
            batch = _data(
                client.post(
                    "/api/batches",
                    json={"folder_path": folder, "provider": args.provider},
                )
            )
        return _follow(client, batch, poll_s=1.0)
    except httpx.TransportError as exc:
        print(f"error: cannot reach Rana at {args.url}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
