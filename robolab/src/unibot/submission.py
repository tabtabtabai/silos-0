"""Launch the submission with explicit, user-supplied LLM API access."""
import argparse
import asyncio
import logging
import os
from pathlib import Path
from urllib.parse import urlsplit

import yaml

from .robolab.config import resolve_config
from .robolab.server import DecisionLog, DisabledVLA, Service, serve


def load_config(path, environ=None):
    env = os.environ if environ is None else environ
    config = resolve_config(yaml.safe_load(Path(path).read_text()))
    base = env.get("UNIBOT_LLM_BASE_URL", "").strip().rstrip("/")
    url = urlsplit(base)
    local = url.hostname in ("localhost", "127.0.0.1", "::1")
    if not url.hostname or url.username or url.password or url.query or url.fragment:
        raise ValueError("Set UNIBOT_LLM_BASE_URL to an API base URL without embedded credentials")
    if url.scheme != "https" and not (local and url.scheme == "http"):
        raise ValueError("Use HTTPS for the LLM API (HTTP is allowed only for local testing)")
    if not env.get("UNIBOT_LLM_API_KEY", "").strip():
        raise ValueError("Set UNIBOT_LLM_API_KEY locally; never commit it")
    config["planner"]["base_url"] = base
    config["planner"]["model"] = env.get("UNIBOT_LLM_MODEL", "").strip() or config["planner"]["model"]
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/submission.yaml"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--log", type=Path, default=Path("outputs/decisions.jsonl"))
    args = parser.parse_args()
    try:
        config = load_config(args.config)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    os.environ["UNIBOT_LLM_REASONING_EFFORT"] = config["planner"]["effort"]
    logging.basicConfig(level=logging.INFO)
    record = DecisionLog(args.log)
    service = None
    try:
        service = Service(config, DisabledVLA, record)
        asyncio.run(serve(service, args.host, args.port))
    finally:
        if service is not None:
            service.close()
        record.close()


if __name__ == "__main__":
    main()
