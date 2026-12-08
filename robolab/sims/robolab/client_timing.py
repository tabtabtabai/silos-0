"""Client-side chunk timing, independent of Isaac and the model provider.

Monotonic timestamps share one client process clock. The execution boundary is
the call into env.step, and completion is its return (including observations).
This measures wall-clock delay, never simulated robot time.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import time

SCHEMA_VERSION = 1


def stats(values):
    values = sorted(values)
    if not values:
        return {"count": 0, "mean_s": None, "p95_s": None}
    index = (len(values) - 1) * .95
    lo = int(index)
    hi = min(lo + 1, len(values) - 1)
    return {"count": len(values), "mean_s": sum(values) / len(values),
            "p95_s": values[lo] + (values[hi] - values[lo]) * (index - lo)}


class ClientTiming:
    def __init__(self, path, *, identity, clock=time.perf_counter_ns):
        self.clock = clock
        self.origin = clock()
        self.identity = dict(identity)
        self.sequence = {}
        self.requests = {}
        self.pending = {}
        self.last_step_end = {}
        self.executed_envs = set()
        # Never overwrite a previous attempt/run's timings.
        self.file = Path(path).open("x", encoding="utf-8")
        self.emit("started", recorded_at_unix_s=time.time())

    def now(self):
        return self.clock() - self.origin

    def emit(self, event, **data):
        self.file.write(json.dumps({"schema_version": SCHEMA_VERSION,
                                   **self.identity, "event": event, **data}, allow_nan=False) + "\n")
        self.file.flush()

    def begin_request(self, env_id, step, slot):
        self.sequence[env_id] = self.sequence.get(env_id, 0) + 1
        self.requests[env_id] = {"env_id": env_id, "slot": slot, "step": step,
                                 "request": self.sequence[env_id], "request_start_ns": self.now()}

    def chunk_ready(self, env_id):
        row = self.requests.pop(env_id)
        ready = self.now()
        row.update(chunk_ready_ns=ready,
                   action_generation_latency_s=(ready - row["request_start_ns"]) / 1e9)
        self.emit("chunk_ready", **row)
        self.pending[env_id] = row

    def request_failed(self, env_id, error):
        row = self.requests.pop(env_id, None)
        if row is not None:
            self.emit("request_failed", **row, error_type=type(error).__name__,
                      failed_request_s=(self.now() - row["request_start_ns"]) / 1e9)

    def before_step(self, env_ids):
        start = self.now()
        rows = []
        for env_id in env_ids:
            row = self.pending.pop(env_id, None)
            if row is None:
                continue
            previous = self.last_step_end.get(env_id) if env_id in self.executed_envs else None
            rows.append({**row, "execution_start_ns": start, "previous_step_end_ns": previous,
                         "replanning_delay_s": (start - previous) / 1e9 if previous is not None else None})
        return rows

    def after_step(self, env_ids, rows):
        ended = self.now()
        for env_id in env_ids:
            self.last_step_end[env_id] = ended
        for row in rows:
            self.executed_envs.add(row["env_id"])
            self.emit("chunk_executed", **row)

    def finish(self, completed):
        try:
            self.emit("finished", completed=completed,
                      pending_requests=len(self.requests), unexecuted_chunks=len(self.pending))
        finally:
            self.file.close()


@contextmanager
def record_episode(client, env, directory, run):
    """Wrap only the existing step boundary; never change actions or stepping."""
    directory = Path(directory)
    identity = {"task": directory.name, "run": run, "benchmark": client._benchmark,
                "open_loop_horizon": client.open_loop_horizon}
    import os
    for key in ("EVAL_RUN_ID", "EVAL_ATTEMPT_ID"):
        identity[key.lower()] = os.environ.get(key)
    recorder = ClientTiming(directory / f"client_timing_run_{run}.jsonl", identity=identity)
    original_step = env.step
    previous_timing = client.timing
    # Restore an inherited method by deleting the instance override, rather than
    # leaving a bound method installed on the environment after the episode.
    had_override = "step" in vars(env)
    original_override = vars(env).get("step")

    def step(*args, **kwargs):
        active = [int(e) for e in env.active_env_ids
                  if client._selected_envs is None or int(e) in client._selected_envs]
        rows = recorder.before_step(active)
        result = original_step(*args, **kwargs)
        recorder.after_step(active, rows)
        return result

    client.timing = recorder
    env.step = step
    completed = False
    try:
        yield
        completed = True
    finally:
        if had_override:
            env.step = original_override
        else:
            del env.step
        client.timing = previous_timing
        recorder.finish(completed)


def summarize_episode(path, *, task, run, env_id, slot=None, eval_run_id=None, eval_attempt_id=None):
    """Missing old-run telemetry stays unknown. Incomplete/new mismatches fail."""
    path = Path(path)
    if not path.exists():
        return None
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows or rows[0].get("event") != "started" or rows[-1].get("event") != "finished":
        raise ValueError(f"Incomplete client timing: {path}")
    for row in rows:
        expected = {"schema_version": SCHEMA_VERSION, "task": task, "run": run}
        if eval_run_id is not None:
            expected["eval_run_id"] = eval_run_id
        if eval_attempt_id is not None:
            expected["eval_attempt_id"] = eval_attempt_id
        if any(row.get(k) != v for k, v in expected.items()):
            raise ValueError(f"Client timing identity mismatch: {path}")
    if not rows[-1].get("completed") or rows[-1].get("pending_requests"):
        raise ValueError(f"Unfinished client timing: {path}")
    selected = [r for r in rows if r.get("env_id") == env_id]
    if slot is not None and any(r.get("slot") != slot for r in selected):
        raise ValueError(f"Client timing slot mismatch: {path}")
    ready = [r for r in selected if r["event"] == "chunk_ready"]
    executed = [r for r in selected if r["event"] == "chunk_executed"]
    if not ready or len(ready) != len(executed):
        raise ValueError(f"Missing executed chunks for env {env_id}: {path}")
    return {"schema_version": SCHEMA_VERSION, "basis": "client_wall_clock",
            "action_generation_latency": stats([r["action_generation_latency_s"] for r in ready]),
            "replanning_delay": stats([r["replanning_delay_s"] for r in executed
                                       if r["replanning_delay_s"] is not None]),
            "request_failures": sum(r["event"] == "request_failed" for r in selected),
            "first_chunk_excluded_from_replanning": True}


def summarize_run(episodes):
    present = [e["client_timing"] for e in episodes if e.get("client_timing") is not None]
    summary = {"episodes": len(episodes), "episodes_with_client_timing": len(present),
               "missing_slots": [e["slot"] for e in episodes if e.get("client_timing") is None],
               "aggregation": "equal weight per episode mean; missing/no-transition values excluded, never zero"}
    for key in ("action_generation_latency", "replanning_delay"):
        means = [t[key]["mean_s"] for t in present if t[key]["mean_s"] is not None]
        summary[key] = {"mean_s": sum(means) / len(means) if means else None,
                        "episodes_measured": len(means), "samples": sum(t[key]["count"] for t in present)}
    return summary


def main():
    parser = argparse.ArgumentParser(description="Combine client timing across one full evaluation")
    parser.add_argument("datasets", type=Path, nargs="+")
    parser.add_argument("--expected-episodes", type=int, required=True)
    args = parser.parse_args()
    episodes, identities = [], set()
    for dataset in args.datasets:
        meta = json.loads((dataset / "meta/eval.json").read_text())
        identities.add(meta.get("eval_run_id"))
        episodes.extend(meta["per_episode"])
    if len(identities) != 1 or None in identities:
        parser.error("Datasets must belong to one tracked evaluation")
    slots = [e["slot"] for e in episodes]
    if len(slots) != args.expected_episodes or set(slots) != set(range(1, args.expected_episodes + 1)):
        parser.error("Expected exactly one result for every protocol slot")
    summary = summarize_run(episodes)
    if summary["missing_slots"]:
        parser.error(f"Missing client timing for slots {summary['missing_slots']}")
    print(json.dumps({"eval_run_id": next(iter(identities)), **summary}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
