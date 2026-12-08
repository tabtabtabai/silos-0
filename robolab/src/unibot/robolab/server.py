"""Serve the LLM-only policy behind the RoboLab Matrix policy contract.

python -m unibot.robolab.server --config configs/submission.yaml \
    --log outputs/harness.jsonl --port 8001
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .config import resolve_config
from .kinematics import Franka, TCP_OFFSET
from .live import LiveTap
from .locator import Locator
from .geometry import CALIBRATION_VERSION
from .planner import make_planner, tools
from .policy import Episode, GRASP_AIDS, HORIZON, V3_DEFAULTS, validate_obs, execution_settings, MOVE_POSITION_TOLERANCE_M, MOVE_ROTATION_TOLERANCE_RAD, MOVE_STALL_CHUNKS, MOVE_MIN_PROGRESS, MOVE_NEAR_STALL_CHUNKS, MOVE_NEAR_POSITION_M, MOVE_NEAR_ROTATION_RAD
from .wire import VLAClient, pack, unpack

log = logging.getLogger(__name__)


class DisabledVLA:
    """No sockets, credentials or upstream model in the LLM-only ablation."""
    metadata = None

    def infer(self, request):
        raise RuntimeError("VLA is disabled in llm-only mode")

    def close(self):
        pass


class DecisionLog:
    def __init__(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = path.open("a", buffering=1)
        self.lock = threading.Lock()

    def __call__(self, **row):
        with self.lock:
            self.file.write(json.dumps({"time": time.time(), **row}, allow_nan=False) + "\n")

    def close(self):
        self.file.close()


@dataclass
class Session:
    episode: Episode
    identity: tuple
    prompt: str
    last_step: int = -HORIZON
    last_reply: dict | None = None
    last_used: float = field(default_factory=time.monotonic)
    lock: threading.Lock = field(default_factory=threading.Lock)
    failed: bool = False


class Service:
    def __init__(self, config, vla_factory, record, *, planner_factory=make_planner,
                 max_sessions=128, idle_seconds=3600, warmup=True):
        config = resolve_config(config)
        if config.get("mode") != "llm-only" or config.get("graspgenx") or config.get("locator"):
            raise ValueError("This bundle supports the submitted LLM-only policy without auxiliary models")

        if config.get("mode", "v2") not in ("v1", "v2", "v3", "llm-only"):
            raise ValueError("mode must be v1, v2, v3 or llm-only")
        self.horizon, self.move_speed_multiplier, self.gripper_settle_steps = execution_settings(config, config.get("mode", "v2"))
        llm_only = config.get("mode") == "llm-only"
        if config.get("on_budget", "hold") not in ("hold", "vla_continue"):
            raise ValueError("on_budget must be hold or vla_continue")
        if llm_only and config.get("on_budget") == "vla_continue":
            raise ValueError("llm-only has no VLA to continue with")
        unknown = set(config.get("v3", {})) - set(V3_DEFAULTS)
        if unknown:
            raise ValueError(f"unknown v3 settings: {sorted(unknown)}")
        if llm_only and any(config.get(k) for k in ("vla_artifact_id", "vla_identity", "vla_hf_revision")):
            raise ValueError("llm-only config must not declare an active VLA")
        grasp_cfg = config.get("graspgenx")
        self.graspgenx, grasp_metadata = None, None
        if grasp_cfg is not None:
            if (not llm_only or config.get("task") != "grasp" or not isinstance(grasp_cfg, dict)
                    or set(grasp_cfg)-{"endpoint_env", "timeout_s", "sampler"}
                    or not isinstance(grasp_cfg.get("endpoint_env"), str) or not grasp_cfg["endpoint_env"].strip()):
                raise ValueError("graspgenx requires llm-only task grasp and endpoint_env (optional timeout_s, sampler)")
            from .graspgenx import GRIPPER, SAMPLERS, GraspGenXClient
            endpoint = os.environ.get(grasp_cfg["endpoint_env"], "")
            if not endpoint:
                raise ValueError(f"graspgenx endpoint environment variable {grasp_cfg['endpoint_env']} is unset")
            self.graspgenx = GraspGenXClient(endpoint, timeout_s=grasp_cfg.get("timeout_s", 60),
                                             sampler=grasp_cfg.get("sampler", "diffusion"))
            sampler = SAMPLERS[self.graspgenx.sampler]
            grasp_metadata = {"gripper": GRIPPER, "protocol": sampler["protocol"],
                              "proposal_request": dict(sampler["request"]),
                              "server": self.graspgenx.metadata()}
        if config.get("locator") is not None:
            if not llm_only:
                raise ValueError("locator is defined for mode llm-only")
            Locator(config["locator"], post=lambda body: {})  # validates the config without a key or request
        for flag in ("pace_note", "move_path", "no_done", "placement_note", "carry_note", "motion_urgency"):
            if not isinstance(config.get(flag, False), bool) or (config.get(flag) and not llm_only):
                raise ValueError(f"{flag} is true/false, for mode llm-only")
        if not isinstance(config.get("multi_locate", False), bool) or (config.get("multi_locate") and not llm_only):
            raise ValueError("multi_locate is true/false, for mode llm-only")
        aids = config.get("grasp_aids")
        if aids is not None:
            if not llm_only:
                raise ValueError("grasp_aids are defined for mode llm-only")
            if (not isinstance(aids, dict) or set(aids) - set(GRASP_AIDS)
                    or not all(isinstance(v, bool) for v in aids.values())):
                raise ValueError(f"grasp_aids takes true/false for {list(GRASP_AIDS)}")
            if aids.get("closeup") and not aids.get("fingertips"):
                raise ValueError("grasp_aids.closeup needs fingertips: the crops are centred on them")
        vla_factory = DisabledVLA if llm_only else vla_factory
        self.config, self.vla_factory, self.record = config, vla_factory, record
        self.live = LiveTap.from_env()
        self.planner_factory = planner_factory
        self.robot = Franka()
        self.sessions = {}
        self.registry_lock = threading.Lock()
        self.max_sessions, self.idle_seconds = max_sessions, idle_seconds
        planner = planner_factory(config)
        upstream = vla_factory()
        try:
            upstream_metadata = upstream.metadata
        finally:
            upstream.close()
        if warmup:
            planner.ping()  # actual configured provider and tool-bearing wire; fail before listen
        revision = os.environ.get("MATRIX_GIT_SHA")
        if not revision:
            try:
                revision = subprocess.check_output(["git", "-C", str(Path(__file__).resolve().parents[3]),
                                                    "rev-parse", "HEAD"], text=True,
                                                   stderr=subprocess.DEVNULL).strip()
            except (OSError, subprocess.CalledProcessError):
                revision = "unknown"
        source_digest = hashlib.sha256()
        package = Path(__file__).parent
        sources = [*package.glob("*.py"), package/"droid_kinematics.json",
                   package.parent/"orchestrator/harness/planner.py", package.parent/"policies/llm_policy.py",
                   package.parent/"llm_tracing.py",
                   *sorted(p for p in (package.parent/"harness_knowledge").rglob("*.*") if "__pycache__" not in p.parts)]
        for path in sorted(sources):
            source_digest.update(str(path.relative_to(package.parent)).encode())
            source_digest.update(path.read_bytes())
        self.metadata = {
            "policy": "robolab-harness-llm" if llm_only else "robolab-harness-vla", "control_space": "joint_position", "action_dim": 8,
            "orchestrator_kind": "harness",
            "vla": {"enabled": False} if llm_only else {"name": "vla", "artifact_id": config.get("vla_artifact_id")},
            "policy_checkpoint": config.get("policy_checkpoint"),
            "open_loop_horizon": self.horizon, "control_hz": 15,
            "move_speed_multiplier": self.move_speed_multiplier,
            "gripper_settle_steps": self.gripper_settle_steps,
            "move_completion": {"deadline": "requested_duration_chunk_rounded",
                                "position_tolerance_m": MOVE_POSITION_TOLERANCE_M,
                                "orientation_tolerance_rad": MOVE_ROTATION_TOLERANCE_RAD,
                                "stall_chunks": MOVE_STALL_CHUNKS,
                                "near_target_stall_chunks": MOVE_NEAR_STALL_CHUNKS,
                                "near_target_position_m": MOVE_NEAR_POSITION_M,
                                "near_target_orientation_rad": MOVE_NEAR_ROTATION_RAD,
                                "min_progress_tolerance_units": MOVE_MIN_PROGRESS,
                                "progress_metric": "sum_of_normalized_excess_pose_errors",
                                "joint_speed_limit_enforced": False},
            "mode": config.get("mode", "v2"), "task": config.get("task"), "planner": planner.provenance(),
            "on_budget": config.get("on_budget", "hold"),
            "v3": {**V3_DEFAULTS, **config.get("v3", {})} if config.get("mode") == "v3" else None,
            **({"grasp_aids": {k: bool(aids.get(k)) for k in GRASP_AIDS}} if aids else {}),
            **({"multi_locate": True} if config.get("multi_locate") else {}),
            **({k: True for k in ("pace_note", "move_path", "no_done", "placement_note", "carry_note", "motion_urgency") if config.get(k)}),
            **({"locator": Locator(config["locator"], post=lambda body: {}).provenance()} if config.get("locator") else {}),
            **({"knowledge": planner.knowledge} if getattr(planner, "knowledge", None) else {}),
            **({"few_calls": True} if config.get("few_calls") else {}),
            "planner_prompt_sha256": hashlib.sha256(planner.system_prompt().encode()).hexdigest(),
            "tools": [t["name"] for t in tools(config.get("mode", "v2"), graspgenx=self.graspgenx is not None,
                                                     multi_locate=bool(config.get("multi_locate")),
                                                     locator=config.get("locator") is not None,
                                                     move_path=bool(config.get("move_path")),
                                                     no_done=bool(config.get("no_done")))],
            "perception": "rgb-depth-v1" if self.graspgenx is not None else
                          "rgb-stereo-correspondence" if config.get("mode", "v2") != "v1" else "rgb-only",
            **({"graspgenx": grasp_metadata} if grasp_metadata is not None else {}),
            "camera_calibration": CALIBRATION_VERSION,
            "kinematics_sha256": self.robot.sha256, "robot_asset_sha256": self.robot.model["asset_sha256"],
            "tcp_offset_base_link_m": TCP_OFFSET.tolist(), "gripper": "0=open,1=closed",
            "source_revision": revision, "source_content_sha256": source_digest.hexdigest(),
            "vla_requested": config.get("vla_identity"),
            "vla_hf_revision": config.get("vla_hf_revision"),
            "vla_metadata": upstream_metadata,
            "config_sha256": hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
        }
        record(event="server_started", metadata=self.metadata)

    def _session(self, obs):
        sid = obs.get("session_id")
        if not isinstance(sid, str) or not sid or len(sid) > 200:
            raise ValueError("session_id must be a nonempty string of at most 200 characters")
        identity = tuple(obs.get(k) for k in ("matrix/benchmark", "matrix/slot", "matrix/env_id", "matrix/episode"))
        key = (sid, identity)
        # Hand-runs have no Matrix slot and reuse run/env IDs across tasks.
        # Keep each instruction's history separate; numbered benchmark slots
        # retain strict task identity checks. A new task must still start at 0.
        if obs.get("matrix/slot") is None:
            key = (sid, identity, obs["prompt"])
        now = time.monotonic()
        with self.registry_lock:
            for old_key, session in list(self.sessions.items()):
                if now-session.last_used > self.idle_seconds and session.lock.acquire(blocking=False):
                    try:
                        session.episode.vla.close()
                        del self.sessions[old_key]
                    finally:
                        session.lock.release()
            session = self.sessions.get(key)
            if session is None:
                if obs["matrix/step"] != 0:
                    raise ValueError("unknown/expired session must start at matrix/step=0 with a new id")
                if len(self.sessions) >= self.max_sessions:
                    raise ValueError("session capacity reached; active episodes cannot be evicted")
                planner = self.planner_factory(self.config)
                episode = Episode(planner, self.vla_factory(), self.robot, self.config.get("mode", "v2"),
                                  record=lambda **row: self.record(session_id=sid, **row),
                                  options={"open_loop_horizon": self.horizon,
                                           "move_speed_multiplier": self.move_speed_multiplier,
                                           "on_budget": self.config.get("on_budget", "hold"),
                                           "multi_locate": bool(self.config.get("multi_locate")),
                                           "move_path": bool(self.config.get("move_path")),
                                           "no_done": bool(self.config.get("no_done")),
                                           "motion_urgency": self.config.get("motion_urgency", False),
                                           **self.config.get("v3", {})},
                                  opening="matrix/task_context" if self.config.get("task") == "grasp" else None,
                                  aids=self.config.get("grasp_aids"), graspgenx=self.graspgenx,
                                  locator=(Locator(self.config["locator"],
                                                   record=lambda **row: self.record(session_id=sid, **row))
                                           if self.config.get("locator") else None))
                episode.record = lambda **row: self.record(session_id=sid, identity=identity,
                                                           episode_id=episode.upstream_session_id, **row)
                planner.record = episode.record
                bind_trace = getattr(planner, "set_trace_context", None)
                if callable(bind_trace):
                    bind_trace(session_id=episode.upstream_session_id, client_session_id=sid,
                               benchmark=identity[0], slot=identity[1], env_id=identity[2], episode=identity[3],
                               mode=self.config.get("mode", "v2"), source_revision=self.metadata["source_revision"],
                               source_content_sha256=self.metadata["source_content_sha256"],
                               config_sha256=self.metadata["config_sha256"],
                               vla_artifact_id=self.config.get("vla_artifact_id"))
                session = self.sessions[key] = Session(episode, identity, obs["prompt"], last_step=-self.horizon)
                self.record(event="session_started", session_id=sid, identity=identity, prompt=obs["prompt"],
                            episode_id=episode.upstream_session_id)
            if identity != session.identity or obs["prompt"] != session.prompt:
                raise ValueError("session identity/task changed: use a new session_id")
            # Reserve before releasing the registry lock so idle cleanup cannot
            # detach a session whose request has already been admitted.
            if not session.lock.acquire(blocking=False):
                raise ValueError("concurrent request for the same session")
            session.last_used = now
            return session

    def infer(self, obs):
        if not isinstance(obs, dict):
            raise ValueError("observation must be a dictionary")
        if self.graspgenx is not None and (obs.get("matrix/observation_profile") != "rgb-depth-v1"
                                           or "observation/robot_base_pose" not in obs):
            raise ValueError("graspgenx needs depth observations and robot-root calibration; enable --depth")
        validate_obs(obs, self.config.get("mode", "v2"))
        step = obs.get("matrix/step")
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError("matrix/step must be a nonnegative integer")
        session = self._session(obs)
        if self.live is not None:
            try:
                self.live.frame(obs, obs.get("session_id"))
            except Exception:
                log.exception("live view frame write failed")  # a viewer never stops an episode
        try:
            if session.failed:
                raise ValueError("session failed; restart the episode with a new session_id")
            if step == session.last_step:
                return session.last_reply  # retransmit after a lost reply without rerunning tools
            if step != session.last_step + self.horizon:
                raise ValueError(f"matrix/step must advance by exactly open_loop_horizon={self.horizon}")
            try:
                bind_trace = getattr(session.episode.planner, "set_trace_context", None)
                if callable(bind_trace):
                    bind_trace(control_step=step)
                started = time.perf_counter()
                reply = session.episode.infer(obs)
                session.episode.record(event="policy_request", step=step,
                                       latency_s=time.perf_counter()-started)
            except Exception:
                session.failed = True  # never retry an uncertain VLA/primitive execution
                raise
            session.last_step, session.last_reply = step, reply
            return reply
        finally:
            session.last_used = time.monotonic()
            session.lock.release()

    def close(self):
        for session in self.sessions.values():
            session.episode.vla.close()


async def handle_connection(ws, service):
    await ws.send(pack(service.metadata))
    async for raw in ws:
        try:
            obs = unpack(raw)
            reply = await asyncio.to_thread(service.infer, obs)
        except Exception as exc:
            log.exception("RoboLab request failed")
            service.record(event="request_failed", error=f"{type(exc).__name__}: {exc}")
            reply = {"type": "error", "message": f"{type(exc).__name__}: {exc}"}
        await ws.send(pack(reply))


async def serve(service, host, port):
    from functools import partial
    from websockets.asyncio.server import serve as websocket_serve

    async with websocket_serve(partial(handle_connection, service=service), host, port,
                               compression=None, max_size=64*1024*1024,
                               ping_interval=None, close_timeout=5):
        log.info("RoboLab policy server ready on %s:%s", host, port)
        await asyncio.Future()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Optional YAML overrides for the default LLM-only policy configuration")
    parser.add_argument("--vla-url")
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    config = resolve_config(yaml.safe_load(args.config.read_text()) if args.config else None)
    if config.get("mode") == "llm-only":
        if args.vla_url or os.environ.get("ROBOLAB_VLA_ARTIFACT_ID"):
            parser.error("llm-only mode must not receive a VLA endpoint or artifact override")
    elif not args.vla_url:
        parser.error("--vla-url is required when the VLA tool is enabled")
    artifact_id = os.environ.get("ROBOLAB_VLA_ARTIFACT_ID")
    if artifact_id:
        config["vla_artifact_id"] = artifact_id
    os.environ["UNIBOT_LLM_REASONING_EFFORT"] = config["planner"]["effort"]
    record = DecisionLog(args.log)
    service = None
    try:
        service = Service(config, lambda: VLAClient(args.vla_url), record)
        asyncio.run(serve(service, args.host, args.port))
    finally:
        if service is not None:
            service.close()
        record.close()
        from unibot.llm_tracing import flush
        flush()


if __name__ == "__main__":
    main()
