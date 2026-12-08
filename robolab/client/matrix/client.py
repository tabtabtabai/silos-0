"""Matrix's RoboLab client: the policy-server contract this submission speaks.

`scripts/install_client.py` copies this file into the RoboLab checkout as `policies/matrix/client.py`; it imports
RoboLab's own base classes. The policy server is written against the request it sends.

The wire protocol is OpenPI's: msgpack-numpy over one WebSocket per environment session, a metadata frame from
the server on connect, then one observation per request and one action chunk per reply.

Request (one environment, one control step), a superset of RoboLab's Cosmos3 request so BFL's stock
`flux-action serve-robolab` serves it unchanged:

    observation/image                 uint8 (540, 640, 3): wrist on top, the two exteriors at half size below
                                      (the Cosmos3 composite; what the stock FLUX server reads)
    observation/exterior_image_1_left uint8 (H, W, 3), the over-shoulder left camera as rendered
    observation/exterior_image_2_left uint8 (H, W, 3), the over-shoulder right camera as rendered
    observation/wrist_image_left      uint8 (H, W, 3), the wrist camera as rendered
    observation/joint_position        float32 (7,)  Franka joints, radians
    observation/gripper_position      float32 (1,)  Robotiq closed fraction in [0, 1] (RoboLab's convention)
    prompt                            str, the task instruction
    session_id                        str, unique per (episode, environment); a stateful server keys on it
    matrix/benchmark, matrix/slot     the registry benchmark and the slot this environment runs, or null
    matrix/env_id, matrix/step        RoboLab's environment id and the control step the observation was taken at
    matrix/motion_time_limit_s        task motion limit from the active environment configuration, seconds
    matrix/control_hz                 control frequency used to convert matrix/step to elapsed motion time
    matrix/state_history              float32 (n, 9): [step, 7 joints, gripper] for every control step since the
                                      previous request, ending with this one (n = the horizon, 1 on the first). The
                                      chunk is played open loop, so these are the only in-chunk states a server sees.

Reply: {"action": float32 (H, 8)} (or "actions"), H rows of [7 joint position targets, gripper], executed
open loop for `open_loop_horizon` steps (32 for the stock FLUX server) before the next request. The gripper is
binarised at 0.5 by the base client. A server that wants a different horizon says so in its metadata frame as
`open_loop_horizon`; the operator passes `--open-loop-horizon` through.
"""
from __future__ import annotations

import os
from functools import wraps

import numpy as np

from policies.cosmos3.client import Cosmos3Client

NATIVE_KEYS = {
    "left_image": "observation/exterior_image_1_left",
    "right_image": "observation/exterior_image_2_left",
    "wrist_image": "observation/wrist_image_left",
}


class MatrixClient(Cosmos3Client):
    """Cosmos3's request plus the native-resolution views and the matrix identity keys."""

    def __init__(self, *args, num_envs: int = 1, benchmark: str | None = None, slots: dict[int, int] | None = None,
                 open_loop_horizon: int | None = None, include_depth: bool = False, **kwargs) -> None:
        if num_envs <= 0:
            raise ValueError("num_envs must be positive")
        if slots is not None and (not slots or any(
            type(env) is not int or not 0 <= env < num_envs or type(slot) is not int or slot < 1
            for env, slot in slots.items()
        ) or len(set(slots.values())) != len(slots)):
            raise ValueError("slots must map distinct valid environment ids to distinct positive slots")
        super().__init__(*args, **kwargs)
        self._selected_envs = None if slots is None else frozenset(slots)
        self._num_envs = num_envs
        self.motion_budget = {}
        if include_depth:
            raise ValueError("This submission uses RGB only")
        self.include_depth = False
        self._benchmark = benchmark or os.environ.get("MATRIX_BENCHMARK") or None
        self._slots = dict(slots or {})       # env_id -> registry slot
        self._steps: dict[int, int] = {}
        self._history: dict[int, list[np.ndarray]] = {}
        self.timing = None  # Installed at the native episode/step boundary.
        metadata = getattr(getattr(self, "client", None), "server_metadata", None)
        advertised = metadata.get("open_loop_horizon") if isinstance(metadata, dict) else None
        if advertised is not None and (type(advertised) is not int or advertised not in (1, 2, 4, 8, 16, 32)):
            raise ValueError("invalid server open_loop_horizon")
        if open_loop_horizon is not None and advertised is not None and open_loop_horizon != advertised:
            raise ValueError("requested open_loop_horizon differs from server metadata")
        if advertised is not None:
            self.open_loop_horizon = advertised
        elif open_loop_horizon is not None:
            self.open_loop_horizon = int(open_loop_horizon)

    def infer(self, obs, instruction, *, env_id: int = 0):
        if self._selected_envs is not None and env_id not in self._selected_envs:
            # Keep the official multi-env layout, but do not query the policy or
            # create a planner session/history for an unselected environment.
            proprio = obs["proprio_obs"]
            joints = np.asarray(self._to_numpy(proprio["arm_joint_pos"], env_id), dtype=np.float32).reshape(-1)
            gripper = np.asarray(self._to_numpy(proprio["gripper_pos"], env_id), dtype=np.float32).reshape(-1)
            if joints.shape != (7,) or gripper.shape != (1,) or not np.isfinite(np.r_[joints, gripper]).all():
                raise ValueError("unselected environment needs finite 7-joint and 1-gripper proprioception")
            action = np.concatenate((joints, (gripper > 0.5).astype(np.float32)))
            return {"action": action, "viz": None}
        if self.timing is not None and self._needs_refresh(env_id):
            self.timing.begin_request(env_id, self._steps.get(env_id, 0), self._slots.get(env_id))
        # Record every step's measured state here, not in _extract_observation: visualize() calls that too.
        try:
            proprio = obs["proprio_obs"]
            joints = np.asarray(self._to_numpy(proprio["arm_joint_pos"], env_id), dtype=np.float32).reshape(-1)
            gripper = np.asarray(self._to_numpy(proprio["gripper_pos"], env_id), dtype=np.float32).reshape(-1)
        except (KeyError, TypeError, IndexError):
            pass  # an observation without proprioception just sends no history
        else:
            row = np.concatenate(([self._steps.get(env_id, 0)], joints[:7], gripper[:1])).astype(np.float32)
            self._history.setdefault(env_id, []).append(row)
        try:
            out = super().infer(obs, instruction, env_id=env_id)
        except Exception as exc:
            if self.timing is not None:
                self.timing.request_failed(env_id, exc)
            raise
        self._steps[env_id] = self._steps.get(env_id, 0) + 1
        return out

    def _set_chunk(self, env_id, chunk):
        super()._set_chunk(env_id, chunk)
        if self.timing is not None:
            self.timing.chunk_ready(env_id)

    def reset(self, *, env_id: int | None = None) -> None:
        if env_id is None:
            self._steps.clear()
            self._history.clear()
        else:
            self._steps.pop(env_id, None)
            self._history.pop(env_id, None)
        super().reset(env_id=env_id)

    def _extract_observation(self, raw_obs, *, env_id: int = 0) -> dict:
        extracted = super()._extract_observation(raw_obs, env_id=env_id)
        # The base class resizes-with-pad its copies for the composite; keep the rendered frames as they are.
        extracted["native"] = {
            "left_image": raw_obs["image_obs"]["over_shoulder_left_camera"][env_id].cpu().numpy(),
            "right_image": raw_obs["image_obs"]["over_shoulder_right_camera"][env_id].cpu().numpy(),
            "wrist_image": raw_obs["image_obs"]["wrist_cam"][env_id].cpu().numpy(),
        }
        extracted["matrix_env_id"] = env_id
        return extracted

    def _pack_request(self, extracted_obs: dict, instruction) -> dict:
        request = super()._pack_request(extracted_obs, instruction)
        for stem, key in NATIVE_KEYS.items():
            request[key] = np.ascontiguousarray(extracted_obs["native"][stem], dtype=np.uint8)
        if self.include_depth:
            request.update(extracted_obs["depth_request"])
        env_id = extracted_obs["matrix_env_id"]
        request["matrix/benchmark"] = self._benchmark
        request["matrix/slot"] = self._slots.get(env_id)
        request["matrix/env_id"] = env_id
        request["matrix/step"] = self._steps.get(env_id, 0)
        request.update(self.motion_budget)
        request["matrix/episode"] = self._eval_episode_idx * self._num_envs + env_id
        history = self._history.pop(env_id, [])
        if history:
            request["matrix/state_history"] = np.stack(history)
        return request


def with_motion_budget(run_episode, *, timing_directory=None):
    """Attach the active task's budget without changing RoboLab's episode loop."""
    @wraps(run_episode)
    def wrapped(*args, **kwargs):
        cfg, client = kwargs["env_cfg"], kwargs["client"]
        client.motion_budget = {
            "matrix/motion_time_limit_s": float(cfg.episode_length_s),
            "matrix/control_hz": 1 / (cfg.sim.dt * cfg.decimation),
        }
        if timing_directory is None:
            return run_episode(*args, **kwargs)
        from sims.robolab.client_timing import record_episode
        env = kwargs.get("env", args[0] if args else None)
        with record_episode(client, env, timing_directory(), kwargs["episode"]):
            return run_episode(*args, **kwargs)
    return wrapped
