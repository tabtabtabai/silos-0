"""One episode's planner and primitive state, with completion evidence from the next observation."""
from __future__ import annotations

import base64
import io
import json
import math
import time
import uuid
from collections import deque

import numpy as np
from PIL import Image

from .geometry import CAMERA_KEYS, calibration, finite, locate, rotation
from .planner import tools
from .kinematics import rotvec

HORIZON = 32
FPS = 15
MOVE_POSITION_TOLERANCE_M = .005
MOVE_ROTATION_TOLERANCE_RAD = .05
MOVE_STALL_CHUNKS = 2
MOVE_NEAR_STALL_CHUNKS = 1
MOVE_NEAR_POSITION_M = .01
MOVE_NEAR_ROTATION_RAD = math.radians(5)
MOVE_MIN_PROGRESS = .2  # tolerance units: 1 mm or 0.01 rad beyond arrival bounds
# Harness mode v3 compares what was commanded with what the robot achieved, at each chunk boundary.
# These are properties of the gripper and the joint controller, not cut-offs fitted to RoboLab's
# checker events. lag_steps, contact_gap_rad and load_floor_rad were measured from recorded RoboLab
# per-step commands and joint readings.
V3_DEFAULTS = {
    "closed_reference": 1.0,   # measured gripper fraction when fully closed on nothing
    "gripper_margin": .02,     # "stopped short of" / "moved toward" the reference
    "lag_steps": 1.5,          # free-motion tracking lag, in commanded control steps
    "contact_gap_rad": .03,    # joint gap beyond that lag: pressing on or pushing something
    "load_floor_rad": .001,    # still-hold sag above an open hand's (about 0): a payload
    "descend_step_m": .02,     # descend moves this far per chunk, then holds still for the comparison
    "descend_contact_m": .005,  # achieved mount height above commanded after a descend step: contact
    "move_max_m": .8,          # move_to/move_pose distance cap (v2: 0.35 m); duration stretches to keep joint speed
    # With matrix/state_history (every control step of the chunk), in control steps:
    "chunk_skip_steps": 6,     # a new chunk's first command jumps; don't read contact there
    "contact_steps": 8,        # contact must persist this long (0.5 s)
    "settle_steps": 8,         # gripper commanded closed this long before "stopped short" counts
    "grasp_steps": 15,         # held steady this long: until="grasped" fires (1 s)
    "still_steps": 10,         # a still tail at least this long gives a load reading (last 6 steps averaged)
}
UNTIL = ("time", "grasped", "released")
# Grasp aids for the RoboLab grasp benchmark (config grasp_aids). Robot constants only: the fingertips are a fixed
# offset from the mount the kinematics already give, and the close-ups are crops of the cameras the planner sees.
READ_TOOLS = ("locate", "locate_many")
GRIPPER_SETTLE_STEPS = 20  # a close takes about 19 control steps in free air  # tools that observe only: no motion, no robot time
GRASP_AIDS = ("fingertips", "closeup")
FINGERTIP_OFFSET_M = .15   # mount to the fingertip ends along base_link x; the lowest recorded close
                           # left the mount 0.151 m over the table
MAX_OPENING_M = .085       # Robotiq 2F-85 stroke
CLOSEUP_RADIUS_M = .15     # a move ending with the fingertips this near the last located point brings close-ups
CLOSEUP_PX = 320           # exterior crop side in native pixels, centred where the fingertip midpoint projects
WRIST_CLOSEUP = (.30, .30, .95, 1.)  # normalized box of the wrist image that holds the fingertips and the gap
                                     # between them (the camera moves with the gripper)
VLA_KEYS = {"observation/image", *CAMERA_KEYS.values(), "observation/joint_position",
            "observation/gripper_position", "session_id", "matrix/benchmark", "matrix/slot",
            "matrix/env_id", "matrix/step", "matrix/episode"}


def motion_budget(obs):
    """Use the simulator's motion clock; older clients may omit the budget."""
    keys = ("matrix/motion_time_limit_s", "matrix/control_hz")
    if not any(key in obs for key in keys):
        return None
    limit, hz, step = (float(obs[key]) for key in (*keys, "matrix/step"))
    if (not all(math.isfinite(v) for v in (limit, hz, step))
            or limit <= 0 or hz <= 0 or step < 0 or not step.is_integer()):
        raise ValueError("Invalid simulator motion budget")
    remaining = max(0., limit - step / hz)
    if remaining >= 30:
        return None
    text = (f"URGENT: Only {remaining:.1f} seconds of motion remain. "
            "Minimize movements made only to explore or inspect; prioritize actions that advance the task. "
            "Retry when needed. Think carefully—thinking does not consume motion time. "
            "Urgency does not mean moving faster.")
    return text, dict(limit_s=limit, elapsed_s=step/hz, remaining_s=remaining,
                      urgent=remaining < 30, control_step=int(step))


def image_block(rgb, scale=1):
    image = Image.fromarray(rgb)
    if scale != 1:
        image = image.resize((image.width*scale, image.height*scale), Image.LANCZOS)
    # Equal scaling preserves normalized pointing coordinates. Keep enough detail
    # for correspondence; the stock composite is passed to FLUX unchanged.
    if image.width > 1280:
        image.thumbnail((1280, 1280))
    out = io.BytesIO()
    image.save(out, format="JPEG", quality=90)
    return ("image", base64.b64encode(out.getvalue()).decode("ascii"))


def state(obs):
    q = finite(obs["observation/joint_position"], (7,), "joint_position")
    grip = finite(obs["observation/gripper_position"], (1,), "gripper_position")[0]
    if not 0 <= grip <= 1:
        raise ValueError("gripper_position outside [0,1]")
    return q, float(grip)


def validate_obs(obs, mode):
    state(obs)
    if mode == "v3" and "matrix/state_history" in obs:
        history = np.asarray(obs["matrix/state_history"], dtype=float)
        if (history.ndim != 2 or history.shape[1] != 9 or not len(history) or not np.isfinite(history).all()
                or np.any(np.diff(history[:, 0]) != 1) or history[-1, 0] != obs.get("matrix/step")):
            raise ValueError("matrix/state_history must be consecutive finite [step, 7 joints, gripper] rows "
                             "ending at matrix/step")
    if not isinstance(obs.get("prompt"), str) or not obs["prompt"].strip():
        raise ValueError("prompt is required")
    for key in ["observation/image", *CAMERA_KEYS.values()]:
        rgb = np.asarray(obs[key])
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 2:
            raise ValueError(f"{key} must be a uint8 RGB image")
    if mode in ("v2", "v3", "llm-only"):
        for side in ("left", "right"):
            calibration(obs, side)


def number(args, key, default, low, high):
    value = args.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        raise ValueError(f"{key} must be a number in [{low},{high}]")
    return float(value)


def execution_settings(config, mode):
    horizon = config.get("open_loop_horizon", 8 if mode == "llm-only" else HORIZON)
    speed = config.get("move_speed_multiplier", 4.)
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon not in (1, 2, 4, 8, 16, 32):
        raise ValueError("open_loop_horizon must be one of 1,2,4,8,16,32")
    if horizon != HORIZON and mode != "llm-only":
        raise ValueError("short execution horizons currently require llm-only mode")
    if isinstance(speed, bool) or not isinstance(speed, (float, int)) or not np.isfinite(speed) or speed < 1:
        raise ValueError("move_speed_multiplier must be finite and >= 1")
    if "gripper_settle_steps" in config:
        raise ValueError("Configure gripper timing with move_speed_multiplier, not gripper_settle_steps")
    settle = max(1, math.ceil((HORIZON / speed) / horizon)) * horizon
    return horizon, float(speed), settle


class Episode:
    def __init__(self, planner, vla, robot, mode="v2", record=lambda **row: None, options=None, opening=None,
                 aids=None, graspgenx=None, locator=None):
        self.planner, self.vla, self.robot = planner, vla, robot
        # The request key the planner's opening message comes from; None means the task prompt itself.
        self.opening = opening
        self.aids = {k: bool((aids or {}).get(k)) for k in GRASP_AIDS}
        self.last_located = None
        self.closeup_due = False
        self.mode, self.record = mode, record
        self.options = {**V3_DEFAULTS, "on_budget": "hold", "multi_locate": False, "move_path": False, "no_done": False,
                        **(options or {})}
        self.horizon, self.move_speed_multiplier, self.gripper_settle_steps = execution_settings(self.options, mode)
        self.graspgenx = graspgenx
        self.locator = locator
        self.allowed = {t["name"] for t in tools(mode, graspgenx=graspgenx is not None,
                                                 multi_locate=self.options["multi_locate"], locator=locator is not None,
                                                 move_path=self.options["move_path"], no_done=self.options["no_done"])}
        self.started = False
        self.stopped = None
        self.active = None
        self.pending = []
        self.gripper_command = None
        self.vla_calls = 0
        # Commanded-vs-achieved state (v3): the chunk just sent and what the gripper/arm did with it.
        self.last_rows = None
        self.prev_grip = None
        self.holding = False
        self.short_streak = 0
        self.payload = None
        self.load = None
        self.handback = False
        self.last_step = None
        self.prev_row = None
        self.closed_run = 0
        self.hold_grip = None
        self.recent_grip = deque(maxlen=self.options["grasp_steps"])
        self.grasp_ready = False
        # Different planner servers may share one VLA server and
        # receive identical RoboLab IDs. Scope its history to this exact episode.
        self.upstream_session_id = "harness-" + uuid.uuid4().hex

    def evidence(self, obs):
        q, gripper = state(obs)
        xyz, R = self.robot.fk(q)
        out = {"joints": q.tolist(), "gripper_measured_closed_fraction": gripper,
               "gripper_base_xyz": xyz.tolist(), "base_link_rotation_matrix": R.tolist()}
        if self.aids["fingertips"]:
            out["fingertips"] = self.fingertips(q, gripper)
        if self.mode != "v3":
            return {**out, "grasp_verified": False}
        return {**out, "gripper": {"commanded": self.gripper_command, "measured": gripper,
                                   "closed_reference": self.options["closed_reference"]}}

    def fingertips(self, q, grip):
        """Where the fingers are, from the joints: the mount pose plus the fixed finger offset."""
        xyz, R = self.robot.fk(q)
        closing = R[:2, 1]  # the fingers close along base_link y
        return {"midpoint_xyz": np.round(xyz+FINGERTIP_OFFSET_M*R[:, 0], 4).tolist(),
                "closing_direction_deg": round(float(np.degrees(np.arctan2(closing[1], closing[0]))) % 180, 1),
                "tilt_deg": round(float(np.degrees(np.arccos(np.clip(-R[2, 0], -1, 1)))), 1),
                "opening_m": round(MAX_OPENING_M*(1-grip), 4)}

    def closeups(self, obs):
        """Enlarged full-resolution crops around the fingertips: each exterior camera, then the wrist camera."""
        q, grip = state(obs)
        tip = np.asarray(self.fingertips(q, grip)["midpoint_xyz"])
        blocks = []
        for side in ("left", "right"):
            rgb = np.asarray(obs[CAMERA_KEYS[side]])
            h, w = rgb.shape[:2]
            K, T = calibration(obs, side)
            local = T[:3, :3].T @ (tip-T[:3, 3])
            u, v = (K @ local)[:2]/local[2] if local[2] > 0 else (-1., -1.)
            if not (0 <= u < w and 0 <= v < h):
                blocks.append(("text", f"{side.upper()} close-up omitted: the fingertips are outside this view."))
                continue
            x0 = int(np.clip(round(u)-CLOSEUP_PX//2, 0, max(w-CLOSEUP_PX, 0)))
            y0 = int(np.clip(round(v)-CLOSEUP_PX//2, 0, max(h-CLOSEUP_PX, 0)))
            crop = rgb[y0:y0+CLOSEUP_PX, x0:x0+CLOSEUP_PX]
            n = lambda x, y: [round(x/(w-1)*1000), round(y/(h-1)*1000)]
            blocks += [("text", f"{side.upper()} close-up, enlarged 2x: region {n(x0, y0)} to "
                                f"{n(x0+crop.shape[1]-1, y0+crop.shape[0]-1)} of the {side.upper()} image "
                                f"(normalized 0..1000); the fingertip midpoint projects to {n(u, v)}."),
                       image_block(np.ascontiguousarray(crop), 2)]
        rgb = np.asarray(obs[CAMERA_KEYS["wrist"]])
        h, w = rgb.shape[:2]
        x0, y0, x1, y1 = (round(f*s) for f, s in zip(WRIST_CLOSEUP, (w, h, w, h)))
        crop = np.ascontiguousarray(rgb[y0:y1, x0:x1])
        scale = 2 if max(crop.shape[:2]) < 640 else 1
        blocks += [("text", f"WRIST close-up{', enlarged 2x' if scale == 2 else ''}: region "
                            f"{[round(1000*f) for f in WRIST_CLOSEUP[:2]]} to {[round(1000*f) for f in WRIST_CLOSEUP[2:]]} "
                            "of the WRIST image, where the fingertips are."),
                   image_block(crop, scale)]
        return blocks

    def blocks(self, obs):
        blocks = []
        for side, key in CAMERA_KEYS.items():
            rgb = np.asarray(obs[key])
            h, w = rgb.shape[:2]
            blocks += [("text", f"{side.upper()} camera, native {w}x{h}; normalized [x,y] 0..1000:"),
                       image_block(rgb)]
        if self.closeup_due:
            self.closeup_due = False
            blocks += self.closeups(obs)
        blocks.append(("text", json.dumps({**self.evidence(obs), "control_step": obs["matrix/step"],
                                             "vla_calls": self.vla_calls})))
        budget = motion_budget(obs) if self.options.get("motion_urgency", False) else None
        if budget is not None:
            text, timing = budget
            blocks.append(("text", text))
            self.record(event="motion_budget", **timing, text=text)
        return blocks

    def hold(self, obs):
        q, grip = state(obs)
        # A grasp can block closure. Keep the commanded value, not an intermediate
        # measured width that binarization would turn into an unintended release.
        if self.gripper_command is None:
            self.gripper_command = float(grip > .5)
        return np.tile(np.r_[q, self.gripper_command], (self.horizon, 1)).astype(np.float32)

    def chunk_states(self, obs):
        """The achieved state after each commanded row of the last chunk, if the client sent them."""
        history = obs.get("matrix/state_history")
        if history is None or self.last_step is None:
            return None
        history = np.asarray(history, dtype=float)
        index = {int(step): k for k, step in enumerate(history[:, 0])}
        wanted = [self.last_step+1+i for i in range(len(self.last_rows))]
        if not all(step in index for step in wanted):
            return None
        rows = history[[index[step] for step in wanted]]
        return rows[:, 1:8], rows[:, 8]

    def observe(self, obs):
        """Compare the chunk just executed with the state(s) it produced (v3 only)."""
        if self.mode != "v3" or self.last_rows is None:
            return []
        q, grip = state(obs)
        t = round(obs["matrix/step"]/FPS, 3)
        states = self.chunk_states(obs)
        events, excess = self.observe_steps(*states) if states else self.observe_boundary(q, grip, t)
        self.prev_grip = grip
        for event in events:
            event.setdefault("robot_s", t)
        row = [t, int(self.last_rows[-1, 7] > .5), round(grip, 4), round(excess, 4)]
        self.record(event="boundary", step=obs["matrix/step"], trace=row, events=events,
                    per_step=states is not None)
        if self.active is not None:
            self.active["trace"].append(row)
            self.active["events"] += events
            self.active["held"] = self.active["held"] or self.holding
        return events

    def observe_boundary(self, q, grip, t):
        """Only the state at the end of the chunk is known: compare it with the chunk's last command."""
        o, rows = self.options, self.last_rows
        gap = float(np.linalg.norm(rows[-1, :7]-q))
        still = float(np.ptp(rows[:, :7], axis=0).max()) < 1e-6
        excess = max(0., gap-o["lag_steps"]*float(np.linalg.norm(rows[-1, :7]-rows[-2, :7])))
        closed = bool(np.all(rows[:, 7] > .5))  # commanded closed for the whole chunk
        short = grip < o["closed_reference"]-o["gripper_margin"]
        moved_in = self.prev_grip is not None and grip >= self.prev_grip+o["gripper_margin"]
        events = []
        if closed and short:
            self.short_streak = self.short_streak+1 if self.short_streak and not moved_in else 1
            if not self.holding:
                self.holding = True
                events.append({"kind": "closed_on_object"})
        else:
            self.short_streak = 0
        if self.holding and closed and moved_in:
            events.append({"kind": "slipped"})
            self.holding = short
        if rows[-1, 7] < .5:
            self.holding, self.payload = False, None
        if still:
            # Holding still: the sag below the command is the load in the hand (or a push).
            events += self.weigh(gap, closed, t)
        elif excess > o["contact_gap_rad"]:
            events.append({"kind": "contact", "gap_rad": round(excess, 4)})
        self.grasp_ready = self.short_streak >= 2
        return events, excess

    def observe_steps(self, joints, grips):
        """Every step of the chunk is known: compare each commanded row with the state it produced."""
        o, rows = self.options, self.last_rows
        n = len(rows)
        times = np.round((self.last_step+1+np.arange(n))/FPS, 3)
        gap = np.linalg.norm(rows[:, :7]-joints, axis=1)
        before = np.vstack((rows[:1, :7] if self.prev_row is None else self.prev_row[None, :7], rows[:-1, :7]))
        excess = np.maximum(0., gap-o["lag_steps"]*np.linalg.norm(rows[:, :7]-before, axis=1))
        excess[:o["chunk_skip_steps"]] = 0
        ref, margin = o["closed_reference"], o["gripper_margin"]
        events, run = [], 0
        for i in range(n):
            run = run+1 if excess[i] > o["contact_gap_rad"] else 0
            if run == o["contact_steps"]:
                start = i-run+1
                events.append({"kind": "contact", "robot_s": float(times[start]),
                               "gap_rad": round(float(excess[start:i+1].max()), 4)})
            closed, g = rows[i, 7] > .5, float(grips[i])
            self.closed_run = self.closed_run+1 if closed else 0
            self.recent_grip.append(g)
            if not closed:
                self.holding, self.payload, self.hold_grip = False, None, None
                continue
            recent = list(self.recent_grip)[-4:]
            steady = len(recent) == 4 and max(recent)-min(recent) < margin/2
            short = g < ref-margin
            if not self.holding and short and steady and self.closed_run >= o["settle_steps"]:
                self.holding, self.hold_grip = True, g
                events.append({"kind": "closed_on_object", "robot_s": float(times[i])})
            elif self.holding and g >= self.hold_grip+margin:
                events.append({"kind": "slipped", "robot_s": float(times[i])})
                self.holding, self.hold_grip = short, g
        recent = list(self.recent_grip)
        self.grasp_ready = (self.holding and self.closed_run >= o["grasp_steps"]
                            and len(recent) == o["grasp_steps"] and max(recent)-min(recent) < margin)
        moving = np.any(np.abs(rows[:, :7]-rows[-1, :7]) > 1e-6, axis=1)
        tail = n-1-int(np.flatnonzero(moving).max()) if moving.any() else n
        if tail >= o["still_steps"]:
            # The arm held still at the end of the chunk: average its sag once settled.
            events += self.weigh(float(gap[-6:].mean()), bool(np.all(rows[-tail:, 7] > .5)), float(times[-1]))
        return events, float(excess.max())

    def weigh(self, sag, closed, t):
        payload = sag > self.options["load_floor_rad"]
        events = []
        if self.payload and closed and not payload:
            events.append({"kind": "load_lost", "robot_s": t})
            self.holding = False
        self.payload = payload
        self.load = {"sag_rad": round(sag, 5), "robot_s": t}
        if self.active is not None:
            self.active["load"] = self.load  # weighed during this call, so it belongs in its result
        return events

    def stop_early(self, obs, events):
        a = self.active
        if self.mode != "v3" or a is None or not a["remaining"]:
            return
        kinds = {e["kind"] for e in events}
        if a["name"] == "vla_act":
            if a["until"] == "grasped" and self.grasp_ready:
                a["stop_reason"] = "grasped"
            elif a["until"] == "released" and a["held"] and self.last_rows[-1, 7] < .5:
                a["stop_reason"] = "released"
        elif a["name"] == "descend" and a["executed"]:
            q, _ = state(obs)
            z = float(self.robot.fk(q)[0][2])
            if z-a["target_z"] > self.options["descend_contact_m"]:
                a["stop_reason"], a["contact_z"] = "contact", round(z, 4)
            elif kinds & {"slipped", "load_lost"}:
                a["stop_reason"] = sorted(kinds & {"slipped", "load_lost"})[0]
        if "stop_reason" in a:
            a["remaining"] = 0

    def complete(self, obs):
        if self.active is None:
            return
        a = self.active
        if "deadline_steps" in a and a["executed"]:
            q, _ = state(obs)
            position, orientation = self.robot.fk(q)
            position_error = float(np.linalg.norm(position-a["target_xyz"]))
            rotation_error = float(np.linalg.norm(rotvec(a["target_rotation"] @ orientation.T)))
            reached = (position_error <= MOVE_POSITION_TOLERANCE_M
                       and rotation_error <= MOVE_ROTATION_TOLERANCE_RAD)
            elapsed = a["executed"] * self.horizon
            # Ignore errors already within tolerance. Require net improvement
            # against the best meaningful residual, so jitter cannot keep a
            # stationary arm alive indefinitely. Start only after the trajectory.
            residual = (max(position_error / MOVE_POSITION_TOLERANCE_M - 1, 0)
                        + max(rotation_error / MOVE_ROTATION_TOLERANCE_RAD - 1, 0))
            near_target = (position_error <= MOVE_NEAR_POSITION_M
                           and rotation_error <= MOVE_NEAR_ROTATION_RAD)
            stall_limit = MOVE_NEAR_STALL_CHUNKS if near_target else MOVE_STALL_CHUNKS
            stalled = False
            if elapsed >= a["trajectory_steps"]:
                if "progress_reference" not in a:
                    a.update(progress_reference=residual, stalled_chunks=0)
                elif a["progress_reference"] - residual >= MOVE_MIN_PROGRESS:
                    a.update(progress_reference=residual, stalled_chunks=0)
                else:
                    a["stalled_chunks"] += 1
                stalled = a["stalled_chunks"] >= stall_limit
            a["arrival"] = dict(target_reached=reached, position_error_m=position_error,
                                orientation_error_rad=rotation_error, elapsed_sim_s=elapsed/FPS,
                                requested_duration_s=a["requested_duration_s"],
                                deadline_sim_s=a["deadline_steps"]/FPS,
                                target_xyz=a["target_xyz"].tolist(), actual_xyz=position.tolist(),
                                stalled_chunks=a.get("stalled_chunks", 0),
                                near_target=near_target, stall_chunk_limit=stall_limit)
            self.record(event="move_progress", call_id=a["id"], step=obs["matrix/step"],
                        residual_tolerance_units=residual,
                        trajectory_finished=elapsed >= a["trajectory_steps"], **a["arrival"])
            if reached or elapsed >= a["deadline_steps"] or stalled:
                a["remaining"] = 0
                a["move_stop_reason"] = ("target_reached" if reached else
                                         "duration_exhausted" if elapsed >= a["deadline_steps"] else "stalled")
            elif not a["remaining"]:
                # Keep the FINAL target, never the current measured position, while catching up.
                a["rows"] = np.tile(a["rows"][-1], (self.horizon, 1))
                a["offset"] = 0
                a["remaining"] = 1
        if a["remaining"]:
            return
        active, self.active = self.active, None
        result = {"ok": True, "action": active["name"], "chunks_executed": active["executed"],
                  "evidence": self.evidence(obs)}
        if active["name"] == "grasp_object":
            try:
                active["routine"].check(active["offset"], *state(obs))
            except ValueError as exc:
                active["error"] = str(exc)
            grip = state(obs)[1]
            result.update(active["details"], ok="error" not in active,
                          grasp_verified=False, closure_obstructed=.02 < grip < .98)
            if "error" in active:
                result["error"] = active["error"]
        if self.mode == "v3":
            default = "max_s" if active["name"] == "vla_act" else "distance" if active["name"] == "descend" else "done"
            result.update(stop_reason=active.get("stop_reason", default), trace=active["trace"],
                          events=active["events"])
            if "load" in active:
                result["load"] = active["load"]
            if active["name"] == "descend":
                result["contact_z"] = active.get("contact_z")
                result["descended_m"] = round(active["descended"], 4)
                if "ik_error" in active:
                    result["ik_error"] = active["ik_error"]
        if "arrival" in active:
            result.update(active["arrival"], ok=active["arrival"]["target_reached"],
                          stop_reason=active["move_stop_reason"])
            if not result["ok"]:
                result["error"] = ("Target not reached: progress stalled after the trajectory finished. "
                                   "Inspect the remaining pose error and choose a revised move."
                                   if active["move_stop_reason"] == "stalled" else
                                   "Target not reached within requested duration; allow more time or choose an easier move.")
        if self.aids["closeup"] and active["name"] in ("move_to", "move_pose", "move_path") and self.last_located is not None:
            gap = float(np.linalg.norm(np.asarray(self.fingertips(*state(obs))["midpoint_xyz"])-self.last_located))
            if gap <= CLOSEUP_RADIUS_M:
                self.closeup_due = True
                result["closeup"] = {"included": True, "fingertips_to_last_located_m": round(gap, 3)}
        self.pending.append((active["id"], json.dumps(result)))
        self.record(event="primitive_completed", call_id=active["id"], result=result)

    @staticmethod
    def count(args):
        n = args.get("max_chunks", 1)
        if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= 4:
            raise ValueError("max_chunks must be an integer in [1,4]")
        return n

    def execute(self, cid, name, args, obs):
        if name not in self.allowed:
            raise ValueError(f"tool {name!r} unavailable in {self.mode}")
        q, grip = state(obs)
        if name == "done":
            self.stopped = "done"
            return {"ok": True, "summary": str(args.get("summary", "")), "simulator_success": "not asserted"}
        if name == "locate":
            if self.locator is not None:
                picked = self.locator.pick(obs, [str(args["object"])])[0]
                if isinstance(picked, str):
                    raise ValueError(picked)
                args = {**args, "left_xy": picked[0], "right_xy": picked[1]}
            result = {**locate(obs, args["left_xy"], args["right_xy"]), "object": str(args["object"])}
            if self.locator is not None:
                result.update(left_xy=args["left_xy"], right_xy=args["right_xy"])
            self.last_located = np.asarray(result["xyz"])
            return result
        if name == "locate_many":
            points = args.get("points")
            if not isinstance(points, list) or not 1 <= len(points) <= 12:
                raise ValueError("locate_many takes 1 to 12 points")
            if self.locator is not None:  # one locator request picks every point of the call
                picks = self.locator.pick(obs, [str(p.get("object") if isinstance(p, dict) else p) for p in points])
                points = [{"object": str(p.get("object") if isinstance(p, dict) else p), "error": pick}
                          if isinstance(pick, str) else
                          {"object": str(p.get("object") if isinstance(p, dict) else p), "left_xy": pick[0], "right_xy": pick[1]}
                          for p, pick in zip(points, picks)]
            out = []
            for point in points:
                try:
                    if "error" in point:
                        raise ValueError(point["error"])
                    found = {**locate(obs, point["left_xy"], point["right_xy"]), "object": str(point["object"])}
                    if self.locator is not None:
                        found.update(left_xy=point["left_xy"], right_xy=point["right_xy"])
                    self.last_located = np.asarray(found["xyz"])
                except (ValueError, TypeError, KeyError) as exc:
                    found = {"object": str(point.get("object") if isinstance(point, dict) else point), "error": str(exc)}
                out.append(found)
            return {"ok": any("xyz" in p for p in out), "points": out}
        if name == "grasp_object":
            from .graspgenx import select_scene
            from .grasp_motion import GraspMotion
            if grip > .01:
                raise ValueError("grasp_object requires a fully open gripper; use release, then observe")
            pc, scene, selection = select_scene(obs, args)
            started = time.perf_counter()
            predictions = self.graspgenx.propose(pc)
            self.record(event="graspgenx_request", latency_s=time.perf_counter()-started,
                        call_id=cid, step=obs.get("matrix/step"), start_joints=q.tolist(), start_gripper=float(grip),
                        selection=selection, proposals=len(predictions["grasps"]), timing=predictions["timing"],
                        grasps_robot_root=predictions["grasps"].tolist(), scores=predictions["scores"].tolist(),
                        sources=predictions.get("sources"))
            routine = GraspMotion.plan(self.robot, q, predictions["grasps"], predictions["scores"], scene,
                                       record=lambda **row: self.record(call_id=cid, **row))
            chunks = len(routine.rows)//self.horizon

            self.active = {"id": cid, "name": name, "remaining": chunks, "chunks": chunks,
                           "executed": 0, "rows": routine.rows, "offset": 0, "routine": routine,
                           "prompt": None, "trace": [], "events": [], "held": False,
                           "details": {**routine.summary, "selection": selection}}
            return None
        rows, prompt, chunks, extra = None, None, 1, {}
        if name == "vla_act":
            prompt = args["prompt"]
            if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 2000:
                raise ValueError("vla_act.prompt must be a nonempty string of at most 2000 characters")
            if self.mode == "v3":
                until = args.get("until", "time")
                if until not in UNTIL:
                    raise ValueError(f"until must be one of {UNTIL}")
                chunks = math.ceil(number(args, "max_s", 10, 2, 20)*FPS/HORIZON)
                extra = {"until": until}
            else:
                chunks = self.count(args)
        elif name == "hold":
            chunks = self.count(args) * (HORIZON // self.horizon)
        elif name == "descend":
            max_m = number(args, "max_m", .1, .01, .3)
            if self.robot.fk(q)[0][2]-max_m < -.05:
                raise ValueError("descend would go below the workspace floor; use a smaller max_m")
            chunks = math.ceil(max_m/self.options["descend_step_m"]-1e-9)
            extra = {"max_m": max_m, "descended": 0., "target_z": None}
        elif name in ("set_gripper", "release"):
            closed = 0 if name == "release" else args["closed"]
            if isinstance(closed, bool) or closed not in (0, 1):
                raise ValueError("closed must be 0 (open) or 1 (closed)")
            self.gripper_command = float(closed)
            chunks = self.gripper_settle_steps // self.horizon
            rows = np.tile(self.hold(obs), (chunks, 1))
            self.record(event="gripper_schedule", call_id=cid, closed=closed,
                        settle_steps=self.gripper_settle_steps, control_hz=FPS,
                        move_speed_multiplier=self.move_speed_multiplier,
                        open_loop_horizon=self.horizon)
        elif name == "move_path":
            waypoints = args.get("waypoints")
            if not isinstance(waypoints, list) or not 1 <= len(waypoints) <= 6:
                raise ValueError("move_path takes 1 to 6 waypoints")
            if sum(float(w.get("duration_s", 1.5)) for w in waypoints) > 16:
                raise ValueError("move_path is limited to 16 robot seconds in all")
            seed, grip, rows = q.copy(), float(self.hold(obs)[0, 7]), []
            for i, w in enumerate(waypoints):
                segment = self.robot.path(seed, w["xyz"], w.get("quaternion_wxyz"), float(w.get("duration_s", 1.5)), 1,
                                          duration_scale=self.move_speed_multiplier, enforce_speed_limit=False)
                rows += [np.r_[joints, grip] for joints in segment]
                seed = segment[-1]
                if "gripper" in w:
                    if isinstance(w["gripper"], bool) or w["gripper"] not in (0, 1):
                        raise ValueError(f"waypoint {i+1}: gripper must be 0 (open) or 1 (closed)")
                    if float(w["gripper"]) != grip:  # let the fingers finish before the next segment
                        grip = float(w["gripper"])
                        # the fingers physically take ~19 steps to close, whatever the move speed
                        rows += [np.r_[seed, grip]] * max(GRIPPER_SETTLE_STEPS, self.gripper_settle_steps)
            while len(rows) % self.horizon:
                rows.append(rows[-1].copy())
            self.gripper_command = grip
            rows = np.asarray(rows, dtype=np.float32)
            chunks = len(rows)//self.horizon
        elif name in ("move_to", "move_pose"):
            quaternion = args["quaternion_wxyz"] if name == "move_pose" else None
            requested = args.get("duration_s", 3.)
            path = self.robot.path(q, args["xyz"], quaternion, requested, 1,
                                   max_move=self.options["move_max_m"] if self.mode == "v3" else .35,
                                   duration_scale=self.move_speed_multiplier, enforce_speed_limit=False)
            deadline_steps = math.ceil(math.ceil(requested*FPS)/self.horizon)*self.horizon
            extra = dict(deadline_steps=deadline_steps, requested_duration_s=requested,
                         target_xyz=np.asarray(args["xyz"], dtype=float),
                         target_rotation=self.robot.fk(q)[1] if quaternion is None else rotation(quaternion))
            motion_steps = len(path)
            padding = (-motion_steps) % self.horizon
            if padding:
                path = np.vstack((path, np.tile(path[-1], (padding, 1))))
            extra["trajectory_steps"] = len(path)
            self.record(event="move_schedule", call_id=cid, requested_duration_s=requested,
                        move_speed_multiplier=self.move_speed_multiplier,
                        scaled_duration_s=requested/self.move_speed_multiplier,
                        motion_steps=motion_steps, padding_steps=padding, control_hz=FPS,
                        open_loop_horizon=self.horizon, deadline_steps=deadline_steps,
                        joint_speed_limit_enforced=False,
                        position_tolerance_m=MOVE_POSITION_TOLERANCE_M,
                        orientation_tolerance_rad=MOVE_ROTATION_TOLERANCE_RAD)
            gripper = self.hold(obs)[0, 7]
            rows = np.column_stack((path, np.full(len(path), gripper))).astype(np.float32)
            chunks = len(rows)//self.horizon
        self.active = {"id": cid, "name": name, "remaining": chunks, "chunks": chunks, "executed": 0,
                       "rows": rows, "prompt": prompt, "offset": 0, "trace": [], "events": [], "held": False,
                       **extra}
        return None

    def flux(self, obs, prompt):
        # Forward the original composite/native images and identities. Only
        # the instruction changes; filter away calibration and extra inputs.
        forwarded = {k: v for k, v in obs.items() if k in VLA_KEYS}
        forwarded["prompt"] = prompt
        forwarded["session_id"] = self.upstream_session_id
        started = time.perf_counter()
        error = None
        try:
            raw = np.asarray(self.vla.infer(forwarded), dtype=np.float32)
        except Exception as exc:
            error = type(exc).__name__
            raise
        finally:
            self.record(event="vla_request", step=obs["matrix/step"],
                        latency_s=time.perf_counter()-started, error=error)
        if raw.ndim != 2 or raw.shape[0] < HORIZON or raw.shape[1] != 8 or not np.isfinite(raw).all():
            raise ValueError("VLA must return at least 32 finite rows of 8 joint-position/gripper values")
        action = raw[:HORIZON].copy()
        # Same binarization as Cosmos3Client; learned outputs can overshoot
        # [0,1] and still denote an unambiguous native binary command.
        action[:, 7] = (action[:, 7] > .5).astype(np.float32)
        self.vla_calls += 1
        return action

    def descend_rows(self, obs, a):
        q, _ = state(obs)
        p = self.robot.fk(q)[0]
        step = min(self.options["descend_step_m"], a["max_m"]-a["descended"])
        # One second of motion, then the rest of the chunk still, so the boundary
        # comparison sees resistance rather than tracking lag.
        path = self.robot.path(q, p-[0, 0, step], None, 1., HORIZON)[:HORIZON]
        a["target_z"] = float(self.robot.fk(path[-1])[0][2])
        a["descended"] += step
        return np.column_stack((path, np.full(HORIZON, self.hold(obs)[0, 7]))).astype(np.float32)

    def infer(self, obs):
        self.stop_early(obs, self.observe(obs))
        self.complete(obs)  # a newly observed state, after the final chunk ran
        if self.active is None and self.stopped is None:
            blocks = self.blocks(obs)
            if not self.started:
                text = obs["prompt"] if self.opening is None else obs.get(self.opening)
                if not isinstance(text, str) or not text.strip():
                    raise ValueError(f"{self.opening} is required for this task")
                self.planner.start(text, blocks)
                self.started = True
            for _ in range(4):
                calls, stop = self.planner.step(blocks, self.pending)
                self.pending = []
                self.record(event="planner", calls=calls, stop=stop, planner_calls=self.planner.calls)
                if stop not in (None, "retry"):
                    self.stopped = stop
                    if stop == "budget" and self.options["on_budget"] == "vla_continue":
                        # Out of planner calls: FLUX carries on with the episode's own instruction.
                        self.stopped, self.handback = "budget_vla_continue", True
                        self.record(event="primitive", call_id="budget_handback", name="vla_act",
                                    args={"prompt": obs["prompt"], "handback": True}, result=None)
                    break
                if not calls:
                    break
                writes = 0
                for index, (cid, name, args) in enumerate(calls):
                    # multi_locate: any number of reads (no motion, no robot time) plus one other tool per turn
                    reading = self.options["multi_locate"] and name in READ_TOOLS
                    if not reading:
                        writes += 1
                    if (index and not self.options["multi_locate"]) or (not reading and writes > 1):
                        result = {"ok": False, "error": ("not executed: one action per turn; locates may be batched"
                                                         if self.options["multi_locate"] else
                                                         "not executed: one tool per turn; reissue after observation")}
                    else:
                        try:
                            result = self.execute(cid, name, args, obs)
                        except (ValueError, TypeError, KeyError, np.linalg.LinAlgError) as exc:
                            result = {"ok": False, "error": str(exc)}
                    self.record(event="primitive", call_id=cid, name=name, args=args, result=result)
                    if result is not None:
                        self.pending.append((cid, json.dumps(result)))
                if self.active is not None or self.stopped is not None:
                    break
        action = self.hold(obs)
        instruction = "hold"
        if self.active is not None:
            a = self.active
            instruction = a["prompt"] or a["name"]
            if a["name"] == "vla_act":
                action = self.flux(obs, a["prompt"])
            elif a["name"] == "descend":
                try:
                    action = self.descend_rows(obs, a)
                except ValueError as exc:
                    # The next step down is out of IK reach. Raising here would fail the
                    # whole request (and RoboLab aborts every env in the batch), so stop
                    # where it is, holding, and report why in the result.
                    a["stop_reason"], a["ik_error"], a["remaining"] = "unreachable", str(exc), 1
                    action = self.hold(obs)
            elif a["rows"] is not None:
                try:
                    if a["name"] == "grasp_object":
                        a["routine"].check(a["offset"], *state(obs))
                    action = a["rows"][a["offset"]:a["offset"]+self.horizon].copy()
                    a["offset"] += self.horizon
                except ValueError as exc:
                    a["error"], a["remaining"] = str(exc), 1
                    action = self.hold(obs)
            a["remaining"] -= 1
            a["executed"] += 1
            self.gripper_command = float(action[-1, 7] > .5)
        elif self.handback:
            instruction = obs["prompt"]
            action = self.flux(obs, instruction)
            self.gripper_command = float(action[-1, 7] > .5)
        self.prev_row = None if self.last_rows is None else self.last_rows[-1]
        self.last_rows, self.last_step = action, obs["matrix/step"]
        self.record(event="action", step=obs["matrix/step"], instruction=instruction,
                    stopped=self.stopped, vla_calls=self.vla_calls, action=action.tolist())
        return {"action": action, "meta.instruction": instruction,
                "harness": {"stopped": self.stopped, "planner_calls": self.planner.calls,
                            "vla_calls": self.vla_calls}}
