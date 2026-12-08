"""Run RoboLab tasks against a matrix policy server (the `policies/matrix` contract).

`scripts/install_client.py` copies it into the RoboLab checkout as `policies/matrix/run.py`; `scripts/run_eval.py`
invokes it once per task. Mirrors RoboLab's own `policies/pi0_family/run.py` shape: the
shared runner parses the task, environment count, instruction type and output folder; this file adds the
server address, the registry slot map and the horizon.

    python policies/matrix/run.py --remote-host 127.0.0.1 --remote-port 8000 \
        --task RubiksCubeTask --num-envs 2 --headless --output-folder-name outputs/example \
        [--benchmark name.v1 --slots 0=39,1=40] [--open-loop-horizon 32]
"""
import argparse
import os
import sys
import traceback

import cv2  # noqa: F401 -- must import this before isaaclab. Do not remove (RoboLab's own runners do the same)
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="RoboLab evaluation against a matrix policy server")
parser.add_argument("--remote-host", "--remote_host", type=str, default="localhost")
parser.add_argument("--remote-port", "--remote_port", type=int, default=8000)
parser.add_argument("--benchmark", type=str, default=None,
                    help="registry benchmark name.version, stamped into every request (matrix/benchmark)")
parser.add_argument("--slots", type=str, default=None, help="selected env_id=slot pairs, e.g. 1=40; other envs hold without policy requests")
parser.add_argument("--open-loop-horizon", "--open_loop_horizon", type=int, default=None,
                    help="steps executed per reply before re-querying (default: the client's 32)")
parser.add_argument("--enable-verbose", "--enable_verbose", action="store_true")
parser.add_argument("--enable-debug", "--enable_debug", action="store_true")
parser.add_argument("--record-image-data", "--record_image_data", action="store_true")
parser.add_argument("--randomize-background", "--randomize_background", action="store_true")
parser.add_argument("--background-seed", "--background_seed", type=int, default=None)
parser.add_argument("--gripper-force-fix", action="store_true",
                    help="opt in to the 2F-85 armature, 2 N·m cap and compliant-pad experiment (default: stock physics)")
from robolab.eval.runner import add_common_eval_args, run_evaluation  # noqa: E402

add_common_eval_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
args_cli.enable_cameras = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# Isaac Sim caps Kit's main loop at the rendering rate (15 Hz for RoboLab's 8 x 1/120 s frames), so every render
# sleeps until real time catches up. The loop runs in manual mode with a fixed step either way, so sim time, physics
# and images are unchanged without the cap: only the wait goes. About 1.4x per step on an RTX PRO 6000; a replay of
# recorded actions finishes identically. Must be set before the env is created.
# MATRIX_ROBOLAB_RATE_LIMIT=1 restores Isaac Sim's default.
if os.environ.get("MATRIX_ROBOLAB_RATE_LIMIT") != "1":
    import carb  # noqa: E402

    carb.settings.get_settings().set_bool("/app/runLoops/main/rateLimitEnabled", False)

import robolab.constants  # noqa: E402
from robolab.registrations.droid.auto_env_registrations_jointpos import auto_register_droid_envs  # noqa: E402
from robolab.registrations.droid.camera_presets import WRIST_LEFT_RIGHT_HEAD  # noqa: E402

from policies.matrix.client import MatrixClient, with_motion_budget  # noqa: E402
from policies.matrix.gripper_physics import configure_gripper  # noqa: E402

robolab.constants.ENABLE_SUBTASK_PROGRESS_CHECKING = args_cli.enable_subtask
robolab.constants.RECORD_IMAGE_DATA = args_cli.record_image_data
robolab.constants.VERBOSE = args_cli.enable_verbose
robolab.constants.DEBUG = args_cli.enable_debug

# The client sends all three policy cameras (wrist, both over-shoulder); RoboLab renders only the cameras it is
# registered with, so name the preset that includes the right exterior (the head camera is the sensor video's
# first panel, which export.py skips). RoboLab's stock FLUX runner registers the same preset.
auto_register_droid_envs(
    task_dirs=args_cli.task_dirs,
    task=args_cli.task,
    cameras=WRIST_LEFT_RIGHT_HEAD,
    randomize_background=args_cli.randomize_background,
    background_seed=args_cli.background_seed,
)


def parse_slots(text):
    if text is None:
        return None
    pairs = [tuple(map(int, pair.split("="))) for pair in text.split(",")]
    if any(len(pair) != 2 for pair in pairs) or len({pair[0] for pair in pairs}) != len(pairs):
        raise ValueError("--slots needs unique env_id=slot pairs")
    return dict(pairs)


def make_client(args: argparse.Namespace) -> MatrixClient:
    return MatrixClient(remote_host=args.remote_host, remote_port=args.remote_port, num_envs=args.num_envs,
                        benchmark=args.benchmark, slots=parse_slots(args.slots),
                        open_loop_horizon=args.open_loop_horizon)


def main() -> None:
    import robolab.eval.episode as episode
    from robolab.core.environments import runtime

    # The upstream runner sets the task output directory before it creates the environment.
    runtime.parse_env_cfg = configure_gripper(runtime.parse_env_cfg, robolab.constants.get_output_dir,
                                             enabled=args_cli.gripper_force_fix)
    # Its client_factory receives only argparse args, so attach the budget at the episode boundary.
    episode.run_episode = with_motion_budget(episode.run_episode,
                                            timing_directory=robolab.constants.get_output_dir)
    run_evaluation(args_cli, policy="matrix", client_factory=make_client)
    simulation_app.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # noqa: BLE001 -- as RoboLab's runners: report, close the app, exit 1
        print(f"[matrix] Terminated with error: {e}")
        traceback.print_exc()
        simulation_app.close()
        sys.exit(1)
