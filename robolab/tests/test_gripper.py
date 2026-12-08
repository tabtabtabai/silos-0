from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest

from client.matrix import gripper_physics


@dataclass
class Spawn:
    usd_path: str

    def replace(self, **kwargs):
        return replace(self, **kwargs)


@pytest.mark.parametrize("options", [{}, {"enabled": False}])
def test_default_and_explicit_off_preserve_original_parser(monkeypatch, options):
    def unexpected(*args, **kwargs):
        raise AssertionError("disabled fix must not wrap the parser or write a USD layer")
    monkeypatch.setattr(gripper_physics, "fix_stock_gripper", unexpected)
    cfg = object()
    parse = lambda *args, **kwargs: cfg
    selected = gripper_physics.configure_gripper(parse, unexpected, **options)
    assert selected is parse
    assert selected("RubiksCubeTask", num_envs=3) is cfg


@pytest.mark.parametrize("stock", [True, False])
def test_gripper_fix_applies_only_to_stock_asset(monkeypatch, tmp_path, stock):
    name = "franka_robotiq_2f_85_flattened.usd" if stock else "franka_robotiq_2f140.usdc"
    spawn = Spawn(f"/assets/{name}")
    drive = SimpleNamespace(joint_names_expr=["finger_joint"], armature=None,
                            effort_limit=16.5, effort_limit_sim=None, stiffness=None, damping=None)
    arm = object()
    robot = SimpleNamespace(spawn=spawn, actuators={"gripper": drive, "arm": arm})
    cfg = SimpleNamespace(scene=SimpleNamespace(robot=robot), actions=object())
    actions = cfg.actions
    writes = []
    monkeypatch.setattr(gripper_physics, "_write_compliant_pad_layer",
                        lambda source, output: writes.append((source, output)))

    def parse(task, *, num_envs):
        assert task == "FoodPacking2BoxesTask" and num_envs == 5
        return cfg

    configured = gripper_physics.configure_gripper(parse, lambda: tmp_path, enabled=True)
    assert configured("FoodPacking2BoxesTask", num_envs=5) is cfg
    if stock:
        layer = tmp_path / "robotiq-2f85-compliant.usda"
        assert writes == [(spawn.usd_path, layer)]
        assert robot.spawn.usd_path == str(layer)
        assert (drive.armature, drive.effort_limit, drive.effort_limit_sim) == (0.02, None, 2.0)
    else:
        assert not writes and robot.spawn is spawn
        assert (drive.armature, drive.effort_limit, drive.effort_limit_sim) == (None, 16.5, None)
    assert robot.actuators["arm"] is arm and cfg.actions is actions
    assert drive.stiffness is None and drive.damping is None
