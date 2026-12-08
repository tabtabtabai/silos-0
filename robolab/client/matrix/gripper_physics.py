"""Correct the stock RoboLab 2F-85 before Isaac Lab spawns it."""

from functools import wraps
from pathlib import Path, PurePosixPath


def configure_gripper(parse_env_cfg, get_output_dir, *, enabled=False):
    """Leave stock physics untouched unless this experiment is explicitly enabled."""
    if not isinstance(enabled, bool):
        raise ValueError("gripper force fix must be a boolean")
    return fix_stock_gripper(parse_env_cfg, get_output_dir) if enabled else parse_env_cfg


def _write_compliant_pad_layer(source_path, layer_path):
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics

    source = Usd.Stage.Open(str(Path(source_path).resolve()))
    if not source or not source.GetDefaultPrim():
        raise ValueError(f"Expected a robot USD with a default prim: {source_path}")

    root_path = source.GetDefaultPrim().GetPath()
    material_path = root_path.AppendPath("Gripper/Robotiq_2F_85/PhysicsMaterial")
    if not source.GetPrimAtPath(material_path).HasAPI(UsdPhysics.MaterialAPI):
        raise ValueError(f"Stock 2F-85 pad material missing from {source_path}")

    stage = Usd.Stage.CreateInMemory()
    layer = stage.GetRootLayer()
    layer.subLayerPaths = [source.GetRootLayer().identifier]
    stage.SetDefaultPrim(stage.GetPrimAtPath(root_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(source))
    UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(source))
    UsdPhysics.SetStageKilogramsPerUnit(stage, UsdPhysics.GetStageKilogramsPerUnit(source))

    material = stage.OverridePrim(material_path)
    material.CreateAttribute("physxMaterial:compliantContactStiffness", Sdf.ValueTypeNames.Float, custom=False).Set(20_000.0)
    material.CreateAttribute("physxMaterial:compliantContactDamping", Sdf.ValueTypeNames.Float, custom=False).Set(25.0)
    if not layer.Export(str(layer_path)):
        raise RuntimeError(f"Could not write compliant 2F-85 USD layer to {layer_path}")


def fix_stock_gripper(parse_env_cfg, get_output_dir):
    """Apply the verified 2F-85 drive and material settings when parsing a task."""
    @wraps(parse_env_cfg)
    def parse(*args, **kwargs):
        cfg = parse_env_cfg(*args, **kwargs)
        robot = getattr(cfg.scene, "robot", None)
        usd_path = getattr(getattr(robot, "spawn", None), "usd_path", None)
        if not usd_path or PurePosixPath(usd_path).name != "franka_robotiq_2f_85_flattened.usd":
            return cfg

        drive = robot.actuators["gripper"]
        if list(drive.joint_names_expr) != ["finger_joint"]:
            raise ValueError("Expected the stock 2F-85 drive to actuate only finger_joint")

        # The GPU velocity-limit solve can cancel the drive impulse at stock inertia.
        drive.armature = 0.02  # kg·m² at the driven hinge
        # Recovered squeeze at the USD's 16.5 N·m limit caused a carton release snag.
        drive.effort_limit = None  # Clear the deprecated alias for implicit actuators.
        drive.effort_limit_sim = 2.0  # N·m, applied by PhysX in both directions

        layer_path = Path(get_output_dir()).resolve() / "robotiq-2f85-compliant.usda"
        _write_compliant_pad_layer(usd_path, layer_path)
        robot.spawn = robot.spawn.replace(usd_path=str(layer_path))
        return cfg

    return parse
