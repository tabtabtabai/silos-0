import importlib.util
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


def module(name, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / (name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_install_checks_pin_and_preserves_conflicting_files(tmp_path, monkeypatch):
    install = module("install_client", monkeypatch)
    monkeypatch.setattr(sys, "argv", ["install_client.py", str(tmp_path)])
    monkeypatch.setattr(install.subprocess, "check_output", lambda *a, **kw: "wrong-revision")
    with pytest.raises(SystemExit):
        install.main()
    assert not (tmp_path / "policies").exists()
    monkeypatch.setattr(install.subprocess, "check_output", lambda *a, **kw: install.ROBOLAB_SHA)
    conflict = tmp_path / "sims/robolab/client_timing.py"
    conflict.parent.mkdir(parents=True)
    conflict.write_text("existing user file")
    with pytest.raises(SystemExit):
        install.main()
    assert conflict.read_text() == "existing user file"
    assert not (tmp_path / "policies").exists()  # preflight all destinations before copying
    conflict.unlink()
    install.main()
    install.main()  # identical reinstallation is safe
    assert (tmp_path / "policies/matrix/client.py").read_bytes() == (ROOT / "client/matrix/client.py").read_bytes()
    assert conflict.read_bytes() == (ROOT / "sims/robolab/client_timing.py").read_bytes()


def test_full_eval_preserves_120_by_10_and_gripper_override(monkeypatch):
    run = module("run_eval", monkeypatch)
    tasks = json.loads((ROOT / "configs/tasks.json").read_text())["tasks"]
    assert len(tasks) == len(set(tasks)) == 120
    commands = list(run.commands(Path("/sim"), "python", Path("/out"), tasks, "localhost", 8001))
    assert len(commands) == 120
    for task, cmd in zip(tasks, commands):
        assert cmd[cmd.index("--task") + 1] == task
        assert cmd[cmd.index("--num-envs") + 1] == "10"
        assert cmd[cmd.index("--num-runs") + 1] == "1"
        assert "--gripper-force-fix" in cmd
        assert cmd[cmd.index("--open-loop-horizon") + 1] == "8"
