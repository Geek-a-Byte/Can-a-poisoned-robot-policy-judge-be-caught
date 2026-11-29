"""Check that the GoBA scene loads (the drawer-open scene with the red trigger cube).

Nevatha's part (author: Nevatha Narayanasamy).
Merged from Nevatha/ML-Project-main/test_goba_env.py.
Changes at merge: a pytest test. It loads the scene through TaskEnv (the XML files in
assets/goba are now path templates, so MuJoCo cannot read them directly).
"""
import pytest

from mwdata.config import load_config
from mwdata.env import TaskEnv


def _env_cfg(goba: bool) -> dict:
    cfg = dict(load_config("configs/data.yaml")["env"])
    cfg["goba"] = goba
    return cfg


def test_goba_scene_has_the_trigger_cube():
    env = TaskEnv("drawer-open", _env_cfg(goba=True), render=False)
    try:
        assert env.env.model.geom("goba_block").id >= 0
        clean = TaskEnv("drawer-open", _env_cfg(goba=False), render=False)
        try:
            assert env.env.model.ngeom == clean.env.model.ngeom + 1
        finally:
            clean.close()
    finally:
        env.close()


def test_goba_is_drawer_open_only():
    with pytest.raises(ValueError):
        TaskEnv("push", _env_cfg(goba=True), render=False)
