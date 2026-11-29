"""Load the library defenses from BackdoorBox and BackdoorBench without their full packages.

STAGING. Nothing in the main project imports this module.

Both libraries are cloned (not pip-installed) to third_party/, at fixed commits:
  git clone https://github.com/THUYimingLi/BackdoorBox third_party/BackdoorBox
  git -C third_party/BackdoorBox checkout af3afd1c0b172cbf4b0f8c030a9afa0fecc13fc1
  git clone https://github.com/SCLBD/BackdoorBench third_party/BackdoorBench
  git -C third_party/BackdoorBench checkout f02e3534645f0ee63d6848653062cd6c0d6c400d

Why a special loader:
- BackdoorBox: `import core` imports all attacks and defenses, which need dlib, CLIP,
  hdbscan, umap and more. The loader makes empty parent packages, so only the files
  that a defense imports are loaded (defenses/base.py and some core/utils files).
- BackdoorBench: defense/sau.py imports the BackdoorBench training framework at the top.
  The Shared_PGD class in that file does not use the framework (its docstring says so).
  The loader reads the file, takes only the Shared_PGD class, and runs that code
  without changes.
- BackdoorBox IBD_PSC calls .cuda() directly. `on_device()` sends those calls to
  another device when there is no GPU.

Licenses: BackdoorBox is GPL-2.0. BackdoorBench is CC BY-NC 4.0.
"""
from __future__ import annotations

import ast
import importlib
import sys
import types
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
BACKDOORBOX_DIR = ROOT / "third_party" / "BackdoorBox"
BACKDOORBENCH_DIR = ROOT / "third_party" / "BackdoorBench"
BACKDOORBOX_COMMIT = "af3afd1c0b172cbf4b0f8c030a9afa0fecc13fc1"
BACKDOORBENCH_COMMIT = "f02e3534645f0ee63d6848653062cd6c0d6c400d"

_BOX_PKG = "_backdoorbox_core"  # private name, so it cannot clash with another "core" package


def _require(path: Path, name: str) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"{name} is not at {path}. Clone it first; see the commands in staging/defenses/libs.py."
        )


def _empty_package(name: str, path: Path) -> None:
    """Register a package that has a search path but does not run its __init__.py."""
    if name in sys.modules:
        return
    mod = types.ModuleType(name)
    mod.__path__ = [str(path)]
    mod.__package__ = name
    sys.modules[name] = mod


def backdoorbox_module(rel: str) -> types.ModuleType:
    """Import one BackdoorBox module, for example "defenses.IBD_PSC" or "defenses.Spectral"."""
    core = BACKDOORBOX_DIR / "core"
    _require(core, "BackdoorBox")
    _empty_package(_BOX_PKG, core)
    _empty_package(f"{_BOX_PKG}.defenses", core / "defenses")
    _empty_package(f"{_BOX_PKG}.utils", core / "utils")
    return importlib.import_module(f"{_BOX_PKG}.{rel}")


def backdoorbench_shared_pgd() -> type:
    """Return BackdoorBench's Shared_PGD class (defense/sau.py), with its code unchanged."""
    path = BACKDOORBENCH_DIR / "defense" / "sau.py"
    _require(path, "BackdoorBench")
    tree = ast.parse(path.read_text(), filename=str(path))
    nodes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Shared_PGD"]
    if len(nodes) != 1:
        raise RuntimeError(f"Shared_PGD not found in {path}; check the BackdoorBench commit.")
    code = compile(ast.Module(body=nodes, type_ignores=[]), filename=str(path), mode="exec")
    import torch.nn.functional as F

    namespace = {"torch": torch, "nn": nn, "F": F, "__name__": "backdoorbench_sau"}
    exec(code, namespace)  # noqa: S102 - runs the library's own class definition only
    return namespace["Shared_PGD"]


@contextmanager
def on_device(device: torch.device):
    """While active, Tensor.cuda() and Module.cuda() move to `device` instead of the GPU.

    On a CUDA device this does nothing. Use the CPU on a Mac: the library code puts
    some tensors on .cpu() and others on .cuda(), and these must be on the same device.
    """
    device = torch.device(device)
    if device.type == "cuda":
        yield
        return
    tensor_cuda, module_cuda = torch.Tensor.cuda, nn.Module.cuda
    torch.Tensor.cuda = lambda self, *a, **k: self.to(device)
    nn.Module.cuda = lambda self, *a, **k: self.to(device)
    try:
        yield
    finally:
        torch.Tensor.cuda, nn.Module.cuda = tensor_cuda, module_cuda


def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
