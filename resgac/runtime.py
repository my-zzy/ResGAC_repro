"""Runtime identification without launching Isaac Sim."""

import sys
from importlib import metadata


def training_action_contract(bounds=None, foot_offset=None, resume_metadata=None):
    """Correct new runs while preserving the contract of an existing checkpoint."""
    if resume_metadata is None:
        inherited_bounds, inherited_offset = "joint_range", 0.037
    else:
        inherited_bounds = resume_metadata.get("action_bounds", "unit")
        inherited_offset = resume_metadata.get("foot_height_offset", 0.0)
    return bounds or inherited_bounds, inherited_offset if foot_offset is None else foot_offset


def environment_snapshot() -> dict:
    versions = {}
    for name in ("isaaclab", "isaacsim", "torch", "gymnasium"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return {"python_executable": sys.executable, "python_version": sys.version, "packages": versions}


def check_versions(snapshot: dict) -> None:
    expected = {"isaaclab": "3.0.0b2", "isaacsim": "6.0.0.1", "torch": "2.11.0", "gymnasium": "1.2.0"}
    for name, version in expected.items():
        actual = snapshot["packages"].get(name)
        if actual is None or actual.split("+")[0] != version:
            raise RuntimeError(f"Expected {name}=={version}, found {actual}; validate a new stack before changing pins")
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError("This reproduction currently targets Python 3.12")
