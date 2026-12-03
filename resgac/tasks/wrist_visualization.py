"""Render commanded wrist frames as non-colliding USD geometry."""

import torch
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from resgac.controllers.se3 import matrix_to_quat_xyzw


class WristCommandAxes:
    def __init__(self, stage, num_envs, length=0.12):
        if length <= 0:
            raise ValueError("Axis length must be positive")
        self.stage, self.num_envs, self.length = stage, num_envs, length
        self.path = "/World/WristCommandAxes"
        self.root = UsdGeom.Xform.Define(stage, self.path)
        self.frames = []
        self.last_poses = None
        colors = ((1.0, 0.04, 0.04), (0.04, 0.9, 0.08), (0.04, 0.18, 1.0))
        for env in range(num_envs):
            for hand in ("left", "right"):
                frame = UsdGeom.Xform.Define(stage, f"{self.path}/env_{env}/{hand}")
                position = frame.AddTranslateOp()
                orientation = frame.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
                self.frames.append((frame, position, orientation))
                for axis, color in enumerate(colors):
                    for part, schema, height, radius, center in (
                        ("shaft", UsdGeom.Cylinder, 0.75 * length, 0.035 * length, 0.375 * length),
                        ("tip", UsdGeom.Cone, 0.25 * length, 0.075 * length, 0.875 * length),
                    ):
                        shape = schema.Define(stage, f"{frame.GetPath()}/{('x', 'y', 'z')[axis]}_{part}")
                        shape.CreateAxisAttr(("X", "Y", "Z")[axis])
                        shape.CreateHeightAttr(height)
                        shape.CreateRadiusAttr(radius)
                        shape.CreateDisplayColorAttr([Gf.Vec3f(*color)])
                        offset = [0.0, 0.0, 0.0]
                        offset[axis] = center
                        shape.AddTranslateOp().Set(Gf.Vec3d(*offset))
        # Pure visual geometry: no rigid-body or collision APIs are applied.
        UsdGeom.Imageable(self.root).MakeInvisible()

    def update(self, desired_world):
        if desired_world.shape != (self.num_envs, 2, 4, 4):
            raise ValueError("Expected world command transforms [environments, two wrists, 4, 4]")
        poses = desired_world.detach().cpu().reshape(-1, 4, 4)
        quaternions = matrix_to_quat_xyzw(poses[:, :3, :3])
        for (_, position, orientation), pose, quat in zip(self.frames, poses, quaternions, strict=True):
            position.Set(Gf.Vec3d(*pose[:3, 3].tolist()))
            x, y, z, w = quat.tolist()
            orientation.Set(Gf.Quatd(w, Gf.Vec3d(x, y, z)))
        self.last_poses = poses.clone()
        UsdGeom.Imageable(self.root).MakeVisible()

    def audit(self):
        cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        matrices = [
            torch.tensor([list(row) for row in cache.GetLocalToWorldTransform(frame.GetPrim())]).T
            for frame, _, _ in self.frames
        ]
        difference = (torch.stack(matrices) - self.last_poses).abs().max().item()
        colliders = [
            str(prim.GetPath())
            for prim in Usd.PrimRange(self.root.GetPrim())
            if prim.HasAPI(UsdPhysics.CollisionAPI) or prim.HasAPI(UsdPhysics.RigidBodyAPI)
        ]
        if difference > 1e-5 or colliders:
            raise RuntimeError(f"Command visualization mismatch: {difference=}, {colliders=}")
        return {
            "drawn_poses": "desired wrist transforms in world coordinates",
            "wrists": ["left", "right"],
            "axis_colors": {"X": "red", "Y": "green", "Z": "blue"},
            "axis_length_m": self.length,
            "render_transform_max_difference": difference,
            "has_collision_or_rigid_body": False,
        }
