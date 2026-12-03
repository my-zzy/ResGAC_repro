"""Standing peg fixture with compound collision geometry, for evaluation only.

The 25 mm peg is attached to the right wrist; a 64-sided 35 mm bore is static.
This is a new sim task, not the paper's unreleased peg/hole asset or calibration.
"""

import math

import isaaclab.sim as sim_utils
import torch
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from .tracking_env import TrackingEnv


class PegGeometryMixin:
    peg_length = 0.08
    peg_radius = 0.0125
    hole_radius = 0.0175
    hole_half_depth = 0.015

    def _setup_scene(self):
        super()._setup_scene()
        provided = getattr(self.cfg, "peg_fixture_rest_pose", None)
        if provided is None:
            bank = torch.load(self.cfg.workspace_path, map_location="cpu", weights_only=True)
            rest = bank["rest"]["H0"][1]
        else:
            rest = torch.tensor(provided, dtype=torch.float32)
        rotation = rest[:3, :3]
        offset = rotation @ torch.tensor([getattr(self, "fixture_distance", self.peg_length + 0.05), 0.0, 0.0])
        center = rest[:3, 3] + offset
        self.fixture_pose_local = rest.clone()
        self.fixture_pose_local[:3, 3] = center
        stage = self.sim.stage
        vertices_local = []
        for segment in range(64):
            a, b = 2 * math.pi * segment / 64, 2 * math.pi * (segment + 1) / 64
            vertices_local.append(
                torch.tensor(
                    [
                        [x, radius * math.cos(angle), radius * math.sin(angle)]
                        for x in (-self.hole_half_depth, self.hole_half_depth)
                        for radius in (self.hole_radius, 0.05)
                        for angle in (a, b)
                    ]
                )
            )
        for env_id in range(self.cfg.scene.num_envs):
            root = stage.GetPrimAtPath(f"/World/envs/env_{env_id}/Robot")
            wrists = [prim for prim in Usd.PrimRange(root) if prim.GetName() == "right_wrist_yaw_link"]
            if len(wrists) != 1:
                raise ValueError(f"Expected one right wrist rigid link, found {[str(p.GetPath()) for p in wrists]}")
            peg = UsdGeom.Cylinder.Define(stage, str(wrists[0].GetPath()) + "/evaluation_peg")
            peg.CreateRadiusAttr(self.peg_radius)
            peg.CreateHeightAttr(self.peg_length)
            peg.CreateAxisAttr("X")
            peg.AddTranslateOp().Set(Gf.Vec3d(self.peg_length / 2, 0, 0))
            peg.CreateDisplayColorAttr([Gf.Vec3f(0.8, 0.3, 0.1)])
            UsdPhysics.CollisionAPI.Apply(peg.GetPrim())
            origin = self.scene.env_origins[env_id].cpu()
            for segment, points in enumerate(vertices_local):
                points = points @ rotation.T + center + origin
                mesh = UsdGeom.Mesh.Define(stage, f"/World/peg_fixtures/env_{env_id}/sector_{segment}")
                mesh.CreatePointsAttr([Gf.Vec3f(*row.tolist()) for row in points])
                mesh.CreateFaceVertexCountsAttr([4] * 6)
                mesh.CreateFaceVertexIndicesAttr(
                    [0, 1, 3, 2, 4, 6, 7, 5, 0, 4, 5, 1, 2, 3, 7, 6, 0, 2, 6, 4, 1, 5, 7, 3]
                )
                mesh.CreateSubdivisionSchemeAttr("none")
                mesh.CreateDisplayColorAttr([Gf.Vec3f(0.2, 0.45, 0.65)])
                UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
                UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
                sim_utils.bind_physics_material(str(mesh.GetPath()), "/World/groundMaterial")
        self.scene.filter_collisions(global_prim_paths=["/World/ground", "/World/peg_fixtures"])


class PegEvaluationEnv(PegGeometryMixin, TrackingEnv):
    pass
