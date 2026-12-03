"""An actual-pose wrist camera and visual landmarks, with no physical payload."""

import numpy as np
import torch
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from resgac.controllers.se3 import matrix_to_quat_xyzw


class WristCamera:
    """Capture along actual wrist +X, preserving its +Z up and all wrist shake."""

    def __init__(self, stage, resolution=(1280, 720)):
        import omni.replicator.core as rep

        self.stage = stage
        self.path = "/World/RightWristCamera"
        self.resolution = resolution
        camera = UsdGeom.Camera.Define(stage, self.path)
        camera.CreateFocalLengthAttr(18.0)
        camera.CreateHorizontalApertureAttr(24.0)
        camera.CreateVerticalApertureAttr(24.0 * resolution[1] / resolution[0])
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100.0))
        self.position = camera.AddTranslateOp()
        self.orientation = camera.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
        self.product = rep.create.render_product(self.path, resolution)
        self.annotator = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
        self.annotator.attach([self.product])
        # USD camera: right +X, up +Y, view -Z. Wrist: view +X, up +Z.
        self.rotation_in_wrist = torch.tensor([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        self.offset_in_wrist = torch.tensor([0.12, 0.0, 0.03])
        self.last_pose = None

    def update(self, actual_right_wrist_world):
        wrist = actual_right_wrist_world.detach().cpu()
        pose = torch.eye(4)
        pose[:3, :3] = wrist[:3, :3] @ self.rotation_in_wrist
        pose[:3, 3] = wrist[:3, 3] + wrist[:3, :3] @ self.offset_in_wrist
        x, y, z, w = matrix_to_quat_xyzw(pose[:3, :3]).tolist()
        self.position.Set(Gf.Vec3d(*pose[:3, 3].tolist()))
        self.orientation.Set(Gf.Quatd(w, Gf.Vec3d(x, y, z)))
        self.last_pose = pose
        return pose.clone()

    def capture(self):
        """Read the same render update used for the external camera."""
        frame = self.annotator.get_data()
        if isinstance(frame, dict):
            frame = frame["data"]
        frame = np.asarray(frame, dtype=np.uint8)
        if frame.size == 0:
            raise RuntimeError("Wrist camera returned an empty frame after rendering")
        return frame.reshape(self.resolution[1], self.resolution[0], -1)[..., :3].copy()

    def audit(self):
        prim = self.stage.GetPrimAtPath(self.path)
        matrix = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
        actual = torch.tensor([list(row) for row in matrix]).T
        difference = (actual - self.last_pose).abs().max().item()
        assert difference < 1e-5
        return {
            "source": "actual measured right wrist, not commanded pose",
            "optical_axis": "wrist +X",
            "up_axis": "wrist +Z",
            "offset_in_wrist_m": self.offset_in_wrist.tolist(),
            "usd_camera_rotation_in_wrist": self.rotation_in_wrist.tolist(),
            "horizontal_fov_deg": 67.380135,
            "resolution": list(self.resolution),
            "render_transform_max_difference": difference,
            "stabilized": False,
            "physical_camera_payload": False,
        }

    def close(self):
        self.annotator.detach([self.product])
        self.product.destroy()


def add_visual_landmarks(stage):
    """Colored compass walls and a half-metre floor grid; no collisions."""
    root = UsdGeom.Xform.Define(stage, "/World/CameraLandmarks")

    def box(name, center, size, color):
        cube = UsdGeom.Cube.Define(stage, f"{root.GetPath()}/{name}")
        cube.CreateSizeAttr(1.0)
        cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        cube.AddTranslateOp().Set(Gf.Vec3d(*center))
        cube.AddScaleOp().Set(Gf.Vec3f(*size))

    for i in range(-12, 13):
        shade = (0.22, 0.25, 0.28) if i % 2 == 0 else (0.43, 0.46, 0.49)
        box(f"grid_x_{i + 12}", (i * 0.5, 0, 0.002), (0.015, 12, 0.003), shade)
        box(f"grid_y_{i + 12}", (0, i * 0.5, 0.002), (12, 0.015, 0.003), shade)
    landmarks = (
        ("positive_x_red", 0, 6, (0.75, 0.12, 0.10)),
        ("negative_x_blue", 0, -6, (0.12, 0.28, 0.75)),
        ("positive_y_green", 1, 6, (0.12, 0.6, 0.25)),
        ("negative_y_gold", 1, -6, (0.8, 0.55, 0.08)),
    )
    for name, axis, distance, color in landmarks:
        for column in range(12):
            for row in range(3):
                center = [column - 5.5, column - 5.5, 0.5 + row]
                center[axis] = distance
                size = [1.0, 1.0, 1.0]
                size[axis] = 0.025
                shade = color if (column + row) % 2 == 0 else (0.72, 0.76, 0.80)
                box(f"{name}_{column}_{row}", center, size, shade)
    assert not any(
        prim.HasAPI(UsdPhysics.CollisionAPI) or prim.HasAPI(UsdPhysics.RigidBodyAPI)
        for prim in Usd.PrimRange(root.GetPrim())
    )
    return {
        "floor_grid_spacing_m": 0.5,
        "walls": {name: {"axis": axis, "position_m": distance} for name, axis, distance, _ in landmarks},
        "has_collision_or_rigid_body": False,
    }
