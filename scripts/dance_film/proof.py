"""Check the full dancer mesh against the optical frustum at every recorded step."""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
from render import LENS, OPTICS, ROOT, scene
from scipy.spatial import ConvexHull

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--folder", type=Path, default=ROOT / "outputs/dance_film")
out = parser.parse_args().folder
d = np.load(out / "dancer.npz")
p = np.load(out / "photographer.npz")
m = scene(Path.home() / "ScaleBFM/ScaleBridge/scalebridge/data/robot/g1_29dof/g1_29dof.xml", orbit="shot_ids" in p)
data = mj.MjData(m)
ids = [m.joint("dance_" + j).qposadr[0] for j in d["joints"]]
root = m.joint("dance_pelvis").qposadr[0]
hulls = []
for g in range(m.ngeom):
    if (m.body(m.geom_bodyid[g]).name or "").startswith("dance_") and m.geom_type[g] == mj.mjtGeom.mjGEOM_MESH:
        mesh = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mesh] : m.mesh_vertadr[mesh] + m.mesh_vertnum[mesh]]
        hulls.append((g, v[ConvexHull(v).vertices]))
bounds = []
wrists = p["wrist"]
poses = d["qpos"][: len(wrists)] if "shot_ids" in p else d["qpos"]
for q, w in zip(poses, wrists, strict=True):
    data.qpos[root : root + 7] = q[:7]
    data.qpos[ids] = q[7:]
    mj.mj_kinematics(m, data)
    v = np.vstack([poly @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g] for g, poly in hulls])
    cam = (v - w[:3, 3] - w[:3, :3] @ LENS) @ (w[:3, :3] @ OPTICS)
    assert np.all(cam[:, 2] < 0)
    unit = cam[:, :2] / (-cam[:, 2, None] * np.tan(np.deg2rad(m.camera("wrist").fovy[0] / 2))) / [720 / 1280, 1.0]
    bounds.append(np.r_[unit.min(0), unit.max(0)])
bounds = np.array(bounds)
print("Complete dancer visible in", np.sum((abs(bounds) <= 1).all(1)), "/", len(bounds), "frames")
print("Extremes [min-x min-y max-x max-y]:", bounds[:, :2].min(0), bounds[:, 2:].max(0))
np.save(out / "frame_bounds.npy", bounds)
