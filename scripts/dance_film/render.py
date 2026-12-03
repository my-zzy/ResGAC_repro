"""Render synchronized measured policy states in one studio, including the actual wrist view."""

import argparse
import copy
import json
import math
from contextlib import ExitStack
from pathlib import Path
from xml.etree import ElementTree as ET

import imageio.v2 as iio
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
from timeline import shot_cuts

ROOT = Path(__file__).resolve().parents[2]
LENS = np.array([0.12, 0, 0.03])
# MuJoCo cameras see along -Z, with +Y up. Wrist +X is the forward axis.
VERTICAL_FOV = 82.0
OPTICS = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]])


def lens_zoom(seconds, peak, *, extended=False):
    """Ease in as the dancer turns and widen before the outstretched-arm move."""

    def ease(start, end):
        u = np.clip((seconds - start) / (end - start), 0.0, 1.0)
        return u**3 * (10 - 15 * u + 6 * u**2)

    start, peak_at, hold_until, end = (4.80, 9.60, 10.0, 12.40) if extended else (1.85, 4.20, 5.15, 6.55)
    return 1.0 + (peak - 1.0) * (ease(start, peak_at) - ease(hold_until, end))


def zoom_comparison(fixed, zoomed, factor, font):
    from PIL import Image, ImageDraw

    canvas = Image.new("RGB", (1080, 1020), (19, 21, 29))
    draw = ImageDraw.Draw(canvas)
    for x, frame, title in ((0, fixed, "Fixed lens   1.00×"), (540, zoomed, f"Zoom lens   {factor:.2f}×")):
        draw.text((x + 22, 12), title, fill="#E7EBEB", font=font)
        canvas.paste(Image.fromarray(frame).resize((540, 960), Image.Resampling.LANCZOS), (x, 60))
    return np.asarray(canvas)


def vec(values):
    return " ".join(f"{x:.8g}" for x in values)


def quat(R):
    return Rotation.from_matrix(R).as_quat()[[3, 0, 1, 2]]


def scene(xml_path, *, extended=False, orbit=False):
    source = ET.parse(xml_path).getroot()
    top = ET.Element("mujoco", model="Dance studio")
    ET.SubElement(top, "compiler", angle="radian", meshdir=str(xml_path.parent / "meshes"))
    visual = ET.SubElement(top, "visual")
    ET.SubElement(visual, "global", offwidth="1280", offheight="1280")
    ET.SubElement(visual, "quality", shadowsize="2048", offsamples="2")
    ET.SubElement(visual, "headlight", ambient=".27 .26 .29", diffuse=".45 .43 .44", specular=".25 .25 .25")
    assets = copy.deepcopy(source.find("asset"))
    top.append(assets)
    for name, rgb, emission in [
        ("slate", (0.078, 0.088, 0.13), 0),
        ("back", (0.17, 0.16, 0.23), 0.06),
        ("rib", (0.21, 0.20, 0.26), 0.04),
        ("cyan", (0.11, 0.73, 0.87), 0.85),
        ("peach", (1, 0.47, 0.27), 0.8),
        ("line", (0.29, 0.29, 0.37), 0.13),
        ("bodyCam", (0.055, 0.084, 0.11), 0),
    ]:
        ET.SubElement(
            assets, "material", name=name, rgba=vec((*rgb, 1)), emission=str(emission), specular=".18", shininess=".18"
        )
    world = ET.SubElement(top, "worldbody")

    def geom(kind, pos, size, mat, **kw):
        return ET.SubElement(world, "geom", type=kind, pos=vec(pos), size=vec(size), material=mat, **kw)

    east = 2.5 if orbit else 0
    geom("plane", (0, 0, -0.003), (0, 0, 0.1), "slate")
    geom("box", (2.6 + east, 0, 2.8), (0.08, 9, 2.8), "back")
    geom("box", (0, 5, 2.4), (9, 0.08, 2.4), "back")
    for y in np.arange(-5, 5.01, 0.40):
        geom("box", (2.50 + east, y, 2.0), (0.03, 0.019, 2), "rib")
    for y in (-2.1, -1.95, 1.95, 2.1):
        geom("box", (2.45 + east, y, 1.15), (0.023, 0.020, 1.15), "peach" if y < 0 else "cyan")
    for y in (-0.95, 0.95):
        mat = "peach" if y < 0 else "cyan"
        for z, length in ((0.33, 0.19), (0.95, 0.31), (1.65, 0.20)):
            geom("box", (2.455 + east, y, z), (0.012, 0.009, length), mat)
    for y in (-3.25, 3.25):
        geom("box", (2.46 + east, y, 1.75), (0.018, 0.012, 1.75), "line")
    for yy in (-1.5, 1.5):
        geom("box", (0.25, yy, 0.001), (1.65, 0.008, 0.001), "line")
    for xx in (-1.4, 1.9):
        geom("box", (xx, 0, 0.001), (0.008, 1.5, 0.001), "line")
    for y in (-3.6, 3.6):
        geom("box", (-0.5, y, 0.007), (3.1, 0.014, 0.007), "peach" if y < 0 else "cyan")
    # Stage marks and front-to-back seams make camera translation legible.
    for y in np.arange(-4.5, 4.6, 0.55):
        geom("box", (1.82, y, 0.002), (0.075, 0.006, 0.002), "line")
    for x, y, z, direction, color in [
        (-2, -1, 4, (0.40, 0.18, -1), (0.88, 0.79, 0.69)),
        (1.6, 1.9, 3.2, (-0.6, -0.6, -1), (0.33, 0.63, 0.86)),
        (1, -2, 2, (-0.34, 0.68, -0.8), (0.85, 0.37, 0.23)),
    ]:
        ET.SubElement(
            world,
            "light",
            pos=vec((x, y, z)),
            dir=vec(direction),
            diffuse=vec(color),
            castshadow="true" if x == -2 else "false",
            directional="true",
        )
    if orbit:
        # The wrist camera sees every side of the studio during the orbit.
        geom("box", (-5.4, 0, 2.2), (0.08, 6, 2.2), "back")
        geom("box", (0, -5.5, 2.2), (6, 0.08, 2.2), "back")
        for k in (-3.7, -2.4, -0.8, 0.8, 2.4, 3.7):
            geom("box", (-5.30, k, 1.35), (0.015, 0.022, 1.35), "cyan" if k > 0 else "peach")
            for y in (-5.40, 4.90):
                geom("box", (k, y, 1.35), (0.022, 0.015, 1.35), "peach" if k > 0 else "cyan")
        for angle in np.linspace(0, 2 * np.pi, 48, endpoint=False):
            geom(
                "box",
                (2.65 * np.cos(angle), 2.65 * np.sin(angle), 0.003),
                (0.009, 0.09, 0.002),
                "line",
                euler=vec([0, 0, angle]),
            )
    for prefix in ("dance_", "photo_"):
        robot = copy.deepcopy(source.find("worldbody/body"))
        for b in robot.iter("body"):
            # Retain the original G1 visual meshes only, discarding duplicate collision geometry.
            for g in list(b):
                if g.tag == "site" or (g.tag == "geom" and not (g.get("mesh") and g.get("group") == "1")):
                    b.remove(g)
            for g in b.findall("geom"):
                mesh = g.get("mesh")
                g.set("contype", "0")
                g.set("conaffinity", "0")
                light = float(g.get("rgba", ".7 .7 .7 1").split()[0]) > 0.48
                color = (0.83, 0.83, 0.81) if light else (0.12, 0.14, 0.18)
                if mesh.startswith(("torso_link", "left_shoulder_roll", "right_shoulder_roll", "pelvis_contour")):
                    color = (0.93, 0.34, 0.16) if prefix == "dance_" else (0.14, 0.58, 0.61)
                if mesh == "head_link":
                    color = (0.21, 0.23, 0.28)
                g.set("rgba", vec((*color, 1)))
        for e in robot.iter():
            if "name" in e.attrib:
                e.set("name", prefix + e.get("name"))
        world.append(robot)
    # A visible camera and short grip travel at the measured wrist. The lens sits
    # just beyond its housing so the housing cannot appear in its own footage.
    rig = ET.SubElement(world, "body", name="rig", mocap="true")
    ET.SubElement(rig, "geom", type="box", pos=".071 0 .035", size=".027 .05 .055", material="bodyCam")
    ET.SubElement(rig, "geom", type="box", pos=".063 0 -.037", size=".016 .015 .031", material="bodyCam")
    ET.SubElement(
        rig, "geom", type="cylinder", pos=".103 0 .03", size=".023 .015", euler="0 1.57079633 0", rgba=".06 .11 .17 1"
    )
    ET.SubElement(rig, "geom", type="sphere", pos=".099 -.036 .061", size=".005", material="peach")
    ET.SubElement(
        rig, "camera", name="wrist", pos=vec(LENS), xyaxes="0 -1 0 0 0 1", fovy=str(86.0 if orbit else VERTICAL_FOV)
    )
    eye = np.array([-2.45, -4.65, 1.70])
    target = np.array([-1.40 if extended else -1.06, 0, 0.68])
    if orbit:
        eye = np.array([-2.7, -6.4, 6.9])
        target = np.array([0, 0, 0.50])
    behind = eye - target
    behind /= np.linalg.norm(behind)
    right = np.cross([0, 0, 1], behind)
    right /= np.linalg.norm(right)
    ET.SubElement(
        world,
        "camera",
        name="wide",
        pos=vec(eye),
        xyaxes=vec(np.r_[right, np.cross(behind, right)]),
        fovy="35.5" if orbit else ("32" if extended else "29"),
    )
    return mj.MjModel.from_xml_string(ET.tostring(top, encoding="unicode"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--xml", type=Path, default=Path.home() / "ScaleBFM/ScaleBridge/scalebridge/data/robot/g1_29dof/g1_29dof.xml"
    )
    ap.add_argument("--folder", type=Path, default=ROOT / "outputs/dance_film")
    ap.add_argument("--preview", action="store_true")
    ap.add_argument(
        "--zoom", type=float, metavar="PEAK", help="Render a portrait zoom take and a fixed-lens comparison."
    )
    args = ap.parse_args()
    if args.zoom is not None and (not math.isfinite(args.zoom) or args.zoom < 1 or args.preview):
        ap.error("--zoom requires a finite magnification of at least 1 and a full render")
    folder = args.folder
    with np.load(folder / "dancer.npz") as states:
        dancer = dict(states)
    with np.load(folder / "photographer.npz") as states:
        photo = dict(states)
    n = len(photo["root"])
    orbit = "shot_ids" in photo
    if orbit:
        dancer["qpos"] = dancer["qpos"][:n]
    assert len(dancer["qpos"]) == n and np.isclose(dancer["dt"], photo["dt"])
    dt = float(photo["dt"])
    duration = n * dt
    m = scene(args.xml, extended=duration > 10, orbit=orbit)
    data = mj.MjData(m)
    dj = [m.joint("dance_" + s).qposadr[0] for s in dancer["joints"]]
    pj = [m.joint("photo_" + s).qposadr[0] for s in photo["joints"]]
    dr = m.joint("dance_pelvis").qposadr[0]
    pr = m.joint("photo_pelvis").qposadr[0]
    rawcam = m.camera("wrist").id
    base_fov = float(m.cam_fovy[rawcam])
    max_mount_error = 0
    lens_path = []
    center_xy = []
    checkpoints = []
    zooming = args.zoom is not None
    if zooming:
        from PIL import ImageFont

        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 27)
    with ExitStack() as stack:
        close = stack.callback
        tall = mj.Renderer(m, height=1280, width=720)
        close(tall.close)
        if not zooming:
            wide = mj.Renderer(m, height=720, width=1280)
            close(wide.close)
        writers = []
        if not args.preview:
            for f in ("wrist_zoom", "zoom_comparison") if zooming else ("wrist_camera", "both_robots"):
                w = iio.get_writer(
                    folder / (f + ".mp4"),
                    fps=round(1 / dt),
                    codec="libx264",
                    quality=8,
                    macro_block_size=2,
                    ffmpeg_params=["-movflags", "+faststart"],
                )
                writers.append(w)
                close(w.close)
        indices = (
            np.rint(np.array([0, 75, 175, 300, 360, 490]) * (n - 1) / 496).astype(int) if args.preview else range(n)
        )
        for i in indices:
            d = dancer["qpos"][i]
            root = photo["root"][i]
            wrist = photo["wrist"][i]
            data.qpos[dr : dr + 7] = d[:7]
            data.qpos[dj] = d[7:]
            data.qpos[pr : pr + 7] = np.r_[root[:3, 3], quat(root[:3, :3])]
            data.qpos[pj] = photo["q"][i]
            data.mocap_pos[0] = wrist[:3, 3]
            data.mocap_quat[0] = quat(wrist[:3, :3])
            mj.mj_forward(m, data)
            assert np.allclose(data.cam_xmat[rawcam].reshape(3, 3), wrist[:3, :3] @ OPTICS, atol=1e-5)
            lens = data.cam_xpos[rawcam].copy()
            assert np.allclose(lens, wrist[:3, 3] + wrist[:3, :3] @ LENS, atol=1e-5)
            if zooming:
                # Render both views from the same physical pose and physics tick.
                m.cam_fovy[rawcam] = base_fov
                tall.update_scene(data, camera="wrist")
                fixed = tall.render()
                factor = lens_zoom(i * dt, args.zoom, extended=duration > 10)
                half_angle = math.radians(base_fov / 2)
                m.cam_fovy[rawcam] = math.degrees(2 * math.atan(math.tan(half_angle) / factor))
                tall.update_scene(data, camera="wrist")
                zoomed = tall.render()
                writers[0].append_data(zoomed)
                writers[1].append_data(zoom_comparison(fixed, zoomed, factor, font))
                continue
            max_mount_error = max(
                max_mount_error, np.linalg.norm(data.xpos[m.body("photo_right_wrist_yaw_link").id] - wrist[:3, 3])
            )
            ray = (d[:3] - lens) @ data.cam_xmat[rawcam].reshape(3, 3)
            assert ray[2] < 0
            center_xy.append(ray[:2] / (-ray[2] * math.tan(math.radians(base_fov / 2))) / np.array([720 / 1280, 1]))
            lens_path.append(lens)
            for j, (renderer, camera) in enumerate([(tall, "wrist"), (wide, "wide")]):
                renderer.update_scene(data, camera=camera)
                frame = renderer.render()
                if args.preview:
                    from PIL import Image

                    im = Image.fromarray(frame)
                    im.thumbnail((560, 512))
                    im.save(folder / f"preview_{camera}_{i}.jpg")
                else:
                    writers[j].append_data(frame)
            if i % 100 == 0:
                print("Rendered", i, "/", n, flush=True)
    if not args.preview and not zooming:
        lens_path = np.array(lens_path)
        if orbit:
            cuts = np.r_[0, 1 + np.flatnonzero(np.diff(photo["shot_ids"])), n]
            for a, b, label in zip(cuts[:-1], cuts[1:], ("orbit", "in", "out"), strict=True):
                record = {"shot": label, "start_s": a * dt, "end_s": b * dt}
                for who, xy in (("lens", lens_path[:, :2]), ("photographer", photo["root"][:, :2, 3])):
                    trace = xy[max(0, a - 1) : b]
                    radius = np.linalg.norm(trace, axis=1)
                    if label == "orbit":
                        angle = np.unwrap(np.arctan2(trace[:, 1], trace[:, 0]))
                        record[who + "_clockwise_deg"] = float(np.rad2deg(angle[0] - angle[-1]))
                        record[who + "_radius_range_m"] = [float(radius.min()), float(radius.max())]
                        record[who + "_closure_m"] = float(np.linalg.norm(trace[0] - trace[-1]))
                        relative = trace - dancer["qpos"][:b, :2]
                        bearing = np.unwrap(np.arctan2(relative[:, 1], relative[:, 0]))
                        record[who + "_clockwise_around_dancer_deg"] = float(np.rad2deg(bearing[0] - bearing[-1]))
                    else:
                        record[who + "_radius_change_m"] = float(radius[-1] - radius[0])
                checkpoints.append(record)
        else:
            cuts = np.rint(shot_cuts(n)).astype(int)
            for a, b, label, axis in zip(
                cuts[:-1], cuts[1:], ("left", "right", "in", "out"), (1, 1, 0, 0), strict=True
            ):
                travel = lens_path[b - 1, axis] - lens_path[max(0, a - 1), axis]
                checkpoints.append(
                    {"shot": label, "start_s": a * dt, "end_s": b * dt, "signed_lens_travel_m": float(travel)}
                )
        report = dict(
            duration_s=duration,
            frames=n,
            measured_moves=checkpoints,
            max_rendered_wrist_position_difference_m=float(max_mount_error),
            max_abs_subject_pelvis_ndc=np.abs(center_xy).max(0).tolist(),
            pelvis_separation_min_m=float(
                np.linalg.norm(photo["root"][:, :2, 3] - dancer["qpos"][:, :2], axis=1).min()
            ),
            photographer_sha256=str(photo["checkpoint_sha256"]),
            dancer_sha256=str(dancer["checkpoint_sha256"]),
            production="Synchronized native rollouts. ScaleBFM in MuJoCo, F60k in Isaac Lab. One render scene, actual wrist optics, no digital stabilization, no inter-robot collision or camera mass.",
        )
        (folder / "demo.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report))


if __name__ == "__main__":
    main()
