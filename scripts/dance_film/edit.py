"""Create a synchronized breakdown from the two verified, unaltered film exports."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import imageio.v2 as iio
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from timeline import shot_cuts

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--folder", type=Path, default=Path(__file__).resolve().parents[2] / "outputs/dance_film")
folder = parser.parse_args().folder
orbit = False
if (folder / "photographer.npz").is_file():
    with np.load(folder / "photographer.npz") as poses:
        orbit = "shot_ids" in poses
        if orbit:
            ids = poses["shot_ids"]
            xy = poses["root"][:, :2, 3]
            angles = np.unwrap(np.arctan2(xy[:, 1], xy[:, 0]))
            degrees = np.rad2deg(angles[0] - angles)
font_base = Path("/usr/share/fonts/truetype/dejavu")


def font(size, bold=False):
    return ImageFont.truetype(str(font_base / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), size)


bg = Image.new("RGB", (1920, 1080), (19, 21, 29))
draw = ImageDraw.Draw(bg)
draw.text((48, 34), "Orbiting the G1 dancer" if orbit else "Filming the G1 dance", font=font(54, True), fill="#F3F1EB")
draw.text((50, 115), "ScaleBFM dancer   /   ResGAC F60k photographer", font=font(26), fill="#CBCBD3")
draw.text((1328, 43), "Right-wrist camera", font=font(28, True), fill="#E0E2E8")
draw.line((1284, 48, 1284, 1030), fill="#40404B", width=2)
draw.text((50, 869), "Camera movement", font=font(23), fill="#C7C9CF")
names = (
    ("Circle the dancer", "Push in", "Pull back") if orbit else ("Slide left", "Slide right", "Push in", "Pull back")
)
chip = font(30, True)
counter = font(26)
with ExitStack() as stack:
    wrist = stack.enter_context(iio.get_reader(folder / "wrist_camera.mp4"))
    wide = stack.enter_context(iio.get_reader(folder / "both_robots.mp4"))
    count = wrist.count_frames()
    fps = wrist.get_meta_data()["fps"]
    assert count == wide.count_frames() and fps == wide.get_meta_data()["fps"]
    cuts = np.rint(shot_cuts(count)).astype(int)
    options = ["-movflags", "+faststart"]
    if orbit:
        assert count == len(ids)
        cuts = np.r_[0, 1 + np.flatnonzero(np.diff(ids)), count]
        options += [
            "-vf",
            "scale=1280:720:flags=lanczos",
            "-profile:v",
            "baseline",
            "-level:v",
            "3.1",
            "-maxrate",
            "3000k",
            "-bufsize",
            "3000k",
            "-g",
            "25",
        ]
    out = stack.enter_context(
        iio.get_writer(
            folder / ("dance_full_orbit.mp4" if orbit else "dance_demo.mp4"),
            fps=fps / 2 if orbit else fps,
            codec="libx264",
            quality=8,
            macro_block_size=2,
            ffmpeg_params=options,
        )
    )
    for i, (a, b) in enumerate(zip(wrist, wide, strict=True)):
        if orbit and i % 2:
            continue
        frame = bg.copy()
        frame.paste(Image.fromarray(b).resize((1200, 675), Image.Resampling.BILINEAR), (48, 166))
        frame.paste(Image.fromarray(a).resize((540, 960), Image.Resampling.LANCZOS), (1328, 89))
        d = ImageDraw.Draw(frame)
        phase = int(np.searchsorted(cuts[1:], i, side="right"))
        if orbit and phase == 0:
            d.text((1050, 869), f"{max(0, degrees[i]):.0f}° / 360°", font=counter, fill="#9BE4DC")
        width = 1196 // len(names)
        for k, name in enumerate(names):
            x = 50 + k * width
            d.rectangle((x, 924, x + width - 27, 928), fill="#42424F")
            if k == phase:
                progress = (i - cuts[k]) / (cuts[k + 1] - cuts[k])
                if orbit and phase == 0:
                    progress = np.clip(degrees[i] / 360, 0, 1)
                d.rectangle((x, 924, x + max(1, int((width - 27) * progress)), 929), fill="#88DBD5")
            d.text((x, 950), name, font=chip, fill="#9BE4DC" if phase == k else "#93949E")
        out.append_data(np.asarray(frame))
