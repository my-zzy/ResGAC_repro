"""Optional MP4 recording for evaluated policies; no effect on control inputs."""

from pathlib import Path


class EvaluationVideo:
    def __init__(self, path, fps, title, subtitle):
        import imageio.v2 as imageio
        from PIL import ImageFont

        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.writer = imageio.get_writer(
            str(self.path),
            fps=fps,
            codec="libx264",
            quality=8,
            macro_block_size=2,
            ffmpeg_params=["-movflags", "+faststart"],
        )
        self.font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 21)
        self.small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 17)
        self.title, self.subtitle = title, subtitle
        self.frames = 0

    def append(
        self, frame, elapsed, forward_command, forward_velocity, position_mm, orientation_deg, active, *, status=None
    ):
        import numpy as np
        from PIL import Image, ImageDraw

        if frame is None or frame.size == 0:
            raise RuntimeError("Renderer returned no image; use --enable_cameras")
        picture = Image.fromarray(frame[..., :3])
        canvas = Image.new("RGB", (picture.width, picture.height + 112), (18, 24, 34))
        canvas.paste(picture, (0, 64))
        draw = ImageDraw.Draw(canvas)
        draw.text((20, 6), self.title, font=self.font, fill=(242, 246, 255))
        draw.text((20, 35), self.subtitle, font=self.small, fill=(170, 188, 208))
        state = "Active" if active else "Trial ended; subsequent frames show auto-reset"
        draw.text(
            (20, picture.height + 70),
            status
            if status is not None
            else (
                f"t={elapsed:05.2f}s | forward command {forward_command:+.2f} m/s | measured {forward_velocity:+.3f} m/s"
                f" | hand error {position_mm:.1f} mm / {orientation_deg:.2f} deg | {state}"
            ),
            font=self.small,
            fill=(242, 246, 255),
        )
        self.writer.append_data(np.asarray(canvas))
        self.frames += 1

    def close(self):
        self.writer.close()


def side_by_side(external, wrist):
    """Synchronized views from one simulation tick, fitted to a 1920×540 canvas."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    canvas = Image.new("RGB", (1920, 540))
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
    for index, (frame, label) in enumerate(((external, "External view"), (wrist, "Actual right-wrist camera"))):
        canvas.paste(Image.fromarray(frame[..., :3]).resize((960, 540), Image.Resampling.LANCZOS), (960 * index, 0))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle((960 * index + 10, 10, 960 * index + 340, 42), fill=(18, 24, 34))
        draw.text((960 * index + 18, 14), label, font=font, fill="white")
    return np.asarray(canvas)
