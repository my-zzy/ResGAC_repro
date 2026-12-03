#!/usr/bin/env python3
"""Build synchronized video comparisons and verify the complete MP4 streams."""

import hashlib
import json
import subprocess
from pathlib import Path

import imageio.v2 as imageio
import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1] / "outputs/stage_c_reward_ablations/videos"
CASES = ("tracking_25000", "baseline_30000", "tracking_30000", "smoothing_30000", "combined_30000")


def verify(path):
    frames, seconds = imageio_ffmpeg.count_frames_and_secs(str(path))
    reader = imageio.get_reader(path)
    metadata = reader.get_meta_data()
    reader.close()
    assert metadata["codec"] == "h264"
    assert metadata["fps"] == 25
    return {"frames": frames, "seconds": seconds, "size": metadata["size"], "fps": metadata["fps"]}


def combine(cases, destination, columns):
    source_hashes = {case: hashlib.sha256((ROOT / case / "inspection.mp4").read_bytes()).hexdigest() for case in cases}
    manifest = destination.with_suffix(".manifest.json")
    if destination.exists() and manifest.exists():
        saved = json.loads(manifest.read_text())
        if (
            saved.get("source_sha256") == source_hashes
            and saved.get("video_sha256") == hashlib.sha256(destination.read_bytes()).hexdigest()
        ):
            return saved
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-threads", "2"]
    for case in cases:
        command.extend(("-i", str(ROOT / case / "inspection.mp4")))
    filters = []
    for i in range(len(cases)):
        filters.append(
            f"[{i}:v]scale=960:624,setsar=1,tpad=stop_mode=clone:stop_duration=60,"
            f"trim=duration=60,setpts=PTS-STARTPTS[v{i}]"
        )
    layout = "|".join(f"{(i % columns) * 960}_{(i // columns) * 624}" for i in range(len(cases)))
    inputs = "".join(f"[v{i}]" for i in range(len(cases)))
    filters.append(f"{inputs}xstack=inputs={len(cases)}:layout={layout}[out]")
    command.extend(
        (
            "-filter_complex_threads",
            "2",
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[out]",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "20",
            "-preset",
            "fast",
            "-threads",
            "4",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(destination),
        )
    )
    subprocess.run(command, check=True)
    result = verify(destination)
    assert result["frames"] == 1500 and abs(result["seconds"] - 60) < 0.1
    result.update(
        cases=cases,
        encoding_command=command,
        source_sha256=source_hashes,
        video_sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
    )
    manifest.write_text(json.dumps(result, indent=2) + "\n")
    return result


def contact_sheet(path, output, times=(6, 16, 25, 35, 44, 53)):
    reader = imageio.get_reader(path)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
    canvas = Image.new("RGB", (1280, 3 * 446), (18, 24, 34))
    draw = ImageDraw.Draw(canvas)
    for i, time in enumerate(times):
        frame = Image.fromarray(reader.get_data(round(time * 25))).resize((640, 416), Image.Resampling.LANCZOS)
        x, y = (i % 2) * 640, (i // 2) * 446
        canvas.paste(frame, (x, y + 30))
        draw.text((x + 12, y + 3), f"t = {time} s", font=font, fill="white")
    reader.close()
    canvas.save(output)


def main():
    validation = {}
    reports = {}
    for case in CASES:
        report = json.loads((ROOT / case / "report.json").read_text())
        assert report["state"] == "completed"
        assert hashlib.sha256(Path(report["checkpoint"]).read_bytes()).hexdigest() == report["checkpoint_sha256"]
        result = verify(ROOT / case / "inspection.mp4")
        assert result["frames"] == report["frames"]
        if report["survived"]:
            assert result["frames"] == 1500 and abs(result["seconds"] - 60) < 0.1
        validation[case] = {**result, "survived": report["survived"], "checkpoint_sha256": report["checkpoint_sha256"]}
        reports[case] = report
        print(case, result, flush=True)
    validation["four_way_comparison"] = combine(
        ["baseline_30000", "tracking_30000", "smoothing_30000", "combined_30000"],
        ROOT / "four_way_comparison.mp4",
        2,
    )
    print("Four-way comparison encoded", flush=True)
    validation["tracking_25000_vs_30000"] = combine(
        ["tracking_25000", "tracking_30000"],
        ROOT / "tracking_25000_vs_30000.mp4",
        2,
    )
    print("Checkpoint comparison encoded", flush=True)
    contact_sheet(ROOT / "tracking_25000/inspection.mp4", ROOT / "recommended_contact_sheet.png")
    reader = imageio.get_reader(ROOT / "four_way_comparison.mp4")
    imageio.imwrite(ROOT / "comparison_frame.png", reader.get_data(35 * 25))
    reader.close()
    (ROOT / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    lines = [
        "# Stage C inspection videos",
        "",
        "All clips show fresh frozen-policy rollouts on the same 60-second command sequence, at 25 fps and real-time playback.",
        "Commands are robot-relative vx/vy (m/s) and yaw rate (rad/s), with peak magnitude 0.3 and 0.6-second smooth transitions.",
        "These changing-command demonstrations are separate from the earlier fixed-command evaluations. No corrective heading controller or new training was added.",
        "",
        "- [Recommended tracking-only checkpoint, 25,000 iterations](tracking_25000/inspection.mp4)",
        "- [Tracking-only: 25,000 versus 30,000 side by side](tracking_25000_vs_30000.mp4)",
        "- [Four reward variants at 30,000, synchronized comparison](four_way_comparison.mp4)",
        "",
        "The four-way layout is baseline / tracking-only on the top row and smoothing-only / combined on the bottom row.",
        "",
        "| Individual clip | Survived full sequence |",
        "|---|---|",
    ]
    for case in CASES:
        lines.append(f"| [{case}]({case}/inspection.mp4) | {reports[case]['survived']} |")
    lines.extend(
        (
            "",
            "## Chapters",
            "",
            "| Time | Command |",
            "|---|---|",
            "| 0–4 s | Stand |",
            "| 4–11 s | Forward |",
            "| 11–13 s | Stop |",
            "| 13–20 s | Backward |",
            "| 20–22 s | Stop |",
            "| 22–29 s | Left sidestep |",
            "| 29–31 s | Stop |",
            "| 31–38 s | Right sidestep |",
            "| 38–40 s | Stop |",
            "| 40–47 s | Turn left |",
            "| 47–49 s | Stop |",
            "| 49–56 s | Turn right |",
            "| 56–60 s | Stop |",
            "",
            "## Reading the overlays",
            "",
            "The camera follows pelvis position while keeping a fixed world azimuth. The ground grid is one metre; the full body and feet remain visible.",
            "RGB axes mark commanded wrist poses. Hand targets are fixed in the trained H0 reference frame, which follows the pelvis heading and planar position.",
            "The path inset shows measured world displacement, actual heading in cyan, and the integrated yaw command in gold. Its X-up/Y-right display is a labelled coordinate plot, not a perspective camera view.",
            "The bottom bar shows commands and trailing one-second mean measured body velocities; yaw error compares measured heading with integrated yaw commands. Hand errors average both wrists.",
            "If a policy fails, recording ends with a clearly labelled frozen last valid frame; resets are not presented as continued survival. Comparison panels would hold that failure frame to the common end time.",
            "",
            "Each clip directory includes the checkpoint hash, command schedule, axis-transform audit, survival result, rollout trace, and renderer log.",
            "[validation.json](validation.json) records full-stream frame counts, durations and codecs; [record_jobs.json](record_jobs.json) records launch commands.",
        )
    )
    (ROOT / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
