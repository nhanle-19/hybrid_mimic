#!/usr/bin/env python3
"""Render selected references for visual review (no policy simulation)."""
import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import imageio_ffmpeg
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, default=ROOT / "configs/force_showcase30_v1.json")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/motion_preparation/force_showcase30_v1/review")
    parser.add_argument("--video", action="store_true", help="Also render four-second highlights at original speed")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    selection = json.loads(args.selection.read_text())
    model = mj.MjModel.from_xml_path(str(ROOT / "GMR/assets/booster_t1/T1_serial.xml"))
    data = mj.MjData(model)
    option = mj.MjvOption()
    option.geomgroup[3] = 0
    camera = mj.MjvCamera()
    camera.azimuth, camera.elevation, camera.distance = 140, -16, 2.4
    font = ImageFont.truetype("/usr/share/fonts/truetype/freefont/FreeSans.ttf", 18)
    small = ImageFont.truetype("/usr/share/fonts/truetype/freefont/FreeSans.ttf", 14)
    joints = [mj.mj_id2name(model, mj.mjtObj.mjOBJ_JOINT, j) for j in range(1, model.njnt)]
    records, sheets = [], []
    writer = None
    if args.video:
        writer = imageio_ffmpeg.write_frames(str(args.output / "reference_highlights.mp4"),
                    (640, 480), fps=25, codec="libx264", quality=7, macro_block_size=2,
                    output_params=["-threads", "2", "-movflags", "+faststart"])
        writer.send(None)
    try:
        with mj.Renderer(model, height=480, width=640) as renderer:
            for index, row in enumerate(selection["motions"]):
                path = ROOT / row["source"]
                if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
                    raise ValueError(f"Source hash changed: {path}")
                with np.load(path, allow_pickle=False) as z:
                    names = z["body_names"].tolist()
                    root = names.index("Trunk")
                    order = [z["joint_names"].tolist().index(j) for j in joints]
                    q = np.c_[z["body_pos_w"][:, root], z["body_quat_w"][:, root], z["joint_pos"][:, order]]
                    q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)
                    fps, n = float(z["fps"].item()), len(q)
                    # Include extreme poses as well as uniformly spaced frames.
                    feet = [i for i, name in enumerate(names) if "foot" in name.lower()]
                    if not feet:
                        feet = [names.index("left_ankle_roll_link"), names.index("right_ankle_roll_link")]
                    peak_lift = int(np.argmax(z["body_pos_w"][:, feet, 2].max(axis=1)))
                    low = int(np.argmin(q[:, 2]))
                    extreme = low if row["family"] in ("crouch_and_rise", "bending_and_reaching") else peak_lift
                    poses = sorted(set([0, n-1, n//4, n//2, 3*n//4, low, peak_lift]))

                def frame(i):
                    data.qpos[:] = q[i]
                    mj.mj_forward(model, data)
                    camera.lookat[:] = [q[i, 0], q[i, 1], .52]
                    renderer.update_scene(data, camera, scene_option=option)
                    canvas = Image.fromarray(renderer.render().copy())
                    draw = ImageDraw.Draw(canvas)
                    draw.rectangle((0, 0, 640, 64), fill=(247, 249, 252))
                    draw.text((12, 4), f'{index+1:02d}/30  {row["label"]}', font=font, fill=(20, 35, 50))
                    draw.text((12, 28), row["file"], font=small, fill=(55, 70, 85))
                    draw.text((12, 46), "REFERENCE ONLY | no learned-policy rollout", font=small, fill=(130, 55, 20))
                    draw.rectangle((0, 450, 640, 480), fill=(247, 249, 252))
                    draw.text((12, 456), f'{i/fps:.2f} / {(n-1)/fps:.2f} s | {row["tier"]}', font=font, fill=(20, 35, 50))
                    return np.asarray(canvas)

                sheet = Image.new("RGB", (320*len(poses), 240), "white")
                for col, i in enumerate(poses):
                    sheet.paste(Image.fromarray(frame(i)).resize((320, 240)), (320*col, 0))
                sheets.append(sheet)
                if len(sheets) == 5 or index == len(selection["motions"])-1:
                    page = Image.new("RGB", (max(s.width for s in sheets), 240*len(sheets)), "white")
                    for j, s in enumerate(sheets):
                        page.paste(s, (0, 240*j))
                    page.save(args.output / f"contact_sheet_{index//5+1:02d}.jpg", quality=93)
                    sheets = []
                start = max(0, min(extreme-int(2*fps), n-int(4*fps)))
                end = min(n, start+int(4*fps))
                if writer:
                    for i in range(start, end, 2):
                        writer.send(frame(i))
                records.append(dict(file=row["file"], sha256=row["sha256"], pose_frames=poses,
                                    preview_start_s=start/fps, preview_end_s=(end-1)/fps,
                                    source_duration_s=(n-1)/fps, reference_only=True))
                print(f'Reviewed {index+1}/30: {row["file"]}', flush=True)
    finally:
        if writer:
            writer.close()
    (args.output / "review.json").write_text(json.dumps(records, indent=2)+"\n")


if __name__ == "__main__":
    main()
