#!/usr/bin/env python3
"""Build the frozen showcase selection from unchanged prepared references."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source/whole_body_tracking/whole_body_tracking/utils"))
from motion_library import MotionLibrary


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, default=ROOT / "configs/force_showcase30_v1.json")
    parser.add_argument("--output", type=Path, help="Default: target in selection config")
    args = parser.parse_args()
    selection = read(args.selection)
    output = args.output or ROOT / selection["target"]
    rows = selection["motions"]
    filenames = {r["file"] for r in rows}
    require(len(rows) == selection["count"] == len(filenames), "Wrong count or duplicate filenames")
    require(len({r["sha256"] for r in rows}) == len(rows), "Duplicate reference payload")
    require(all(Path(n).name == n and n.endswith(".npz") for n in filenames), "Unsafe output filename")
    require(not ({p.name for p in output.glob("*.npz")} - filenames), "Output contains unselected NPZs")

    eval_path = ROOT / "retargeted_motion/hdm05_feet_only_v2/eval/manifest.json"
    eval_manifest = read(eval_path)
    eval_hashes = {r["sha256"] for r in eval_manifest["motions"]}
    eval_sources = {r["source"] for r in eval_manifest["motions"]}
    eval_groups = {r["split_group"] for r in eval_manifest["motions"]}
    require(not eval_hashes.intersection(r["sha256"] for r in rows), "Held-out payload in training selection")
    frozen_split = {r["file"]: r for r in read(ROOT / "configs/hdm05_split_v1.json")["recordings"]}
    short_sources = {r["name"]: r for r in read(ROOT / "configs/contact_training_sources.json")["sources"]}
    manifests, records, ordering = {}, [], None
    for row in rows:
        source = ROOT / row["source"]
        source_manifest = ROOT / row["source_manifest"]
        if source_manifest not in manifests:
            manifests[source_manifest] = {r["file"]: r for r in read(source_manifest)["motions"]}
        original = manifests[source_manifest][source.name]
        require(sha(source) == row["sha256"] == original["sha256"], f"Source hash mismatch: {source}")
        target = output / row["file"]
        require(not target.exists() or sha(target) == row["sha256"], f"Refusing to replace changed file: {target}")
        with np.load(source, allow_pickle=False) as z:
            fps, frames = float(z["fps"].item()), len(z["joint_pos"])
            require(fps == row["fps"] == 50 and frames == row["frames"], f"Timing mismatch: {source}")
            names = (tuple(z["joint_names"].tolist()), tuple(z["body_names"].tolist()))
            require(ordering is None or names == ordering, f"Joint/body ordering mismatch: {source}")
            ordering = names
            shapes = {"joint_pos": (frames, len(names[0])), "joint_vel": (frames, len(names[0])),
                      "body_pos_w": (frames, len(names[1]), 3), "body_quat_w": (frames, len(names[1]), 4),
                      "body_lin_vel_w": (frames, len(names[1]), 3), "body_ang_vel_w": (frames, len(names[1]), 3)}
            for key, shape in shapes.items():
                require(z[key].shape == shape and np.isfinite(z[key]).all(), f"Bad {key}: {source}")
            require(np.max(np.abs(np.linalg.norm(z["body_quat_w"], axis=-1)-1)) < 1e-5,
                    f"Nonunit quaternion: {source}")

        provenance = original.get("source_provenance") or short_sources.get(source.stem) or {"source": original["source"]}
        origin_name = Path(provenance["source"]).name
        hdm_split = None
        if origin_name.startswith("HDM_"):
            require(origin_name in frozen_split, f"Unknown HDM recording: {origin_name}")
            hdm_split = frozen_split[origin_name]
            require(hdm_split["split"] == "train" and hdm_split["source"] not in eval_sources
                    and hdm_split["split_group"] not in eval_groups, f"Held-out source/group: {origin_name}")
        records.append({**row, "duration_s": frames/fps, "bytes": source.stat().st_size,
                        "source_manifest_sha256": sha(source_manifest), "source_record": original,
                        "upstream_provenance": provenance,
                        "hdm_split": ({k: hdm_split[k] for k in ("source", "source_sha256", "split", "split_group")}
                                      if hdm_split else None)})

    # Verify everything before exporting; existing matching copies are reusable.
    output.mkdir(parents=True, exist_ok=True)
    for row in records:
        target = output / row["file"]
        if not target.exists():
            shutil.copy2(ROOT / row["source"], target)
        require(sha(target) == row["sha256"], f"Copy hash mismatch: {target}")
    library = MotionLibrary(output, device="cpu")
    require(library.num_clips == len(rows), "Loader clip count mismatch")
    require(library.time_step_total == sum(r["frames"] for r in rows), "Loader frame count mismatch")
    manifest = {k: v for k, v in selection.items() if k != "motions"}
    manifest.update(selection_config=str(args.selection.resolve().relative_to(ROOT)),
                    selection_config_sha256=sha(args.selection), complete=True,
                    completion_meaning="All selected payloads copied and loader-validated; not policy performance.",
                    total_frames=library.time_step_total, total_seconds=sum(r["duration_s"] for r in records),
                    total_bytes=sum(r["bytes"] for r in records),
                    family_counts=dict(Counter(r["family"] for r in records)),
                    tier_counts=dict(Counter(r["tier"] for r in records)),
                    held_out_audit={"manifest": str(eval_path.relative_to(ROOT)), "sha256": sha(eval_path),
                                    "recordings": len(eval_sources), "payload_overlap": 0,
                                    "hdm_source_or_group_overlap": 0,
                                    "note": "Source/group audit includes the two existing HDM dance excerpts."},
                    validation={"hashes": True, "finite_arrays": True, "unit_quaternions": True,
                                "consistent_names_and_shapes": True, "motion_library_cpu": True},
                    motions=records)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(json.dumps({k: manifest[k] for k in ("library_id", "count", "total_frames", "total_seconds",
                                              "total_bytes", "family_counts", "tier_counts", "validation")}, indent=2))


if __name__ == "__main__":
    main()
