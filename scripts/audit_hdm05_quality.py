"""Cheap kinematic screening and selected training-reference previews for HDM05.

No simulation, dataset edits, split changes, or held-out policy evaluation.
Run with rl_lab; rendering uses CPU OSMesa by default.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import csv
import html
import json
import os
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from prepare_hdm05 import ROOT, ASSETS, atomic_json, sha

DEFAULT_MODEL = ROOT/'configs/t1_retarget_collision/t1_force2.xml'


def sustained(mask, minimum):
    """Keep only complete true runs of at least minimum frames."""
    mask = np.asarray(mask, dtype=bool)
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    result = np.zeros_like(mask)
    for a, b in zip(edges[::2], edges[1::2]):
        if b-a >= minimum:
            result[a:b] = True
    return result


def sole_motion(position, quat_wxyz, vertices, fps):
    rotation = Rotation.from_quat(quat_wxyz[:, [1, 2, 3, 0]]).as_matrix()
    points = np.einsum('nij,vj->nvi', rotation, vertices)+position[:, None]
    velocity = np.gradient(points, 1/fps, axis=0)
    minimum = points[..., 2].min(axis=1)
    near_lowest = points[..., 2] <= minimum[:, None]+.005
    # Conservative pivot allowance: use the slowest of the lowest sole corners.
    # Differentiate each fixed material point before selecting corners, avoiding
    # artificial spikes when the identity of the lowest corner changes.
    speed = np.linalg.norm(velocity[..., :2], axis=-1)
    speed = np.where(near_lowest, speed, np.inf).min(axis=1)
    near_floor = sustained(minimum <= .02, max(2, round(.1*fps)))
    return minimum, speed, near_floor


def signals(values, raw):
    fps = float(values['fps'].item())
    root = values['body_names'].tolist().index('Trunk')
    position = values['body_pos_w'][:, root].astype(float)
    original = gaussian_filter1d(raw['q'][:, 2], .03*float(raw['fps'].item()), mode='nearest')
    before = np.interp(values['source_time_s'], raw['source_time_s'], original)
    correction = position[:, 2]-before
    acceleration = np.gradient(values['body_lin_vel_w'][:, root].astype(float), 1/fps, axis=0)
    contacts = json.loads((ASSETS/'wbc_acc_contacts.json').read_text())['bodies']
    heights, speeds, masks = [], [], []
    for name in ('left_foot_link', 'right_foot_link'):
        i = values['body_names'].tolist().index(name)
        height, speed, mask = sole_motion(values['body_pos_w'][:, i].astype(float),
                                         values['body_quat_w'][:, i],
                                         np.array(contacts[name]['sole_vertices']), fps)
        heights.append(height)
        speeds.append(speed)
        masks.append(mask)
    return dict(root_z=position[:, 2], before_z=before, correction=correction,
                correction_step=np.r_[0., np.abs(np.diff(correction))],
                root_z_step=np.r_[0., np.abs(np.diff(position[:, 2]))],
                root_acceleration=np.linalg.norm(acceleration, axis=-1),
                vertical_acceleration=np.abs(acceleration[:, 2]),
                sole_height=np.array(heights).T, sole_speed=np.array(speeds).T,
                near_floor=np.array(masks).T)


def scan(args):
    started = time.monotonic()
    rows = []
    for split in ('train', 'eval'):
        manifest = json.loads((args.dataset/split/'manifest.json').read_text())
        if not manifest['complete']:
            raise ValueError(f'Incomplete dataset: {split}')
        for record in manifest['motions']:
            path = args.dataset/split/record['file']
            if sha(path) != record['sha256']:
                raise ValueError(f'Changed export: {path}')
            rawpath = args.work/'raw'/record['file']
            meta = json.loads(rawpath.with_suffix('.json').read_text())
            if sha(rawpath) != meta['sha256'] or meta['signature'] != record['build_signature']:
                raise ValueError(f'Changed raw cache: {rawpath}')
            with np.load(path, allow_pickle=False) as archive:
                values = dict(archive)
            with np.load(rawpath, allow_pickle=False) as archive:
                raw = dict(archive)
            s = signals(values, raw)
            if abs(s['correction'].max()-record['preparation']['max_root_lift_m']) > 1e-5:
                raise ValueError(f'Height correction reconstruction mismatch: {path}')
            fps = float(values['fps'].item())
            eligible = s['near_floor']
            slipping = eligible & (s['sole_speed'] > .2)
            slip_frame = np.where(eligible, s['sole_speed'], 0.).max(axis=1)
            slip_values = s['sole_speed'][eligible]
            row = dict(file=record['file'], split=split, sha256=record['sha256'],
                       frames=len(s['root_z']), duration_s=(len(s['root_z'])-1)/fps,
                       floor_lift_max_m=float(s['correction'].max()),
                       floor_lift_range_m=float(np.ptp(s['correction'])),
                       floor_lift_step_max_m=float(s['correction_step'].max()),
                       floor_lift_step_p99_m=float(np.quantile(s['correction_step'], .99)),
                       root_z_step_max_m=float(s['root_z_step'].max()),
                       root_z_min_m=float(s['root_z'].min()),
                       vertical_acceleration_max_m_s2=float(s['vertical_acceleration'].max()),
                       vertical_acceleration_p99_m_s2=float(np.quantile(s['vertical_acceleration'], .99)),
                       root_acceleration_max_m_s2=float(s['root_acceleration'].max()),
                       root_acceleration_p99_m_s2=float(np.quantile(s['root_acceleration'], .99)),
                       near_floor_foot_frames=int(eligible.sum()),
                       slip_foot_frames=int(slipping.sum()),
                       slip_fraction=float(slipping.sum()/max(1, eligible.sum())),
                       slip_speed_p95_m_s=float(np.quantile(slip_values, .95)) if len(slip_values) else 0.,
                       slip_speed_max_m_s=float(slip_frame.max()),
                       both_feet_above_2cm_fraction=float(np.mean(np.all(s['sole_height'] > .02, axis=1))),
                       sole_min_m=float(s['sole_height'].min()),
                       timing_scale=record['preparation']['timing_scale'],
                       events=dict(correction_step=int(np.argmax(s['correction_step'])),
                                   slip=int(np.argmax(slip_frame)),
                                   acceleration=int(np.argmax(s['vertical_acceleration'])),
                                   floor_lift=int(np.argmax(s['correction'])),
                                   low_root=int(np.argmin(s['root_z']))))
            row['screening_flags'] = []
            for flag, condition in (
                ('correction_changes_over_2cm_in_20ms', row['floor_lift_step_max_m'] > .02),
                ('near_floor_sliding_over_10percent', row['slip_fraction'] > .1),
                ('vertical_acceleration_over_2g', row['vertical_acceleration_max_m_s2'] > 19.62),
            ):
                if condition:
                    row['screening_flags'].append(flag)
            rows.append(row)
        print(f'Scanned {split}: {len(manifest["motions"])} recordings', flush=True)
    metrics = [k for k, value in rows[0].items() if isinstance(value, (int, float))]
    summary = dict(clips=len(rows), total_frames=sum(r['frames'] for r in rows),
                   elapsed_s=time.monotonic()-started, by_split={})
    for split in ('train', 'eval'):
        selected = [r for r in rows if r['split'] == split]
        summary['by_split'][split] = dict(
            clips=len(selected), flagged_clips=sum(bool(r['screening_flags']) for r in selected),
            flag_counts=dict(Counter(f for r in selected for f in r['screening_flags'])),
            distributions={key: dict(zip(('min', 'median', 'p90', 'max'),
                                        np.quantile([r[key] for r in selected], [0, .5, .9, 1]).tolist())) for key in metrics},
            frame_weighted_slip_fraction=sum(r['slip_foot_frames'] for r in selected)/max(1, sum(r['near_floor_foot_frames'] for r in selected)))
    report = dict(version=1, dataset=str(args.dataset), summary=summary, recordings=rows,
                  methodology=dict(fps=50, near_floor_height_m=.02, minimum_near_floor_duration_s=.1,
                                   sliding_threshold_m_s=.2, sole_point_selection='slowest of corners within 5 mm of lowest corner',
                                   correction_step_threshold_m=.02, vertical_acceleration_threshold_m_s2=19.62),
                  limitations='Screening cues, not pass/fail feasibility tests. Near-floor motion is a sliding proxy without contact labels; takeoff/landing can trigger it. Acceleration spikes can be intentional. No policy or physics rollout. All eval files receive the same fixed asset checks; visual selection and pilot use train only.',
                  provenance=dict(script_sha256=sha(Path(__file__)), plan_sha256=sha(ROOT/'configs/hdm05_split_v1.json'),
                                  train_manifest_sha256=sha(args.dataset/'train/manifest.json'),
                                  eval_manifest_sha256=sha(args.dataset/'eval/manifest.json')))
    atomic_json(args.output/'audit.json', report)
    fields = [key for key in rows[0] if key not in ('events', 'screening_flags')]+['screening_flags']
    with (args.output/'metrics.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({**{k: r[k] for k in fields}, 'screening_flags': ';'.join(r['screening_flags'])} for r in rows)
    selection = select_training(rows)
    atomic_json(args.output/'selection.json', selection)
    print(json.dumps(dict(clips=summary['clips'], elapsed_s=summary['elapsed_s'],
                          training_flags=summary['by_split']['train']['flag_counts'],
                          previews=len(selection)), indent=2), flush=True)


def select_training(rows):
    train = [r for r in rows if r['split'] == 'train']
    selected, groups = [], set()

    def add(row, reason, event):
        group = '_'.join(row['file'].split('_')[1:3])
        if group in groups:
            return False
        groups.add(group)
        selected.append(dict(file=row['file'], split='train', sha256=row['sha256'], reason=reason,
                             center_frame=row['events'].get(event, row['frames']//2)))
        return True

    for metric, reason, event, count in (
        ('floor_lift_step_max_m', 'largest changes in floor correction', 'correction_step', 2),
        ('slip_fraction', 'highest near-floor sliding fractions', 'slip', 2),
        ('vertical_acceleration_max_m_s2', 'largest vertical acceleration spikes', 'acceleration', 2),
        ('floor_lift_max_m', 'large total floor correction', 'floor_lift', 1),
    ):
        taken = 0
        for row in sorted(train, key=lambda r: r[metric], reverse=True):
            taken += add(row, reason, event)
            if taken == count:
                break
    typical = [r for r in train if r['floor_lift_max_m'] <= .1]
    median_slip = np.median([r['slip_fraction'] for r in typical])
    taken = 0
    for row in sorted(typical, key=lambda r: abs(r['slip_fraction']-median_slip)):
        taken += add(row, 'typical clip without original floor-correction warning', 'middle')
        if taken == 3:
            break
    return selected


def collisions(args):
    """Check every exported pose against the existing USD-derived colliders."""
    import mujoco as mj
    description = json.loads(args.model.with_name('model.json').read_text())
    assert description['model_sha256'] == sha(args.model)
    assert description['source_dynamics_sha256'] == sha(ASSETS/'wbc_acc_dynamics.json')
    model = mj.MjModel.from_xml_path(str(args.model))
    state = mj.MjData(model)
    started, rows = time.monotonic(), []
    audit = json.loads((args.output/'audit.json').read_text())
    joint_names = [mj.mj_id2name(model, mj.mjtObj.mjOBJ_JOINT, j) for j in range(1, model.njnt)]
    for record in audit['recordings']:
        path = args.dataset/record['split']/record['file']
        assert sha(path) == record['sha256']
        with np.load(path, allow_pickle=False) as archive:
            values = dict(archive)
        root_index = values['body_names'].tolist().index('Trunk')
        order = [values['joint_names'].tolist().index(name) for name in joint_names]
        poses = np.c_[values['body_pos_w'][:, root_index], values['body_quat_w'][:, root_index], values['joint_pos'][:, order]]
        row = dict(file=record['file'], split=record['split'], sha256=record['sha256'], frames=len(poses),
                   ground_max_m=0., self_max_m=0., ground_frames_over_3mm=0, self_frames_over_3mm=0,
                   ground_peak_frame=0, self_peak_frame=0, ground_pair=[], self_pair=[])
        for i, pose in enumerate(poses):
            state.qpos[:] = pose
            mj.mj_fwdPosition(model, state)
            ground, internal = 0., 0.
            for contact in state.contact:
                depth = -float(contact.dist)
                if depth <= 0:
                    continue
                bodies = model.geom_bodyid[contact.geom]
                kind = 'ground' if 0 in bodies else 'self'
                if kind == 'ground':
                    ground = max(ground, depth)
                else:
                    internal = max(internal, depth)
                if depth > row[kind+'_max_m']:
                    row[kind+'_max_m'] = depth
                    row[kind+'_peak_frame'] = i
                    row[kind+'_pair'] = [mj.mj_id2name(model, mj.mjtObj.mjOBJ_GEOM, int(g)) for g in contact.geom]
            row['ground_frames_over_3mm'] += int(ground > .003)
            row['self_frames_over_3mm'] += int(internal > .003)
        rows.append(row)
        if len(rows) % 25 == 0:
            print(f'Collision screen {len(rows)}/{len(audit["recordings"])}', flush=True)
    summary = {split: dict(clips=sum(r['split'] == split for r in rows),
                           ground_flagged=sum(r['split'] == split and r['ground_max_m'] > .003 for r in rows),
                           self_flagged=sum(r['split'] == split and r['self_max_m'] > .003 for r in rows),
                           max_ground_m=max(r['ground_max_m'] for r in rows if r['split'] == split),
                           max_self_m=max(r['self_max_m'] for r in rows if r['split'] == split)) for split in ('train', 'eval')}
    result = dict(summary=summary, elapsed_s=time.monotonic()-started, recordings=rows,
                  model_sha256=sha(args.model), threshold_m=.003, every_exported_frame_checked=True,
                  limitation='Geometric overlaps of USD-derived collision shapes in MuJoCo; not a dynamic rollout or exact PhysX contact result.')
    atomic_json(args.output/'collisions.json', result)
    selection = json.loads((args.output/'selection.json').read_text())[:10]
    used_groups = {'_'.join(r['file'].split('_')[1:3]) for r in selection}
    for key, reason in (('self_max_m', 'largest self-collider overlap'),
                        ('ground_frames_over_3mm', 'persistent ground penetration')):
        for row in sorted((r for r in rows if r['split'] == 'train'), key=lambda r: r[key], reverse=True):
            group = '_'.join(row['file'].split('_')[1:3])
            if group not in used_groups:
                kind = 'self' if key.startswith('self') else 'ground'
                selection.append(dict(file=row['file'], split='train', sha256=row['sha256'], reason=reason,
                                      center_frame=row[kind+'_peak_frame']))
                used_groups.add(group)
                break
    atomic_json(args.output/'selection.json', selection)
    print(json.dumps({k: v for k, v in result.items() if k != 'recordings'}, indent=2), flush=True)


def preview_model(model_path, output):
    """Keep actual training kinematics; add visual meshes and a floor grid."""
    model_report = json.loads(model_path.with_name('model.json').read_text())
    if model_report['source_dynamics_sha256'] != sha(ASSETS/'wbc_acc_dynamics.json') or model_report['model_sha256'] != sha(model_path):
        raise ValueError('Stale independent MuJoCo model')
    root = ET.parse(model_path).getroot()
    asset = ET.SubElement(root, 'asset')
    ET.SubElement(asset, 'texture', name='grid', type='2d', builtin='checker', rgb1='.87 .89 .91', rgb2='.69 .74 .79', width='512', height='512')
    ET.SubElement(asset, 'material', name='floor_grid', texture='grid', texrepeat='8 8', reflectance='.05')
    gmr = ET.parse(ROOT/'GMR/assets/booster_t1/T1_serial.xml').getroot()
    for item in gmr.find('asset'):
        if item.tag == 'mesh':
            item = copy.deepcopy(item)
            item.set('file', str(ROOT/'GMR/assets/booster_t1/meshes'/item.get('file')))
            asset.append(item)
    bodies = {b.get('name'): b for b in root.iter('body')}
    for body in gmr.iter('body'):
        if body.get('name') not in bodies:
            continue
        for geom in body.findall('geom'):
            if geom.get('class') == 'visual':
                ET.SubElement(bodies[body.get('name')], 'geom', type='mesh', mesh=geom.get('mesh'),
                              group='2', contype='0', conaffinity='0', density='0',
                              rgba='.25 .40 .58 1', **{k: v for k, v in geom.attrib.items() if k in ('pos', 'quat')})
    for geom in root.iter('geom'):
        if geom.get('name', '').endswith('_collision'):
            geom.set('group', '3')
        if geom.get('name') == 'floor':
            geom.set('material', 'floor_grid')
    ET.SubElement(root.find('worldbody'), 'light', pos='0 -2 4', dir='0 .3 -1', diffuse='.8 .8 .8')
    path = output/'preview_model.xml'
    ET.ElementTree(root).write(path, encoding='unicode')
    return path


def render(args):
    os.environ.setdefault('MUJOCO_GL', 'osmesa')
    import mujoco as mj
    import imageio_ffmpeg
    from PIL import Image, ImageDraw, ImageFont
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    report = json.loads((args.output/'audit.json').read_text())
    rows = {r['file']: r for r in report['recordings']}
    selection = json.loads((args.output/'selection.json').read_text())
    model = mj.MjModel.from_xml_path(str(preview_model(args.model, args.output)))
    model.vis.global_.offwidth, model.vis.global_.offheight = 640, 480
    state, option = mj.MjData(model), mj.MjvOption()
    option.geomgroup[3] = 0
    camera = mj.MjvCamera()
    camera.azimuth, camera.elevation, camera.distance = 135, -20, 2.7
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 15)
    cards, render_records = [], []
    with mj.Renderer(model, height=480, width=640) as renderer:
        for index, item in enumerate(selection):
            assert item['split'] == 'train'
            path = args.dataset/'train'/item['file']
            assert sha(path) == item['sha256']
            with np.load(path, allow_pickle=False) as archive:
                values = dict(archive)
            with np.load(args.work/'raw'/item['file'], allow_pickle=False) as archive:
                raw = dict(archive)
            s = signals(values, raw)
            fps, n = float(values['fps'].item()), len(values['joint_pos'])
            names = values['body_names'].tolist()
            root_index = names.index('Trunk')
            joints = [mj.mj_id2name(model, mj.mjtObj.mjOBJ_JOINT, j) for j in range(1, model.njnt)]
            order = [values['joint_names'].tolist().index(name) for name in joints]
            q = np.c_[values['body_pos_w'][:, root_index], values['body_quat_w'][:, root_index], values['joint_pos'][:, order]]
            bids = [mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, name) for name in names]
            errors = []
            for i in np.unique(np.r_[np.linspace(0, n-1, 20).astype(int), item['center_frame']]):
                state.qpos[:] = q[i]
                mj.mj_kinematics(model, state)
                errors.append(float(np.abs(state.xpos[bids]-values['body_pos_w'][i]).max()))
            if max(errors) > 3e-6:
                raise ValueError(f'Preview model FK differs from exported body poses: {path}: {max(errors)}')
            start = max(0, min(n-round(6*fps), item['center_frame']-round(3*fps)))
            end = min(n, start+round(6*fps))
            stem = path.stem

            def frame(i, label):
                state.qpos[:] = q[i]
                mj.mj_forward(model, state)
                camera.lookat[:] = [q[i, 0], q[i, 1], .58]
                renderer.update_scene(state, camera, scene_option=option)
                canvas = Image.fromarray(renderer.render().copy())
                draw = ImageDraw.Draw(canvas)
                draw.rectangle((0, 0, 640, 57), fill=(245, 248, 251))
                draw.text((10, 5), f'{index+1:02d} {stem}', font=font, fill=(25, 40, 60))
                draw.text((10, 30), f'{label} | {i/fps:.2f}s | reference, no policy', font=font, fill=(25, 40, 60))
                draw.rectangle((0, 446, 640, 480), fill=(245, 248, 251))
                speeds = [f'{s["sole_speed"][i,j]:.2f}' if s['near_floor'][i,j] else 'air' for j in range(2)]
                draw.text((10, 453), f'Floor lift {s["correction"][i]*100:.1f} cm | near-floor speed L/R {speeds[0]}/{speeds[1]} m/s', font=font, fill=(25, 40, 60))
                return canvas

            # 50/2 = 25 fps; real-time six-second excerpts, never sped up.
            video = args.output/(stem+'.mp4')
            writer = imageio_ffmpeg.write_frames(str(video), (640, 480), fps=25, codec='libx264', quality=6,
                                                output_params=['-movflags', '+faststart'])
            writer.send(None)
            try:
                for i in range(start, end, 2):
                    writer.send(np.asarray(frame(i, 'Selected event')))
            finally:
                writer.close()
            detail_ids = np.linspace(start, end-1, 6).astype(int)
            overview_ids = np.linspace(0, n-1, 6).astype(int)
            for label, ids in (('detail', detail_ids), ('overview', overview_ids)):
                sheet = Image.new('RGB', (1920, 960), 'white')
                for k, i in enumerate(ids):
                    sheet.paste(frame(i, label), ((k%3)*640, (k//3)*480))
                sheet.save(args.output/(stem+'_'+label+'.jpg'), quality=88)
            t = np.arange(n)/fps
            figure, axes = plt.subplots(3, 1, figsize=(10, 6), sharex=True)
            axes[0].plot(t, s['before_z'], label='before floor correction', lw=.8)
            axes[0].plot(t, s['root_z'], label='exported', lw=.8)
            axes[0].set_ylabel('root z (m)'); axes[0].legend(fontsize=8)
            axes[1].plot(t, 100*s['correction'], lw=.8); axes[1].set_ylabel('floor lift (cm)')
            for j, name in enumerate(('left', 'right')):
                axes[2].plot(t, np.where(s['near_floor'][:, j], s['sole_speed'][:, j], np.nan), label=name, lw=.7)
            axes[2].axhline(.2, color='black', ls='--', lw=.7); axes[2].set_ylabel('near-floor speed (m/s)')
            axes[2].set_xlabel('recording time (s)'); axes[2].legend(fontsize=8)
            for axis in axes:
                axis.axvspan(start/fps, (end-1)/fps, color='gold', alpha=.15)
            figure.suptitle(stem); figure.tight_layout(); figure.savefig(args.output/(stem+'_metrics.png'), dpi=110)
            plt.close(figure)
            row = rows[item['file']]
            cards.append(f'<section><h2>{index+1}. {html.escape(stem)}</h2><p>{html.escape(item["reason"])}. '
                         f'Lift max {row["floor_lift_max_m"]*100:.1f} cm; largest correction step {row["floor_lift_step_max_m"]*100:.1f} cm/20 ms; '
                         f'near-floor sliding {row["slip_fraction"]*100:.1f}%; peak vertical acceleration {row["vertical_acceleration_max_m_s2"]:.1f} m/s².</p>'
                         f'<video controls preload="metadata" src="{stem}.mp4"></video><p>Selected event {start/fps:.2f}–{(end-1)/fps:.2f}s of {(n-1)/fps:.2f}s.</p>'
                         f'<a href="{stem}_detail.jpg">Event frames</a> · <a href="{stem}_overview.jpg">Whole-clip samples</a>'
                         f'<img loading="lazy" src="{stem}_metrics.png"></section>')
            render_records.append(dict(**item, start_s=start/fps, end_s=(end-1)/fps, max_fk_error_m=max(errors),
                                       video_bytes=video.stat().st_size))
            print(f'Rendered {index+1}/{len(selection)}: {stem}', flush=True)
    atomic_json(args.output/'renders.json', render_records)
    (args.output/'report.html').write_text('<!doctype html><meta charset="utf-8"><title>HDM05 quality review</title>'
        '<style>body{font:16px system-ui;max-width:1050px;margin:30px auto;padding:0 20px;color:#22364a;line-height:1.5}video{width:640px;max-width:100%}img{max-width:100%}section{margin:40px 0;border-top:1px solid #ccd}a{color:#17688b}</style>'
        f'<h1>HDM05 reference quality review</h1><p>All 215 files screened; {len(selection)} training recordings selected for visual review. '
        'These are kinematic reference previews, not policy rollouts. Camera follows the root; the floor grid remains fixed in the world.</p>'
        '<p>Near-floor sliding is a conservative proxy without contact labels. Thresholds prioritize review and do not classify feasibility. '
        'The 54 held-out recordings were screened with identical fixed asset checks and were not used for visual selection or pilot training.</p>'
        '<p><a href="audit.json">Full audit</a> · <a href="collisions.json">All-frame collision checks</a> · <a href="metrics.csv">Per-recording metrics</a> · <a href="selection.json">Selection</a></p>'+''.join(cards))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('scan', 'collisions', 'render', 'all'))
    parser.add_argument('--dataset', type=Path, default=ROOT/'retargeted_motion/hdm05')
    parser.add_argument('--work', type=Path, default=ROOT/'outputs/motion_preparation/hdm05_v1')
    parser.add_argument('--output', type=Path, default=ROOT/'outputs/motion_preparation/hdm05_v1/quality_review')
    parser.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage in ('scan', 'all'):
        scan(args)
    if args.stage in ('collisions', 'all'):
        collisions(args)
    if args.stage in ('render', 'all'):
        render(args)


if __name__ == '__main__':
    main()
