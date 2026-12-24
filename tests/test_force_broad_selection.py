"""Guard the broad restart against source leakage and recipe drift."""
import copy
import importlib.util
import json
from pathlib import Path
import shlex
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('broad_builder', ROOT/'scripts/prepare_force_broad147.py')
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


@pytest.fixture
def selection():
    return json.loads((ROOT/'configs/force_broad147_v1.json').read_text())


@pytest.fixture
def frozen():
    return {r['file']:r for r in json.loads((ROOT/'configs/hdm05_split_v1.json').read_text())['recordings']}


def test_frozen_selection_has_disjoint_sources_and_fixed_panel(selection, frozen):
    assert builder.audit_splits(selection, frozen)['hdm_heldout_recordings'] == 50
    heldout = {r['file']:r for r in selection['motions'] if r['split']=='eval'}
    assert len(selection['heldout_panel']) == 11
    assert {heldout[n]['family'] for n in selection['heldout_panel']} == {r['family'] for r in heldout.values()}
    train = [r for r in selection['motions'] if r['split']=='train']
    assert len(train) == 147
    assert sum(r['kind']=='synthetic_contact_fixture' for r in train) == 4
    assert not any('_mirrored' in r['file'] for r in train)


def test_reject_duplicate_payload_across_splits(selection, frozen):
    source = next(r for r in selection['motions'] if r['split']=='train')
    target = next(r for r in selection['motions'] if r['split']=='eval')
    target['sha256'] = source['sha256']
    with pytest.raises(ValueError, match='Duplicate payload'):
        builder.audit_splits(selection, frozen)


def test_reject_heldout_recording_even_with_new_filename_and_payload(selection, frozen):
    heldout = next(r for r in selection['motions'] if r['split']=='eval')
    target = next(r for r in selection['motions'] if r['split']=='train')
    target.update(origin=heldout['origin'], origin_sha256=heldout['origin_sha256'],
                  split_group=heldout['split_group'])
    with pytest.raises(ValueError, match='Frozen split violation'):
        builder.audit_splits(selection, frozen)


def test_reject_wrong_hdm_group(selection, frozen):
    selection['motions'][0]['split_group'] = 'different/group'
    with pytest.raises(ValueError, match='Incorrect source group'):
        builder.audit_splits(selection, frozen)


def test_reject_hard16_source_variant_in_training(selection, frozen):
    target = next(r for r in selection['motions'] if r['kind']=='synthetic_contact_fixture')
    target['origin'] = selection['protected_hard16'][0]['origin']
    target['file'] = 'newly_retargeted_mirrored_quick_advance.npz'
    with pytest.raises(ValueError, match='Hard16 held-out origin'):
        builder.audit_splits(selection, frozen)


def test_launcher_uses_stronger_cap_penalty_and_uniform_sampling_and_allows_overrides():
    recipe = json.loads((ROOT/'configs/force_dec9_restart_v1.json').read_text())
    result = subprocess.run(['bash', str(ROOT/'scripts/train_force.sh'), '--dry-run'],
                            text=True, capture_output=True, check=True)
    args = shlex.split(result.stdout)
    replacements = {'env.rewards.action_change.weight=-0.1': 'env.rewards.action_change.weight=-0.15',
                    'env.force_sampling.enabled=true': 'env.force_sampling.enabled=false'}
    expected = [replacements.get(a, a) for a in recipe['hydra_overrides']
                if not a.startswith('env.force_sampling.length_weighted_after_iterations=')]
    assert [a for a in args if '=' in a] == expected
    for flag, expected in [('--task',recipe['task']), ('--motion_dir',recipe['restart']['motion_dir']),
                           ('--logger','wandb'), ('--log_project_name','hybrid_mimic'),
                           ('--device','cuda:0'), ('--seed','42')]:
        assert args[args.index(flag)+1] == expected
    override = subprocess.run(['bash', str(ROOT/'scripts/train_force.sh'), '--dry-run',
                               '--num_envs','64','--max_iterations','1'],
                              text=True, capture_output=True, check=True)
    assert shlex.split(override.stdout)[-4:] == ['--num_envs','64','--max_iterations','1']
