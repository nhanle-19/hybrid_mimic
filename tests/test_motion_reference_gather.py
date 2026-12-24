"""Active reference reads preserve values without copying the full library."""
import ast
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch


PATH = Path(__file__).resolve().parents[1]/'source/whole_body_tracking/whole_body_tracking/tasks/tracking/mdp/commands.py'


def command_properties():
    tree = ast.parse(PATH.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'MotionCommand')
    cls.bases = []
    names = {'body_pos_w', 'body_quat_w', 'body_lin_vel_w', 'body_ang_vel_w', 'contact_state',
             'anchor_pos_w', 'anchor_quat_w', 'anchor_lin_vel_w', 'anchor_ang_vel_w'}
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    namespace = dict(torch=torch, THRESH=.04)
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(PATH), 'exec'), namespace)
    return namespace['MotionCommand']


@pytest.mark.parametrize('device', ['cpu']+(['cuda'] if torch.cuda.is_available() else []))
def test_joint_frame_body_gather_matches_original_order_and_live_reference_edits(device):
    command = command_properties()()
    command.time_steps = torch.tensor([0, 19, 7, 7, 1], device=device)
    command.body_indexes = torch.tensor([3, 0, 2], device=device)
    command.motion_anchor_body_index = 1
    command.eef_indexes = [2, 0]
    command._env = NS(scene=NS(env_origins=torch.randn(5, 3, device=device)))
    class Motion:
        def __getattr__(self, name):
            raise AssertionError(f'Full-library property must not be read: {name}')
    command.motion = Motion()
    for name, dim in [('pos', 3), ('quat', 4), ('lin_vel', 3), ('ang_vel', 3)]:
        raw = torch.randn(20, 4, dim, device=device)
        setattr(command.motion, f'_body_{name}_w', raw)
        for edit in (False, True):
            if edit:
                raw[7] += 10.
            selected = raw[:, command.body_indexes][command.time_steps]
            anchor = selected[:, command.motion_anchor_body_index]
            if name == 'pos':
                selected = selected+command._env.scene.env_origins[:, None]
                anchor = anchor+command._env.scene.env_origins
            torch.testing.assert_close(getattr(command, f'body_{name}_w'), selected, atol=0, rtol=0)
            torch.testing.assert_close(getattr(command, f'anchor_{name}_w'), anchor, atol=0, rtol=0)
    expected = (command.body_pos_w[:, command.eef_indexes, 2] < .04).float()
    torch.testing.assert_close(command.contact_state, expected, atol=0, rtol=0)
