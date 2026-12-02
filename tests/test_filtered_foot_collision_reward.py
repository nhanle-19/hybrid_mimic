"""Exercise the reward without launching Isaac Sim or importing its app."""
import ast
from pathlib import Path
from types import SimpleNamespace as NS

import torch


def reward_function():
    path = Path(__file__).resolve().parents[1]/'source/whole_body_tracking/whole_body_tracking/tasks/tracking/mdp/rewards.py'
    function = next(n for n in ast.parse(path.read_text()).body
                    if isinstance(n, ast.FunctionDef) and n.name == 'left_foot_right_foot_collision')
    module = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), function], type_ignores=[])
    namespace = {'torch': torch}
    exec(compile(ast.fix_missing_locations(module), str(path), 'exec'), namespace)
    return namespace[function.name]


def call(data):
    env = NS(scene=NS(sensors={'filtered': NS(data=data)}))
    return reward_function()(env, NS(name='filtered'), threshold=1.)


def test_legacy_filtered_matrix_and_unrelated_ground_forces():
    matrix = torch.zeros(2, 1, 1, 3)
    matrix[1, 0, 0, 0] = 2.
    data = NS(force_matrix_w=matrix, net_forces_w=torch.full((2, 1, 3), 500.))
    torch.testing.assert_close(call(data), torch.tensor([0., 1.]))


def test_history_retains_brief_collision_after_current_force_disappears():
    history = torch.zeros(2, 3, 1, 1, 3)
    history[0, 2, 0, 0, 1] = 2.
    data = NS(force_matrix_w_history=history, force_matrix_w=torch.zeros(2, 1, 1, 3), net_forces_w=torch.zeros(2, 1, 3))
    torch.testing.assert_close(call(data), torch.tensor([1., 0.]))


def test_missing_filter_returns_zero_instead_of_using_net_contact():
    data = NS(force_matrix_w=None, net_forces_w=torch.full((2, 1, 3), 500.))
    torch.testing.assert_close(call(data), torch.zeros(2))
