"""Equal physical lift goals without cap-based success or planted-foot locks."""
from types import SimpleNamespace as NS

import pytest
import torch

from test_wbc_force2_rewards import (
    make_env, load_with_floor_padding, rewards, force_rewards, reward_config,
)


def configure_goal(rewards, references, actual, dt=.02, ground=.0):
    references=torch.as_tensor(references,dtype=torch.float64)
    actual=torch.as_tensor(actual,dtype=torch.float64)
    env=make_env(frames=len(references),steps=tuple(range(len(references))),dt=dt)
    env._wbc_force_reference_clearance=(references,[2,0],ground)
    points=rewards.sole_vertices(dtype=torch.float64)
    data=env.command_manager.get_term('motion').robot.data
    data.body_link_pos_w[:,[2,0],2]=env.scene.env_origins[:,2:3]+ground+actual-points[:,0,2]
    cfg=NS(params={'swing_clearance':.005,'lift_clearance':.005},weight=-.1)
    return env,cfg


def test_missed_shallow_and_high_lifts_have_equal_cost_and_partial_progress_is_visible(rewards):
    env,cfg=configure_goal(rewards,
        [[.006]*4+[0.]*4,[.6]*4+[0.]*4,[.006]*4+[0.]*4,[.6]*4+[0.]*4],
        [[0.,0.],[0.,0.],[.0025,0.],[.006,0.]],ground=.4)
    term=rewards.SwingClearancePenalty(cfg,env)
    torch.testing.assert_close(term(env)/term.scale,torch.tensor([1.,1.,.5,0.],dtype=torch.float64))
    weighted=term(env)*cfg.weight*env.step_dt
    torch.testing.assert_close(weighted,torch.tensor([-.005,-.005,-.0025,0.],dtype=torch.float64))
    # Zero caps cannot hide a grounded foot; positive caps do not erase clearance.
    env.action_manager.action.fill_(-40.)
    torch.testing.assert_close(term(env)*cfg.weight*env.step_dt,weighted)
    env.action_manager.action.fill_(40.)
    torch.testing.assert_close(term(env)*cfg.weight*env.step_dt,weighted)


def test_toe_heel_support_and_stance_are_exempt_both_swing_feet_count(rewards):
    env,cfg=configure_goal(rewards,
        [[.03,.03,0.,0.]+[0.]*4,[0.]*8,[.005]*8],[[0.,0.]]*3)
    term=rewards.SwingClearancePenalty(cfg,env)
    torch.testing.assert_close(term(env)/term.scale,torch.tensor([0.,0.,2.],dtype=torch.float64))


def test_raising_other_corners_cannot_hide_a_dragging_edge(rewards):
    env,cfg=configure_goal(rewards,[[.02]*4+[0.]*4],[[0.,0.]])
    data=env.command_manager.get_term('motion').robot.data
    angle=torch.tensor(.3,dtype=torch.float64)
    data.body_link_quat_w[:,2]=torch.tensor([torch.cos(angle/2),0.,torch.sin(angle/2),0.])
    rotation=rewards.rotation_xyzw(data.body_link_quat_w[:,2,[1,2,3,0]])
    offsets=rewards.sole_vertices(dtype=torch.float64)[0]@rotation.transpose(-1,-2)
    data.body_link_pos_w[:,2,2]=env.scene.env_origins[:,2]-offsets[...,2].amin(-1)
    term=rewards.SwingClearancePenalty(cfg,env)
    torch.testing.assert_close(term(env)/term.scale,torch.ones(1,dtype=torch.float64))
    data.body_link_pos_w[:,2,2]+=.006
    torch.testing.assert_close(term(env),torch.zeros(1,dtype=torch.float64))


def test_export_floor_padding_does_not_invent_a_lift_request(rewards,tmp_path):
    env=make_env(frames=6,steps=tuple(range(6)))
    command=env.command_manager.get_term('motion')
    command.motion._body_pos_w[:,2,2]+=torch.tensor([0.,.004,.006]*2)
    load_with_floor_padding(env,tmp_path,[3,3],[.003,.006])
    cfg=NS(params={'swing_clearance':.005,'lift_clearance':.005},weight=-.1)
    term=rewards.SwingClearancePenalty(cfg,env)
    torch.testing.assert_close(term(env)/term.scale,torch.tensor([0.,0.,1.]*2,dtype=torch.float64))


@pytest.mark.parametrize('dt',[.01,.02,.04])
def test_cost_has_fixed_time_scale_and_does_not_disappear_on_failure(rewards,dt):
    env,cfg=configure_goal(rewards,[[.006]*4+[0.]*4]*2,[[0.,0.]]*2,dt=dt)
    command=env.command_manager.get_term('motion')
    command.motion.clip_bounds=lambda f:(torch.tensor([0,1]),torch.tensor([1,1000]))
    env.termination_manager.terminated[:]=True
    term=rewards.SwingClearancePenalty(cfg,env)
    torch.testing.assert_close(term(env)*dt*cfg.weight,torch.full((2,),-.1*2.5*dt,dtype=torch.float64))


@pytest.mark.parametrize('name',['swing_clearance','lift_clearance'])
@pytest.mark.parametrize('value',[0.,-.001,float('nan'),float('inf')])
def test_invalid_clearance_goal_is_rejected(rewards,name,value):
    env,cfg=configure_goal(rewards,[[.006]*4+[0.]*4],[[0.,0.]])
    cfg.params[name]=value
    with pytest.raises(ValueError,match=name):rewards.SwingClearancePenalty(cfg,env)


def test_experiment_is_disabled_in_regular_force_defaults(reward_config):
    assert reward_config.swing_clearance.weight==0.
