"""Physical FORCE2 objectives, independent of Isaac Sim and policy cap values.

Errors outside accepted bands use Huber costs with linear, unbounded tails.
Scores are 1 - cost, NOT probabilities: poor behavior may have negative scores.
Reference membership and satisfied goals deliberately saturate; error costs do not.
"""
from dataclasses import dataclass, fields
import math
import torch


@dataclass
class PhysicalRewardCfg:
    contact_height: float = .003
    airborne_height: float = .010
    clearance_margin: float = .003
    required_clearance_max: float = .020
    height_scale: float = .010
    window_s: float = .100
    contact_force_bw: float = .010
    contact_fraction: float = .5
    contact_presence_cost: float = .5
    velocity_tolerance: float = .010
    velocity_relative_tolerance: float = .20
    velocity_noise_floor: float = .002
    velocity_scale: float = .050
    roughness_tolerance: float = .020
    roughness_scale: float = .100
    roughness_weight: float = .10
    # The stored toe/sole rotations move only ~0.4-2.3 degrees per 100 ms.
    # A 3-degree deadband would reward standing still throughout those clips.
    rotation_tolerance: float = math.radians(.3)
    rotation_scale: float = math.radians(3.)
    slide_speed_start: float = .020
    slide_speed_full: float = .050
    height_tolerance: float = .030
    body_height_scale: float = .050
    tilt_tolerance: float = math.radians(5.)
    tilt_scale: float = math.radians(10.)
    com_tolerance: float = .050
    com_scale: float = .100
    swing_load_tolerance_bw: float = .020
    slide_load_tolerance_bw: float = .150
    slide_load_weight: float = .10

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f'{field.name} must be finite and nonnegative')
        for name in ('height_scale', 'window_s', 'contact_force_bw', 'contact_fraction',
                     'velocity_scale', 'roughness_scale', 'rotation_scale', 'body_height_scale', 'tilt_scale', 'com_scale'):
            if getattr(self, name) <= 0:
                raise ValueError(f'{name} must be positive')
        if not self.contact_height < self.airborne_height:
            raise ValueError('airborne_height must exceed contact_height')
        if not self.slide_speed_start < self.slide_speed_full:
            raise ValueError('slide_speed_full must exceed slide_speed_start')
        if self.contact_fraction > 1 or self.required_clearance_max <= self.contact_height:
            raise ValueError('Invalid contact fraction or maximum required clearance')


def huber(error):
    magnitude = error.abs()
    quadratic = magnitude.clamp_max(1.)
    return .5*quadratic.square()+magnitude-quadratic


def outside_band(error, tolerance, scale):
    return huber((error.abs()-tolerance).clamp_min(0.)/scale)


def smooth_membership(value, low, high):
    phase = ((value-low)/(high-low)).clamp(0., 1.)
    return phase.square()*(3.-2.*phase)


def reference_intent(height, velocity, cfg):
    ground = 1.-smooth_membership(height, cfg.contact_height, cfg.airborne_height)
    foot_ground = ground.amax(-1)
    speed = (velocity[..., :2].norm(dim=-1)*ground).sum(-1)/ground.sum(-1).clamp_min(1e-8)
    slide = foot_ground*smooth_membership(speed, cfg.slide_speed_start, cfg.slide_speed_full)
    required = (height-cfg.clearance_margin).clamp(0., cfg.required_clearance_max)
    return dict(ground=ground, foot_ground=foot_ground, swing=1.-foot_ground,
                slide=slide, required=required)


def contact_cost(height, intent, contact_presence, cfg):
    # Penetration remains costly even when the reference corner is airborne.
    grounded_error = (height-cfg.contact_height).clamp_min(0.)/cfg.height_scale
    raised_error = (intent['required']-height).clamp_min(0.)/cfg.height_scale
    penetration = (-height-cfg.contact_height).clamp_min(0.)/cfg.height_scale
    patch_geometry = (intent['ground']*huber(grounded_error)
                      +(1.-intent['ground'])*huber(raised_error)).mean(-1)
    # During whole-foot swing, lifting other corners cannot hide a dragging
    # toe/heel. The lowest reference corner sets the clearance-only target;
    # neither extra kick height nor a particular airborne orientation is asked
    # for. Existing smooth swing membership blends back to per-corner contact
    # geometry at takeoff/landing, preserving intentional toe/heel contacts.
    swing_error = (intent['required'].amin(-1)-height.amin(-1)).clamp_min(0.)/cfg.height_scale
    geometry = (1.-intent['swing'])*patch_geometry+intent['swing']*huber(swing_error)
    geometry += huber(penetration).mean(-1)
    # Confirmation is capped per physics sample BEFORE time averaging, so a
    # large single impact cannot impersonate sustained light contact.
    missing_contact = 1.-(contact_presence/cfg.contact_fraction).clamp(0., 1.)
    confirmation = cfg.contact_presence_cost*intent['foot_ground']*missing_contact
    return geometry+confirmation


def movement_cost(actual_velocity, reference_velocity, actual_angular, reference_angular,
                  ground, duration, cfg):
    error = (actual_velocity[..., :2]-reference_velocity[..., :2]).norm(dim=-1)
    speed = reference_velocity[..., :2].norm(dim=-1)
    tolerance = torch.minimum(cfg.velocity_tolerance+cfg.velocity_relative_tolerance*speed,
                              .5*speed+cfg.velocity_noise_floor)
    translation = (outside_band(error, tolerance, cfg.velocity_scale)*ground).sum(-1)
    translation = translation/ground.sum(-1).clamp_min(1e-8)
    # Integrated world angular velocity is a short-window rotation proxy. It
    # supplies the missing signal when a pivot's contacting point is stationary.
    rotation_error = (actual_angular-reference_angular).norm(dim=-1)*duration
    rotation = outside_band(rotation_error, cfg.rotation_tolerance, cfg.rotation_scale)
    return (translation+rotation)*ground.amax(-1)


def balance_cost(height_error, tilt_error, com_xy_error, cfg):
    return (outside_band(height_error, cfg.height_tolerance, cfg.body_height_scale)
            +outside_band(tilt_error, cfg.tilt_tolerance, cfg.tilt_scale)
            +outside_band(com_xy_error, cfg.com_tolerance, cfg.com_scale))/3.


def roughness_cost(actual_std, reference_std, ground, cfg):
    excess = (actual_std[..., :2].norm(dim=-1)-reference_std[..., :2].norm(dim=-1)).clamp_min(0.)
    cost = outside_band(excess, cfg.roughness_tolerance, cfg.roughness_scale)
    return cfg.roughness_weight*(cost*ground).sum(-1)/ground.sum(-1).clamp_min(1e-8)


def load_cost(force_bw, intent, cfg):
    swing = intent['swing']*(force_bw-cfg.swing_load_tolerance_bw).clamp_min(0.)
    slide = cfg.slide_load_weight*intent['slide']*(force_bw-cfg.slide_load_tolerance_bw).clamp_min(0.)
    return swing+slide


class PhysicalWindow:
    """Batched short histories; clears selected environments on every reset."""
    def __init__(self, steps, count, device, dtype):
        self.steps, self.index = steps, 0
        self.valid = torch.zeros(steps, count, dtype=torch.bool, device=device)
        self.data = {}

    def reset(self, env_ids):
        self.valid[:, env_ids] = False
        for value in self.data.values():
            value[:, env_ids] = 0.

    def append(self, **values):
        for key, value in values.items():
            if key not in self.data:
                self.data[key] = value.new_zeros((self.steps,)+tuple(value.shape))
            self.data[key][self.index] = value
        self.valid[self.index] = True
        self.index = (self.index+1)%self.steps

    def mean(self, key, weights=None):
        value = self.data[key]
        valid = self.valid.reshape(self.valid.shape+(1,)*(value.ndim-2)).to(value)
        if weights is not None:
            weight = self.data[weights]
            valid = valid*weight.reshape(weight.shape+(1,)*(value.ndim-weight.ndim))
        # Invalid/reset samples must have no numerator or denominator contribution.
        return (value*valid).sum(0)/valid.sum(0).clamp_min(1e-8)

    def duration(self, dt):
        return self.valid.sum(0)*dt

    def std(self, key, weights=None):
        value = self.data[key]
        mean = self.mean(key, weights)
        valid = self.valid.reshape(self.valid.shape+(1,)*(value.ndim-2)).to(value)
        if weights is not None:
            weight = self.data[weights]
            valid = valid*weight.reshape(weight.shape+(1,)*(value.ndim-weight.ndim))
        variance = ((value-mean[None]).square()*valid).sum(0)/valid.sum(0).clamp_min(1e-8)
        return variance.clamp_min(0.).sqrt()
