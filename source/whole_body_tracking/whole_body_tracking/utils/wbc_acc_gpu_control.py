"""Batched version of the reference-conditioned contact WBCACC reference controller and physical QP.

All dynamics, objective assembly, equality elimination and solves stay on the
input torch device. The two-foot layout uses 61 variables and 80 inequality
rows for region caps, or 86 rows for FORCE's eight corner caps, before six
balance equalities are eliminated. FORCE may supply
explicit point geometry with more regions, retaining fixed sizes per layout.
Unavailable force columns are masked out of physics, with decoupled regularized
dummy variables instead of zero-capacity barrier constraints.
"""
import math
import torch

try:
    from .wbc_acc_torch_model import mv, skew
    from .wbc_acc_batched_qp import solve_batched_qp
    from .wbc_acc_contact_policy import decode_actions, sole_vertices
except ImportError:
    from wbc_acc_torch_model import mv, skew
    from wbc_acc_batched_qp import solve_batched_qp
    from wbc_acc_contact_policy import decode_actions, sole_vertices

FEET = ('left_foot_link', 'right_foot_link')


def select_state(state, ids):
    return {k: ({name: {key: value[ids] for key, value in frame.items()}
                 for name, frame in v.items()} if k == 'frames' else
                v if k in ('mass', 'gravity') else v[ids]) for k, v in state.items()}


def rotation_log(r):
    """SO(3) logarithm, including the neighborhood of a half turn."""
    vector = torch.stack((r[..., 2, 1]-r[..., 1, 2], r[..., 0, 2]-r[..., 2, 0],
                          r[..., 1, 0]-r[..., 0, 1]), -1) / 2
    sine = vector.norm(dim=-1)
    cosine = ((r.diagonal(dim1=-2, dim2=-1).sum(-1)-1)/2).clamp(-1., 1.)
    angle = torch.atan2(sine, cosine)
    regular = vector * (angle/sine.clamp_min(1e-15))[..., None]
    # Near pi, the antisymmetric part vanishes; recover the axis from R+I.
    symmetric = (r+r.transpose(-1, -2))/2
    diagonal = ((symmetric.diagonal(dim1=-2, dim2=-1)+1)/2).clamp_min(0).sqrt()
    index = diagonal.argmax(-1)
    axis_rows = (symmetric+torch.eye(3, device=r.device, dtype=r.dtype))/2
    axis = axis_rows.gather(-2, index[..., None, None].expand(*index.shape, 1, 3)).squeeze(-2)
    axis = axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-15)
    axis = torch.where((axis*vector).sum(-1, keepdim=True) < 0, -axis, axis)
    return torch.where((cosine < -0.999999)[..., None], axis*angle[..., None], regular)


def relative_com_momentum_rate(state, reference, gain, anchor='slower_reference_foot'):
    """COM feedback independent of the robot's/reference's global translations.

    Training selects the foot with lower reference 3D linear speed (left on
    exact ties). Evaluation may explicitly supply a precomputed anchor history
    or use the midpoint. This changes neither contact masks nor force caps.
    """
    if anchor not in ('midpoint', 'slower_reference_foot'):
        raise ValueError('Unknown relative COM anchor')
    if anchor == 'slower_reference_foot':
        if 'com_anchor_index' in reference:
            selected = reference['com_anchor_index']
        else:
            speed_squared = torch.stack([reference['frames'][foot]['velocity'][:, :3].square().sum(-1)
                                         for foot in FEET], -1)
            selected = speed_squared.argmin(-1)
    def relative(value):
        if anchor == 'midpoint':
            position = sum(value['frames'][foot]['position'] for foot in FEET)/2
        else:
            positions = torch.stack([value['frames'][foot]['position'] for foot in FEET], 1)
            position = positions.gather(1, selected[:, None, None].expand(-1, 1, 3)).squeeze(1)
        return value['com']-position
    linear = state['mass']*gain*(relative(reference)-relative(state))
    return torch.cat((linear, torch.zeros_like(linear)), -1)


def reference_tasks(state, ref, action, cfg, active, posture_gains=None):
    nj = state['M'].shape[-1]-6
    desired_linear = ref['momentum'][:, :3]
    desired_angular = ref['momentum'][:, 3:]
    linear_rate = cfg.linear_momentum_gain*(desired_linear-state['momentum'][:, :3])
    # Global COM-position feedback remains optional for legacy/ACC replay.
    # FORCE instead uses COM relative to the same selected foot on each robot.
    if cfg.com_position_gain:
        linear_rate = linear_rate+state['mass']*cfg.com_position_gain*(ref['com']-state['com'])
    rate = torch.cat((linear_rate,
                      cfg.angular_momentum_gain*(desired_angular-state['momentum'][:, 3:])), -1)
    if getattr(cfg, 'relative_com_position_gain', 0.):
        rate = rate+relative_com_momentum_rate(state, ref, cfg.relative_com_position_gain)
    # Optional reference-rate feedforward. References without it retain the
    # original feedback-only behavior (including archived checkpoint replay).
    if 'momentum_rate' in ref:
        rate = rate+ref['momentum_rate']
    kp = cfg.posture_position_gain if posture_gains is None else posture_gains[:, 0:1]
    kd = cfg.posture_velocity_gain if posture_gains is None else posture_gains[:, 1:2]
    target = kp*(ref['q'][:, 7:]-state['q'][:, 7:])
    target += kd*(ref['v'][:, 6:]-state['v'][:, 6:])
    identity = torch.eye(nj+6, device=action.device, dtype=action.dtype)[6:].expand(len(action), -1, -1)
    tasks = [(identity, target, cfg.posture_weight)]
    if cfg.pelvis_weight:
        pelvis, desired = state['frames']['Trunk'], ref['frames']['Trunk']
        angular = cfg.pelvis_position_gain*rotation_log(desired['rotation']@pelvis['rotation'].transpose(-1, -2))
        angular += cfg.pelvis_velocity_gain*(desired['velocity'][:, 3:]-pelvis['velocity'][:, 3:])
        tasks.append((pelvis['J'][:, 3:], angular-pelvis['bias'][:, 3:], cfg.pelvis_weight))
    if cfg.swing_weight:
        for i, foot in enumerate(FEET):
            current, desired = state['frames'][foot], ref['frames'][foot]
            error = torch.cat((desired['position']-current['position'],
                               rotation_log(desired['rotation']@current['rotation'].transpose(-1, -2))), -1)
            acceleration = cfg.swing_position_gain*error+cfg.swing_velocity_gain*(desired['velocity']-current['velocity'])
            tasks.append((current['J'], acceleration-current['bias'], cfg.swing_weight*(~active[:, i])))
    return rate, tasks


class WBCACCGPUQP:
    contact_model = 'sole_corners'

    def __init__(self, cfg, friction=.6, tolerance=2e-5, max_iterations=100, solver_tolerance=1e-9, backend="batched"):
        self.cfg, self.friction, self.tolerance = cfg, friction, tolerance
        self.backend = backend
        self.max_iterations, self.solver_tolerance = max_iterations, solver_tolerance
        self.torque_smoothing_weight = getattr(cfg, 'torque_smoothing_weight', 0.)
        if not math.isfinite(self.torque_smoothing_weight) or self.torque_smoothing_weight < 0:
            raise ValueError('torque_smoothing_weight must be finite and nonnegative')

    def decode_policy(self, actions):
        return decode_actions(actions, self.cfg)

    def posture_gains(self, actions):
        return None

    def contact_points(self, device, dtype):
        """Fixed force application points in each foot's link frame."""
        return sole_vertices(device, dtype)

    def force_capacities(self, state, activation):
        return activation*activation.new_tensor(self.cfg.contact_force_max)

    def contact_objective(self, frame, desired, weights, support, tensor):
        target = desired['acceleration']+tensor(self.cfg.contact_velocity_gain)*(desired['velocity']-frame['velocity'])
        return target, weights

    def extra_wrench_constraints(self, state, points, rays, enabled, nv, actions):
        return None

    def additional_motion_tasks(self, state, reference):
        return [], {}

    def additional_force_tasks(self, state, reference, gmap):
        """Optional soft tasks coupling acceleration and physical force rays."""
        return []

    def additional_tasks(self, state, reference, gmap):
        """Prepare optional costs together so controllers can share their work."""
        tasks, diagnostics = self.additional_motion_tasks(state, reference)
        return tasks, self.additional_force_tasks(state, reference, gmap), diagnostics

    def solve(self, state, reference, actions, masks, limits, external=None, *, contact_geometry=None,
              previous_torque=None, torque_history_valid=None, compute_diagnostics=True):
        """Solve with optional previous total commands in model joint order.

        History belongs to the caller: omit it on the first update, or mask
        reset environments with torque_history_valid. The cost uses torque
        differences per QP update, without dividing by the update interval.
        """
        n, nv = state['bias'].shape
        if self.torque_smoothing_weight and previous_torque is not None:
            if previous_torque.shape != (n, nv-6) or not bool(torch.isfinite(previous_torque).all()):
                raise ValueError('Previous total joint torque must be finite with shape (N,joints)')
            if torque_history_valid is None:
                torque_history_valid = torch.ones(n, dtype=torch.bool, device=actions.device)
            if torque_history_valid.shape != (n,) or torque_history_valid.dtype != torch.bool:
                raise ValueError('Torque history validity must be boolean with shape (N,)')
        activation, weights = self.decode_policy(actions)
        nc = activation.shape[1]
        if contact_geometry is None:
            point_count = self.contact_points(state['q'].device, state['q'].dtype).shape[1]
            if masks.shape == (n, 2):
                masks = masks[:, :, None].expand(-1, -1, point_count)
            if nc != 2 or masks.shape != (n, 2, point_count) or masks.dtype != torch.bool:
                raise ValueError(f'Actual support geometry must be boolean (N,2,{point_count})')
        else:
            if weights is not None or self.cfg.swing_weight:
                raise ValueError('Explicit contact points require FORCE without foot-motion objectives')
            if masks.ndim != 3 or masks.shape[:2] != (n, nc) or masks.dtype != torch.bool:
                raise ValueError('Explicit support geometry must be boolean (N,contacts,points)')
            np = masks.shape[2]
            for key, shape in (('position', (n, nc, np, 3)), ('J', (n, nc, np, 3, nv)),
                               ('bias', (n, nc, np, 3)), ('origin', (n, nc, 3))):
                value = contact_geometry[key]
                if value.shape != shape or not bool(torch.isfinite(value).all()):
                    raise ValueError(f'Invalid explicit contact geometry: {key}')
        if activation.ndim == 3 and activation.shape != masks.shape:
            raise ValueError('Point force activations must match the contact-point layout')
        point_masks = masks & ((activation > 0) if activation.ndim == 3 else (activation > 0)[:, :, None])
        gains = self.posture_gains(actions)
        rate, tasks = reference_tasks(state, reference, actions, self.cfg, point_masks.any(-1), gains)
        result = self._solve_fixed(state, rate, tasks, limits, external, weights, activation, point_masks,
                                   reference, actions, contact_geometry, previous_torque, torque_history_valid,
                                   compute_diagnostics)
        result.update(desired_rate=rate, activation=activation, available=point_masks)
        if weights is not None:
            result['contact_weights'] = weights
        if gains is not None:
            result['posture_gains'] = gains
        return result

    def _solve_fixed(self, s, rate, tasks, limits, external, weights, activation, point_masks, ref, actions,
                     contact_geometry=None, previous_torque=None, torque_history_valid=None, compute_diagnostics=True):
        n, nv = s['bias'].shape
        nc, np = point_masks.shape[1:]
        nr = nc*np*4
        nx = nv+nr
        zeros = lambda *shape: s['M'].new_zeros(shape)
        tensor = lambda value: torch.as_tensor(value, device=s['M'].device, dtype=s['M'].dtype)
        points = self.contact_points(s['q'].device, s['q'].dtype) if contact_geometry is None else None
        mu = self.friction
        rays = tensor([[0., 0., -mu, mu], [mu, -mu, 0., 0.], [1., 1., 1., 1.]])
        enabled = point_masks.reshape(n, nc*np).repeat_interleave(4, dim=-1)
        extra = self.extra_wrench_constraints(s, points, rays, enabled, nv, actions)
        if extra is not None and bool((extra[1] == 0).any()):
            # rho >= 0 and a same-sign zero wrench row imply that every
            # participating rho is exactly zero. Eliminate those force rays
            # before the interior-point solve: their feasible face has no
            # strictly positive slack. Repeat because removing rays can make
            # another zero row one-sided. This changes no feasible forces.
            coefficients = extra[0][..., nv:]
            zero = extra[1] == 0
            for _ in range(nr):
                active = coefficients*enabled[:, None]
                nonnegative = (active >= 0).all(-1)
                nonpositive = (active <= 0).all(-1)
                forced = (zero[..., None] & (
                    (nonnegative[..., None] & (active > 0)) |
                    (nonpositive[..., None] & (active < 0)))).any(1)
                changed = enabled & forced
                enabled = enabled & ~forced
                if not bool(changed.any()):
                    break
        if contact_geometry is None:
            locations, jacobians, origins = [], [], []
            for i, foot in enumerate(FEET):
                frame = s['frames'][foot]
                offsets = points[i]@frame['rotation'].transpose(-1, -2)
                locations.append(frame['position'][:, None]+offsets)
                jacobians.append(frame['J'][:, None, :3]-skew(offsets)@frame['J'][:, None, 3:])
                origins.append(frame['position'])
            location = torch.stack(locations, 1)
            jp = torch.stack(jacobians, 1)
            origin = torch.stack(origins, 1)
        else:
            location, jp, origin = (contact_geometry[k] for k in ('position', 'J', 'origin'))
        qmap = torch.cat((rays.expand(n, nc, np, -1, -1),
                          skew(location-s['com'][:, None, None])@rays), -2)
        qmap = qmap.permute(0, 3, 1, 2, 4).reshape(n, 6, nr)
        gmap = (jp.transpose(-1, -2)@rays).permute(0, 3, 1, 2, 4).reshape(n, nv, nr)
        # Physical rho = enabled * latent rho. Disabled columns cannot exert
        # force, but retain independent positive quadratic curvature so the
        # fixed-size Newton system remains nonsingular without rho<=0/-rho<=0.
        qmap *= enabled[:, None]
        gmap *= enabled[:, None]
        wg = torch.cat((s['mass']*s['gravity'], zeros(3))).expand(n, -1)
        wext, gext = zeros(n, 6), zeros(n, nv)
        if external is not None:
            for i, frame in enumerate(s['frames'].values()):
                wrench = external[:, i]
                wext += torch.cat((wrench[:, :3], wrench[:, 3:]+torch.cross(frame['position']-s['com'], wrench[:, :3], dim=-1)), -1)
                gext += mv(frame['J'].transpose(-1, -2), wrench)
        torque_map = torch.cat((s['M'][:, 6:], -gmap[:, 6:]), -1)
        torque_bias = s['bias'][:, 6:]-gext[:, 6:]
        objective = torch.cat((s['Ag'], zeros(n, 6, nr)), -1)
        wh = tensor(self.cfg.momentum_weights)
        hessian = objective.transpose(-1, -2)@(wh[None, :, None]*objective)
        hessian += torch.diag(torch.cat((tensor(self.cfg.acceleration_weight).expand(nv), tensor(self.cfg.force_weight).expand(nr))))
        linear = -mv(objective.transpose(-1, -2), wh*(rate-s['Ag_bias']))
        if self.torque_smoothing_weight and previous_torque is not None:
            # Soft total-torque change cost: w/2 * ||B*x+b-tau_previous||^2.
            # B includes acceleration AND contact-force decisions; b includes
            # gravity/Coriolis and known external wrenches. All physical
            # constraints still act on the current, unfiltered QP solution.
            weight = self.torque_smoothing_weight*torque_history_valid.to(hessian.dtype)
            hessian += weight[:, None, None]*(torque_map.transpose(-1, -2)@torque_map)
            linear += weight[:, None]*mv(torque_map.transpose(-1, -2), torque_bias-previous_torque)
        eq, rhs = [torch.cat((s['Ag'], -qmap), -1)], [wg+wext-s['Ag_bias']]
        # All six body-frame motion requests are soft, including swing bodies.
        # Spatial vectors and Jacobians are world-aligned [linear, angular] at
        # each body origin. a_ref differentiates that same spatial velocity.
        for i, foot in enumerate(FEET if weights is not None else ()):
            frame, desired = s['frames'][foot], ref['frames'][foot]
            target_acceleration, weight = self.contact_objective(
                frame, desired, weights[:, i], point_masks[:, i].any(-1), tensor)
            j = torch.cat((frame['J'], zeros(n, 6, nr)), -1)
            hessian += j.transpose(-1, -2)@(weight[:, :, None]*j)
            linear += mv(j.transpose(-1, -2), weight*(frame['bias']-target_acceleration))
        extra_tasks, force_tasks, task_diagnostics = self.additional_tasks(s, ref, gmap)
        for jacobian, target, weight in (*tasks, *extra_tasks):
            j = torch.cat((jacobian, zeros(n, jacobian.shape[1], nr)), -1)
            weight = torch.as_tensor(weight, device=s['M'].device, dtype=s['M'].dtype).expand(n)
            hessian += weight[:, None, None]*(j.transpose(-1, -2)@j)
            linear -= weight[:, None]*mv(j.transpose(-1, -2), target)
        for j, target, weight in force_tasks:
            weight = torch.as_tensor(weight, device=s['M'].device, dtype=s['M'].dtype).expand(n)
            hessian += weight[:, None, None]*(j.transpose(-1, -2)@j)
            linear -= weight[:, None]*mv(j.transpose(-1, -2), target)
        equality, target = torch.cat(eq, 1), torch.cat(rhs, 1)
        nonnegative = torch.cat((zeros(n, nr, nv), -torch.diag_embed(enabled.to(s['q'].dtype))), -1)
        capacities = self.force_capacities(s, activation)
        if activation.ndim == 3:
            # Each row sums only one point's four friction rays. There is no
            # additional per-foot cap and no sharing of unused point capacity.
            normal_rows = zeros(n, nc*np, nx)
            normal_rows[:, :, nv:] = torch.eye(nc*np, device=actions.device, dtype=actions.dtype).repeat_interleave(4, -1)[None]*enabled[:, None]
            support = point_masks.reshape(n, nc*np)
            capacities = capacities.reshape(n, nc*np)
        else:
            normal_rows = zeros(n, nc, nx)
            for i in range(nc):
                sl = slice(i*np*4, (i+1)*np*4)
                normal_rows[:, i, nv+sl.start:nv+sl.stop] = enabled[:, sl]
            support = point_masks.any(-1)
        # Disabled rows are 0 <= 1, strictly feasible and independent of x.
        # In particular zero-activation feet never introduce a zero-width
        # feasible interval into the interior-point solver.
        inequality = torch.cat((torque_map, -torque_map, nonnegative, normal_rows), 1)
        bound = torch.cat((limits-torque_bias, limits+torque_bias,
                           (~enabled).to(s['q'].dtype), torch.where(support, capacities, 1.)), -1)
        extra = self.extra_wrench_constraints(s, points, rays, enabled, nv, actions)
        if extra is not None:
            inequality = torch.cat((inequality, extra[0]), 1)
            bound = torch.cat((bound, extra[1]), 1)
        fixed = None
        if extra is not None and bool((extra[1] == 0).any()):
            # An exact zero directional cap is an equality, not a pair of
            # opposing zero-width barrier inequalities. Keep batch dimensions
            # fixed, including rank-deficient / repeated zero-wrench rows.
            zero = extra[1] == 0
            exact_rows = torch.where(zero[..., None], extra[0], 0.)
            equality = torch.cat((equality, exact_rows), 1)
            target = torch.cat((target, torch.zeros_like(extra[1])), 1)
            inequality[:, -extra[1].shape[1]:] = torch.where(zero[..., None], 0., extra[0])
            bound[:, -extra[1].shape[1]:] = torch.where(zero, 1., extra[1])
            norm = equality.abs().amax(-1).clamp_min(1.)
            u, singular, vh = torch.linalg.svd(equality/norm[..., None], full_matrices=True)
            cutoff = singular[:, :1]*max(equality.shape[1:])*torch.finfo(singular.dtype).eps
            independent = singular > cutoff
            coefficients = torch.where(independent, mv(u.transpose(-1, -2), target/norm)/singular.clamp_min(torch.finfo(singular.dtype).tiny), 0.)
            offset = mv(vh[:, :singular.shape[1]].transpose(-1, -2), coefficients)
            rank = independent.sum(-1)
            fixed = torch.arange(nx, device=s['M'].device)[None] < rank[:, None]
            basis = vh.transpose(-1, -2)*~fixed[:, None, :]
        else:
            q, r = torch.linalg.qr(equality.transpose(-1, -2), mode='complete')
            ne = equality.shape[1]
            offset = mv(q[:, :, :ne], torch.linalg.solve_triangular(
                r[:, :ne].transpose(-1, -2), target[..., None], upper=False).squeeze(-1))
            basis = q[:, :, ne:]
        h = basis.transpose(-1, -2)@hessian@basis
        if fixed is not None:
            h += torch.diag_embed(fixed.to(h.dtype))
        g = mv(basis.transpose(-1, -2), linear+mv(hessian, offset))
        reduced_inequality = inequality@basis
        reduced_bound = bound-mv(inequality, offset)
        # Exact zero wrench limits can make a nonnegativity inequality an
        # identity after equality elimination. SVD roundoff leaves ~1e-16
        # coefficients; row scaling would magnify them into fictitious bounds.
        # Remove only numerically constant, satisfied rows. Original physical
        # inequalities are still checked on the reconstructed solution below.
        roundoff = 64*torch.finfo(h.dtype).eps*inequality.abs().sum(-1).clamp_min(1.)
        redundant = (reduced_inequality.abs().amax(-1) <= roundoff) & (reduced_bound >= -roundoff)
        reduced_inequality = torch.where(redundant[..., None], 0., reduced_inequality)
        reduced_bound = torch.where(redundant, 1., reduced_bound)
        if self.backend == 'osqp':
            reduced, info = self._osqp(h, g, reduced_inequality, reduced_bound,
                                      tolerance=self.solver_tolerance)
        else:
            reduced, info = solve_batched_qp(h, g, reduced_inequality, reduced_bound,
                max_iterations=self.max_iterations, tolerance=self.solver_tolerance)
        converged = info['converged']
        x = offset+mv(basis, reduced)
        torque = mv(torque_map, x)+torque_bias
        acceleration, rho = x[:, :nv], x[:, nv:]*enabled
        inverse = mv(s['M'], acceleration)+s['bias']-mv(gmap, rho)-gext-torch.cat((zeros(n, 6), torque), -1)
        residual = torch.stack(((mv(equality, x)-target).abs().amax(-1),
                                (mv(inequality, x)-bound).clamp_min(0).amax(-1),
                                inverse.abs().amax(-1),
                                (s['momentum']-mv(s['Ag'], s['v'])).abs().amax(-1)), -1).amax(-1)
        valid = converged & torch.isfinite(x).all(-1) & (residual <= self.tolerance)
        # Failure is explicit; the action term applies bounded damping torque.
        torque = torch.where(valid[:, None], torque, 0.)
        acceleration = torch.where(valid[:, None], acceleration, 0.)
        rho = torch.where(valid[:, None], rho, 0.)
        forces = rho.reshape(n, nc, np, 4)@rays.T
        wrenches = torch.cat((forces.sum(2), torch.cross(location-origin[:, :, None], forces, dim=-1).sum(2)), -1)
        result = dict(torque=torque, acceleration=acceleration, rho=rho, residual=residual,
                    failed=~valid, wrenches=wrenches, point_forces=forces,
                    normal_force_limits=capacities.reshape_as(activation),
                    solver_converged=converged, solver_optimality_residual=info['residual'],
                    solver_complementarity=info['complementarity'], **task_diagnostics)
        if compute_diagnostics:
            if contact_geometry is None:
                contact_acceleration = torch.stack([mv(s['frames'][foot]['J'], acceleration)+s['frames'][foot]['bias'] for foot in FEET], 1)
            else:
                contact_acceleration = mv(jp, acceleration[:, None, None])+contact_geometry['bias']
            result.update(contact_acceleration=contact_acceleration,
                          rate=mv(s['Ag'], acceleration)+s['Ag_bias'],
                          generalized_contact_force=mv(gmap, rho))
        return result

    @staticmethod
    def _osqp(hessian, linear, inequality, bound, tolerance=1e-9):
        import numpy as np
        import osqp
        from scipy import sparse
        out = torch.zeros_like(linear)
        valid = torch.zeros(len(linear), dtype=torch.bool, device=linear.device)
        residuals = torch.full_like(valid, torch.inf, dtype=linear.dtype)
        gaps = torch.full_like(residuals, torch.inf)
        for i in range(len(linear)):
            solver = osqp.OSQP()
            scale = hessian[i].diagonal().clamp_min(1e-12).rsqrt()
            h = hessian[i]*scale[:, None]*scale[None, :]
            g = inequality[i]*scale[None, :]
            row_norm = g.abs().amax(-1)
            row = torch.where(row_norm > 0, row_norm.clamp_min(1e-12).reciprocal(), 1.)
            solver.setup(P=sparse.csc_matrix(np.triu(h.cpu().numpy())), q=(linear[i]*scale).cpu().numpy(),
                         A=sparse.csc_matrix((g*row[:, None]).cpu().numpy()), l=np.full(bound.shape[1], -np.inf),
                         u=(bound[i]*row).cpu().numpy(), eps_abs=min(tolerance, 1e-10), eps_rel=min(tolerance, 1e-10), max_iter=100000, verbose=False, polish=True)
            result = solver.solve()
            if result.x is not None and result.y is not None and result.info.status_val in (1, 2):
                primal = torch.as_tensor(result.x, device=linear.device)
                dual = torch.as_tensor(result.y, device=linear.device)
                scaled_g, scaled_b = g*row[:, None], bound[i]*row
                slack = scaled_b-mv(scaled_g, primal)
                stationarity = mv(h, primal)+linear[i]*scale+mv(scaled_g.T, dual)
                residuals[i] = torch.maximum(stationarity.abs().max()/(1+(linear[i]*scale).abs().max()),
                                            (-slack).clamp_min(0).max()/(1+scaled_b.abs().max()))
                gaps[i] = (slack*dual).abs().mean()
                out[i] = primal*scale
                objective_scale = 1+(primal*mv(h, primal)).abs().sum()+(primal*linear[i]*scale).abs().sum()
                valid[i] = (result.info.status_val == 1 or
                            bool((residuals[i] <= tolerance) & (gaps[i]/objective_scale <= tolerance) & (dual >= -tolerance).all()))
        return out, dict(converged=valid, residual=residuals, complementarity=gaps)
