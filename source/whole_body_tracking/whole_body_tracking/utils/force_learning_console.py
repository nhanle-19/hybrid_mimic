"""Block-style progress display for the native FORCE learners."""


def _duration(seconds):
    seconds = max(0, int(seconds))
    return f'{seconds//3600:02d}:{seconds//60%60:02d}:{seconds%60:02d}'


def format_learning_block(method, values, *, total_iterations, completed_iterations,
                          elapsed, iteration_steps, success_fraction=None, width=100, pad=35):
    """Display existing metrics; missing measurements remain explicitly unavailable."""
    iteration = int(values['iteration'])
    rows = ['#'*width, f'Learning iteration {iteration}/{total_iterations}'.center(width), '']

    def row(label, value):
        rows.append(f'{label+":":>{pad}} {value}')

    def learner(name, label, digits=4, suffix=''):
        key = 'Learner/'+name
        if key in values:
            row(label, f'{values[key]:.{digits}f}{suffix}')

    label = 'Hybrid MPO' if method == 'hybrid_mpo' else 'Sequence search + distillation'
    row('Method', label)
    seconds = values['seconds']
    throughput = iteration_steps/seconds if seconds > 0 else 0.
    collection = values.get('Learner/collection_seconds', 0.)
    learning = values.get('Learner/learning_seconds', 0.)
    collection_label = 'collection' if method == 'hybrid_mpo' else 'search'
    row('Computation', f'{throughput:.0f} steps/s ({collection_label}: {collection:.3f}s, learning: {learning:.3f}s)')
    if method == 'hybrid_mpo':
        for key, name in (
            ('critic_loss', 'Mean critic loss'), ('actor_loss', 'Mean actor loss'),
            ('temperature', 'MPO temperature'), ('kl_categorical', 'Categorical KL'),
            ('kl_mean', 'Continuous mean KL'), ('kl_std', 'Continuous scale KL'),
            ('reward_per_step', 'Mean reward per step'),
        ):
            learner(key, name)
        if 'Learner/critic_loss' not in values:
            row('Learning', 'collecting replay warmup')
    else:
        for key, name in (
            ('distillation_loss', 'Mean distillation loss'), ('pattern_loss', 'Mean pattern loss'),
            ('magnitude_loss', 'Mean magnitude loss'), ('baseline_return', 'Mean student window return'),
            ('best_return', 'Mean best search return'), ('teacher_improvement', 'Mean teacher improvement'),
        ):
            learner(key, name)
        learner('teacher_samples', 'New teacher frames per worker', digits=0)
        fraction = values.get('Learner/improved_groups_fraction')
        if fraction is not None:
            row('Improved search groups', f'{100*fraction:.1f}%')
        if 'Learner/distillation_loss' not in values:
            row('Learning', 'waiting for improving teacher data on every worker')
    learner('replay_size', 'Replay frames per worker', digits=0)
    rows += ['-'*width]
    row('Total timesteps', str(int(values['total_steps'])))
    row('Iteration time', f'{seconds:.2f}s')
    row('Time elapsed (this session)', _duration(elapsed))
    remaining = max(0, total_iterations-iteration)
    row('ETA', _duration(elapsed/max(1, completed_iterations)*remaining))
    rows.append('')
    if method == 'search_distill':
        rows.append('  Search-candidate diagnostics below; evaluate the student separately for policy success.')
    prefix = ('SearchCandidates/' if method == 'search_distill' else '')+'WBCForce/'

    def number(name, suffix='', digits=1):
        value = values.get(prefix+name)
        return 'n/a' if value is None else f'{value:.{digits}f}{suffix}'

    threshold = '' if success_fraction is None else f'; lift & tracking >= {100*success_fraction:g}%'
    rows.append('  FORCE: full-motion completion '+number('FullMotion/completion_percent', '%')
                +' ('+number('FullMotion/episode_count', digits=0)+' episodes), success '
                +number('FullMotion/success_percent', '%')+' ('
                +number('FullMotion/success_eligible_count', digits=0)+' swing attempts'+threshold+')')
    rows.append('  Suffix: completion '+number('Episode/suffix_completion_percent', '%')+', success '
                +number('Episode/suffix_success_percent', '%')+' ('
                +number('Episode/success_eligible_count', digits=0)+' swing attempts; '
                +number('Episode/no_swing_count', digits=0)+' without swing), mean start '
                +number('Episode/start_phase_percent', '%')+' into clip')
    rows.append('  Actual swing lift L/R: '+number('Contact/left_swing_actual_lift_percent', '%')+' / '
                +number('Contact/right_swing_actual_lift_percent', '%')+'; tracking within tolerance: '
                +number('Tracking/within_success_tolerance_percent', '%'))
    rows.append('  Swing zero cap L/R: '+number('Contact/left_swing_zero_cap_percent', '%')+' / '
                +number('Contact/right_swing_zero_cap_percent', '%')+'; swing mean cap L/R: '
                +number('Contact/left_swing_cap_mean', digits=3)+' / '+number('Contact/right_swing_cap_mean', digits=3))
    rows.append('  Swing measured load L/R (policy-step mean): '
                +number('Contact/left_swing_interval_normal_force_N', ' N')+' / '
                +number('Contact/right_swing_interval_normal_force_N', ' N'))
    rows.append('  Reference support insufficient: '+number('Support/insufficient_percent', '%')
                +'; requested/capacity: '+number('Support/requested_force_N', ' N')+' / '
                +number('Support/reference_capacity_N', ' N')+'; mean deficit: '+number('Support/deficit_N', ' N'))
    if prefix+'Sampling/clip_probability_min_percent' in values:
        sampling = 'length-proportional' if values.get(prefix+'Sampling/length_weighted', 0.) >= .5 else 'equal-probability'
        rows.append('  Sampling: '+sampling+' clips; clip probability min/max '
                    +number('Sampling/clip_probability_min_percent', '%')+' / '
                    +number('Sampling/clip_probability_max_percent', '%'))
    return '\n'.join(rows)+'\n'
