from isaaclab.utils import configclass


@configclass
class HybridPolicyCfg:
    class_name = 'HybridCapPolicy'
    hidden_dims = [256, 256]
    initial_std = .6
    repeat_probability = .7
    initial_cap = .35


@configclass
class MPOCfg:
    class_name = 'HybridMPO'
    learning_rate = 3.e-4
    critic_learning_rate = 3.e-4
    dual_learning_rate = 1.e-2
    critic_hidden_dims = [256, 256]
    batch_size = 256
    replay_capacity = 50000
    replay_device = 'cpu'
    warmup_transitions = 1024
    updates_per_iteration = 16
    n_step = 3
    gamma = .99
    target_samples = 4
    action_samples = 20
    target_tau = .01
    epsilon_e_step = .1
    epsilon_categorical = .01
    epsilon_mean = .01
    epsilon_std = .001
    max_grad_norm = 10.


@configclass
class SearchCfg:
    class_name = 'SearchDistillation'
    learning_rate = 3.e-4
    batch_size = 256
    replay_capacity = 50000
    replay_device = 'cpu'
    updates_per_iteration = 32
    candidates = 16
    elites = 4
    rounds = 3
    horizon = 64
    chunk_steps = 4
    gamma = .99
    initial_std = .8
    min_std = .15
    cem_update_rate = .7
    improvement_threshold = .001
    continuous_weight = 1.
    max_grad_norm = 10.
    paired_reset_tolerance = .002


@configclass
class ForceMPORunnerCfg:
    class_name = 'ForceLearningRunner'
    learner = 'hybrid_mpo'
    seed = 42
    device = 'cuda:0'
    num_steps_per_env = 24
    max_iterations = 8000
    save_interval = 100
    save_replay = False
    empirical_normalization = False  # Native policy includes checkpointed normalization.
    experiment_name = 'force_mpo'
    run_name = ''
    logger = 'wandb'
    wandb_project = 'hybrid_mimic'
    neptune_project = 'hybrid_mimic'
    resume = False
    load_run = '.*'
    load_checkpoint = 'model_.*.pt'
    policy = HybridPolicyCfg()
    algorithm = MPOCfg()


@configclass
class ForceSearchRunnerCfg(ForceMPORunnerCfg):
    learner = 'search_distill'
    experiment_name = 'force_search'
    # A search cycle contains eight times the default MPO simulator steps.
    max_iterations = 1000
    algorithm = SearchCfg()
