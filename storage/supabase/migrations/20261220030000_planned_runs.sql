CREATE TABLE IF NOT EXISTS planned_runs (
    -- Run identification
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    synced_at BIGINT,
    machine_id TEXT NOT NULL,
    experiment_type TEXT NOT NULL,
    os_name TEXT NOT NULL,

    -- Hardware specs
    cpu_model TEXT NOT NULL,
    cpu_physical_cores_total INTEGER NOT NULL,
    cpu_logical_cores_total INTEGER NOT NULL,
    cpu_p_cores_allocated INTEGER NOT NULL,
    cpu_e_cores_allocated INTEGER NOT NULL,
    cpu_p_core_max_ghz REAL NOT NULL,
    cpu_e_core_max_ghz REAL NOT NULL,
    ram_total_mb INTEGER NOT NULL,
    ram_allocated_limit_mb INTEGER,
    ram_speed_mhz INTEGER,
    ram_type TEXT,

    -- Hyperparameters
    algo TEXT NOT NULL,
    seed INTEGER NOT NULL,
    learning_rate REAL NOT NULL,
    learning_rate_schedule TEXT NOT NULL,
    batch_size INTEGER NOT NULL,
    buffer_size INTEGER NOT NULL,
    normalize INTEGER NOT NULL,
    hidden_units INTEGER NOT NULL,
    num_layers INTEGER NOT NULL,
    vis_encode_type TEXT NOT NULL,
    gamma REAL NOT NULL,
    reward_strength REAL NOT NULL,
    keep_checkpoints INTEGER NOT NULL,
    max_steps INTEGER NOT NULL,
    time_horizon INTEGER NOT NULL,
    summary_freq INTEGER NOT NULL,

    -- PPO specific
    ppo_beta REAL,
    ppo_epsilon REAL,
    ppo_lambd REAL,
    ppo_num_epoch INTEGER,

    -- SAC specific
    sac_buffer_init_steps INTEGER,
    sac_tau REAL,
    sac_steps_per_update INTEGER,
    sac_save_replay_buffer INTEGER,
    sac_init_entcoef REAL,
    sac_reward_signal_steps_per_update INTEGER,

    -- Experiment sampling
    sampling_seed BIGINT NOT NULL,
    adaptability_mode INTEGER NOT NULL,
    meaningful_mode INTEGER NOT NULL,

    -- Experiment status
    status TEXT NOT NULL DEFAULT 'Awaiting execution'
);

CREATE INDEX IF NOT EXISTS idx_planned_runs_machine_status
ON planned_runs(machine_id, status);
