from pathlib import Path
import yaml
import random
import json
import math
import uuid

from storage.run_data_model import (
    PlannedRunData,
    ExperimentType,
    ExperimentStatus,
)
from storage import local_store, storage_scripts

from runner.machine_specs import read_specs

ROOT = Path(__file__).resolve().parent.parent # Parent of this parent folder is root

BASE_PPO_CONFIG_TEMPLATE = ROOT / "ml-agents" / "config" / "ppo" / "3DBallHard.yaml"
BASE_SAC_CONFIG_TEMPLATE = ROOT / "ml-agents" / "config" / "sac" / "3DBallHard.yaml"
OUTPUT_DIRECTORY = ROOT / "configuration" / "generated_configs"


MAX_EXPERIMENT_PLAN_SIZE = 25

TRAINING_PARAMETERS_ALL_RANGES = ROOT / "configuration" / "training_parameters" / "all_ranges.json"
TRAINING_PARAMETERS_CURRENT_RANGES = ROOT / "configuration" / "training_parameters" / "current_ranges.json"

HARDWARE_ALL_RANGES = ROOT / "configuration" / "hardware" / "all_ranges.json"
HARDWARE_CURRENT_RANGES = ROOT / "configuration" / "hardware" / "current_ranges.json"

ADAPTABILITY_MODE = True #Set to true if you want an experiment plan that adapts to what data is most lacking in SUPABASE
MEANINGFUL_MODE = True #Set to true if you only want parameters that are most likely to affect to training performances to be randomized

AUTO_PLAN = False #Set to true if you want automatic planning of new experiments

RESEARCH_QUESTION_FOCUS = "RQ3" 
# RQ1 randomizes only hardware features
# RQ2 randomizes only reinforcement learning hyperparameters
# RQ3 randomizes both

DEFAULT_HARDWARE = {
    "cpu_cores": 4,
    "memory_limit_gb": None
} # TODO: Add the additional hardware features here and in hardware.all_ranges.json and current_ranges.json

COMMON_PARAMETER_MAPPING = {
    "learning_rate": "learning_rate",
    "learning_rate_schedule": "learning_rate_schedule",
    "batch_size": "batch_size",
    "buffer_size": "buffer_size",
    "normalize": "normalize",
    "hidden_units": "hidden_units",
    "num_layers": "num_layers",
    "vis_encode_type": "vis_encode_type",
    "gamma": "gamma",
    "reward_strength": "reward_strength",
    "keep_checkpoints": "keep_checkpoints",
    "max_steps": "max_steps",
    "time_horizon": "time_horizon",
    "summary_freq": "summary_freq"
}

PPO_PARAMETER_MAPPING = {
    "beta": "ppo_beta",
    "epsilon": "ppo_epsilon",
    "lambd": "ppo_lambd",
    "num_epoch": "ppo_num_epoch"
}

SAC_PARAMETER_MAPPING = {
    "buffer_init_steps": "sac_buffer_init_steps",
    "tau": "sac_tau",
    "steps_per_update": "sac_steps_per_update",
    "save_replay_buffer": "sac_save_replay_buffer",
    "init_entcoef": "sac_init_entcoef",
    "reward_signal_steps_per_update": (
        "sac_reward_signal_steps_per_update"
    )
}

TRAINER_PARAMETER_MAPPINGS = {
    "ppo": PPO_PARAMETER_MAPPING,
    "sac": SAC_PARAMETER_MAPPING
}

SAC_PARAMETER_DEFINITIONS = {
    "buffer_init_steps": {
        "section": "hyperparameters"
    },
    "tau": {
        "section": "hyperparameters"
    },
    "steps_per_update": {
        "section": "hyperparameters"
    },
    "save_replay_buffer": {
        "section": "hyperparameters"
    },
    "init_entcoef": {
        "section": "hyperparameters"
    },
    "reward_signal_steps_per_update": {
        "section": "hyperparameters"
    }
}


def generate_config(run: PlannedRunData):

    training_parameters = (
        get_training_parameters_from_planned_run(run)
    )

    trainer_type = run.algo.lower()
    template = get_base_template(trainer_type=trainer_type)
    with open(template, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    with open(TRAINING_PARAMETERS_ALL_RANGES, "r", encoding="utf-8") as file:
        parameter_definitions = json.load(file)

    if trainer_type == "sac":
        parameter_definitions.update(
            SAC_PARAMETER_DEFINITIONS
        )

    ball_config = config["behaviors"]["3DBallHard"]

    for parameter, value in training_parameters.items():
        if parameter not in parameter_definitions:
            raise ValueError(f"Unknown training parameter: {parameter}")

        definition = parameter_definitions[parameter]
        section = definition["section"]
        yaml_key = definition.get("yaml_key", parameter)

        target = ball_config

        if section != "behavior":
            for section_name in section.split("."):
                target = target[section_name]

        target[yaml_key] = value

    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIRECTORY / f"3DBallHard_current.yaml"

    with open(output_path, "w", encoding="utf-8") as file:
        yaml.safe_dump(config, file, sort_keys=False)

    return output_path

def sample_parameters(rng, all_ranges_path, current_ranges_path):
    with open(all_ranges_path, "r", encoding="utf-8") as file:
        all_ranges = json.load(file)

    if ADAPTABILITY_MODE:
        with open(current_ranges_path, "r", encoding="utf-8") as file:
            ranges = json.load(file)
    else:
        ranges = all_ranges

    selected = {}

    for name, settings in ranges.items():
        feature = all_ranges[name]

        if not feature.get("randomizable", True):
            continue

        if not feature.get("meaningful", True) and MEANINGFUL_MODE:
            continue

        if ADAPTABILITY_MODE and not settings.get("active", False):
            continue

        sampling = settings["sampling"]

        if sampling == "choice":
            selected[name] = rng.choices(
                settings["values"],
                weights=settings.get("weights"),
                k=1
            )[0]
        elif sampling in ("uniform", "log_uniform"):
            minimum = settings["min"]
            maximum = settings["max"]

            if sampling == "log_uniform":
                minimum = math.log(minimum)
                maximum = math.log(maximum)

            if "bins" in settings:
                bins = settings["bins"]

                bin_index = rng.choices(
                    range(bins),
                    weights=settings.get("weights"),
                    k=1
                )[0]

                width = (maximum - minimum) / bins

                bin_min = minimum + bin_index * width
                bin_max = minimum + (bin_index + 1) * width

                minimum = bin_min
                maximum = bin_max
                
            value = rng.uniform(minimum, maximum)

            if sampling == "log_uniform":
                value = math.exp(value)

            selected[name] = float(f"{value:.6g}") #Ensures values are rounded to six significant digits

    return selected

def generate_planned_run(hardware, hyperparameters, machine_specs, name, machine, training_seed, sampling_seed) -> PlannedRunData:

    experiment_type = {
        "RQ1": ExperimentType.ALTER_HARDWARE.value,
        "RQ2": ExperimentType.ALTER_PARAMETERS.value,
        "RQ3": ExperimentType.ALTER_BOTH.value
    }[RESEARCH_QUESTION_FOCUS]

    memory_limit = hardware["memory_limit_gb"]

    return PlannedRunData(
        # Id
        id=str(uuid.uuid4()),
        name=name,
        machine_id=machine,
        experiment_type=experiment_type,
        status=ExperimentStatus.AWAITING_EXECUTION.value,

        # Hardware specs
        os_name=machine_specs.os_name,
        cpu_model=machine_specs.cpu_model,
        cpu_physical_cores_total=machine_specs.cpu_physical_cores_total,
        cpu_logical_cores_total=machine_specs.cpu_logical_cores_total,
        cpu_p_core_max_ghz=machine_specs.cpu_p_core_max_ghz,
        cpu_e_core_max_ghz=machine_specs.cpu_e_core_max_ghz,
        ram_total_mb=machine_specs.ram_total_mb,
        ram_speed_mhz=machine_specs.ram_speed_mhz,
        ram_type=machine_specs.ram_type,

        # Planned hardware allocations
        cpu_p_cores_allocated=hardware["cpu_cores"],
        cpu_e_cores_allocated=0,
        ram_allocated_limit_mb=(
            int(memory_limit * 1024)
            if memory_limit is not None
            else None
        ),

        # Training params
        algo=hyperparameters["trainer_type"].upper(),
        seed=training_seed,
        learning_rate=hyperparameters["learning_rate"],
        learning_rate_schedule=hyperparameters["learning_rate_schedule"],
        batch_size=hyperparameters["batch_size"],
        buffer_size=hyperparameters["buffer_size"],
        normalize=hyperparameters["normalize"],
        hidden_units=hyperparameters["hidden_units"],
        num_layers=hyperparameters["num_layers"],
        vis_encode_type=hyperparameters["vis_encode_type"],
        gamma=hyperparameters["gamma"],
        reward_strength=hyperparameters["reward_strength"],
        keep_checkpoints=hyperparameters["keep_checkpoints"],
        max_steps=hyperparameters["max_steps"],
        time_horizon=hyperparameters["time_horizon"],
        summary_freq=hyperparameters["summary_freq"],

        # PPO
        ppo_beta=hyperparameters.get("beta"),
        ppo_epsilon=hyperparameters.get("epsilon"),
        ppo_lambd=hyperparameters.get("lambd"),
        ppo_num_epoch=hyperparameters.get("num_epoch"),

        # SAC
        sac_buffer_init_steps=hyperparameters.get("buffer_init_steps"),
        sac_tau=hyperparameters.get("tau"),
        sac_steps_per_update=hyperparameters.get("steps_per_update"),
        sac_save_replay_buffer=hyperparameters.get("save_replay_buffer"),
        sac_init_entcoef=hyperparameters.get("init_entcoef"),
        sac_reward_signal_steps_per_update=hyperparameters.get(
            "reward_signal_steps_per_update"
        ),

        # Sampling metadata
        sampling_seed=sampling_seed,
        adaptability_mode=ADAPTABILITY_MODE,
        meaningful_mode=MEANINGFUL_MODE
    )

def generate_experiment_plan(count=25, seed=None):

    if not 1 <= count <= MAX_EXPERIMENT_PLAN_SIZE:
        raise ValueError(f"Count must be between 1 and {MAX_EXPERIMENT_PLAN_SIZE}")

    if seed is None:
        seed = random.SystemRandom().randrange(2**63)
    
    rng = random.Random(seed)

    if RESEARCH_QUESTION_FOCUS not in ("RQ1", "RQ2", "RQ3"):
        raise ValueError(f"Invalid focus: {RESEARCH_QUESTION_FOCUS}")

    name = storage_scripts.get_name()
    machine = storage_scripts.get_machine_name()
    machine_specs = read_specs()


    sqlite = local_store.get_db()

    try:
        local_store.init_db(sqlite)

        outstanding_count = local_store.count_remaining_experiments(
            sqlite, machine
        )

        add_count = max(0, count - outstanding_count)

        for i in range(add_count):

            hardware = DEFAULT_HARDWARE.copy()
            hyperparameters = get_default_training_parameters()

            if RESEARCH_QUESTION_FOCUS in ("RQ1", "RQ3"):
                hardware.update(sample_parameters(
                    rng,
                    HARDWARE_ALL_RANGES,
                    HARDWARE_CURRENT_RANGES
                ))

            if RESEARCH_QUESTION_FOCUS in ("RQ2", "RQ3"):
                hyperparameters.update(sample_parameters(
                    rng,
                    TRAINING_PARAMETERS_ALL_RANGES,
                    TRAINING_PARAMETERS_CURRENT_RANGES
                ))

            # TODO: INSERT VALIDATION FOR HYPERPARAMETERS HERE -> Marcel

            experiment = generate_planned_run(
                hardware=hardware,
                hyperparameters=hyperparameters,
                machine_specs=machine_specs,
                name=name,
                machine=machine,
                training_seed=random.SystemRandom().randrange(2**31),
                sampling_seed=seed
            )

            local_store.insert_run(sqlite, "planned_runs", experiment)

        print(f"Generated {add_count} new experiments.")

    finally:
        sqlite.close()


def get_default_training_parameters(trainer_type: str = "ppo"):

    template = get_base_template(trainer_type=trainer_type)
    with open(template, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    behavior = config["behaviors"]["3DBallHard"]
    extrinsic = behavior["reward_signals"]["extrinsic"]

    defaults = {
        **behavior["hyperparameters"],
        **behavior["network_settings"],
        "gamma": extrinsic["gamma"],
        "reward_strength": extrinsic["strength"],
        "time_horizon": behavior["time_horizon"],
        "trainer_type": behavior["trainer_type"],
        "max_steps": behavior["max_steps"],
        "keep_checkpoints": behavior["keep_checkpoints"],
        "summary_freq": behavior["summary_freq"]
    }

    return defaults

def get_training_parameters_from_planned_run(run: PlannedRunData) -> dict:
    trainer_type = run.algo.lower()

    if trainer_type not in TRAINER_PARAMETER_MAPPINGS:
        raise ValueError(
            f"The following trainer type {trainer_type} is invalid"
        )

    full_parameter_mapping = {
        **COMMON_PARAMETER_MAPPING, 
        **TRAINER_PARAMETER_MAPPINGS[trainer_type]
    }

    training_parameters = { "trainer_type": trainer_type }

    for parameter, planned_run_data_attr in full_parameter_mapping.items():
        value = getattr(run, planned_run_data_attr)

        if value is None:
            raise ValueError(
                f"Missing {trainer_type} parameter: {parameter}"
            )

        training_parameters[parameter] = value

    return training_parameters

def get_base_template(trainer_type: str = "ppo") -> Path:

    trainer_templates = {"ppo": BASE_PPO_CONFIG_TEMPLATE, "sac": BASE_SAC_CONFIG_TEMPLATE}

    type = trainer_type.lower()

    if type not in trainer_templates:
        raise ValueError(
            f"Unsupported trainer type: {trainer_type}"
        )

    return trainer_templates[type]

if __name__ == "__main__":
   
    generate_experiment_plan(count=10)