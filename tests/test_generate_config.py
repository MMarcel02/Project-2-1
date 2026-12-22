from dataclasses import replace
import uuid
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from configuration import generate_config as generator

import sqlite3
import uuid

from dataclasses import asdict, replace
from runner.machine_specs import HardwareSpecs
from storage import local_store
from storage.run_data_model import (
    PlannedRunData,
    ExperimentStatus,
    ExperimentType
)

class TestGenerateConfig(unittest.TestCase):

    # Creates a usable planned run to test methods
    def _create_artificial_planned_run(self):
        artificial_machine_specs = HardwareSpecs(
            os_name = "Windows",
            cpu_model = "Test CPU model",
            cpu_physical_cores_total=8,
            cpu_logical_cores_total=16,
            cpu_p_cores_allocated=8,
            cpu_e_cores_allocated=0,
            cpu_p_core_max_ghz=4.5,
            cpu_e_core_max_ghz=0.0,
            ram_total_mb=16384
        )

        with (
            patch.object(generator, "RESEARCH_QUESTION_FOCUS", "RQ3"),
            patch.object(generator, "ADAPTABILITY_MODE", True),
            patch.object(generator, "MEANINGFUL_MODE", True)
        ):
            return generator.generate_planned_run(hardware={"cpu_cores": 4, "memory_limit_gb": 8},
                                                  hyperparameters=generator.get_default_training_parameters(),
                                                  machine_specs = artificial_machine_specs,
                                                  name="Tester",
                                                  machine= "Test machine",
                                                  training_seed=42,
                                                  sampling_seed = 12345
            )

    def _create_artificial_sac_planned_run(self):

        return replace(
            self._create_artificial_planned_run(),

            algo="SAC",

            ppo_beta=None,
            ppo_epsilon=None,
            ppo_lambd=None,
            ppo_num_epoch=None,

            sac_buffer_init_steps=0,
            sac_tau=0.005,
            sac_steps_per_update=10.0,
            sac_save_replay_buffer=False,
            sac_init_entcoef=0.5,
            sac_reward_signal_steps_per_update=10.0
        )

    def _create_test_database(self):
        migration_path = (
            generator.ROOT
            / "storage"
            / "supabase"
            / "migrations"
            / "20261220030000_planned_runs.sql"
        )

        conn = sqlite3.connect(":memory:")
        conn.row_factory = sqlite3.Row

        conn.executescript(
            migration_path.read_text(encoding="utf-8")
        )

        self.addCleanup(conn.close)

        return conn

    def test_generate_planned_run(self):
        planned_run = self._create_artificial_planned_run()
        defaults  = generator.get_default_training_parameters()

        self.assertIsInstance(planned_run, PlannedRunData)

        self.assertEqual(str(uuid.UUID(planned_run.id)), planned_run.id)
        self.assertEqual(planned_run.name, "Tester")
        self.assertEqual(planned_run.machine_id, "Test machine")
        self.assertEqual(
            planned_run.experiment_type,
            ExperimentType.ALTER_BOTH.value
        )
        self.assertEqual(planned_run.cpu_physical_cores_total, 8)
        self.assertEqual(planned_run.cpu_logical_cores_total, 16)
        self.assertEqual(planned_run.cpu_p_cores_allocated, 4)
        self.assertEqual(planned_run.cpu_e_cores_allocated, 0)
        self.assertEqual(planned_run.ram_allocated_limit_mb, 8192)

        self.assertEqual(planned_run.algo, "PPO")
        self.assertEqual(planned_run.seed, 42)
        self.assertEqual(
            planned_run.learning_rate,
            defaults["learning_rate"]
        )
        self.assertEqual(planned_run.batch_size, defaults["batch_size"])
        self.assertEqual(planned_run.ppo_beta, defaults["beta"])
        self.assertIsNone(planned_run.sac_tau)

        self.assertEqual(planned_run.sampling_seed, 12345)
        self.assertTrue(planned_run.adaptability_mode)
        self.assertTrue(planned_run.meaningful_mode)

        self.assertEqual(
            planned_run.status,
            ExperimentStatus.AWAITING_EXECUTION.value
        )

        self.assertNotIn("final_mean_reward", asdict(planned_run))
        self.assertNotIn("step_throughput", asdict(planned_run))


    def test_planned_run_database_insertion(self):
        planned_run = self._create_artificial_planned_run()

        migration_path = (
            generator.ROOT
            / "storage"
            / "supabase"
            / "migrations"
            / "20261220030000_planned_runs.sql"
        )

        # ensures a temporary copy of the local database is created rather than connecting to the actual one
        conn = sqlite3.connect(":memory:")
        conn.row_factory = sqlite3.Row

        try:
            conn.executescript(
                migration_path.read_text(encoding="utf-8")
            )

            local_store.insert_dict(
                conn,
                "planned_runs",
                asdict(planned_run)
            )

            row = conn.execute(
                "SELECT * FROM planned_runs WHERE id = ?",
                (planned_run.id,)
            ).fetchone()

            self.assertIsNotNone(row)
            self.assertIsNone(row["synced_at"])

            # Verifies that every field survived the insertion
            for field, expected_value in asdict(planned_run).items():
                with self.subTest(field=field):
                    self.assertEqual(row[field], expected_value)
        finally:
            conn.close()

    def test_default_training_parameters(self):
        defaults = generator.get_default_training_parameters()

        self.assertIn("learning_rate", defaults)
        self.assertIn("batch_size", defaults)
        self.assertIn("hidden_units", defaults)
        self.assertIn("gamma", defaults)
        self.assertIn("time_horizon", defaults)
        self.assertIn("reward_strength", defaults)

        self.assertEqual(defaults["trainer_type"], "ppo")

    def test_adaptive_mode_skips_inactive_parameters(self):
        with (
            patch.object(generator, "ADAPTABILITY_MODE", True),
            patch.object(generator, "MEANINGFUL_MODE", True)
        ):
            selected = generator.sample_parameters(
                random.Random(42),
                generator.TRAINING_PARAMETERS_ALL_RANGES,
                generator.TRAINING_PARAMETERS_CURRENT_RANGES
            )

        self.assertIn("learning_rate", selected)
        self.assertIn("batch_size", selected)

        self.assertNotIn("epsilon", selected)
        self.assertNotIn("num_layers", selected)
        self.assertNotIn("normalize", selected)

    def test_nonadaptive_mode_ignores_locks(self):
        with (
            patch.object(generator, "ADAPTABILITY_MODE", False),
            patch.object(generator, "MEANINGFUL_MODE", True)
        ):
            selected = generator.sample_parameters(
                random.Random(42),
                generator.TRAINING_PARAMETERS_ALL_RANGES,
                generator.TRAINING_PARAMETERS_CURRENT_RANGES
            )

        self.assertIn("epsilon", selected)
        self.assertIn("num_layers", selected)
        self.assertIn("normalize", selected)

        self.assertNotIn("vis_encode_type", selected)
        self.assertNotIn("reward_strength", selected)

    def test_meaningful_mode_disabled(self):
        with (
            patch.object(generator, "ADAPTABILITY_MODE", False),
            patch.object(generator, "MEANINGFUL_MODE", False)
        ):
            selected = generator.sample_parameters(
                random.Random(42),
                generator.TRAINING_PARAMETERS_ALL_RANGES,
                generator.TRAINING_PARAMETERS_CURRENT_RANGES
            )

        self.assertIn("vis_encode_type", selected)
        self.assertIn("reward_strength", selected)

        self.assertNotIn("trainer_type", selected)
        self.assertNotIn("max_steps", selected)

    def test_rq1_uses_fixed_training_parameters(self):
        self._test_research_focus("RQ1")

    def test_rq2_uses_fixed_hardware(self):
        self._test_research_focus("RQ2")

    def test_rq3_samples_both(self):
        self._test_research_focus("RQ3")

    def _test_research_focus(self, research_focus):

        artificial_run = self._create_artificial_planned_run()

        with tempfile.TemporaryDirectory() as directory:
            database_path = Path(directory) / "test_runs.db"

            migration_path = (
                        generator.ROOT
                        / "storage"
                        / "supabase"
                        / "migrations"
                        / "20261220030000_planned_runs.sql"
                    )

            conn = local_store.get_db(database_path)
            try:
                conn.executescript(
                    migration_path.read_text(encoding="utf-8")
                )
            finally:
                conn.close()

            with (
                patch.object(
                    generator, "RESEARCH_QUESTION_FOCUS", research_focus
                ),
                patch.object(generator, "ADAPTABILITY_MODE", True),
                patch.object(generator, "MEANINGFUL_MODE", True),
                patch.object(generator.storage_scripts, "get_name", return_value=artificial_run.name),
                patch.object(generator.storage_scripts, "get_machine_name", return_value=artificial_run.machine_id),
                patch.object(local_store, "get_db", side_effect=lambda: sqlite3.connect(database_path)),
                patch.object(local_store, "init_db")
            ):
                generator.generate_experiment_plan(count=5, seed=42)

            conn = local_store.get_db(database_path)

            try:
                experiments = conn.execute(
                    "SELECT * FROM planned_runs"
                ).fetchall()
            finally:
                conn.close()


            self.assertEqual(len(experiments), 5)

            defaults = generator.get_default_training_parameters()

            expected_type = {
                "RQ1": ExperimentType.ALTER_HARDWARE.value,
                "RQ2": ExperimentType.ALTER_PARAMETERS.value,
                "RQ3": ExperimentType.ALTER_BOTH.value
            }[research_focus]

            for experiment in experiments:
                self.assertEqual(
                    experiment["experiment_type"],
                    expected_type
                )

                self.assertEqual(
                    experiment["status"],
                    ExperimentStatus.AWAITING_EXECUTION.value
                )

                self.assertEqual(experiment["sampling_seed"], 42)

                if research_focus == "RQ1":
                    self.assertEqual(
                        experiment["learning_rate"],
                        defaults["learning_rate"]
                    )
                    self.assertEqual(
                        experiment["batch_size"],
                        defaults["batch_size"]
                    )
                    self.assertEqual(
                        experiment["hidden_units"],
                        defaults["hidden_units"]
                    )

                if research_focus == "RQ2":
                    self.assertEqual(
                        experiment["cpu_p_cores_allocated"],
                        generator.DEFAULT_HARDWARE["cpu_cores"]
                    )

                if research_focus in ("RQ2", "RQ3"):
                    self.assertEqual(
                        experiment["ppo_epsilon"],
                        defaults["epsilon"]
                    )

    def test_plan_appends_without_overwriting(self):

        artificial_run = self._create_artificial_planned_run()

        with tempfile.TemporaryDirectory() as directory:
            database_path = Path(directory) / "test_runs.db"
            
            migration_path = (
                generator.ROOT
                / "storage"
                / "supabase"
                / "migrations"
                / "20261220030000_planned_runs.sql"
            )
            
            conn = local_store.get_db(database_path)
            try:
                conn.executescript(
                    migration_path.read_text(encoding="utf-8")
                )

                with (
                    patch.object(generator, "RESEARCH_QUESTION_FOCUS", "RQ2"),
                    patch.object(generator, "ADAPTABILITY_MODE", True),
                    patch.object(generator, "MEANINGFUL_MODE", True),
                    patch.object(generator.storage_scripts, "get_name", return_value=artificial_run.name),
                    patch.object(generator.storage_scripts, "get_machine_name", return_value=artificial_run.machine_id),
                    patch.object(local_store, "get_db", side_effect=lambda: sqlite3.connect(database_path)),
                    patch.object(local_store, "init_db")
                ):
                    generator.generate_experiment_plan(count=5, seed=42)

                    original = conn.execute(
                        "SELECT * FROM planned_runs"
                    ).fetchall()

                    self.assertEqual(len(original), 5)

                    for experiment in original[:2]:
                        conn.execute(
                            "UPDATE planned_runs SET status = ? WHERE id = ?",
                            (
                                ExperimentStatus.DONE.value,
                                experiment["id"]
                            )
                        )

                    conn.commit()

                    generator.generate_experiment_plan(count=5, seed=43)

                    updated = conn.execute(
                        "SELECT * FROM planned_runs"
                    ).fetchall()

                    self.assertEqual(len(updated), 7)

                    original_ids = {row["id"] for row in original}
                    updated_ids = {row["id"] for row in updated}

                    self.assertTrue(original_ids.issubset(updated_ids))

                    completed = [
                        row for row in updated
                        if row["status"] == ExperimentStatus.DONE.value
                    ]

                    self.assertEqual(len(completed), 2)

                    self.assertEqual(
                        local_store.count_remaining_experiments(
                            conn, artificial_run.machine_id
                        ),
                        5
                    )

                    generator.generate_experiment_plan(count=5, seed=44)

                    generator.generate_experiment_plan(count=3, seed=45)

                    final_count = conn.execute(
                        "SELECT COUNT(*) FROM planned_runs"
                    ).fetchone()[0]

                    self.assertEqual(final_count, 7)

            finally:
                conn.close()

    def test_count_remaining_experiments(self):
        artificial_run = self._create_artificial_planned_run()

        migration_path = (
                    generator.ROOT
                    / "storage"
                    / "supabase"
                    / "migrations"
                    / "20261220030000_planned_runs.sql"
                )

        conn = sqlite3.connect(":memory:")
        conn.row_factory = sqlite3.Row

        try:
            conn.executescript(
                migration_path.read_text(encoding="utf-8")
            )

            test_cases = [
                (
                    ExperimentStatus.AWAITING_EXECUTION.value,
                    artificial_run.machine_id
                ),
                (
                    ExperimentStatus.AWAITING_EXECUTION.value,
                    artificial_run.machine_id
                ),
                (
                    ExperimentStatus.EXECUTING.value,
                    artificial_run.machine_id
                ),
                (
                    ExperimentStatus.DONE.value,
                    artificial_run.machine_id
                ),
                (
                    ExperimentStatus.FAILURE.value,
                    artificial_run.machine_id
                ),
                (
                    ExperimentStatus.AWAITING_EXECUTION.value,
                    "Another machine"
                )
            ]

            for status, machine in test_cases:

                experiment = replace(
                    artificial_run,
                    id=str(uuid.uuid4()),
                    status=status,
                    machine_id=machine
                )

                local_store.insert_run(
                    conn, "planned_runs", experiment
                )

            self.assertEqual(
                local_store.count_remaining_experiments(
                    conn, artificial_run.machine_id
                ),
                3
            )

            self.assertEqual(
                local_store.count_remaining_experiments(
                    conn, "Another machine"
                ),
                1
            )

            self.assertEqual(
                local_store.count_remaining_experiments(
                    conn, "Nonexistent machine"
                ),
                0
            )

        finally:
            conn.close()

    def test_get_next_experiment(self):
        artificial_run = self._create_artificial_planned_run()

        conn = sqlite3.connect(":memory:")
        conn.row_factory = sqlite3.Row

        try:
            local_store.init_db(conn)

            # Empty database
            self.assertIsNone(
                local_store.get_next_experiment(
                    conn, artificial_run.machine_id
                )
            )

            # Experiment assigned to another machine
            other_machine_run = replace(
                artificial_run,
                id=str(uuid.uuid4()),
                machine_id="Another machine"
            )

            # Completed experiment
            completed_run = replace(
                artificial_run,
                id=str(uuid.uuid4()),
                status=ExperimentStatus.DONE.value
            )

            local_store.insert_run(
                conn, "planned_runs", other_machine_run
            )

            local_store.insert_run(
                conn, "planned_runs", completed_run
            )

            # Neither experiment should be selected
            self.assertIsNone(
                local_store.get_next_experiment(
                    conn, artificial_run.machine_id
                )
            )

            # Insert a valid awaiting experiment
            local_store.insert_run(
                conn, "planned_runs", artificial_run
            )

            retrieved_run = local_store.get_next_experiment(
                conn, artificial_run.machine_id
            )

            self.assertIsInstance(retrieved_run, PlannedRunData)
            self.assertEqual(retrieved_run, artificial_run)

        finally:
            conn.close()

    def test_update_experiment_status(self):

        artificial_run = self._create_artificial_planned_run()

        conn = sqlite3.connect(":memory:")
        conn.row_factory = sqlite3.Row

        try:
            local_store.init_db(conn)

            local_store.insert_run(
                conn, "planned_runs", artificial_run
            )

            statuses = [
                ExperimentStatus.EXECUTING,
                ExperimentStatus.DONE,
                ExperimentStatus.FAILURE
            ]

            for status in statuses:

                with self.subTest(status=status):

                    # Simulate previous synchronization
                    local_store.mark_synced(
                        conn,
                        "planned_runs",
                        123456789,
                        artificial_run.id
                    )

                    local_store.update_experiment_status(
                        conn,
                        artificial_run.id,
                        status
                    )

                    row = conn.execute(
                        "SELECT * FROM planned_runs WHERE id = ?",
                        (artificial_run.id,)
                    ).fetchone()

                    self.assertEqual(row["status"], status.value)
                    self.assertIsNone(row["synced_at"])

                    # Experiment must no longer be selectable
                    self.assertIsNone(
                        local_store.get_next_experiment(
                            conn, artificial_run.machine_id
                        )
                    )

        finally:
            conn.close()

    def test_generated_values_within_ranges(self):
        with (
            patch.object(generator, "ADAPTABILITY_MODE", False),
            patch.object(generator, "MEANINGFUL_MODE", True)
        ):
            selected = generator.sample_parameters(
                random.Random(42),
                generator.TRAINING_PARAMETERS_ALL_RANGES,
                generator.TRAINING_PARAMETERS_CURRENT_RANGES
            )

        self.assertGreaterEqual(selected["learning_rate"], 0.0001)
        self.assertLessEqual(selected["learning_rate"], 0.001)

        self.assertIn(
            selected["batch_size"],
            [64, 128, 256, 512]
        )

        self.assertIn(
            selected["buffer_size"],
            [4096, 8192, 16384, 32768]
        )

        self.assertGreaterEqual(selected["epsilon"], 0.1)
        self.assertLessEqual(selected["epsilon"], 0.3)

    def test_plan_size_limit(self):

        invalid_counts = [
            -1,
            0,
            generator.MAX_EXPERIMENT_PLAN_SIZE + 1
        ]
        with patch.object(local_store, "get_db") as mock_get_db:

            for count in invalid_counts:
                with self.subTest(count=count):
                    with self.assertRaises(ValueError):
                        generator.generate_experiment_plan(count=count)

        mock_get_db.assert_not_called()

    def test_generate_config_writes_correct_sections(self):

        experiment = replace(
            self._create_artificial_planned_run(),
            learning_rate=0.0005,
            hidden_units=256,
            gamma=0.95,
            reward_strength=2.0,
            time_horizon=128
        )

        with tempfile.TemporaryDirectory() as directory:
            with patch.object(
                generator, "OUTPUT_DIRECTORY", Path(directory)
            ):
                output_path = generator.generate_config(experiment)

                with open(output_path, "r", encoding="utf-8") as file:
                    config = yaml.safe_load(file)

        ball_config = config["behaviors"]["3DBallHard"]

        self.assertEqual(
            ball_config["hyperparameters"]["learning_rate"], 0.0005
        )
        self.assertEqual(
            ball_config["network_settings"]["hidden_units"], 256
        )
        self.assertEqual(
            ball_config["reward_signals"]["extrinsic"]["gamma"], 0.95
        )
        self.assertEqual(
            ball_config["reward_signals"]["extrinsic"]["strength"], 2.0
        )
        self.assertEqual(ball_config["time_horizon"], 128)

    def test_generate_config_preserves_defaults(self):

        experiment = self._create_artificial_planned_run()

        with tempfile.TemporaryDirectory() as directory:
            with patch.object(
                generator, "OUTPUT_DIRECTORY", Path(directory)
            ):
                output_path = generator.generate_config(experiment)

                with open(output_path, "r", encoding="utf-8") as file:
                    generated = yaml.safe_load(file)

        template = generator.get_base_template("ppo")

        with open(template, "r", encoding="utf-8") as file:
            original = yaml.safe_load(file)

        self.assertEqual(generated, original)

    def test_generate_config_rejects_unknown_parameter(self):

        experiment = self._create_artificial_planned_run()

        parameters = {
            "completely_unknown_parameter": 123
        }

        with tempfile.TemporaryDirectory() as directory:
            with (
                patch.object(
                    generator, "OUTPUT_DIRECTORY", Path(directory)
                ),
                patch.object(
                    generator,
                    "get_training_parameters_from_planned_run",
                    return_value=parameters
                )
            ):
                with self.assertRaisesRegex(
                    ValueError,
                    "Unknown training parameter"
                ):
                    generator.generate_config(experiment)

    
    def test_inactive_parameters_keep_defaults(self):
        defaults = generator.get_default_training_parameters()

        with (
            patch.object(generator, "ADAPTABILITY_MODE", True),
            patch.object(generator, "MEANINGFUL_MODE", True)
        ):
            sampled = generator.sample_parameters(
                random.Random(42),
                generator.TRAINING_PARAMETERS_ALL_RANGES,
                generator.TRAINING_PARAMETERS_CURRENT_RANGES
            )

        inactive_parameters = [
            "epsilon",
            "lambd",
            "num_layers",
            "time_horizon",
            "normalize",
            "learning_rate_schedule",
            "vis_encode_type",
            "reward_strength",
            "trainer_type",
            "max_steps",
            "keep_checkpoints",
            "summary_freq"
        ]

        for parameter in inactive_parameters:
            self.assertNotIn(parameter, sampled)

        training_parameters = defaults.copy()
        training_parameters.update(sampled)

        for parameter in inactive_parameters:
            self.assertEqual(
                training_parameters[parameter],
                defaults[parameter]
            )

    def _assert_config_round_trip(self, experiment):

        experiment = replace(
            experiment,
            learning_rate=0.0007,
            batch_size=128,
            buffer_size=8192,
            hidden_units=256,
            normalize=True,
            reward_strength=2.0
        )

        conn = sqlite3.connect(":memory:")
        conn.row_factory = sqlite3.Row

        try:
            local_store.init_db(conn)

            local_store.insert_run(
                conn,
                "planned_runs",
                experiment
            )

            retrieved_experiment = local_store.get_next_experiment(
                conn,
                experiment.machine_id
            )

            self.assertIsNotNone(retrieved_experiment)
            self.assertEqual(retrieved_experiment, experiment)

            with tempfile.TemporaryDirectory() as directory:

                with patch.object(
                    generator,
                    "OUTPUT_DIRECTORY",
                    Path(directory)
                ):
                    output_path = (
                        generator.generate_config(
                            retrieved_experiment
                        )
                    )

                self.assertTrue(output_path.exists())

                with open(output_path, "r", encoding="utf-8") as file:
                    config = yaml.safe_load(file)

                behavior = config["behaviors"]["3DBallHard"]

                # Behavior parameters
                self.assertEqual(
                    behavior["trainer_type"],
                    experiment.algo.lower()
                )
                self.assertEqual(
                    behavior["max_steps"],
                    experiment.max_steps
                )
                self.assertEqual(
                    behavior["keep_checkpoints"],
                    experiment.keep_checkpoints
                )
                self.assertEqual(
                    behavior["summary_freq"],
                    experiment.summary_freq
                )
                self.assertEqual(
                    behavior["time_horizon"],
                    experiment.time_horizon
                )

                # Shared hyperparameters
                hyperparameters = behavior["hyperparameters"]

                for parameter in (
                    "learning_rate",
                    "learning_rate_schedule",
                    "batch_size",
                    "buffer_size"
                ):
                    with self.subTest(parameter=parameter):
                        self.assertEqual(
                            hyperparameters[parameter],
                            getattr(experiment, parameter)
                        )

                # Network settings
                network_settings = behavior["network_settings"]

                for parameter in (
                    "normalize",
                    "hidden_units",
                    "num_layers",
                    "vis_encode_type"
                ):
                    with self.subTest(parameter=parameter):
                        self.assertEqual(
                            network_settings[parameter],
                            getattr(experiment, parameter)
                        )

                self.assertIs(network_settings["normalize"], True)

                # Reward signals
                extrinsic = behavior["reward_signals"]["extrinsic"]

                self.assertEqual(
                    extrinsic["gamma"],
                    experiment.gamma
                )
                self.assertEqual(
                    extrinsic["strength"],
                    experiment.reward_strength
                )

                # Algorithm-specific parameters
                if experiment.algo.upper() == "PPO":

                    expected = {
                        "beta": experiment.ppo_beta,
                        "epsilon": experiment.ppo_epsilon,
                        "lambd": experiment.ppo_lambd,
                        "num_epoch": experiment.ppo_num_epoch
                    }

                    excluded = {
                        "buffer_init_steps",
                        "tau",
                        "steps_per_update",
                        "save_replay_buffer",
                        "init_entcoef",
                        "reward_signal_steps_per_update"
                    }

                else:

                    expected = {
                        "buffer_init_steps":
                            experiment.sac_buffer_init_steps,
                        "tau":
                            experiment.sac_tau,
                        "steps_per_update":
                            experiment.sac_steps_per_update,
                        "save_replay_buffer":
                            experiment.sac_save_replay_buffer,
                        "init_entcoef":
                            experiment.sac_init_entcoef,
                        "reward_signal_steps_per_update":
                            experiment.sac_reward_signal_steps_per_update
                    }

                    excluded = {
                        "beta",
                        "epsilon",
                        "lambd",
                        "num_epoch"
                    }

                    self.assertIs(
                        hyperparameters["save_replay_buffer"],
                        False
                    )

                for parameter, value in expected.items():

                    with self.subTest(parameter=parameter):
                        self.assertEqual(
                            hyperparameters[parameter],
                            value
                        )

                # Ensure no incompatible hyperparameters exist
                for parameter in excluded:

                    with self.subTest(excluded=parameter):
                        self.assertNotIn(
                            parameter,
                            hyperparameters
                        )

        finally:
            conn.close()

    def test_reconstruct_ppo_training_parameters(self):

        experiment = self._create_artificial_planned_run()

        parameters = (
            generator.get_training_parameters_from_planned_run(experiment)
        )

        expected = {
            "trainer_type": "ppo",
            "learning_rate": experiment.learning_rate,
            "learning_rate_schedule": experiment.learning_rate_schedule,
            "batch_size": experiment.batch_size,
            "buffer_size": experiment.buffer_size,
            "normalize": experiment.normalize,
            "hidden_units": experiment.hidden_units,
            "num_layers": experiment.num_layers,
            "vis_encode_type": experiment.vis_encode_type,
            "gamma": experiment.gamma,
            "reward_strength": experiment.reward_strength,
            "keep_checkpoints": experiment.keep_checkpoints,
            "max_steps": experiment.max_steps,
            "time_horizon": experiment.time_horizon,
            "summary_freq": experiment.summary_freq,
            "beta": experiment.ppo_beta,
            "epsilon": experiment.ppo_epsilon,
            "lambd": experiment.ppo_lambd,
            "num_epoch": experiment.ppo_num_epoch
        }

        self.assertEqual(parameters, expected)
        self.assertEqual(len(parameters), 19)

    def test_reconstruct_sac_training_parameters(self):

        experiment = self._create_artificial_sac_planned_run()

        parameters = (
            generator.get_training_parameters_from_planned_run(
                experiment
            )
        )

        expected = {
            "trainer_type": "sac",
            "learning_rate": experiment.learning_rate,
            "learning_rate_schedule": experiment.learning_rate_schedule,
            "batch_size": experiment.batch_size,
            "buffer_size": experiment.buffer_size,
            "normalize": experiment.normalize,
            "hidden_units": experiment.hidden_units,
            "num_layers": experiment.num_layers,
            "vis_encode_type": experiment.vis_encode_type,
            "gamma": experiment.gamma,
            "reward_strength": experiment.reward_strength,
            "keep_checkpoints": experiment.keep_checkpoints,
            "max_steps": experiment.max_steps,
            "time_horizon": experiment.time_horizon,
            "summary_freq": experiment.summary_freq,
            "buffer_init_steps": 0,
            "tau": 0.005,
            "steps_per_update": 10.0,
            "save_replay_buffer": False,
            "init_entcoef": 0.5,
            "reward_signal_steps_per_update": 10.0
        }

        self.assertEqual(parameters, expected)
        self.assertEqual(len(parameters), 21)

        self.assertIs(parameters["save_replay_buffer"], False)
        self.assertEqual(parameters["buffer_init_steps"], 0)

    def test_ppo_config_round_trip(self):

        experiment = self._create_artificial_planned_run()

        self._assert_config_round_trip(experiment)

    def test_sac_config_round_trip(self):

        experiment = self._create_artificial_sac_planned_run()

        self._assert_config_round_trip(experiment)

    def test_reject_unsupported_trainer(self):

        experiment = replace(
            self._create_artificial_planned_run(),
            algo="UNKNOWN"
        )

        with self.assertRaises(ValueError):
            generator.get_training_parameters_from_planned_run(
                experiment
            )

        with self.assertRaises(ValueError):
            generator.generate_config(
                experiment
            )

    def test_reject_missing_algorithm_parameters(self):
        experiments = [
            replace(
                self._create_artificial_planned_run(),
                ppo_beta=None
            ),
            replace(
                self._create_artificial_sac_planned_run(),
                sac_tau=None
            )
        ]

        for experiment in experiments:

            with self.subTest(trainer=experiment.algo):

                with self.assertRaises(ValueError):

                    generator.get_training_parameters_from_planned_run(
                        experiment
                    )


    def test_ignore_irrelevant_algorithm_parameters(self):

        experiment = replace(
            self._create_artificial_planned_run(),
            sac_tau=0.005
        )

        parameters = (
            generator.get_training_parameters_from_planned_run(
                experiment
            )
        )

        self.assertNotIn("tau", parameters)

        experiment = replace(
            self._create_artificial_sac_planned_run(),
            ppo_epsilon=0.2
        )

        parameters = (
            generator.get_training_parameters_from_planned_run(
                experiment
            )
        )

        self.assertNotIn("epsilon", parameters)
if __name__ == "__main__":
    unittest.main()
