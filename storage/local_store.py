import sqlite3
from pathlib import Path

from storage.run_data_model import ExperimentStatus

from dataclasses import asdict
from storage.run_data_model import RunData, PlannedRunData

CURR_DIR = Path(__file__).parent
DB_PATH = CURR_DIR / "runs.db"
SCHEMA_DIR = CURR_DIR / "sqlite_migrations"


def get_db(path: Path = DB_PATH) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(conn: sqlite3.Connection):
    conn.execute("BEGIN IMMEDIATE")
    try:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS db_migrations_applied (migration TEXT PRIMARY KEY);"
        )

        # just for testing
        # conn.execute("INSERT INTO db_migrations_applied (migration) VALUES (1)")

        # Get existing migrations applied
        migrations_applied = set()
        rows = conn.execute("SELECT * FROM db_migrations_applied").fetchall()
        for row in rows:
            migrations_applied.add(row["migration"])

        # Look at all migrations, apply only ones not yet applied
        migrations = sorted(SCHEMA_DIR.glob("*.sql"))
        for migration in migrations:
            if migration.name not in migrations_applied:
                for sql_statment in get_complete_statements(migration):
                    conn.execute(sql_statment)
                conn.execute(
                    "INSERT INTO db_migrations_applied (migration) VALUES (?)",
                    (migration.name,),
                )
        conn.commit()
    except Exception:
        conn.rollback()
        raise


# helper to parse if have multiple sql statements in one migration file
# this way we can make
def get_complete_statements(path):
    sql_statements = []
    buf = ""
    for line in path.read_text().splitlines(keepends=True):
        buf += line
        statement = buf.strip()
        if statement and sqlite3.complete_statement(statement):
            sql_statements.append(statement)
            buf = ""
    if buf.strip():
        raise ValueError(
            "make sure sql file ends with sql statement (check syntax if breakign)"
        )
    return sql_statements


def insert_dict(conn: sqlite3.Connection, table_name: str, data: dict):
    cols = ", ".join(data.keys())
    placeholders = ", ".join(["?"] * len(data))

    conn.execute(
        f"INSERT INTO {table_name} ({cols}) VALUES ({placeholders})",
        list(data.values()),
    )
    conn.commit()

def insert_run(conn: sqlite3.Connection, table_name: str, run_data: RunData | PlannedRunData):
    insert_dict(conn, table_name, asdict(run_data))

def mark_synced(conn: sqlite3.Connection, table_name: str, sync_time: int, id: str):
    conn.execute(f"UPDATE {table_name} SET synced_at = ? WHERE id = ?", (sync_time, id))
    conn.commit()


def get_pending_runs(conn: sqlite3.Connection, table_name: str):
    rows = conn.execute(f"SELECT * FROM {table_name} WHERE synced_at IS NULL")
    return [dict(row) for row in rows]


def def_get_machine_spec(conn: sqlite3.Connection, NAME, MACHINE):
    rows = conn.execute(
        "SELECT * FROM machine_specs WHERE NAME = ? AND MACHINE = ?",
        (NAME, MACHINE),
    )
    return [dict(row) for row in rows]

def count_remaining_experiments(conn: sqlite3.Connection, machine: str):
    row = conn.execute(
        "SELECT COUNT(*) FROM planned_runs WHERE machine_id = ? AND status IN (?, ?)",
        (machine, ExperimentStatus.AWAITING_EXECUTION.value, ExperimentStatus.EXECUTING.value)
    ).fetchone()

    return row[0]

def get_next_experiment(conn: sqlite3.Connection, machine: str) -> PlannedRunData | None:
    row = conn.execute("SELECT * FROM planned_runs WHERE machine_id = ? AND status = ? ORDER BY rowid ASC LIMIT 1",
                (machine, ExperimentStatus.AWAITING_EXECUTION.value)
    ).fetchone()

    if row is None:
        print(f"No experiments awaiting execution for this machine")
        return None

    experiment = dict(row)
    experiment.pop("synced_at")

    experiment["normalize"] = bool(experiment["normalize"])
    experiment["adaptability_mode"] = bool(experiment["adaptability_mode"])
    experiment["meaningful_mode"] = bool(experiment["meaningful_mode"])

    if experiment["sac_save_replay_buffer"] is not None:
        experiment["sac_save_replay_buffer"] = bool(
            experiment["sac_save_replay_buffer"]
        )

    return PlannedRunData(**experiment)

def update_experiment_status(conn: sqlite3.Connection, experiment_id: str, status: ExperimentStatus):
    conn.execute("UPDATE planned_runs SET status = ?, synced_at = NULL WHERE id = ?", (status.value, experiment_id))
    conn.commit()