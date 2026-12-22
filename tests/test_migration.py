import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory

from storage import local_store


TABLES = ["our_run_data", "external_run_data"]

NULLABLE_COLUMNS = {
    "our_run_data": [
        "ram_allocated_limit_mb",
        "ram_speed_mhz",
        "ram_type",
        "p_core_avg_util",
        "e_core_avg_util",
        "avg_effective_clock_ghz",
        "steps_to_convergence",
        "time_to_convergence_s",
    ],
    "external_run_data": [
        "steps_to_convergence",
        "time_to_convergence_s",
    ],
}


def get_records(conn, table_name):
    rows = conn.execute(
        f"SELECT * FROM {table_name} ORDER BY id"
    ).fetchall()

    return [dict(row) for row in rows]


def get_columns(conn, table_name):
    return conn.execute(
        f"PRAGMA table_info({table_name})"
    ).fetchall()


def test_migration():

    backup_path = Path("storage/runs_backup.db")

    if not backup_path.is_file():
        raise FileNotFoundError(backup_path)

    with TemporaryDirectory() as directory:

        test_path = Path(directory) / "migration_test.db"

        # Create an isolated copy of the backup
        source = sqlite3.connect(
            backup_path.resolve().as_uri() + "?mode=ro",
            uri=True
        )
        conn = local_store.get_db(test_path)

        try:
            source.backup(conn)
        finally:
            source.close()

        try:
            print("\n--- BEFORE MIGRATION ---")

            original_records = {}
            original_columns = {}

            for table in TABLES:

                original_records[table] = get_records(conn, table)

                original_columns[table] = [
                    column["name"]
                    for column in get_columns(conn, table)
                ]

                print(
                    f"{table}: "
                    f"{len(original_records[table])} records"
                )

            # Inspect existing indexes, triggers and views
            print("\n--- EXISTING SCHEMA OBJECTS ---")

            objects = conn.execute("""
                SELECT type, name, tbl_name
                FROM sqlite_master
                WHERE type IN ('index', 'trigger', 'view')
                AND name NOT LIKE 'sqlite_%'
            """).fetchall()

            for obj in objects:
                print(dict(obj))

            # Apply migrations
            print("\n--- APPLYING MIGRATIONS ---")

            local_store.init_db(conn)

            print("Migration successful")

            # Verify preservation
            print("\n--- AFTER MIGRATION ---")

            for table in TABLES:

                migrated_records = get_records(conn, table)

                migrated_columns = [
                    column["name"]
                    for column in get_columns(conn, table)
                ]

                assert original_columns[table] == migrated_columns, (
                    f"Column definitions or ordering changed: {table}"
                )

                assert original_records[table] == migrated_records, (
                    f"Records changed during migration: {table}"
                )

                print(
                    f"{table}: "
                    f"All {len(migrated_records)} records preserved"
                )

            # Verify corrected nullability
            print("\n--- NULLABILITY CHECK ---")

            for table, columns in NULLABLE_COLUMNS.items():

                schema = {
                    column["name"]: column
                    for column in get_columns(conn, table)
                }

                for column in columns:

                    assert schema[column]["notnull"] == 0, (
                        f"{table}.{column} still requires NOT NULL"
                    )

                    print(f"{table}.{column}: OK")

            # Verify planned_runs exists
            print("\n--- NEW TABLE CHECK ---")

            planned_runs = conn.execute("""
                SELECT name
                FROM sqlite_master
                WHERE type = 'table'
                AND name = 'planned_runs'
            """).fetchone()

            assert planned_runs is not None

            print("planned_runs exists")

            # Verify database integrity
            print("\n--- INTEGRITY CHECK ---")

            result = conn.execute(
                "PRAGMA integrity_check"
            ).fetchone()[0]

            assert result == "ok", result

            print("Database integrity: OK")

            # Verify repeated initialization
            local_store.init_db(conn)

            print("Repeated initialization: OK")

            print("\nALL MIGRATION TESTS PASSED")

        finally:
            conn.close()


if __name__ == "__main__":
    test_migration()