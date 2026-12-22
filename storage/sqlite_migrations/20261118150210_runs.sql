CREATE TABLE IF NOT EXISTS machine_specs (
    researcher_name TEXT NOT NULL,
    machine_name TEXT NOT NULL,
    synced_at BIGINT,

    os_name TEXT NOT NULL,
    os_version TEXT,
    cpu_architecture TEXT NOT NULL,

    cpu_model TEXT NOT NULL,

    PRIMARY KEY (researcher_name, machine_name)
);
