import platform

import psutil

from storage import local_store, storage_scripts

# TODO: This will scan your hardware, ask for input on unclear stuff
# and then use a method in storage_scripts to upload it
# therefore will also need a method in storage scripts to get it later but doesnt matter rn


def read_hardware_info():
    os_type = platform.system()
    cpu_model = "unknown"

    if os_type == "Windows":
        try:
            import winreg

            cpu_model = winreg.QueryValueEx(
                winreg.OpenKey(
                    winreg.HKEY_LOCAL_MACHINE,
                    r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
                ),
                "ProcessorNameString",
            )[0].strip()
        except Exception:
            cpu_model = platform.processor()
    elif os_type == "Linux":
        try:
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.startswith("model name"):
                        cpu_model = line.split(":", 1)[1].strip()
                        break
        except Exception:
            cpu_model = platform.processor()
    else:
        cpu_model = platform.processor()

    # fetch max clock frequency across platforms
    freq = psutil.cpu_freq()
    max_ghz = round((freq.max or freq.current) / 1000, 2) if freq else 3.5

    return {
        "os_name": os_type,
        "cpu_model": cpu_model or "unknown",
        "cpu_physical_cores_total": psutil.cpu_count(logical=False) or 1,
        "cpu_logical_cores_total": psutil.cpu_count(logical=True) or 1,
        "ram_total_mb": round(psutil.virtual_memory().total / (1024 * 1024)),
        "max_ghz": max_ghz,
    }


def main():
    name, machine, sqlite, supabase = storage_scripts.init()
    machine_specs = read_hardware_info()
    machine_specs["NAME"] = name
    machine_specs["machine"] = machine

    for val in machine_specs.values():
        print(val)
    # local_store.insert_dict(sqlite, "machine_specs", machine_specs)


if __name__ == "__main__":
    main()
