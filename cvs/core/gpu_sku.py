'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.
'''

import json
import os
import shutil
import socket
import subprocess  # nosec B404 - runs amd-smi with an argument list, never a shell

# amd-smi reports no SKU name on every part (MI450X shows "AMD Radeon Graphics" and N/A
# board fields), so the SKU comes from the PCI IDs. The firmware image name also carries
# a SKU, but it changes with the image, so it is not used. Tokens are the platform names
# in cvs/tests/_metadata_defaults.yaml.
ROCM_BIN = "/opt/rocm/bin"
PROBE_ARGS = ("amd-smi", "static", "-g", "0", "--asic", "--json")
PROBE = f"PATH=$PATH:{ROCM_BIN} {' '.join(PROBE_ARGS)} 2>/dev/null"

# (device_id, subsystem_id): for parts whose device ID may be shared with another product.
# MI450X and MI455X both report this pair; CVS treats them as one platform.
SKU_BY_IDS = {
    ("0x75c7", "0x75c1"): "mi45xx",
}

# device_id: for parts whose device ID names one SKU. A virtual function (VF, a GPU passed
# into a VM) and the HF boards are the same SKU as far as suite support goes.
SKU_BY_DEVICE = {
    "0x74a1": "mi300x",
    "0x74a9": "mi300x",
    "0x74b5": "mi300x",
    "0x74bd": "mi300x",
    "0x74a5": "mi325x",
    "0x74b9": "mi325x",
    "0x75a0": "mi350x",
    "0x75a3": "mi355x",
}


def _hex_id(value):
    if isinstance(value, int):
        return f"0x{value:04x}"
    if isinstance(value, str) and value.strip().lower().startswith("0x"):
        return value.strip().lower()
    return None


def parse_asic(text):
    """{"device_id", "subsystem_id"} from ``amd-smi static --asic --json``; values are None when absent.

    Accepts the ``{"gpu_data": [...]}`` form and the bare list older amd-smi prints, and
    skips any warning lines before the JSON.
    """
    ids = {"device_id": None, "subsystem_id": None}
    text = text or ""
    starts = [i for i in (text.find("{"), text.find("[")) if i >= 0]
    if not starts:
        return ids
    try:
        data, _ = json.JSONDecoder().raw_decode(text[min(starts) :])
    except ValueError:
        return ids
    gpus = data.get("gpu_data", []) if isinstance(data, dict) else data
    asic = gpus[0].get("asic", {}) if gpus and isinstance(gpus[0], dict) else {}
    if isinstance(asic, dict):
        ids["device_id"] = _hex_id(asic.get("device_id"))
        ids["subsystem_id"] = _hex_id(asic.get("subsystem_id"))
    return ids


def sku(ids):
    """The SKU token for ``ids`` from parse_asic, or None when the tables do not know it."""
    device, subsystem = ids.get("device_id"), ids.get("subsystem_id")
    return SKU_BY_IDS.get((device, subsystem)) or SKU_BY_DEVICE.get(device)


def describe(ids):
    """The IDs as a reader would add them to the tables, or why there are none."""
    if not ids.get("device_id"):
        return "amd-smi reported no device ID"
    return f"device {ids['device_id']}, subsystem {ids.get('subsystem_id') or 'unknown'}"


def identify(handle, timeout=60):
    """{host: {"sku", "device_id", "subsystem_id"}} for GPU 0 of every host ``handle`` reaches.

    ``handle`` is anything with ``exec(cmd, timeout=, print_console=)`` returning {host: output}.
    """
    out = handle.exec(PROBE, timeout=timeout, print_console=False) or {}
    return {host: _facts(text) for host, text in out.items()}


def identify_local(timeout=60):
    """identify() for GPU 0 of this host, keyed by its hostname; no amd-smi gives no IDs."""
    amd_smi = shutil.which(PROBE_ARGS[0], path=os.pathsep.join([os.environ.get("PATH", ""), ROCM_BIN]))
    text = ""
    if amd_smi:
        try:
            text = subprocess.run(  # nosec B603 - amd-smi found on PATH, fixed argument list, no shell
                [amd_smi, *PROBE_ARGS[1:]], capture_output=True, text=True, timeout=timeout
            ).stdout
        except (OSError, subprocess.TimeoutExpired):
            text = ""
    return {socket.gethostname(): _facts(text)}


def _facts(text):
    ids = parse_asic(text)
    return {"sku": sku(ids), **ids}
