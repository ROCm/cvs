"""Host and container commands shared by the PyTorch training jobs."""

import base64
import gzip
import re
import shlex
from pathlib import Path

# Fragment of the kernel-log scan command that verify_lib issues (``_DMESG_ISO_CMD``
# in cvs/lib/verify_lib.py). BoundedHostHandle recognises the scan by it, so a
# change to that command must change this too; test_host checks the two still match.
DMESG_SCAN = "dmesg --time-format iso -x"
# The per-host launch command path has no structured exit status, so each node's
# command prints its own after it finishes; a node killed or timed out prints none.
EXIT_STATUS = "CVS_TRAINING_EXIT_STATUS="
_EXIT_STATUS_LINE = re.compile(rf"^{EXIT_STATUS}(\d+)$", re.M)
_STOP_RUN = Path(__file__).with_name("stop_run.py")

# Replaces the image's libibverbs with the host copy named by CVS_HOST_LIBIBVERBS.
# Each target is written beside itself and renamed over, so a process that has the
# old library loaded keeps its mapping instead of reading a half-written file.
HOST_VERBS_SCRIPT = r"""
import os, shutil, tempfile
src = os.environ["CVS_HOST_LIBIBVERBS"]
if not os.path.isfile(src) or os.path.getsize(src) == 0:
    raise SystemExit(f"host libibverbs is not mounted at {src}")
links = [p for p in ("/usr/lib/x86_64-linux-gnu/libibverbs.so.1", "/lib/x86_64-linux-gnu/libibverbs.so.1") if os.path.lexists(p)]
if not links:
    raise SystemExit("the image has no libibverbs.so.1; multi-node RDMA needs rdma-core (libibverbs1, ibverbs-providers) in the image")
src_real = os.path.realpath(src)
for target in sorted({os.path.realpath(link) for link in links} - {src_real}):
    fd, staged = tempfile.mkstemp(dir=os.path.dirname(target), prefix=".cvs-libibverbs-")
    try:
        with os.fdopen(fd, "wb") as out, open(src, "rb") as data:
            shutil.copyfileobj(data, out)
        shutil.copymode(target, staged)
        os.replace(staged, target)
    except BaseException:
        os.unlink(staged)
        raise
"""
OPEN_RDMA_DEVICES_SCRIPT = r"""
import ctypes, os
expected = [name for name in os.environ["CVS_RDMA_DEVICES"].split(",") if name]
try:
    lib = ctypes.CDLL("libibverbs.so.1")
except OSError as exc:
    raise SystemExit(f"cannot load libibverbs.so.1 ({exc}); multi-node RDMA needs rdma-core in the image")
lib.ibv_get_device_list.argtypes = [ctypes.POINTER(ctypes.c_int)]
lib.ibv_get_device_list.restype = ctypes.POINTER(ctypes.c_void_p)
lib.ibv_get_device_name.argtypes = [ctypes.c_void_p]
lib.ibv_get_device_name.restype = ctypes.c_char_p
lib.ibv_open_device.argtypes = [ctypes.c_void_p]
lib.ibv_open_device.restype = ctypes.c_void_p
lib.ibv_close_device.argtypes = [ctypes.c_void_p]
count = ctypes.c_int()
devices = lib.ibv_get_device_list(ctypes.byref(count))
if not devices:
    raise SystemExit("ibv_get_device_list returned no devices")
opened = []
for index in range(count.value):
    name = lib.ibv_get_device_name(devices[index]).decode()
    if name not in expected:
        continue
    context = lib.ibv_open_device(devices[index])
    if not context:
        raise SystemExit(f"ibv_open_device failed for {name}")
    lib.ibv_close_device(context)
    opened.append(name)
missing = [name for name in expected if name not in opened]
if missing:
    raise SystemExit(f"RDMA devices named by NCCL_IB_HCA did not open: {missing}; opened {sorted(opened)}")
print("RDMA_DEVICES " + " ".join(sorted(opened)))
"""


def normalized_hardware_name(value):
    return re.sub(r"[^A-Z0-9]", "", str(value).upper())


def output_text(result):
    if isinstance(result, dict):
        return result.get("output") or result.get("stdout") or ""
    return str(result or "")


def marker_payload(text, prefix):
    """The rest of the first line of ``text`` that starts with ``prefix``, or None."""
    for line in text.splitlines():
        if line.startswith(prefix):
            return line[len(prefix) :]
    return None


def reporting_exit_status(command):
    """``command`` followed by a line carrying its exit status, for a per-host launch."""
    return f"( {command} ); echo {EXIT_STATUS}$?"


def with_exit_status(host_output):
    """``{"output", "exit_code"}`` for one node of a per-host launch; ``exit_code`` is
    ``None`` when the command never reported one."""
    text = output_text(host_output)
    statuses = _EXIT_STATUS_LINE.findall(text)
    return {
        "output": _EXIT_STATUS_LINE.sub("", text),
        "exit_code": int(statuses[-1]) if statuses else None,
    }


def require_success(result, hosts, action):
    """Every host must answer with a structured exit status of zero.

    A host that did not answer, a reply with no exit status, and a bare string
    are all failures. Checking only the hosts that answered would let one
    successful reply satisfy a two-node run.
    """
    if not result:
        raise RuntimeError(f"{action} returned no host results")
    missing = sorted(set(hosts) - set(result))
    failures = {}
    for host, host_result in result.items():
        exit_code = host_result.get("exit_code") if isinstance(host_result, dict) else None
        if exit_code != 0:
            failures[host] = output_text(host_result)[-1500:]
    if missing or failures:
        raise RuntimeError(f"{action} failed: missing={missing}, failures={failures}")


def write_file_command(source, target):
    """Shell command that writes the local file ``source`` to ``target`` on the host."""
    encoded = base64.b64encode(gzip.compress(Path(source).read_bytes(), compresslevel=9)).decode("ascii")
    return f"printf %s {shlex.quote(encoded)} | base64 -d | gzip -d > {shlex.quote(target)}"


def claim_dir_command(path, token):
    """Create ``path`` holding an owner token; fails when the directory already exists.

    A run-scoped directory in a reused container could otherwise be written by two
    jobs, and only the job that knows the token may later remove it.
    """
    owner = f"{path}/.owner"
    return f"mkdir -m 700 {shlex.quote(path)} && printf %s {shlex.quote(token)} > {shlex.quote(owner)}"


def remove_owned_dir_command(path, token):
    """Remove ``path`` only when it holds ``token``; any other directory, including one
    that made claim_dir_command refuse, is left alone."""
    owner = shlex.quote(f"{path}/.owner")
    return f'if [ "$(cat {owner} 2>/dev/null)" = {shlex.quote(token)} ]; then rm -rf {shlex.quote(path)}; fi'


def stop_run_command(variable, run_id):
    """Command that stops every process whose environment sets ``variable`` to ``run_id``."""
    return f"python3 -c {shlex.quote(_STOP_RUN.read_text())} {shlex.quote(variable)} {shlex.quote(run_id)}"


def rdma_device_names(hca, suite):
    """Device names in an NCCL_IB_HCA inclusion list; RuntimeError when it lists none."""
    hca = str(hca or "").strip()
    # NCCL_IB_HCA entries may carry a port (mlx5_0:1); "^" excludes and "=" matches
    # exactly, so only a plain inclusion list names devices that must open.
    if not hca or hca.startswith("^"):
        raise RuntimeError(f"distributed {suite} requires NCCL_IB_HCA to list the RDMA devices to use; got {hca!r}")
    names = [part.split(":", 1)[0].strip() for part in hca.lstrip("=").split(",") if part.strip()]
    if any(not re.fullmatch(r"[A-Za-z0-9_.-]+", name) for name in names):
        raise RuntimeError(f"NCCL_IB_HCA names an invalid RDMA device: {hca!r}")
    return names


def host_verbs_command(names, host_library=None):
    """Open every named RDMA device, first swapping in the host libibverbs when one is mounted.

    Some fabrics' kernel drivers need a newer library than the image ships, and
    loading their provider into the older one crashes inside it.
    """
    script = (HOST_VERBS_SCRIPT if host_library else "") + OPEN_RDMA_DEVICES_SCRIPT
    return (
        f"export CVS_RDMA_DEVICES={shlex.quote(','.join(names))} "
        f"CVS_HOST_LIBIBVERBS={shlex.quote(host_library or '')}; python3 -c {shlex.quote(script)}"
    )


def image_ids(orch, image):
    """Map each host to its local ID for ``image``.

    The ID changes only when the image is rebuilt, retagged, or committed, so
    equal IDs before and after a run show the run left the image as it found it.
    An empty string means the host could not report one.
    """
    command = f"{orch.sudo_prefix()}docker image inspect --format '{{{{.Id}}}}' {shlex.quote(image)}"
    result = orch.all.exec(command, timeout=30, detailed=True, print_console=False)
    ids = {}
    for host, host_result in (result or {}).items():
        # Only a structured zero exit shows the host reported an ID; a bare string
        # or a missing exit code is treated as no answer.
        if not isinstance(host_result, dict) or host_result.get("exit_code", 1) != 0:
            ids[host] = ""
            continue
        lines = output_text(host_result).strip().splitlines()
        ids[host] = lines[-1].strip() if lines else ""
    return ids


class BoundedHostHandle:
    """Host handle for verify_lib's dmesg window: bounded, non-interactive, and checked on every host."""

    def __init__(self, handle, expected_hosts):
        self._handle = handle
        self._expected_hosts = set(expected_hosts)

    def exec(self, command, print_console=False):
        # Kernel-log scans must stay out of the run log, so print_console is
        # accepted for the shared verify_lib caller and always forced off.
        del print_console
        if DMESG_SCAN in command:
            # Scheduler-managed runs execute host commands through /bin/sh (dash on
            # Ubuntu), which has no `set -o pipefail`; SSH mode got bash from the login
            # shell. Run the pipeline under bash explicitly so both modes behave alike.
            # The awk filter drops the same known noise the shared scan drops:
            # ALLOWED|DENIED (verify_lib._DMESG_ISO_CMD) and the IPVS line that
            # verify_lib classifies as a known, harmless message.
            command = "bash -c " + shlex.quote(
                f"set -o pipefail; sudo -n {DMESG_SCAN} | awk '$0 !~ /ALLOWED|DENIED|IPVS: .*no destination available/'"
            )
        else:
            command = command.replace("sudo dmesg", "sudo -n dmesg").replace("| sudo tee ", "| sudo -n tee ")
        result = self._handle.exec(
            command,
            timeout=60,
            detailed=True,
            print_console=False,
        )
        missing = self._expected_hosts - set(result or {})
        failures = {
            host: output_text(host_result)[-1000:]
            for host, host_result in (result or {}).items()
            if not isinstance(host_result, dict) or host_result.get("exit_code") != 0
        }
        if missing or failures:
            raise RuntimeError(f"bounded host command failed: missing={sorted(missing)}, failures={failures}")
        return {host: output_text(host_result) for host, host_result in result.items()}
