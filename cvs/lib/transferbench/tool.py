"""Shared TransferBench discovery, invocation, and topology parsing."""

import json
import os
import re
import shlex

from cvs.lib import globals
from cvs.lib.env_lib import build_env_prefix

log = globals.log

_LINUX_ID_LIST_PART_RE = re.compile(r'^(\d+)(?:-(\d+))?$')

DETECT_NUM_CPU_DEVICES_CMD = (
    "c=0; "
    "for f in /sys/devices/system/node/node*/cpulist; do "
    "[ -f \"$f\" ] || continue; "
    "grep -q '[0-9]' \"$f\" || continue; "
    "c=$((c+1)); "
    "done; "
    "if [ \"$c\" -gt 0 ]; then printf '%s\\n' \"$c\"; "
    "else awk '/^Mems_allowed_list:/ {print $2}' /proc/self/status; fi"
)


def count_linux_id_list(spec):
    """Count IDs in a Linux cpuset-style list such as ``0-1,4,6-8``."""
    text = str(spec or '').strip()
    if not text:
        raise ValueError('linux id list is empty')
    total = 0
    for part in text.split(','):
        part = part.strip()
        match = _LINUX_ID_LIST_PART_RE.fullmatch(part)
        if not match:
            raise ValueError(f'invalid linux id list: {spec!r}')
        start = int(match.group(1))
        end = int(match.group(2) or start)
        if end < start:
            raise ValueError(f'invalid linux id list: {spec!r}')
        total += end - start + 1
    return total


def parse_cpu_device_count(value):
    """Accept an int, a numeric string, or a Linux cpuset list (``0-1`` -> 2)."""
    if value is None or value == '':
        return None
    if isinstance(value, bool):
        raise ValueError(f'invalid CPU device count: {value!r}')
    if isinstance(value, int):
        if value < 1:
            raise ValueError('num_cpu_devices must be >= 1')
        return value
    text = str(value).strip()
    if re.fullmatch(r'\d+', text):
        parsed = int(text)
        if parsed < 1:
            raise ValueError('num_cpu_devices must be >= 1')
        return parsed
    return count_linux_id_list(text)


def payload_sudo_prefix(orch):
    """Sudo for a command passed to orch.exec().

    sudo_prefix() is host passwordless sudo. Container exec already applies
    that to `docker exec`, and the payload runs inside the container.
    """
    if getattr(orch, 'orchestrator_type', None) == 'container':
        return ''
    return orch.sudo_prefix()


def detect_num_cpu_devices(orch):
    """Probe populated CPU NUMA nodes; return a count only when all hosts agree."""
    out_dict = orch.exec(DETECT_NUM_CPU_DEVICES_CMD, timeout=30)
    counts = {}
    for node, output in (out_dict or {}).items():
        text = output if isinstance(output, str) else (output or {}).get('output', '')
        line = next((ln.strip() for ln in str(text).splitlines() if ln.strip()), '')
        try:
            counts[node] = parse_cpu_device_count(line)
        except (TypeError, ValueError):
            log.warning('Could not parse CPU NUMA count from %s: %r', node, line)
    values = {count for count in counts.values() if count}
    if len(values) == 1:
        return next(iter(values))
    if len(values) > 1:
        log.warning('NUMA CPU device counts disagree across nodes: %s', counts)
    return None


def detect_rocm_path(orch, config_rocm_path):
    """
    Detect the ROCm installation path, supporting both old (/opt/rocm) and new (/opt/rocm/core-X.Y) layouts.
    Args:
        orch: Orchestrator instance
        config_rocm_path (str): Configured ROCm path from config file (empty string for auto-detect)
    Returns:
        str: Detected ROCm path
    """
    # If rocm_path is explicitly configured, validate and use it. The validation
    # is a glob+pipe pipeline (does {path}/lib exist AND does it contain a
    # libamdhip64.so*?), wrapped in explicit `bash -c` because
    # ContainerOrchestrator's docker-exec transport does not spawn a shell.
    if config_rocm_path and config_rocm_path != '<changeme>':
        quoted = shlex.quote(config_rocm_path)
        probe = f'test -d {quoted}/lib && ls {quoted}/lib/libamdhip64.so* 2>/dev/null | head -1'
        out_dict = orch.exec(f'bash -c {shlex.quote(probe)}')
        for node, output in out_dict.items():
            if output.strip() and 'libamdhip64.so' in output:
                log.info('Using configured ROCm path: %s (validated)', config_rocm_path)
                return config_rocm_path
            else:
                log.warning(
                    'Configured ROCm path %s does not contain required libraries, will auto-detect', config_rocm_path
                )

    # Auto-detect ROCm path
    log.info('Auto-detecting ROCm path...')

    # Try new ROCm 7.x structure first (/opt/rocm/core-X.Y). Glob+pipe wrapped
    # in explicit `bash -c`; same rationale as the configured-path probe above.
    out_dict = orch.exec("bash -c 'ls -d /opt/rocm/core-* 2>/dev/null | sort -V | tail -1'")
    for node, output in out_dict.items():
        if output and '/opt/rocm/core-' in output:
            rocm_path = output.strip()
            # Validate it has the library
            validate_dict = orch.exec(
                f"bash -c 'test -d {rocm_path}/lib && ls {rocm_path}/lib/libamdhip64.so* 2>/dev/null | head -1'"
            )
            for _, lib_output in validate_dict.items():
                if lib_output.strip() and 'libamdhip64.so' in lib_output:
                    log.info(f'Detected ROCm path (new layout): {rocm_path}')
                    return rocm_path

    # Fall back to legacy /opt/rocm
    out_dict = orch.exec("bash -c 'test -d /opt/rocm/lib && ls /opt/rocm/lib/libamdhip64.so* 2>/dev/null | head -1'")
    for node, output in out_dict.items():
        if output.strip() and 'libamdhip64.so' in output:
            log.info('Detected ROCm path (legacy layout): /opt/rocm')
            return '/opt/rocm'

    # If nothing found, default to /opt/rocm (will fail gracefully later)
    log.warning('Could not detect ROCm path with required libraries, defaulting to /opt/rocm')
    return '/opt/rocm'


def build_transferbench_binary_command(binary, rocm_path, args='', extra_env=None, sudo_prefix=''):
    """Build a TransferBench invocation with env inside an inner bash.

    Cluster/PSSH ``env_vars`` do not survive sudo wrappers, so NUM_CPU_DEVICES
    and LD_LIBRARY_PATH are exported in the inner script. sudo strips the
    environment, which is why the exports sit inside bash -c after the prefix.
    sudo_prefix is payload_sudo_prefix(): '' inside a container, 'sudo -n ' on
    bare metal.
    """
    tail = f' {args}' if args else ''
    env = {'LD_LIBRARY_PATH': f'{rocm_path}/lib:$LD_LIBRARY_PATH'}
    if extra_env:
        env.update(extra_env)
    exports = build_env_prefix(env)
    inner = f'{exports} && echo "LD_LIBRARY_PATH: $LD_LIBRARY_PATH" && {binary}{tail}'
    return f'{sudo_prefix}bash -c {shlex.quote(inner)}'


def build_transferbench_command(path, rocm_path, preset, extra_env=None, sudo_prefix=''):
    """Build a TransferBench invocation with env inside an inner bash.

    Cluster/PSSH ``env_vars`` do not survive sudo wrappers, so NUM_CPU_DEVICES
    and LD_LIBRARY_PATH are exported in the inner script. sudo strips the
    environment, which is why the exports sit inside bash -c after the prefix.
    sudo_prefix is payload_sudo_prefix(): '' inside a container, 'sudo -n ' on
    bare metal.
    """
    return build_transferbench_binary_command(f'{path}/TransferBench', rocm_path, preset, extra_env, sudo_prefix)


HEALTH_CONFIG = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    'input',
    'config_file',
    'health',
    'health_config.json',
)
SYSTEM_TB_DIRS = ('/opt/rocm/bin', '/opt/amdtools/transferbench', '/opt/amdtools/rvs/bin')


def installer_transferbench_dir(username):
    """Directory the health suite's install_transferbench builds into, or None without a username.

    The installer clones into <git_install_path>/TransferBench, so the shipped health config is the
    single source for where a CVS-installed binary lands.
    """
    if not username:
        return None
    with open(HEALTH_CONFIG, encoding='utf-8') as stream:
        install_path = json.load(stream)['transferbench']['git_install_path']
    return install_path.rstrip('/').replace('{user-id}', username) + '/TransferBench'


def transferbench_search_dirs(rocm_path, installer_dir=None):
    """Return directories searched after PATH, in discovery order."""
    dirs = [f'{rocm_path}/bin', SYSTEM_TB_DIRS[0]]
    if installer_dir:
        dirs.append(installer_dir)
    dirs.extend(SYSTEM_TB_DIRS[1:])
    return list(dict.fromkeys(dirs))


def search_description(rocm_path, installer_dir=None):
    """Describe the discovery locations with real paths for a not-found message."""
    return ', '.join(['PATH'] + transferbench_search_dirs(rocm_path, installer_dir))


def transferbench_candidates(rocm_path, installer_dir=None):
    """Return fallback binary paths in discovery order."""
    return [f'{path}/TransferBench' for path in transferbench_search_dirs(rocm_path, installer_dir)]


def build_discover_transferbench_cmd(rocm_path, override=None, installer_dir=None):
    """Probe executable TransferBench paths without terminating the remote shell."""
    if override:
        return (
            f'c={shlex.quote(override)}; [ -d "$c" ] && c="$c/TransferBench"; '
            'if [ -x "$c" ] && [ ! -d "$c" ]; then printf "CVS_TB_BIN %s\\n" "$c"; '
            'else echo CVS_TB_BIN_NOT_FOUND; fi'
        )
    candidates = ' '.join(shlex.quote(path) for path in transferbench_candidates(rocm_path, installer_dir))
    return (
        'found=0; for c in "$(command -v TransferBench 2>/dev/null)" '
        f'{candidates}; do '
        'if [ -n "$c" ] && [ -x "$c" ] && [ ! -d "$c" ]; then '
        'printf "CVS_TB_BIN %s\\n" "$c"; found=1; break; fi; '
        'done; [ "$found" -eq 1 ] || echo CVS_TB_BIN_NOT_FOUND'
    )


def parse_discovered_binary(output):
    """Read the first tagged binary path from a discovery response."""
    match = re.search(r'^CVS_TB_BIN (.+)$', str(output or ''), re.MULTILINE)
    return match.group(1).strip() if match else None


class TransferBenchTopologyError(ValueError):
    """TransferBench produced no usable NIC topology table."""


def parse_transferbench_version(output):
    """Read the TransferBench banner version, if present."""
    match = re.search(r'TransferBench\s+v([0-9]+(?:\.[0-9A-Za-z]+)*)', output or '')
    return match.group(1) if match else ''


def _cells(line):
    # Keep the leading cell: the GPU table's header has a blank corner cell, and dropping it shifts every header index by one.
    return [part.strip() for part in re.split(r'[|│]', line.strip().rstrip('|│'))]


def _closest_gpu_indices(value):
    if value.strip().lower() in ('', '-', 'n/a', 'none'):
        return []
    indices = set()
    for token in re.split(r'[,\s]+', value.strip()):
        if re.fullmatch(r'\d+-\d+', token):
            start, end = map(int, token.split('-'))
            indices.update(range(start, end + 1))
        elif token.isdigit():
            indices.add(int(token))
    return sorted(indices)


def parse_topology_table(output):
    """Parse TransferBench's no-argument GPU and NIC tables by header names."""
    lines = (output or '').splitlines()
    nics = []
    gpus = {}
    nic_seen = False
    table = None
    columns = {}
    for line in lines:
        if not line.strip():
            table = None
            continue
        if re.fullmatch(r'[-+=─┼┬┴|│ ]+', line):
            continue
        if '|' not in line and '│' not in line:
            table = None
            continue
        cells = _cells(line)
        lowered = [cell.lower() for cell in cells]
        if any(cell.startswith('device name') for cell in lowered) and any(
            cell.startswith('closest gpu') for cell in lowered
        ):
            table = 'nic'
            nic_seen = True
            columns = {
                'index': next((i for i, cell in enumerate(lowered) if cell.startswith('nic')), 0),
                'name': next(i for i, cell in enumerate(lowered) if cell.startswith('device name')),
                'closest': next(i for i, cell in enumerate(lowered) if cell.startswith('closest gpu')),
                'active': next((i for i, cell in enumerate(lowered) if cell.startswith('active')), None),
                'pci': next((i for i, cell in enumerate(lowered) if cell.startswith('pcie')), None),
            }
            continue
        if any(cell.startswith('gpu') for cell in lowered) and any(cell.startswith('pcie bus') for cell in lowered):
            table = 'gpu'
            columns = {'pci': next(i for i, cell in enumerate(lowered) if cell.startswith('pcie bus'))}
            continue
        if table == 'nic' and len(cells) > max(i for i in columns.values() if i is not None):
            index = cells[columns['index']]
            active_raw = cells[columns['active']] if columns['active'] is not None else ''
            nics.append(
                {
                    'index': int(index) if index.isdigit() else None,
                    'name': cells[columns['name']],
                    'active': active_raw.lower() in ('yes', 'y', 'true', 'active', '1'),
                    'active_raw': active_raw,
                    'pci_bus': cells[columns['pci']] if columns['pci'] is not None else '',
                    'closest_gpus': _closest_gpu_indices(cells[columns['closest']]),
                }
            )
        elif table == 'gpu' and len(cells) > columns['pci']:
            match = re.match(r'GPU\s*(\d+)\b', next((c for c in cells if c), ''), re.IGNORECASE)
            if match:
                gpus[int(match.group(1))] = {'pci_bus': cells[columns['pci']]}
    if not nic_seen:
        raise TransferBenchTopologyError('TransferBench printed no NIC table (built without NIC support?)')
    count = re.search(r'(\d+)\s+GPU device', output or '', re.IGNORECASE)
    return {
        'version': parse_transferbench_version(output),
        'gpu_count': int(count.group(1)) if count else (len(gpus) if gpus else None),
        'gpus': gpus,
        'nics': nics,
    }
