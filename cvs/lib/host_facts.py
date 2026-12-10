'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.

Read host and hardware facts from one node.

Every probe returns a list of candidate values: ``[]`` when the node gave no
reading, one entry for a clear answer, several when the node supports more than
one defensible answer. Deciding what to write for each case is the caller's job.
A list-valued fact (for example ``nic_link_interfaces``) has lists as candidates.

All commands are read-only and run unprivileged, as the platform checks do; the one
privileged read, the IFoE firmware query shared with those checks, uses ``sudo -n``,
so a node with restricted sudo never blocks on a password prompt. ``amd-smi`` is only
called with section-specific arguments, because a bare ``amd-smi metric`` resets the
xGMI error counters. A reading that covers only some of the node's devices gives no
value, so a partly unreadable node is never reported as a clear answer.
'''

import re
import shlex
import subprocess  # nosec B404 - runs the same read-only probe commands SSH mode sends, on this host

from cvs.lib import host_configs_rundeck, linux_utils, rocm_plib
from cvs.lib.rdma_gid_lib import build_gid_table_cmd, nic_gid_candidates, parse_gid_table_output

READ_TIMEOUT = 60
FIRMWARE_PREFIX = 'fw_dict.'

_PRETTY_NAME_RE = re.compile(r'^PRETTY_NAME="?([^"\n]+?)"?\s*$', re.M)
_GPU_MODEL_RE = re.compile(r'\bMI\d{3}[A-Z]*\b', re.I)
_PCIE_SPEED_RE = re.compile(r'^([0-9]+(?:\.[0-9]+)?)\s*GT/s')
_CMD_DENIED = 'CVS_CMD_DENIED'
# Netdevs that never carry inter-node traffic, so they are never offered as socket interfaces.
_VIRTUAL_NETDEV_PREFIXES = ('lo', 'docker', 'br-', 'virbr', 'veth', 'cni', 'flannel', 'cali', 'tun', 'tap')

_OS_RELEASE_CMD = 'cat /etc/os-release'
_KERNEL_CMD = 'uname -r'
# A non-login SSH PATH can miss /opt/rocm/bin; rocm_plib falls back to it the same way.
_AMD_SMI = 'PATH="$PATH:/opt/rocm/bin" amd-smi'
_ROCM_CMD = f'{_AMD_SMI} version'
_BIOS_CMD = 'cat /sys/class/dmi/id/bios_version 2>/dev/null'
_MEMORY_CMD = 'lsmem'
_ACCELERATORS_CMD = 'lspci | grep "accelerators" --color=never'
_GPU_ASIC_CMD = f'{_AMD_SMI} static --asic'
_IPV4_ADDR_CMD = f'{linux_utils.IP_BIN} -o -4 addr show'
# /opt/rocm is the symlink every CVS config defaults to; versioned trees are the fallback.
_ROCM_DIR_CMD = (
    'if [ -d /opt/rocm/bin ]; then echo /opt/rocm; '
    'else for d in $(ls -d /opt/rocm-* 2>/dev/null | sort -V -r); do '
    '[ -d "$d/bin" ] && { echo "$d"; break; }; done; fi'
)


class LocalHandle:
    """An exec handle for the node this process runs on, shaped like the SSH handle FactReader is given.

    ``exec`` runs the command with bash and returns ``{node: output}``, stdout then stderr with tabs
    expanded as the SSH handle does, so every probe reads the same text in both modes.
    """

    def __init__(self, node):
        self.node = node

    def exec(self, cmd, timeout=None, print_console=False, detailed=False, **kwargs):
        try:
            done = subprocess.run(  # nosec B603 B607 - bash with a probe command, as over SSH
                ['bash', '-c', cmd], capture_output=True, text=True, timeout=timeout, check=False
            )
            text, code = (done.stdout or '') + (done.stderr or ''), done.returncode
        except subprocess.TimeoutExpired as exc:
            partial = exc.stdout.decode(errors='replace') if isinstance(exc.stdout, bytes) else (exc.stdout or '')
            text, code = f'{partial}ABORT: Timeout Error in Host: {self.node}\n', -1
        text = text.replace('\t', '   ')
        return {self.node: {'output': text, 'exit_code': code}} if detailed else {self.node: text}


class FactReader:
    """Run read-only commands on one node and keep their output.

    ``handle`` is an exec handle that reaches only that node, such as ``orch.all`` of
    an orchestrator built for the reference node. Several facts share one reading
    (the backend NIC list feeds most network facts), so each command runs once and
    each shared reading is computed once.

    ``node_address`` is the address other nodes use to reach this node; it picks the
    front-end interface.
    """

    def __init__(self, handle, node, node_address=None):
        self.handle = handle
        self.node = node
        self.node_address = node_address or node
        self._outputs = {}
        self._shared = {}

    def run(self, cmd):
        """Return the node's output for ``cmd``, running it only the first time."""
        if cmd not in self._outputs:
            out = self.handle.exec(cmd, timeout=READ_TIMEOUT, print_console=False)
            self._outputs[cmd] = str(self.for_node(out) or '')
        return self._outputs[cmd]

    def shared(self, name, compute):
        """Return ``compute(self)``, computed once per reader under ``name``.

        A failure is kept too, so a command that times out is not retried for every
        fact that shares its reading.
        """
        if name not in self._shared:
            try:
                self._shared[name] = (compute(self), None)
            except Exception as exc:
                self._shared[name] = (None, exc)
        value, error = self._shared[name]
        if error is not None:
            raise error
        return value

    def for_node(self, per_node):
        """Return this node's entry from a ``{node: value}`` result."""
        if self.node in per_node:
            return per_node[self.node]
        return next(iter(per_node.values()), None) if len(per_node) == 1 else None


def _unique(values):
    """Drop empty values and duplicates, keeping first-seen order."""
    seen = []
    for value in values:
        if value in (None, '', []) or value in seen:
            continue
        seen.append(value)
    return seen


def _complete(values):
    """``values`` without duplicates, or ``[]`` when any device gave no reading."""
    values = list(values)
    return [] if None in values else _unique(values)


def _single_token(text):
    value = str(text).strip()
    return value if value and len(value.split()) == 1 and _CMD_DENIED not in value else None


def os_version(reader):
    match = _PRETTY_NAME_RE.search(reader.run(_OS_RELEASE_CMD))
    return _unique([match.group(1).strip() if match else None])


def kernel_version(reader):
    return _unique([_single_token(reader.run(_KERNEL_CMD))])


def rocm_version(reader):
    return _unique([host_configs_rundeck.parse_rocm_version(reader.run(_ROCM_CMD))])


def bios_version(reader):
    return _unique([_single_token(reader.run(_BIOS_CMD))])


def online_memory(reader):
    return _unique([host_configs_rundeck.parse_online_memory(reader.run(_MEMORY_CMD))])


def _accelerator_count(reader):
    return host_configs_rundeck.count_accelerators(reader.run(_ACCELERATORS_CMD))


def _covers_every_gpu(reader, reported):
    """Whether a tool reported at least the GPUs ``lspci`` lists.

    At least, not exactly: a partitioned GPU (CPX mode) is listed once by ``lspci``
    but as several logical GPUs by ``amd-smi``. When ``lspci`` lists none, coverage
    cannot be checked, so no reading counts as covering every GPU.
    """
    count = _accelerator_count(reader)
    return count > 0 and reported >= count


def gpu_count(reader):
    count = _accelerator_count(reader)
    return [str(count)] if count else []


def gpu_name(reader):
    """Product names such as ``MI325X``, from the ASIC market names ``amd-smi`` reports."""
    names = []
    for line in reader.run(_GPU_ASIC_CMD).splitlines():
        match = _GPU_MODEL_RE.search(line) if 'MARKET_NAME' in line.upper() else None
        if match:
            names.append(match.group(0).upper())
    return _unique(names) if _covers_every_gpu(reader, len(names)) else []


def pcie_link_cmd(device_dirs):
    """Print ``<dir>|<current_link_speed>|<current_link_width>`` for each sysfs PCI device dir."""
    targets = ' '.join(shlex.quote(path) for path in device_dirs)
    return (
        f'for d in {targets}; do echo "$d|$(cat "$d/current_link_speed" 2>/dev/null)'
        '|$(cat "$d/current_link_width" 2>/dev/null)"; done'
    )


def parse_pcie_links(output):
    """Return ``[(speed, width), ...]`` such as ``('32', '16')``; unreadable fields are None."""
    links = []
    for line in str(output).splitlines():
        parts = line.strip().split('|')
        if len(parts) != 3 or not parts[0]:
            continue
        speed = _PCIE_SPEED_RE.match(parts[1].strip())
        width = parts[2].strip()
        links.append(
            (
                speed.group(1).removesuffix('.0') if speed else None,
                width if width.isdigit() else None,
            )
        )
    return links


def _read_links(reader, dirs):
    """The PCIe links of ``dirs``, or ``[]`` unless a row came back for every one."""
    links = parse_pcie_links(reader.run(pcie_link_cmd(dirs))) if dirs else []
    return links if len(links) == len(dirs) else []


def _gpu_links(reader):
    buses = reader.for_node(rocm_plib.get_gpu_pcie_bus_dict(reader.handle, use_sudo=False)) or {}
    bdfs = [str(card.get('PCI Bus', '')).lower() for card in buses.values() if isinstance(card, dict)]
    dirs = [f'/sys/bus/pci/devices/{bdf}' for bdf in bdfs if bdf]
    return _read_links(reader, dirs) if _covers_every_gpu(reader, len(dirs)) else []


def gpu_pcie_speed(reader):
    return _complete(speed for speed, _ in reader.shared('gpu_links', _gpu_links))


def gpu_pcie_width(reader):
    return _complete(width for _, width in reader.shared('gpu_links', _gpu_links))


def _backend_groups(reader):
    """Candidate backend NIC lists: the largest same-model RDMA netdev groups, management NICs excluded.

    Raises when ``lshw`` does not list an RDMA netdev: its model is unknown, so any
    list would be a guess that might leave a backend NIC out.
    """
    lshw = reader.for_node(linux_utils.get_lshw_network_dict(reader.handle, use_sudo=False)) or {}
    rdma_netdevs = reader.for_node(linux_utils.get_rdma_capable_devices_dict(reader.handle)) or []
    management = reader.for_node(linux_utils.get_management_netdev_dict(reader.handle)) or []
    unlisted = [name for name in rdma_netdevs if name not in lshw and name not in management]
    if unlisted:
        raise ValueError(f'lshw does not list RDMA netdevs {", ".join(unlisted)}, so their NIC model is unknown')
    return [names for _, names in linux_utils.backend_nic_groups(lshw, rdma_netdevs, management)]


def _backend_nics(reader):
    return _unique(name for group in reader.shared('backend_groups', _backend_groups) for name in group)


def nic_link_interfaces(reader):
    return _unique(reader.shared('backend_groups', _backend_groups))


def backend_nic_count(reader):
    return _unique(str(len(group)) for group in reader.shared('backend_groups', _backend_groups))


def _nic_links(reader):
    return _read_links(reader, [f'/sys/class/net/{name}/device' for name in _backend_nics(reader)])


def nic_pcie_speed(reader):
    return _complete(speed for speed, _ in reader.shared('nic_links', _nic_links))


def nic_pcie_width(reader):
    return _complete(width for _, width in reader.shared('nic_links', _nic_links))


def nic_link_speed(reader):
    names = _backend_nics(reader)
    if not names:
        return []
    links = host_configs_rundeck.parse_nic_links(reader.run(host_configs_rundeck.nic_link_speed_cmd(names)))
    speeds = [links.get(name, {}).get('speed') for name in names]
    return _complete(str(speed) if speed and speed > 0 else None for speed in speeds)


def _rdma_groups(reader):
    """The RDMA device names behind each candidate backend NIC list, in the same order.

    Raises when ``rdma link`` maps a candidate netdev to no device. Dropping that list
    would offer a partial device list, or settle a tie between two NIC models, on
    missing data.
    """
    rdma = reader.for_node(linux_utils.get_rdma_nic_dict(reader.handle)) or {}
    by_netdev = {info.get('eth_device'): dev for dev, info in rdma.items() if info.get('eth_device')}
    groups = reader.shared('backend_groups', _backend_groups)
    unmapped = [name for group in groups for name in group if name not in by_netdev]
    if unmapped:
        raise ValueError(f'rdma link maps backend netdevs {", ".join(unmapped)} to no RDMA device')
    return [[by_netdev[name] for name in group] for group in groups]


def rdma_interfaces(reader):
    return _unique(reader.shared('rdma_groups', _rdma_groups))


def rdma_device_list(reader):
    return _unique(','.join(group) for group in reader.shared('rdma_groups', _rdma_groups))


def expected_nic_count(reader):
    return _unique(str(len(group)) for group in reader.shared('rdma_groups', _rdma_groups))


def gid_index(reader):
    """GID indices usable (RoCE v2 with an IPv4-mapped address, or InfiniBand) on every device of a candidate list.

    Each candidate backend list is a possible answer on its own, so its common indices
    are found separately and the candidates are the union over the lists.

    Raises when a device's table was not read, or holds no usable index. Either would
    empty that list's common indices without a word, so another list's indices could
    look like the only answer on missing data.
    """
    groups = reader.shared('rdma_groups', _rdma_groups)
    devices = _unique(device for group in groups for device in group)
    if not devices:
        return []
    tables = parse_gid_table_output(reader.run(build_gid_table_cmd(devices)))
    missing = [device for device in devices if device not in tables]
    if missing:
        raise ValueError(f'the GID table read returned no entries for {", ".join(missing)}')
    candidates, errors = {}, []
    for device in devices:
        candidates[device], error = nic_gid_candidates(tables[device], f'NIC {device}')
        if error:
            errors.append(error)
    if errors:
        raise ValueError('; '.join(errors))
    indices = set()
    for group in groups:
        indices |= set.intersection(*(candidates[device] for device in group))
    return [str(index) for index in sorted(indices)]


def parse_ipv4_addresses(output):
    """Return ``[(netdev, address, scope), ...]`` from ``ip -o -4 addr show``."""
    entries = []
    for line in str(output).splitlines():
        fields = line.split()
        if len(fields) < 4 or fields[2] != 'inet':
            continue
        scope = fields[fields.index('scope') + 1] if 'scope' in fields[:-1] else ''
        entries.append((fields[1].split('@', 1)[0], fields[3].split('/', 1)[0], scope))
    return entries


def socket_ifname(reader):
    """The netdev carrying the node's address; otherwise every global, non-backend IPv4 netdev."""
    entries = parse_ipv4_addresses(reader.run(_IPV4_ADDR_CMD))
    owning = _unique(name for name, address, _ in entries if address == reader.node_address)
    if owning:
        return owning
    backend = set(_backend_nics(reader))
    return _unique(
        name
        for name, _, scope in entries
        if scope == 'global' and name not in backend and not name.startswith(_VIRTUAL_NETDEV_PREFIXES)
    )


def rocm_dir(reader):
    return _unique([_single_token(reader.run(_ROCM_DIR_CMD))])


def _firmware(reader):
    """Map each firmware id to its distinct versions, for ids every GPU on the node reports."""
    payload = reader.for_node(rocm_plib.get_amd_smi_fw_dict(reader.handle, use_sudo=False))
    gpus = payload.get('gpu_data', []) if isinstance(payload, dict) else payload or []
    if not gpus:
        raise RuntimeError('amd-smi firmware gave no GPU entries (no output, or output that is not JSON)')
    per_gpu = []
    for gpu in gpus:
        entries = gpu.get('fw_list', []) if isinstance(gpu, dict) else []
        per_gpu.append({e.get('fw_id'): str(e['fw_version']) for e in entries if e.get('fw_version') not in (None, '')})
    if not _covers_every_gpu(reader, len(per_gpu)):
        return {}
    complete = set.intersection(*(set(versions) for versions in per_gpu))
    return {fw_id: _unique(versions[fw_id] for versions in per_gpu) for fw_id in complete if fw_id}


def _ifoe_versions(reader, cmd, extract):
    output = reader.run(cmd)
    markers = (host_configs_rundeck.CVS_IFOE_ABSENT, host_configs_rundeck.CVS_IFOE_READER_MISSING, _CMD_DENIED)
    if any(marker in output for marker in markers):
        return []
    versions, device_count = extract(output)
    return _unique(versions) if len(versions) == device_count else []


def ifoe_fw_version(reader):
    return _ifoe_versions(reader, host_configs_rundeck.IFOE_FW_CMD, host_configs_rundeck.extract_ifoe_firmware)


def ifoe_kmod_version(reader):
    return _ifoe_versions(reader, host_configs_rundeck.IFOE_KMOD_CMD, host_configs_rundeck.extract_ifoe_kmod)


PROBES = {
    'os_version': os_version,
    'kernel_version': kernel_version,
    'rocm_version': rocm_version,
    'expected_rocm_version': rocm_version,
    'bios_version': bios_version,
    'online_memory': online_memory,
    'gpu_name': gpu_name,
    'gpu_count': gpu_count,
    'gpu_pcie_speed': gpu_pcie_speed,
    'gpu_pcie_width': gpu_pcie_width,
    'nic_pcie_speed': nic_pcie_speed,
    'nic_pcie_width': nic_pcie_width,
    'nic_link_speed': nic_link_speed,
    'nic_link_interfaces': nic_link_interfaces,
    'backend_nic_count': backend_nic_count,
    'preflight.connectivity_check.rdma.interfaces': rdma_interfaces,
    'expected_nic_count': expected_nic_count,
    'NCCL_IB_HCA': rdma_device_list,
    'MORI_RDMA_DEVICES': rdma_device_list,
    'NCCL_IB_GID_INDEX': gid_index,
    'MC_GID_INDEX': gid_index,
    'gid_index': gid_index,
    'NCCL_SOCKET_IFNAME': socket_ifname,
    'GLOO_SOCKET_IFNAME': socket_ifname,
    'GLOO_TCP_IFNAME': socket_ifname,
    'TP_SOCKET_IFNAME': socket_ifname,
    'rocm_dir': rocm_dir,
    'rocm_path': rocm_dir,
    'rvs.path': rocm_dir,
    'ifoe_fw_version': ifoe_fw_version,
    'ifoe_kmod_version': ifoe_kmod_version,
}


def has_probe(key):
    """Whether ``key`` (a template key, ``fw_dict.<id>`` for firmware) can be read from a node."""
    return key in PROBES or key.startswith(FIRMWARE_PREFIX)


def detect(reader, key):
    """Return the candidate values for template key ``key``."""
    if key.startswith(FIRMWARE_PREFIX):
        return reader.shared('firmware', _firmware).get(key[len(FIRMWARE_PREFIX) :], [])
    return PROBES[key](reader)
