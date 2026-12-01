'''
Copyright 2025 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.
'''

import json
import time

import pytest

from cvs.lib import globals, host_configs_rundeck, linux_utils
from cvs.lib.preflight import host_readiness_base, host_readiness_checks
from cvs.lib.preflight.ifoe_l2_connectivity import build_afmctl_command
from cvs.lib.report.health_lifecycle import HealthLifecycle, timed_stage
from cvs.lib.rocm_plib import *
from cvs.lib.utils_lib import *
from cvs.lib.verify_lib import *

log = globals.log


# Importing additional cmd line args to script ..
@pytest.fixture(scope="module")
def cluster_file(pytestconfig):
    """
    Return the path to the cluster configuration file provided via pytest CLI.

    Expects pytest to be invoked with:
      --cluster_file <path>
    """
    return pytestconfig.getoption("cluster_file")


@pytest.fixture(scope="module")
def config_file(pytestconfig):
    """
    Return the path to the test configuration file provided via pytest CLI.

    Expects pytest to be invoked with:
      --config_file <path>
    """
    return pytestconfig.getoption("config_file")


@pytest.fixture(scope="module")
def cluster_dict(cluster_file):
    """
    Load and return the cluster definition as a dictionary.

    Behavior:
      - Opens the JSON file specified by cluster_file.
      - Logs and returns the parsed content (assumed to include node_dict, username, priv_key_file).

    Notes:
      - Ensure the JSON schema matches what downstream fixtures/functions expect.
    """
    with open(cluster_file) as json_file:
        cluster_dict = json.load(json_file)

    # Resolve path placeholders like {user-id} in cluster config
    cluster_dict = resolve_cluster_config_placeholders(cluster_dict)
    log.info("%s", cluster_dict)
    return cluster_dict


@pytest.fixture(scope="module")
def config_dict(config_file, cluster_dict):
    """
    Load and return the host-level test configuration sub-dictionary.

    Behavior:
      - Opens the JSON file specified by config_file.
      - Extracts and returns the 'host' sub-dictionary (config values used by tests).

    Notes:
      - The top-level JSON is expected to include a 'host' key.
      - Keys whose names start with '_' (_example_*, _comment*) are documentation
        and are removed before placeholder checks and test comparisons.
      - Adjust if your configuration schema changes.
    """
    with open(config_file) as json_file:
        config_dict_t = json.load(json_file)
    config_dict = omit_doc_config_keys(config_dict_t['host'])

    # Resolve path placeholders like {user-id}, {home-mount-dir}, etc.
    config_dict = resolve_test_config_placeholders(config_dict, cluster_dict)
    log.info("%s", config_dict)
    return config_dict


@pytest.fixture(scope="module")
def lifecycle():
    """Wall-clock of each host check, bound as the deck lifecycle source."""
    return HealthLifecycle()


@pytest.fixture(scope="module")
def host_res_dict():
    """
    Module-scoped structured host-check results for the Run Deck status matrix.

    Each check merges its per-node verdict into this dict. The host_configs_cvs
    profile names this fixture in sources.results, so session binding captures
    it at module teardown.
    """
    return {}


def _capture_host_rundeck(host_res_dict, cluster_dict, group, records, version=None):
    """Best-effort: a reporting problem must not change the host-check pass/fail."""
    if host_res_dict is None:
        return
    try:
        meta = host_configs_rundeck.make_meta(cluster_dict, 'host_configs_cvs', version)
        host_configs_rundeck.record_group(host_res_dict, group, records, meta=meta)
    except Exception as exc:
        log.warning("Host configs '%s': could not capture Run Deck results: %s", group, exc)


def _fail_messages(messages):
    for message in messages:
        fail_test(message)


def _link_cmds_for_card(out_dict, card_no, field, records):
    '''One shell command per node, aligned with out_dict order.

    Nodes without this card's bus id run ``true`` and are failed on their own.
    Their empty output is not parsed as LnkSta.
    '''
    present, missing = host_configs_rundeck.partition_pcie_cards(out_dict, card_no, field)
    cmd_list = []
    for node in out_dict:
        if node in present:
            cmd_list.append(linux_utils.pcie_link_status_cmd(present[node]))
        else:
            cmd_list.append('true')
            message = f'PCIe bus map missing for card {card_no} on node {node}'
            if host_configs_rundeck.note_missing_link(records, node, message):
                fail_test(message)
    return cmd_list, present


def _record_stage(lifecycle, label, seconds):
    '''Record a stage time. A reporting problem must not change the verdict.'''
    if lifecycle is None:
        return
    try:
        lifecycle.record(label, seconds)
    except (AttributeError, TypeError, ValueError):
        return


# Main Test cases start from here ..


def test_check_os_release(orch, config_dict, host_res_dict, cluster_dict, lifecycle):
    """
    Validate that each node's OS release matches the expected version.

    This test:
      - Reads the expected OS version from config_dict['os_version'].
      - Executes 'cat /etc/os-release' on all nodes via phdl.
      - Fails the test if any node's /etc/os-release content does not contain
        the expected version string.
      - Extracts and reports the actual detected version (best-effort) on failure.
      - Calls update_test_result() at the end to report pass/fail.

    Args:
        phdl: Remote execution handle. Expected to provide exec(cmd: str) -> Dict[node, str].
        config_dict: Configuration dict containing 'os_version' (string to search for).

    Notes:
        - The regex used to extract actual version assumes a line like VERSION="..."
          and may need adjustment for distro-specific variations.
        - globals.error_list is reset at test start; fail_test() should append errors.
    """
    globals.error_list = []  # Reset error accumulator before running this test
    log.info('Testcase check OS Version')
    os_version = config_dict['os_version']  # Expected version substring/pattern
    with timed_stage(lifecycle, host_configs_rundeck.OS_RELEASE):
        out_dict = orch.all.exec('cat /etc/os-release')
    records, messages = host_configs_rundeck.eval_os_release(out_dict, os_version)
    _fail_messages(messages)
    _capture_host_rundeck(host_res_dict, cluster_dict, host_configs_rundeck.OS_RELEASE, records)
    update_test_result()


def test_check_kernel_version(orch, config_dict, host_res_dict, cluster_dict, lifecycle):
    """
    Validate that each node's kernel version matches the expected version.

    This test:
      - Reads the expected kernel version from config_dict['kernel_version'].
      - Executes 'uname -a' on all nodes via phdl.
      - Fails the test if the output does not include the expected kernel version.
      - Extracts and reports the actual detected kernel version (best-effort) on failure.
      - Calls update_test_result() at the end to report pass/fail.

    Args:
        phdl: Remote execution handle. Expected to provide exec(cmd: str) -> Dict[node, str].
        config_dict: Configuration dict containing 'kernel_version' (string to search for).

    Notes:
        - The extraction regex targets versions ending with 'generic' (Ubuntu-style).
          Adjust for other kernel package naming conventions if needed.
        - globals.error_list is reset at test start; fail_test() should append errors.
    """

    globals.error_list = []
    log.info('Testcase check Kernel Version')
    kernel_version = config_dict['kernel_version']
    with timed_stage(lifecycle, host_configs_rundeck.KERNEL_VERSION):
        out_dict = orch.all.exec('uname -a')
    records, messages = host_configs_rundeck.eval_kernel_version(out_dict, kernel_version)
    _fail_messages(messages)
    _capture_host_rundeck(host_res_dict, cluster_dict, host_configs_rundeck.KERNEL_VERSION, records)
    update_test_result()


def test_check_bios_version(orch, config_dict, host_res_dict, cluster_dict, lifecycle):
    """
    Verify that each node's BIOS/firmware version matches the expected value.

    This test:
      - Reads the expected BIOS version from config_dict['bios_version'].
      - Reads /sys/class/dmi/id/bios_version on all nodes via orch.all.
        A missing or unreadable file is CVS_CMD_DENIED, not an empty version.
      - Fails the test for any node whose output does not contain the expected version.
      - Attempts to extract and report the actual BIOS version when a mismatch is found.
      - Calls update_test_result() at the end to record pass/fail.

    Args:
        phdl: Remote execution handle with exec(cmd: str) -> Dict[node, str].
        config_dict: Configuration containing:
            - 'bios_version': Expected BIOS/firmware version string (substring/pattern).

    Notes:
        - globals.error_list is reset at test start; fail_test() should record failures there.
    """
    globals.error_list = []
    log.info('Testcase check BIOS Version')
    bios_version = config_dict['bios_version']
    with timed_stage(lifecycle, host_configs_rundeck.BIOS_VERSION):
        out_dict = orch.all.exec(linux_utils._read_or_denied('cat /sys/class/dmi/id/bios_version'))
    records, messages = host_configs_rundeck.eval_bios_version(out_dict, bios_version)
    _fail_messages(messages)
    _capture_host_rundeck(host_res_dict, cluster_dict, host_configs_rundeck.BIOS_VERSION, records)
    update_test_result()


def test_check_rocm_version(orch, config_dict, host_res_dict, cluster_dict, lifecycle):
    """
    Verify that each node's ROCm version matches the expected value.

    This test:
      - Reads the expected ROCm version from config_dict['rocm_version'].
      - Executes 'amd-smi version' on all nodes via phdl.
      - Fails the test for any node whose output does not contain the expected version.
      - Attempts to extract and report the actual ROCm version from the tool output.
      - Calls update_test_result() at the end to record pass/fail.

    Args:
        phdl: Remote execution handle with exec(cmd: str) -> Dict[node, str].
        config_dict: Configuration containing:
            - 'rocm_version': Expected ROCm version string (substring/pattern).

    Notes:
        - The extraction regex specifically looks for a line like 'ROCm version: X.Y.Z'.
          If amd-smi?s format differs across versions, the regex may require adjustment.
        - globals.error_list is reset at test start; fail_test() should record failures there.
    """

    globals.error_list = []
    log.info('Testcase check rocm version')
    rocm_version = config_dict['rocm_version']
    with timed_stage(lifecycle, host_configs_rundeck.ROCM_VERSION):
        out_dict = orch.all.exec('amd-smi version')
    records, messages, detected = host_configs_rundeck.eval_rocm_version(out_dict, rocm_version)
    _fail_messages(messages)
    _capture_host_rundeck(host_res_dict, cluster_dict, host_configs_rundeck.ROCM_VERSION, records, version=detected)
    update_test_result()


def test_check_gpu_fw_version(orch, config_dict, host_res_dict, cluster_dict, lifecycle):
    """
    Validate GPU firmware versions on each node against expected versions.

    This test:
      - Reads expected firmware versions from config_dict['fw_dict'] as a mapping of
        {<fw_id>: <expected_version>}.
      - Uses get_amd_smi_fw_dict(orch.all, use_sudo=False) to collect per-node GPU firmware data with the
        following assumed structure:
          {
            "<node>": [
              {
                "gpu": "<gpu_index_or_id>",
                "fw_list": [
                  {"fw_id": "<firmware_key>", "fw_version": "<version_str>"},
                  ...
                ]
              },
              ...
            ]
          }
      - Compares each reported firmware version with the expected version for the matching fw_id.
      - Calls fail_test() if any mismatch is detected, then update_test_result() to record status.

    Args:
        phdl: Remote execution/transport handle used by get_amd_smi_fw_dict.
        config_dict: Configuration dict containing:
            - fw_dict (dict): Expected firmware versions keyed by firmware identifier.

    Notes:
        - globals.error_list is reset at test start; fail_test() should append errors there.
        - Assumes fw_id keys in fw_list appear in config_dict['fw_dict'].
    """

    globals.error_list = []
    log.info('Testcase check GPU Firmware versions')
    fw_dict = config_dict['fw_dict']
    with timed_stage(lifecycle, host_configs_rundeck.GPU_FW):
        out_dict = get_amd_smi_fw_dict(orch.all, use_sudo=False)
    records, messages = host_configs_rundeck.eval_firmware(out_dict, fw_dict)
    _fail_messages(messages)
    _capture_host_rundeck(host_res_dict, cluster_dict, host_configs_rundeck.GPU_FW, records)
    update_test_result()


def _resolve_tool(var, tool, fallbacks):
    '''Resolve ``tool`` to an absolute path in ``var``, trying ``fallbacks`` in order.

    A non-login SSH PATH may omit a tool's directory (for example ``modinfo`` in
    /usr/sbin), so the path is captured from ``command -v`` (which prints the resolved
    location, not the tool's output) and each known install path in ``fallbacks`` is
    probed with ``-x`` when that misses. This runs only after the module-presence gate,
    so an unresolved tool on a loaded-module node is a read failure
    (``CVS_IFOE_READER_MISSING``), not the absent-module sentinel.
    '''
    candidates = ' '.join(fallbacks)
    return (
        f'{var}="$(command -v {tool} 2>/dev/null)"; '
        f'[ -n "${var}" ] || for _cvs_c in {candidates}; do '
        f'[ -x "$_cvs_c" ] && {{ {var}="$_cvs_c"; break; }}; done; '
        f'case "${var}" in /*) ;; *) echo CVS_IFOE_READER_MISSING; exit 0 ;; esac; '
    )


# The ifoe kernel module loaded is the single "IFoE present on this node" signal for
# both checks. When it is absent the node is not an IFoE compute tray, so the outer
# branch emits CVS_IFOE_ABSENT and the evals record NA. When it is loaded, the shared
# build_afmctl_command resolves afmctl around sudo's secure_path (the same mechanism
# ibperf uses for AFM discovery) and reads ``show device --json``. The denied_marker
# checks the actual afmctl read, so a refused sudo for afmctl itself emits
# CVS_CMD_DENIED (recorded as a denial); an unresolved binary emits
# CVS_IFOE_READER_MISSING, so the check fails as unreadable rather than recording NA.
_IFOE_FW_CMD = (
    'if [ -d /sys/module/ifoe ]; then '
    + build_afmctl_command(
        'show device --json',
        'afmctl',
        fallbacks=('/usr/sbin/afmctl', '/opt/amd/afm/bin/afmctl'),
        denied_marker='CVS_CMD_DENIED',
        missing_marker=host_configs_rundeck.CVS_IFOE_READER_MISSING,
    )
    + '; else echo CVS_IFOE_ABSENT; fi'
)
# modinfo reports the on-disk .ko metadata whether or not the module is loaded, so
# gate on the loaded state first. A loaded module with no version line yields empty
# output (a recorded "could not be read"), not NA. modinfo lives in /usr/sbin, which
# a non-login ssh PATH may omit, so resolve its absolute path the same way.
_IFOE_KMOD_CMD = (
    'if [ -d /sys/module/ifoe ]; then '
    + _resolve_tool('_mi', 'modinfo', ['/usr/sbin/modinfo', '/sbin/modinfo'])
    + '"$_mi" ifoe 2>/dev/null | grep -E \'^(version|srcversion):\' || true; '
    'else echo CVS_IFOE_ABSENT; fi'
)


def test_check_ifoe_sw_details(orch, config_dict, host_res_dict, cluster_dict, lifecycle):
    """
    Report and validate the host IFoE software details on each node.

    Collects two per-node attributes, each recorded as its own Run Deck row:
      - IFoE/AFM device firmware version from ``afmctl show device --json``.
      - ``ifoe`` kernel module version from ``modinfo ifoe``.

    Validation is hybrid for both: when the matching config key
    (``ifoe_fw_version`` / ``ifoe_kmod_version``) is set the detected version must
    equal it, otherwise the detected version is recorded and passes only when it is
    a well-formed version string. A node without IFoE (``/sys/module/ifoe`` absent)
    reports NA and does not fail. Both rows are captured before the single pass/fail
    verdict, so one attribute failing still records the other.
    """
    globals.error_list = []
    log.info('Testcase check IFoE software details (firmware, kmod version)')

    with timed_stage(lifecycle, host_configs_rundeck.IFOE_FW):
        fw_out = orch.all.exec(_IFOE_FW_CMD)
    fw_records, fw_messages = host_configs_rundeck.eval_ifoe_firmware(fw_out, config_dict.get('ifoe_fw_version'))
    _capture_host_rundeck(host_res_dict, cluster_dict, host_configs_rundeck.IFOE_FW, fw_records)

    with timed_stage(lifecycle, host_configs_rundeck.IFOE_KMOD):
        kmod_out = orch.all.exec(_IFOE_KMOD_CMD)
    kmod_records, kmod_messages = host_configs_rundeck.eval_ifoe_kmod(kmod_out, config_dict.get('ifoe_kmod_version'))
    _capture_host_rundeck(host_res_dict, cluster_dict, host_configs_rundeck.IFOE_KMOD, kmod_records)

    _fail_messages(fw_messages)
    _fail_messages(kmod_messages)
    update_test_result()


def test_check_pci_realloc(orch, config_dict, host_res_dict, cluster_dict, lifecycle):
    """
    Verify that the kernel command line contains the expected PCI realloc flag.

    This test:
      - Reads the desired PCI realloc setting from config_dict['pci_realloc'] (e.g., 'off' or 'on').
      - Executes 'cat /proc/cmdline' on all nodes via phdl.
      - Ensures 'pci=realloc=<value>' is present; fails if not found.
      - Calls update_test_result() to record pass/fail.

    Args:
        phdl: Remote execution handle capable of exec(cmd: str) -> Dict[node, str].
        config_dict: Configuration dict containing:
            - pci_realloc (str): Expected realloc value (e.g., "off", "on").

    Notes:
        - globals.error_list is reset at test start; fail_test() should record any failures.
    """
    globals.error_list = []
    log.info('Testcase check pci realloc')
    pci_realloc = config_dict['pci_realloc']
    with timed_stage(lifecycle, host_configs_rundeck.PCI_REALLOC):
        out_dict = orch.all.exec('cat /proc/cmdline')
    records, messages = host_configs_rundeck.eval_pci_realloc(out_dict, pci_realloc)
    _fail_messages(messages)
    _capture_host_rundeck(host_res_dict, cluster_dict, host_configs_rundeck.PCI_REALLOC, records)
    update_test_result()


def test_check_iommu_pt(orch, config_dict, host_res_dict, cluster_dict, lifecycle):
    """
    Verify that IOMMU is configured in pass-through mode (iommu=pt) on all nodes.

    This test:
      - Executes 'cat /proc/cmdline' on all nodes via phdl.
      - Ensures 'iommu=pt' is present on the kernel command line; fails if not found.
      - Calls update_test_result() to record pass/fail.

    Args:
        phdl: Remote execution handle capable of exec(cmd: str) -> Dict[node, str].
        config_dict: Unused in this test (kept for consistent test function signature).

    Notes:
        - globals.error_list is reset at test start; fail_test() should record failures.
    """

    globals.error_list = []
    log.info('Testcase check IOMMU PT')
    with timed_stage(lifecycle, host_configs_rundeck.IOMMU_PT):
        out_dict = orch.all.exec('cat /proc/cmdline')
    records, messages = host_configs_rundeck.eval_iommu_pt(out_dict)
    _fail_messages(messages)
    _capture_host_rundeck(host_res_dict, cluster_dict, host_configs_rundeck.IOMMU_PT, records)
    update_test_result()


def test_check_numa_balancing(orch, config_dict, host_res_dict, cluster_dict, lifecycle):
    """
    Verify that automatic NUMA balancing is disabled across all nodes.

    This test:
      - Reads /proc/sys/kernel/numa_balancing on each node via orch.all.
      - Prints it as 'kernel.numa_balancing = <value>' so the existing '=0' / '= 0' check applies.
      - Records a failure if any node does not report a disabled state.
      - Calls update_test_result() at the end to record pass/fail.

    Args:
        phdl: Remote execution handle. Expected to provide exec(cmd: str) -> Dict[node, str].
        config_dict: Included for consistency with other tests (not used here).

    Notes:
        - globals.error_list is reset at test start; fail_test() should append errors.
        - /usr/sbin/sysctl is not on the agent PATH once sudo (and its secure_path) is gone.
    """
    globals.error_list = []
    log.info('Testcase check NUMA balancing')
    with timed_stage(lifecycle, host_configs_rundeck.NUMA_BALANCING):
        out_dict = orch.all.exec("printf 'kernel.numa_balancing = %s\\n' \"$(cat /proc/sys/kernel/numa_balancing)\"")
    records, messages = host_configs_rundeck.eval_numa_balancing(out_dict)
    _fail_messages(messages)
    _capture_host_rundeck(host_res_dict, cluster_dict, host_configs_rundeck.NUMA_BALANCING, records)
    update_test_result()


def test_check_online_memory(orch, config_dict, host_res_dict, cluster_dict, lifecycle):
    """
    Validate that the total online memory matches the expected value on each node.

    This test:
      - Reads the expected value from config_dict['online_memory'] (e.g., "512G").
      - Runs 'lsmem' on each node via phdl and searches for the "Total online memory" line.
      - Compares the actual reported value to the expected; fails if there is a mismatch.
      - Calls update_test_result() at the end to record pass/fail.

    Args:
        phdl: Remote execution handle. Expected to provide exec(cmd: str) -> Dict[node, str].
        config_dict: Must include:
            - 'online_memory' (str): Expected memory string as reported by lsmem (units included).

    Notes:
        - globals.error_list is reset at test start; fail_test() should append errors.
        - The regex extracts "Total online memory: <value>" as a single token; ensure units match
          (e.g., MB/GB/GiB) with what lsmem reports on your systems.
    """
    globals.error_list = []
    log.info('Testcase check online memory')
    online_mem = config_dict['online_memory']
    with timed_stage(lifecycle, host_configs_rundeck.ONLINE_MEMORY):
        out_dict = orch.all.exec('lsmem')
    records, messages = host_configs_rundeck.eval_online_memory(out_dict, online_mem)
    _fail_messages(messages)
    _capture_host_rundeck(host_res_dict, cluster_dict, host_configs_rundeck.ONLINE_MEMORY, records)
    update_test_result()


def test_check_pci_accelerators(orch, config_dict, host_res_dict, cluster_dict, lifecycle):
    """
    Confirm that the expected number of GPUs (accelerators) are enumerated on PCIe.

    This test:
      - Reads the expected GPU count from config_dict['gpu_count'].
      - Executes 'lspci | grep "accelerators" --color=never' on each node via phdl.
      - Counts the number of lines matching 'accelerators: Advanced' and compares to expected.
      - Calls update_test_result() at the end to record pass/fail.

    Args:
        phdl: Remote execution handle. Expected to provide exec(cmd: str) -> Dict[node, str].
        config_dict: Must include:
            - 'gpu_count' (int or str): Expected number of accelerators reported by lspci.

    Notes:
        - globals.error_list is reset at test start; fail_test() should append errors.
        - The pattern 'accelerators: Advanced' is vendor/driver specific; adjust the regex if
          your platform reports accelerators differently in lspci output.
    """

    globals.error_list = []
    log.info('Testcase check online GPUs in pcie')
    gpu_count = config_dict['gpu_count']
    with timed_stage(lifecycle, host_configs_rundeck.PCI_ACCELERATORS):
        out_dict = orch.all.exec('lspci | grep "accelerators" --color=never')
    records, messages = host_configs_rundeck.eval_pci_accelerators(out_dict, gpu_count)
    _fail_messages(messages)
    _capture_host_rundeck(host_res_dict, cluster_dict, host_configs_rundeck.PCI_ACCELERATORS, records)
    update_test_result()


def test_check_gpu_pcie_speed_width(orch, config_dict, host_res_dict, cluster_dict, lifecycle):
    """
    Verify PCIe link speed and width for each GPU on all nodes.

    This test:
      - Reads expected PCIe speed and width from config_dict:
          - gpu_pcie_speed (e.g., "32" for 32 GT/s)
          - gpu_pcie_width (e.g., "16" for x16)
      - Uses get_gpu_pcie_bus_dict(orch.all, use_sudo=False) to collect GPU PCI bus IDs per node.
      - Assumes a homogeneous cluster (same set/order of GPUs on every node) and
        builds a command list per card index to run in parallel across nodes.
        Link speed and width come from sysfs current_link_speed/current_link_width,
        printed as an LnkSta line, because unprivileged lspci -vvv hides LnkSta.
      - Checks each node's LnkSta line for:
          - Speed <gpu_pcie_speed>GT
          - Width x<gpu_pcie_width>
          - Not in a downgrade state
      - Calls update_test_result() at the end to record pass/fail.

    Args:
      phdl: Remote execution handle; must provide:
            - exec_cmd_list(list[str]) -> dict[node, str]
      config_dict: Must include:
            - 'gpu_pcie_speed': expected GT/s as string (e.g., "32")
            - 'gpu_pcie_width': expected width as string (e.g., "16")

    Notes:
      - globals.error_list is reset at test start; fail_test() should accumulate failures.
      - Assumes get_gpu_pcie_bus_dict returns:
          { node: { card_index: {"PCI Bus": "<domain:bus:slot.func>"} } }
      - The variable bus_no is taken from the earlier loop; in failure messages it may
        not correspond to the specific p_node when iterating pci_dict (kept as-is).
    """

    globals.error_list = []
    log.info('Testcase check online GPUs in pcie')
    gpu_pcie_speed = config_dict['gpu_pcie_speed']
    gpu_pcie_width = config_dict['gpu_pcie_width']
    records = {}

    # We are making an assumption that it is a homogenous cluster
    # and all nodes have same PCI Bus number
    with timed_stage(lifecycle, host_configs_rundeck.GPU_PCIE):
        out_dict = get_gpu_pcie_bus_dict(orch.all, use_sudo=False)
        card_list = host_configs_rundeck.pcie_card_list(out_dict)
        if not card_list:
            message = 'No GPU PCIe bus ids reported by any node (rocm-smi/amd-smi missing or returned no GPUs)'
            fail_test(message)
            records = host_configs_rundeck.config_error_records(orch.hosts, 'gpu_pcie_bus', message)
        for card_no in card_list:
            cmd_list, present = _link_cmds_for_card(out_dict, card_no, 'PCI Bus', records)
            pci_dict = orch.all.exec_cmd_list(cmd_list)
            pci_dict = {node: pci_dict[node] for node in present}
            _fail_messages(
                host_configs_rundeck.absorb_gpu_pcie(
                    records, pci_dict, out_dict, card_no, gpu_pcie_speed, gpu_pcie_width
                )
            )
    _capture_host_rundeck(host_res_dict, cluster_dict, host_configs_rundeck.GPU_PCIE, records)
    update_test_result()


def test_check_be_nic_pcie_speed_width(orch, config_dict, host_res_dict, cluster_dict, lifecycle):
    """
    Verify PCIe link speed and width for each Backend NIC on all nodes.

    Reads 'nic_pcie_speed' and 'nic_pcie_width' from config_dict.
    Uses get_gpu_nic_mapping_dict(orch.all, use_sudo=False, active_only=False) to get NIC BDF per card per node.
    Reads each NIC's sysfs link speed and width and prints an LnkSta line.
    Checks Speed, Width, and absence of 'downgrade' in the output.
    """
    globals.error_list = []
    log.info('Testcase check backend NIC PCIe speed and width')

    # if nic on the Scale Out network is connected via UAlink (example, MI450) insteaad
    # of PCIe then skip this test
    if 'nic_pcie_speed' not in config_dict or 'nic_pcie_width' not in config_dict:
        log.info('nic_pcie_speed or nic_pcie_width not in config_dict, skipping test')
        return

    nic_pcie_speed = config_dict['nic_pcie_speed']
    nic_pcie_width = config_dict['nic_pcie_width']
    records = {}

    with timed_stage(lifecycle, host_configs_rundeck.NIC_PCIE):
        # A NIC's PCIe link is up whether or not its network link is.
        out_dict = linux_utils.get_gpu_nic_mapping_dict(orch.all, use_sudo=False, active_only=False)
        for card_no in host_configs_rundeck.pcie_card_list(out_dict):
            cmd_list, present = _link_cmds_for_card(out_dict, card_no, 'nic_bdf', records)
            pci_dict = orch.all.exec_cmd_list(cmd_list)
            pci_dict = {node: pci_dict[node] for node in present}
            _fail_messages(
                host_configs_rundeck.absorb_nic_pcie(
                    records, pci_dict, out_dict, card_no, nic_pcie_speed, nic_pcie_width
                )
            )
    _capture_host_rundeck(host_res_dict, cluster_dict, host_configs_rundeck.NIC_PCIE, records)
    update_test_result()


def test_check_be_nic_link_speed(orch, config_dict, host_res_dict, cluster_dict, lifecycle):
    """
    Verify the network link speed of every backend NIC on all nodes.

    Enforce backend_nic_count per node and nic_link_speed (Mb/s, default 400000).
    Auto-detection excludes default-route and SSH netdevs. Read each remaining
    interface's sysfs speed and fail if unreadable, down, or unexpected.
    """
    globals.error_list = []
    log.info('Testcase check backend NIC link speed')
    configured = config_dict.get('nic_link_interfaces')
    configured = [configured] if isinstance(configured, str) else configured
    configured = list(dict.fromkeys(configured or []))
    field = 'nic_link_speed'
    try:
        expected = host_configs_rundeck.parse_nic_link_speed_setting(config_dict.get('nic_link_speed'))
        field = 'backend_nic_count'
        expected_count = host_configs_rundeck.resolve_backend_nic_count(config_dict.get(field), configured)
    except ValueError as exc:
        fail_test(str(exc))
        records = host_configs_rundeck.config_error_records(orch.hosts, field, str(exc))
        _capture_host_rundeck(host_res_dict, cluster_dict, host_configs_rundeck.NIC_LINK, records)
        update_test_result()
        return

    with timed_stage(lifecycle, host_configs_rundeck.NIC_LINK):
        if configured:
            out_dict = orch.all.exec(host_configs_rundeck.nic_link_speed_cmd(configured))
            nics_by_node = {node: list(configured) for node in orch.hosts}
        else:
            log.info('nic_link_interfaces not set, auto-detecting backend NICs')
            nics_by_node = linux_utils.get_backend_nic_dict(orch.all, exclude_management=True)
            for node in orch.hosts:
                nics_by_node.setdefault(node, [])
            union = [nic for nics in nics_by_node.values() for nic in nics]
            out_dict = orch.all.exec(host_configs_rundeck.nic_link_speed_cmd(union))
    records, messages = host_configs_rundeck.eval_nic_link_speed(out_dict, nics_by_node, expected, expected_count)
    _fail_messages(messages)
    _capture_host_rundeck(host_res_dict, cluster_dict, host_configs_rundeck.NIC_LINK, records)
    update_test_result()


def test_check_pci_acs(orch, config_dict, host_res_dict, cluster_dict, lifecycle):
    """
    Verify PCIe ACS is disabled on all nodes.

    This test:
      - Runs 'sudo -n lspci -vv | grep ACSCtl | grep SrcValid+' on each node.
      - If 'ACSCtl:' appears in output, flags a failure (indicates ACS is enabled).
      - Calls update_test_result() to record pass/fail.

    Args:
      phdl: Remote execution handle with exec(cmd: str) -> dict[node, str].
      config_dict: Unused; kept for consistent test signature.

    Notes:
      - globals.error_list is reset at test start; fail_test() records failures.
      - Command pipeline assumes lspci is present and accessible with required privileges.
    """

    globals.error_list = []
    with timed_stage(lifecycle, host_configs_rundeck.PCI_ACS):
        out_dict = orch.all.exec(
            linux_utils._sudo_n_or_denied('sudo -n lspci -vv', "grep ACSCtl | grep SrcValid+ --color=never")
        )
    records, messages = host_configs_rundeck.eval_pci_acs(out_dict)
    _fail_messages(messages)
    _capture_host_rundeck(host_res_dict, cluster_dict, host_configs_rundeck.PCI_ACS, records)
    update_test_result()


def test_check_dmesg_driver_errors(orch, config_dict, host_res_dict, cluster_dict, lifecycle):
    """
    Check dmesg for AMDGPU driver errors and reset/hang lines on each node.

    dmesg is parsed with node-scraper. Healthy zero-valued status fields
    (WALKER_ERROR: 0x0, MAPPING_ERROR: 0x0) and hypervisor ``[Firmware Bug]:``
    warnings are not failures.

    Args:
      phdl: Remote execution handle with exec(cmd: str) -> dict[node, str].
      config_dict: Unused; kept for consistent test signature.

    Notes:
      - globals.error_list is reset at test start; fail_test() accumulates failures.
      - dmesg content depends on the kernel ring buffer.
    """

    globals.error_list = []
    # One dmesg read feeds both checks. Split that shared time evenly so
    # neither stage clock owns the whole command.
    started = time.perf_counter()
    out_dict = orch.all.exec(
        linux_utils._sudo_n_or_denied(
            'sudo -n /usr/bin/dmesg --time-format iso -x',
            "egrep -v 'ALLOWED|DENIED' --color=never",
        ),
        print_console=False,
    )
    denied_nodes = [node for node, output in out_dict.items() if 'CVS_CMD_DENIED' in str(output)]
    readable = {node: output for node, output in out_dict.items() if node not in denied_nodes}
    events_by_node = parse_dmesg_nodes(readable)
    driver_records, driver_messages, reset_records, reset_messages = host_configs_rundeck.eval_dmesg_node_events(
        events_by_node, denied_nodes=denied_nodes
    )
    each_stage = (time.perf_counter() - started) / 2.0
    _record_stage(lifecycle, host_configs_rundeck.DMESG_DRIVER, each_stage)
    _fail_messages(driver_messages)
    _capture_host_rundeck(host_res_dict, cluster_dict, host_configs_rundeck.DMESG_DRIVER, driver_records)
    update_test_result()
    _record_stage(lifecycle, host_configs_rundeck.DMESG_RESET, each_stage)
    _fail_messages(reset_messages)
    _capture_host_rundeck(host_res_dict, cluster_dict, host_configs_rundeck.DMESG_RESET, reset_records)
    update_test_result()


def _inventory_export_dir():
    """Directory for this run's inventory JSON, or None when the run layout cannot be resolved."""
    from cvs.core.run_layout import RunLayout

    try:
        run_dir = RunLayout.get().run_dir
    except RuntimeError as exc:
        log.warning('Host inventory JSON will not be written: %s', exc)
        return None
    return str(run_dir / f'host_inventory_{time.strftime("%Y%m%d_%H%M%S")}')


def _report_host_readiness(check, results):
    """Log one line per finding, then the node count. Return the nodes that failed."""
    for node, result in sorted(results.items()):
        for error in result['errors']:
            log.error('Node %s %s: %s', node, check.label, error)
        for warning in result['warnings']:
            log.warning('Node %s %s: %s', node, check.label, warning)
    passed, total, warned = host_readiness_base.count_summary(results)
    suffix = f' ({warned} with warnings)' if warned else ''
    log.info('%s results: %d/%d nodes pass%s', check.label, passed, total, suffix)
    return sorted(node for node, result in results.items() if result['status'] == host_readiness_base.STATUS_FAIL)


def _run_host_readiness(check_id, orch, config_dict, host_res_dict, cluster_dict, lifecycle):
    """Run one host readiness check and record its per-node results.

    A missing or disabled section skips the test. A malformed section fails only this test.
    A node that fails never stops the other nodes or the other checks.
    """
    globals.error_list = []
    section = host_readiness_checks.section_of(check_id)
    nodes = [str(host) for host in orch.hosts]
    log.info('Testcase %s', check_id)
    unknown = host_readiness_base.unknown_sections(config_dict)
    if unknown:
        log.warning('host_readiness has unknown section(s) that are ignored: %s', ', '.join(unknown))
    try:
        settings, skip_reason = host_readiness_base.section_settings(config_dict, section)
    except ValueError as exc:
        message = str(exc)
        _capture_host_rundeck(
            host_res_dict, cluster_dict, check_id, host_configs_rundeck.config_error_records(nodes, check_id, message)
        )
        fail_test(message)
        update_test_result()
        return
    if settings is None:
        _capture_host_rundeck(
            host_res_dict, cluster_dict, check_id, host_configs_rundeck.skip_records(nodes, skip_reason)
        )
        pytest.skip(skip_reason)

    export_dir = _inventory_export_dir() if check_id == host_configs_rundeck.HOST_INVENTORY else None
    check = host_readiness_checks.build_check(check_id, orch, settings, config_dict, export_dir)
    with timed_stage(lifecycle, check_id):
        results = check.run()
    failed = _report_host_readiness(check, results)
    note = export_dir if getattr(check, 'exported', False) else ''
    _capture_host_rundeck(
        host_res_dict, cluster_dict, check_id, host_configs_rundeck.eval_host_readiness(check_id, results, note)
    )
    if not results:
        fail_test(f'{check.label}: no node returned output')
    elif failed:
        fail_test(f'Check failed on {len(failed)} node(s): {", ".join(failed)}')
    update_test_result()


def test_gpu_idle_state(orch, config_dict, host_res_dict, cluster_dict, lifecycle):
    """
    Verify every GPU is idle before a qualification workload starts.

    Reads ``amd-smi`` samples and the GPU process list. It starts no workload. GFX, memory
    and VRAM use the lowest sample, temperature the highest, and any GPU process outside
    ``allowed_procs`` fails the node. Configured by ``host_readiness.idle_state``.
    """
    _run_host_readiness(host_configs_rundeck.GPU_IDLE_STATE, orch, config_dict, host_res_dict, cluster_dict, lifecycle)


def test_host_kernel_params(orch, config_dict, host_res_dict, cluster_dict, lifecycle):
    """
    Verify the kernel command line carries the required parameters on every node.

    Match is per parameter. Required and forbidden tokens come from ``host_readiness.kernel_params``,
    and each node is also compared with its peers (``drift``).
    """
    _run_host_readiness(
        host_configs_rundeck.HOST_KERNEL_PARAMS, orch, config_dict, host_res_dict, cluster_dict, lifecycle
    )


def test_host_os_tuning(orch, config_dict, host_res_dict, cluster_dict, lifecycle):
    """
    Verify deep CPU idle states are disabled, and optionally the governor and C-state limits.

    Configured by ``host_readiness.os_tuning``. Each node is also compared with its peers (``drift``).
    """
    _run_host_readiness(host_configs_rundeck.HOST_OS_TUNING, orch, config_dict, host_res_dict, cluster_dict, lifecycle)


def test_host_persistent_env(orch, config_dict, host_res_dict, cluster_dict, lifecycle):
    """
    Verify the required environment variables are set persistently on every node.

    Source files are parsed, never sourced. ``check_session`` also compares the value a remote
    command sees, and is skipped under SPUR and Slurm. Configured by ``host_readiness.env``.
    """
    _run_host_readiness(
        host_configs_rundeck.HOST_PERSISTENT_ENV, orch, config_dict, host_res_dict, cluster_dict, lifecycle
    )


def test_host_inventory(orch, config_dict, host_res_dict, cluster_dict, lifecycle):
    """
    Collect each node's hardware inventory and compare it with its SKU profile and its peers.

    Writes the inventory JSON under the run directory. Configured by ``host_readiness.inventory``.
    """
    _run_host_readiness(host_configs_rundeck.HOST_INVENTORY, orch, config_dict, host_res_dict, cluster_dict, lifecycle)


def test_host_platform_extras(orch, config_dict, host_res_dict, cluster_dict, lifecycle):
    """
    Verify Large BAR, AtomicOps, login limits and RDMA modules, and optionally ROCm library dependencies.

    Each part is switchable in ``host_readiness.platform_extras``.
    """
    _run_host_readiness(
        host_configs_rundeck.HOST_PLATFORM_EXTRAS, orch, config_dict, host_res_dict, cluster_dict, lifecycle
    )
