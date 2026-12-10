'''
Copyright 2025 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent
publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.
'''

import json
import re
import shlex

import pytest
from packaging import version

from cvs.lib import globals, rvs_rundeck
from cvs.lib.report.health_lifecycle import HealthLifecycle, timed_stage
from cvs.lib.rvs_env import (
    RvsEnvError,
    align_conf_paths,
    build_rvs_ld_path,
    detect_rocm_major,
    detect_rocm_path,
    ld_library_path_assignment,
    resolve_rvs_bin_dir,
    verify_rvs_runtime,
)
from cvs.lib.utils_lib import *

log = globals.log

_RESOLVED_LD_KEY = 'resolved_ld_library_path'


def _payload_sudo_prefix(orch):
    """Sudo for a command passed to orch.exec().

    sudo_prefix() is host passwordless sudo. Container exec already applies
    that to `docker exec`, and the payload runs inside the container.
    """
    if getattr(orch, 'orchestrator_type', None) == 'container':
        return ''
    return orch.sudo_prefix()


# Importing additional cmd line args to script ..
@pytest.fixture(scope="module")
def cluster_file(pytestconfig):
    return pytestconfig.getoption("cluster_file")


@pytest.fixture(scope="module")
def config_file(pytestconfig):
    return pytestconfig.getoption("config_file")


# Importing the cluster and cofig files to script to access node, switch, test config params
@pytest.fixture(scope="module")
def cluster_dict(cluster_file):
    with open(cluster_file) as json_file:
        cluster_dict = json.load(json_file)

    # Resolve path placeholders like {user-id} in cluster config
    cluster_dict = resolve_cluster_config_placeholders(cluster_dict)

    log.info("%s", cluster_dict)
    return cluster_dict


@pytest.fixture(scope="module")
def config_dict(config_file, cluster_dict):
    config_dict = load_config_section(config_file, 'rvs')

    # Resolve path placeholders like {user-id}, {home-mount-dir}, etc.
    config_dict = resolve_test_config_placeholders(config_dict, cluster_dict)

    log.info("%s", config_dict)
    return config_dict


@pytest.fixture(scope="module")
def rvs_test_level(config_dict):
    """Get RVS test level from config file, default to 4 if not provided or invalid"""
    level = config_dict.get('rvs_test_level', 4)

    # Validate level is between 0 and 5
    # Level 0 is special: run all individual tests regardless of RVS version
    try:
        level_int = int(level)
        if 0 <= level_int <= 5:
            log.info(f'Using RVS test level from config file: {level_int}')
            return level_int
        else:
            log.warning(f'Invalid RVS test level in config: {level}. Using default level 4')
            return 4
    except (ValueError, TypeError):
        log.warning(f'Invalid RVS test level format in config: {level}. Using default level 4')
        return 4


@pytest.fixture(scope="module")
def lifecycle():
    """Wall-clock of each RVS command, bound as the deck lifecycle source."""
    return HealthLifecycle()


@pytest.fixture(scope="module")
def rvs_res_dict():
    """
    Module-scoped structured RVS results for the Run Deck status matrix.

    Each module test merges its per-node pass/fail into this dict. The rvs_cvs
    profile names this fixture in sources.results, so session binding captures
    it at module teardown.
    """
    return {}


def _rvs_ld_path(config_dict):
    """LD_LIBRARY_PATH prefix for rvs: the one resolved by ``rvs_runtime``, else the configured override."""
    return config_dict.get(_RESOLVED_LD_KEY) or config_dict.get('rocm_runtime_lib_path') or ''


@pytest.fixture(scope="module", autouse=True)
def rvs_runtime(orch, config_dict):
    """
    Locate rvs and the libraries it must load, once per module, before any test runs it.

    Finds the directory that holds ``rvs`` for the installed ROCm (the configured ``path``
    first), builds the matching LD_LIBRARY_PATH, and checks on every node that the binary
    resolves all its shared libraries. ``config_dict`` is updated so every command built from
    it uses the resolved directory and library path.
    """
    rocm_path = detect_rocm_path(orch, config_dict.get('rocm_path', ''))
    try:
        rocm_major = detect_rocm_major(orch, rocm_path)
        git_install_path = (config_dict.get('git_install_path') or '').rstrip('/')
        extra_dirs = [f'{git_install_path}/bin'] if git_install_path else []
        bin_dir = resolve_rvs_bin_dir(orch, config_dict.get('path'), rocm_path, rocm_major, extra_dirs)
        ld_path = build_rvs_ld_path(bin_dir, rocm_path, config_dict.get('rocm_runtime_lib_path') or '')
        verify_rvs_runtime(orch, bin_dir, ld_path)
    except RvsEnvError as exc:
        pytest.fail(f'RVS is not usable on the cluster: {exc}', pytrace=False)

    config_dict['path'] = bin_dir
    config_dict[_RESOLVED_LD_KEY] = ld_path
    align_conf_paths(orch, bin_dir, config_dict)
    log.info(f'RVS runtime: ROCm {rocm_major} at {rocm_path}, rvs in {bin_dir}, LD_LIBRARY_PATH={ld_path}')


@pytest.fixture(scope="module")
def rvs_version(orch, config_dict):
    """
    Detect RVS version from all nodes.
    Returns the minimum version across all nodes.
    """
    return get_rvs_version(orch, config_dict['path'], _rvs_ld_path(config_dict))


def get_rvs_version(orch, rvs_path, ld_path=None):
    """
    Get RVS version from all nodes.

    Args:
      orch: Orchestrator instance
      rvs_path: Path to RVS binary
      ld_path: Optional LD_LIBRARY_PATH prefix for tarball installs

    Returns:
      str: Minimum version across all nodes (e.g., "1.2.0", "1.3.0")
    """
    version_dict = {}

    out_dict = orch.exec(_build_rvs_cmd(rvs_path, '--version', ld_path=ld_path), timeout=30)

    for node, output in out_dict.items():
        output = output.strip()

        # Extract version - output is just the version number like "1.2.0" or "1.3.0"
        # First try to match version pattern (digits.digits.digits)
        version_match = re.search(r'(\d+\.\d+\.\d+)', output)

        if version_match:
            node_version = version_match.group(1)
            log.info(f'Node {node}: RVS version {node_version}')
            version_dict[node] = node_version
        else:
            log.warning(f'Node {node}: Could not detect RVS version from output: {output}')
            version_dict[node] = "0.0.0"

    # Return minimum version across all nodes
    if version_dict:
        min_version = min(version_dict.values(), key=lambda v: version.parse(v))
        log.info(f'Using minimum RVS version across all nodes: {min_version}')
        return min_version
    else:
        log.error('Could not determine RVS version from any node')
        return "0.0.0"


def pytest_collection_modifyitems(config, items):
    """
    Modify test collection based on RVS version and test level.

    Logic:
    - If rvs_test_level == 0: Run all individual tests, skip level_config
    - If RVS version < 1.3.0: Run all individual tests, skip level_config
    - If RVS version >= 1.3.0 and rvs_test_level != 0: Run only level_config, skip individual tests
    """
    # We need to get RVS version, but fixtures aren't available here yet
    # So we'll mark tests and handle skipping in the test functions themselves
    pass


def should_skip_level_test(rvs_version_str, rvs_test_level):
    """
    Determine if level_config test should be skipped.

    Args:
      rvs_version_str: RVS version string (e.g., "1.2.0")
      rvs_test_level: Test level (0-5)

    Returns:
      tuple: (should_skip, reason)
    """
    # Skip if level is 0 (user wants individual tests)
    if rvs_test_level == 0:
        return (True, "rvs_test_level=0: Running individual tests instead")

    # Skip if RVS version < 1.3.0
    if version.parse(rvs_version_str) < version.parse("1.3.0"):
        return (True, f"RVS version {rvs_version_str} < 1.3.0: LEVEL configs not supported")

    return (False, None)


def should_skip_individual_test(rvs_version_str, rvs_test_level):
    """
    Determine if individual tests should be skipped.

    Args:
      rvs_version_str: RVS version string (e.g., "1.2.0")
      rvs_test_level: Test level (0-5)

    Returns:
      tuple: (should_skip, reason)
    """
    # Don't skip if level is 0 (user explicitly wants individual tests)
    if rvs_test_level == 0:
        return (False, None)

    # Don't skip if RVS version < 1.3.0 (level test not available)
    if version.parse(rvs_version_str) < version.parse("1.3.0"):
        return (False, None)

    # Skip individual tests if RVS >= 1.3.0 and level != 0
    reason = (
        f"RVS version {rvs_version_str} >= 1.3.0: the combined LEVEL-{rvs_test_level} test "
        "(test_rvs_level_config) covers this module. Set rvs_test_level=0 to run individual module tests instead"
    )
    return (True, reason)


def get_gpu_device_name(orch):
    """
    Detect GPU device name from amd-smi JSON output to match with RVS config folders.

    Args:
      orch: Orchestrator instance

    Returns:
      dict: Dictionary of node -> device name (e.g., 'MI300X', 'MI308X', 'MI300XHF', etc.)
    """
    device_map = {}

    out_dict = orch.exec(f'{_payload_sudo_prefix(orch)}amd-smi static -a -g 0 --json', timeout=30)

    for node, output in out_dict.items():
        try:
            # Parse JSON output
            gpu_info = json.loads(output)

            # Extract market name from the first GPU
            if 'gpu_data' in gpu_info and len(gpu_info['gpu_data']) > 0:
                market_name = gpu_info['gpu_data'][0].get('asic', {}).get('market_name', '')

                if market_name:
                    # Remove "AMD Instinct " prefix and any spaces
                    device_name = market_name.replace('AMD Instinct ', '').replace(' ', '')

                    if device_name:
                        log.info(f'Node {node}: Detected GPU device from market_name: {market_name} -> {device_name}')
                        device_map[node] = device_name
                    else:
                        log.warning(f'Node {node}: Market name found but device name is empty after processing')
                        device_map[node] = None
                else:
                    log.warning(f'Node {node}: Market name not found in JSON output')
                    device_map[node] = None
            else:
                log.warning(f'Node {node}: No GPU data found in JSON output')
                device_map[node] = None

        except json.JSONDecodeError as e:
            log.error(f'Node {node}: Failed to parse JSON output from amd-smi: {e}')
            device_map[node] = None
        except Exception as e:
            log.error(f'Node {node}: Error processing amd-smi output: {e}')
            device_map[node] = None

    return device_map


def get_available_device_folders(orch, base_config_path):
    """
    Get list of available MI300 variant device-specific folders in RVS config directory.
    Only returns folders starting with 'MI3' (MI300 variants).

    Args:
      orch: Orchestrator instance
      base_config_path: Base path for RVS configurations

    Returns:
      dict: Dictionary of node -> list of available MI300 device folders
    """
    available_folders = {}

    out_dict = orch.exec(f'ls -d {shlex.quote(base_config_path)}/*/ 2>/dev/null', timeout=30)

    for node, output in out_dict.items():
        folders = []
        for line in output.split('\n'):
            if line.strip():
                # Extract folder name from path like '/opt/rocm/.../MI300X/'
                folder_match = re.search(r'/([^/]+)/$', line.strip())
                if folder_match:
                    folder_name = folder_match.group(1)
                    # Only add folders that start with 'MI3' (MI300 variants)
                    if folder_name.startswith('MI3'):
                        folders.append(folder_name)

        available_folders[node] = folders
        log.info(f'Node {node}: Available MI300 variant device folders: {folders}')

    return available_folders


def determine_rvs_config_path(orch, config_dict, config_file):
    """
    Determine the correct configuration file path for RVS tests.
    Dynamically detects GPU device and checks for device-specific config folders.

    Args:
      orch: Orchestrator instance
      config_dict: RVS configuration dictionary
      config_file: Name of the configuration file to look for

    Returns:
      str: Full path to the configuration file to use
      None: If config file is not found on any node
    """
    base_path = config_dict['config_path_default']
    default_path = f"{base_path}/{config_file}"

    # Step 1: Detect GPU device name on each node
    device_map = get_gpu_device_name(orch)

    # Step 2: Get available device-specific folders
    available_folders = get_available_device_folders(orch, base_path)

    # Step 3: Check for device-specific config on each node
    device_specific_exists = False
    default_exists = False
    chosen_path = None

    for node in device_map:
        device_name = device_map.get(node)
        node_folders = available_folders.get(node, [])

        if device_name and device_name in node_folders:
            # Device-specific folder exists, check if config file is present
            device_specific_path = f"{base_path}/{device_name}/{config_file}"

            out_dict = orch.exec(f'ls -l {shlex.quote(device_specific_path)}', timeout=30)
            if not re.search('No such file', out_dict[node], re.IGNORECASE):
                log.info(f'Node {node}: Device-specific config found: {device_specific_path}')
                device_specific_exists = True
                chosen_path = device_specific_path
            else:
                log.info(
                    f'Node {node}: Device-specific folder exists but config file not found: {device_specific_path}'
                )
        else:
            log.info(f'Node {node}: No device-specific folder match for device: {device_name}')

    # If device-specific config exists on any node, use it
    if device_specific_exists:
        log.info(f'Using device-specific config: {chosen_path}')
        return chosen_path

    # Step 4: Fall back to default config (no device subfolder)
    log.info('Falling back to default config path')
    out_dict = orch.exec(f'ls -l {shlex.quote(default_path)}', timeout=30)

    for node, output in out_dict.items():
        if not re.search('No such file', output, re.IGNORECASE):
            log.info(f'Node {node}: Default config found: {default_path}')
            default_exists = True
        else:
            log.error(f'Node {node}: Default config not found: {default_path}')

    # Use default path if it exists on any node
    if default_exists:
        log.info(f'Using default config: {default_path}')
        return default_path

    # If neither exists on any node, return None
    log.error(f'Configuration file {config_file} not found in either device-specific or default location on any node')
    return None


def _build_rvs_cmd(rvs_path, rvs_args, *, sudo_prefix='', ld_path=None):
    """
    Build a fully-formed RVS command string with PATH and, when given, LD_LIBRARY_PATH set.

    Why this helper exists:
      RVS binaries packaged under /opt/rocm/extras-N are built against the ROCm runtime
      of that major version, which can differ from the one /opt/rocm symlinks to.
      Prepending the matching ROCm lib directories to LD_LIBRARY_PATH makes the dynamic
      loader pick up the right libs (amd_smi, rocm_smi, hsa, libdrm shims) instead of the
      system ones, and putting the rvs directory on PATH lets rvs find its sibling tools.
      Privileged tests pass _payload_sudo_prefix() ('' inside a container, 'sudo -n ' on
      bare metal). sudo strips both variables, so they go through `env` when that prefix
      is set.

    Args:
      rvs_path: Directory containing the rvs binary (e.g. '/opt/rocm/extras-10/bin').
      rvs_args: Args to rvs (e.g. '-c /path/to.conf', '-r 4').
      sudo_prefix: From _payload_sudo_prefix(); empty when the command must not sudo.
      ld_path: Optional LD_LIBRARY_PATH prefix; falsy values mean "don't override".

    Returns:
      str: Shell command suitable for orch.exec(...).
    """
    bin_path = shlex.quote(f'{rvs_path}/rvs')
    env_assignments = []
    if ld_path:
        env_assignments.append(ld_library_path_assignment(ld_path))
    env_assignments.append(f'PATH={shlex.quote(rvs_path)}:"$PATH"')
    assignments = ' '.join(env_assignments)
    if sudo_prefix:
        return f'{sudo_prefix}env {assignments} {bin_path} {rvs_args}'
    return f'{assignments} {bin_path} {rvs_args}'


def parse_rvs_test_results(test_config, out_dict):
    """
    Generic parser for RVS test results that validates against expected patterns.

    Args:
      test_config: Test configuration dictionary containing name and fail_regex_pattern
      out_dict: Dictionary of node -> command output
    """
    test_name = test_config.get('name', 'unknown')
    fail_pattern = test_config.get('fail_regex_pattern', r'\[ERROR\s*\]')

    # Standard parsing for all tests
    for node, output in out_dict.items():
        if re.search(fail_pattern, output, re.IGNORECASE):
            fail_test(f'RVS {test_name} test failed on node {node}')
        else:
            log.info(f'RVS {test_name} test passed on node {node}')


def _capture_rvs_rundeck(rvs_res_dict, cluster_dict, group, out_dict, fail_patterns, version):
    """Best-effort: a reporting problem must not change the RVS pass/fail."""
    if rvs_res_dict is None:
        return
    try:
        meta = rvs_rundeck.make_meta(cluster_dict, version, "rvs_cvs")
        rvs_rundeck.record_outputs(rvs_res_dict, group, out_dict, fail_patterns, meta=meta)
    except Exception as exc:
        log.warning("RVS '%s': could not capture Run Deck results: %s", group, exc)


def execute_rvs_test(
    orch, config_dict, test_name, rvs_res_dict=None, cluster_dict=None, rvs_version=None, lifecycle=None
):
    """
    Generic function to execute any RVS test.

    Args:
      orch: Orchestrator instance
      config_dict: RVS configuration dictionary
      test_name: Name of the test to execute
    """
    globals.error_list = []

    # Get test configuration
    test_config = next((test for test in config_dict['tests'] if test['name'] == test_name), None)

    if not test_config:
        fail_test(f'Test configuration for {test_name} not found')
        update_test_result()
        return

    log.info(f'Testcase Run RVS {test_config.get("description", test_name)}')

    rvs_path = config_dict['path']
    config_file = test_config.get('config_file')
    timeout = test_config.get('timeout', 9000)

    # Determine config path
    config_path = determine_rvs_config_path(orch, config_dict, config_file)

    # TEMP-FIX start
    if test_name == 'gst_single':
        # Check if MI355X string is present in the config_path
        if config_path and ('MI355X' in config_path or 'MI350X' in config_path):
            # Copy and modify config file on remote nodes
            source_config = config_path
            temp_config = "/tmp/gst_single.conf"

            # Step 1 & 2: Copy config file to /tmp (overwrite if exists)
            copy_result = orch.exec(f'cp {shlex.quote(source_config)} {temp_config}', timeout=30)

            # Verify copy was successful
            for node, output in copy_result.items():
                if output.strip() and 'No such file' in output:
                    fail_test(f'Failed to copy GST config file on node {node}: {output}')

            # Step 4: Add compute_type parameter after specific action names using sed
            sed_commands = [
                f"sed -i '/^- name: gst-Tflops-8K-trig-fp64$/,/^- name:/{{ /^  data_type: fp64_r$/a\\\n  compute_type: fp64_r\n}}' {temp_config}",
                f"sed -i '/^- name: gst-Tflops-8K-rand-fp64$/,/^- name:/{{ /^  data_type: fp64_r$/a\\\n  compute_type: fp64_r\n}}' {temp_config}",
            ]

            for sed_cmd in sed_commands:
                sed_result = orch.exec(sed_cmd, timeout=30)
                for node, output in sed_result.items():
                    if output.strip():
                        log.warning(f'Node {node}: sed command output: {output}')

            # Step 5: Use the modified temp config path
            config_path = temp_config
            log.info(f'Using custom modified MI355X config path for gst_single test: {config_path}')

    # TEMP-FIX  end

    if config_path is not None:
        ld_path = _rvs_ld_path(config_dict)

        # PEQT requires elevated permissions when passwordless sudo exists.
        sudo_prefix = _payload_sudo_prefix(orch) if test_name == 'peqt_single' else ''
        rvs_cmd = _build_rvs_cmd(rvs_path, f'-c {shlex.quote(config_path)}', sudo_prefix=sudo_prefix, ld_path=ld_path)

        with timed_stage(lifecycle, test_name):
            out_dict = orch.exec(f'{rvs_cmd}', timeout=timeout)
        print_test_output(log, out_dict)
        scan_test_results(out_dict)

        # Parse and validate results
        parse_rvs_test_results(test_config, out_dict)
        fail_pattern = test_config.get('fail_regex_pattern', r'\[ERROR\s*\]')
        _capture_rvs_rundeck(rvs_res_dict, cluster_dict, test_name, out_dict, [fail_pattern], rvs_version)
    else:
        fail_test(f'Configuration file [{config_file}] for {test_name} not found on any/some node.')

    update_test_result()


def parse_rvs_level_results(test_config, out_dict, level):
    """
    Parser for RVS LEVEL-based test results.
    Checks for multiple failure patterns from all RVS modules.

    Args:
      test_config: Test configuration dictionary
      out_dict: Dictionary of node -> command output
      level: RVS test level (1-5)
    """
    fail_patterns = test_config.get('fail_regex_patterns', [])

    if not fail_patterns:
        log.warning(f'No fail patterns defined for RVS LEVEL {level} test')
        return

    for node, output in out_dict.items():
        node_passed = True
        failures_found = []

        for pattern in fail_patterns:
            if re.search(pattern, output, re.IGNORECASE):
                failures_found.append(pattern)
                node_passed = False

        # Report results
        if not node_passed:
            fail_msg = (
                f'RVS LEVEL-{level} test failed on node {node}. Failure patterns found: {", ".join(failures_found)}'
            )
            fail_test(fail_msg)
        else:
            log.info(f'RVS LEVEL-{level} test passed on node {node}: All module checks passed')


################################################################################
# Testcases for RVS modules
################################################################################


def test_rvs_level_config(orch, config_dict, rvs_version, rvs_test_level, rvs_res_dict, cluster_dict, lifecycle):
    """
    Run RVS LEVEL-based configuration test.
    This test runs all RVS modules collectively using the -r (run level) option.

    Valid levels: 1-5 (default: 4)
    Level 1: Quick basic checks
    Level 2: Standard validation
    Level 3: Extended validation
    Level 4: Comprehensive testing (default)
    Level 5: Maximum stress testing

    Args:
      orch: Orchestrator instance
      config_dict: RVS configuration dictionary
      rvs_test_level: Test level (0-5)
      rvs_version: RVS version string
    """
    # Check if test should be skipped
    should_skip, skip_reason = should_skip_level_test(rvs_version, rvs_test_level)
    if should_skip:
        pytest.skip(f"test_rvs_level_config: {skip_reason}")

    globals.error_list = []

    log.info(f'Testcase Run RVS LEVEL-{rvs_test_level} Configuration Test')
    log.info(f'RVS Version: {rvs_version}')

    # Get test configuration
    test_config = next((test for test in config_dict['tests'] if test['name'] == 'level_config'), None)

    if not test_config:
        log.warning('LEVEL test configuration not found in config file. Using default settings.')
        test_config = {
            'name': 'level_config',
            'description': f'RVS LEVEL-{rvs_test_level} Comprehensive Test',
            'timeout': 7200,
            'fail_regex_patterns': [],
            'expected_pass_patterns': [],
        }

    rvs_path = config_dict['path']
    timeout = test_config.get('timeout', 7200)

    ld_path = _rvs_ld_path(config_dict)

    # Run RVS with level configuration
    # The -r option runs all modules with predefined configuration for that level
    rvs_cmd = _build_rvs_cmd(
        rvs_path, f'-r {shlex.quote(str(rvs_test_level))}', sudo_prefix=_payload_sudo_prefix(orch), ld_path=ld_path
    )

    log.info(f'Executing: {rvs_cmd}')
    with timed_stage(lifecycle, "level_config"):
        out_dict = orch.exec(rvs_cmd, timeout=timeout)
    print_test_output(log, out_dict)
    scan_test_results(out_dict)

    # Parse and validate results
    parse_rvs_level_results(test_config, out_dict, rvs_test_level)
    _capture_rvs_rundeck(
        rvs_res_dict,
        cluster_dict,
        "level_config",
        out_dict,
        test_config.get('fail_regex_patterns', []),
        rvs_version,
    )

    update_test_result()


def test_rvs_gpu_enumeration(orch, config_dict, rvs_res_dict, cluster_dict, rvs_version, lifecycle):
    """
    Run RVS GPU enumeration test to detect and validate GPU presence.
    This is a basic connectivity and detection test.

    Args:
      orch: Orchestrator instance
      config_dict: RVS configuration dictionary
    """
    globals.error_list = []
    log.info('Testcase Run RVS GPU Enumeration Test')

    rvs_path = config_dict['path']
    ld_path = _rvs_ld_path(config_dict)

    with timed_stage(lifecycle, "gpu_enumeration"):
        out_dict = orch.exec(_build_rvs_cmd(rvs_path, '-g', ld_path=ld_path), timeout=60)
    print_test_output(log, out_dict)
    scan_test_results(out_dict)

    # Validate that GPUs are detected
    for node, output in out_dict.items():
        if re.search(r'No supported GPUs available', output, re.IGNORECASE):
            fail_test(f'No GPUs detected in RVS enumeration on node {node}')

    _capture_rvs_rundeck(
        rvs_res_dict,
        cluster_dict,
        "gpu_enumeration",
        out_dict,
        [r"No supported GPUs available"],
        rvs_version,
    )
    update_test_result()


def test_rvs_mem_test(orch, config_dict, rvs_version, rvs_test_level, rvs_res_dict, cluster_dict, lifecycle):
    """
    Run RVS Memory Test.
    This test validates GPU memory functionality and integrity.

    Args:
      orch: Orchestrator instance
      config_dict: RVS configuration dictionary
      rvs_version: RVS version string
      rvs_test_level: Test level (0-5)
    """
    # Check if test should be skipped
    should_skip, skip_reason = should_skip_individual_test(rvs_version, rvs_test_level)
    if should_skip:
        pytest.skip(f"test_rvs_mem_test: {skip_reason}")

    test_name = 'mem_test'
    execute_rvs_test(
        orch,
        config_dict,
        test_name,
        rvs_res_dict=rvs_res_dict,
        cluster_dict=cluster_dict,
        rvs_version=rvs_version,
        lifecycle=lifecycle,
    )


def test_rvs_gst_single(orch, config_dict, rvs_version, rvs_test_level, rvs_res_dict, cluster_dict, lifecycle):
    """
    Run RVS GST (GPU Stress Test) - Single GPU validation test.
    This test runs the GPU stress test configuration to validate GPU functionality
    and performance under load.

    Args:
      orch: Orchestrator instance
      config_dict: RVS configuration dictionary
      rvs_version: RVS version string
      rvs_test_level: Test level (0-5)
    """
    # Check if test should be skipped
    should_skip, skip_reason = should_skip_individual_test(rvs_version, rvs_test_level)
    if should_skip:
        pytest.skip(f"test_rvs_gst_single: {skip_reason}")

    test_name = 'gst_single'
    execute_rvs_test(
        orch,
        config_dict,
        test_name,
        rvs_res_dict=rvs_res_dict,
        cluster_dict=cluster_dict,
        rvs_version=rvs_version,
        lifecycle=lifecycle,
    )


def test_rvs_iet_stress(orch, config_dict, rvs_version, rvs_test_level, rvs_res_dict, cluster_dict, lifecycle):
    """
    Run RVS IET (Peak Power Test) - Single GPU validation test.
    This test validates power consumption and thermal behavior under load.

    Args:
      orch: Orchestrator instance
      config_dict: RVS configuration dictionary
      rvs_version: RVS version string
      rvs_test_level: Test level (0-5)
    """
    # Check if test should be skipped
    should_skip, skip_reason = should_skip_individual_test(rvs_version, rvs_test_level)
    if should_skip:
        pytest.skip(f"test_rvs_iet_stress: {skip_reason}")

    test_name = 'iet_stress'
    execute_rvs_test(
        orch,
        config_dict,
        test_name,
        rvs_res_dict=rvs_res_dict,
        cluster_dict=cluster_dict,
        rvs_version=rvs_version,
        lifecycle=lifecycle,
    )


def test_rvs_pebb_single(orch, config_dict, rvs_version, rvs_test_level, rvs_res_dict, cluster_dict, lifecycle):
    """
    Run RVS PEBB (PCI Express Bandwidth Benchmark).
    This test measures and validates PCI Express bandwidth performance.

    Args:
      orch: Orchestrator instance
      config_dict: RVS configuration dictionary
      rvs_version: RVS version string
      rvs_test_level: Test level (0-5)
    """
    # Check if test should be skipped
    should_skip, skip_reason = should_skip_individual_test(rvs_version, rvs_test_level)
    if should_skip:
        pytest.skip(f"test_rvs_pebb_single: {skip_reason}")

    test_name = 'pebb_single'
    execute_rvs_test(
        orch,
        config_dict,
        test_name,
        rvs_res_dict=rvs_res_dict,
        cluster_dict=cluster_dict,
        rvs_version=rvs_version,
        lifecycle=lifecycle,
    )


def test_rvs_pbqt_single(orch, config_dict, rvs_version, rvs_test_level, rvs_res_dict, cluster_dict, lifecycle):
    """
    Run RVS PBQT (P2P Benchmark and Qualification Tool).
    This test validates peer-to-peer communication between GPUs.

    Args:
      orch: Orchestrator instance
      config_dict: RVS configuration dictionary
      rvs_version: RVS version string
      rvs_test_level: Test level (0-5)
    """
    # Check if test should be skipped
    should_skip, skip_reason = should_skip_individual_test(rvs_version, rvs_test_level)
    if should_skip:
        pytest.skip(f"test_rvs_pbqt_single: {skip_reason}")

    test_name = 'pbqt_single'
    execute_rvs_test(
        orch,
        config_dict,
        test_name,
        rvs_res_dict=rvs_res_dict,
        cluster_dict=cluster_dict,
        rvs_version=rvs_version,
        lifecycle=lifecycle,
    )


def test_rvs_babel_stream(orch, config_dict, rvs_version, rvs_test_level, rvs_res_dict, cluster_dict, lifecycle):
    """
    Run RVS BABEL Benchmark test.
    This test runs the BABEL streaming benchmark for GPU memory bandwidth validation.

    Args:
      orch: Orchestrator instance
      config_dict: RVS configuration dictionary
      rvs_version: RVS version string
      rvs_test_level: Test level (0-5)
    """
    # Check if test should be skipped
    should_skip, skip_reason = should_skip_individual_test(rvs_version, rvs_test_level)
    if should_skip:
        pytest.skip(f"test_rvs_babel_stream: {skip_reason}")

    test_name = 'babel_stream'
    execute_rvs_test(
        orch,
        config_dict,
        test_name,
        rvs_res_dict=rvs_res_dict,
        cluster_dict=cluster_dict,
        rvs_version=rvs_version,
        lifecycle=lifecycle,
    )
