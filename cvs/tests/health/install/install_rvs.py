'''
Copyright 2025 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.
'''

import json
import posixpath
import re
import shlex
from urllib.parse import urlparse

import pytest

from cvs.core.scheduler import is_managed_compute
from cvs.lib import globals
from cvs.lib.rvs_env import (
    LEGACY_ROCM_MAJOR,
    RvsEnvError,
    align_conf_paths,
    build_rvs_ld_path,
    detect_rocm_major,
    detect_rocm_path,
    extras_dir,
    ld_library_path_assignment,
    resolve_rvs_bin_dir,
    verify_rvs_runtime,
)
from cvs.lib.utils_lib import *
from cvs.lib.verify_lib import *

log = globals.log

_RVS_PATH_KEYS = ('path', 'config_path_default')

_NEW_REPO_FIRST_MAJOR = 10
_NEW_REPO_URL = 'https://stable.repo.amd.com/rocm'
# Maintenance point: add the slug AMD publishes under extras/rvs/packages/ for each new distro release.
# A distro not listed here installs the tarball instead, with the reason logged.
_NEW_REPO_DISTROS = ('ubuntu2204', 'ubuntu2404', 'ubuntu2604', 'debian12', 'debian13')
_NEW_REPO_KEYRING = '/etc/apt/keyrings/amdrocm.gpg'
_NEW_REPO_SOURCES = '/etc/apt/sources.list.d/amdrocm-rvs.sources'
# Default for ROCm 10 only. Bump it with the RVS release for that ROCm; rvs.tarball_url overrides it
# when the pinned file is superseded or removed. Newer ROCm majors must set rvs.tarball_url.
_DEFAULT_TARBALL_URL = f'{_NEW_REPO_URL}/extras/rvs/tarball/amdrocm10-rvs-1.7.112-1077-Linux.tar.gz'

_SHA256_RE = re.compile(r'[0-9a-fA-F]{64}')
_LEGACY_TARBALL_INDEX_URL = 'https://repo.amd.com/rocm/rvs/tarball/'
_LEGACY_EXTRAS_DIR = extras_dir(LEGACY_ROCM_MAJOR)
_LEGACY_TARBALL_PREFIX = f'amdrocm{LEGACY_ROCM_MAJOR}-rvs'

_APT_FAILURE_RE = (
    'Unable to locate package|Package.*not found|E: Could not get lock|dpkg: error'
    '|has no installation candidate|unmet dependencies|not available'
    '|Could not open lock file|are you root|Unable to acquire the dpkg'
)

_PACKAGE_ENV_MARK = 'RVS_PKG_ENV:'
_PACKAGE_ENV_CMD = (
    'if [ "$(id -u)" = 0 ]; then priv=root; else priv=user; fi; '
    'if command -v apt-get >/dev/null 2>&1; then pkg=apt; else pkg=none; fi; '
    'if sudo -n true >/dev/null 2>&1; then sudo=yes; else sudo=no; fi; '
    f'echo "{_PACKAGE_ENV_MARK}$priv:$pkg:$sudo"'
)


def _realign_install_paths(config_dict, old_root, new_root):
    for key in _RVS_PATH_KEYS:
        if key in config_dict and isinstance(config_dict[key], str):
            config_dict[key] = config_dict[key].replace(old_root, new_root)


def _payload_sudo_prefix(orch):
    """Sudo for a command passed to orch.exec().

    sudo_prefix() is host passwordless sudo. Container exec already applies
    that to `docker exec`, and the payload runs inside the container.
    """
    if getattr(orch, 'orchestrator_type', None) == 'container':
        return ''
    return orch.sudo_prefix()


def _gst_conf_ls_cmd(config_dict):
    default = config_dict.get('config_path_default') or ''
    if not default:
        return 'echo "No such file - no RVS config directory is set"'
    quoted = shlex.quote(default)
    return f'ls -l {quoted}/gst_single.conf {quoted}/*/gst_single.conf 2>/dev/null'


@pytest.fixture(scope="module")
def cluster_file(pytestconfig):
    """
    Retrieve the --cluster_file CLI option provided to pytest.

    Args:
      pytestconfig: Built-in pytest fixture exposing command-line options.

    Returns:
      str: Path to the cluster configuration JSON file.
    """
    return pytestconfig.getoption("cluster_file")


@pytest.fixture(scope="module")
def config_file(pytestconfig):
    """
    Retrieve the --config_file CLI option provided to pytest.

    Args:
      pytestconfig: Built-in pytest fixture exposing command-line options.

    Returns:
      str: Path to the test configuration JSON file.

    Notes:
      - Ensure your pytest invocation includes: --config_file=/path/to/config.json
      - Module scope ensures this is resolved once per module.
    """
    return pytestconfig.getoption("config_file")


@pytest.fixture(scope="module")
def cluster_dict(cluster_file):
    """
    Load and return the entire cluster configuration.

    Args:
      cluster_file (str): Path to the cluster configuration JSON file.

    Returns:
      dict: Parsed cluster configuration (nodes, credentials, etc).
    """
    with open(cluster_file) as json_file:
        cluster_dict = json.load(json_file)

    cluster_dict = resolve_cluster_config_placeholders(cluster_dict)

    log.info("%s", cluster_dict)
    return cluster_dict


@pytest.fixture(scope="module")
def config_dict(config_file, cluster_dict):
    """
    Load and return the RVS test configuration subsection.

    Args:
      config_file (str): Path to the test configuration JSON file.

    Returns:
      dict: The 'rvs' configuration block containing expected results, paths, etc.
    """
    config_dict = load_config_section(config_file, 'rvs')

    config_dict = resolve_test_config_placeholders(config_dict, cluster_dict)

    log.info("%s", config_dict)
    return config_dict


def _probe_package_env(orch):
    """Per node ``(priv, pkg, sudo)`` from one shell probe: ``root``/``user``, ``apt``/``none``, ``yes``/``no``.

    A node that gave no usable answer maps to None.
    """
    out_dict = orch.exec(_PACKAGE_ENV_CMD, timeout=30)
    envs = {}
    for node, output in out_dict.items():
        match = re.search(rf'{_PACKAGE_ENV_MARK}(\w+):(\w+):(\w+)', output or '')
        envs[node] = match.groups() if match else None
    return envs


def _privilege_problem(env, sudo_prefix):
    """Why a node cannot run privileged commands the way the install issues them, or '' when it can.

    With a sudo prefix every command goes through ``sudo -n``, so sudo has to work; with
    none the commands run as the SSH user, which has to be root.
    """
    priv, _pkg, sudo = env
    if sudo_prefix:
        return '' if sudo == 'yes' else 'passwordless sudo is not available'
    if priv == 'root':
        return ''
    if sudo == 'yes':
        return 'has passwordless sudo, but the cluster-wide sudo check found none'
    return 'not root and no passwordless sudo'


def _package_install_blocker(orch, sudo_prefix):
    """
    Why a package-manager install cannot run on every node, or '' when it can.

    apt needs root, or passwordless sudo that the install will actually use, and
    ``apt-get`` itself, on every node. Checking first lets the install fall back to
    the tarball with the reason, instead of running apt and misreading its error.
    """
    envs = _probe_package_env(orch)
    problems = []
    for node, env in envs.items():
        if env is None:
            problems.append(f'{node}: could not check for root, sudo and apt-get')
        elif env[1] != 'apt':
            problems.append(f'{node}: apt-get is not installed')
        else:
            problem = _privilege_problem(env, sudo_prefix)
            if problem:
                problems.append(f'{node}: {problem}')
    if not envs:
        problems.append('no node answered the root, sudo and apt-get check')
    if not problems:
        return ''
    return 'a package install needs root or passwordless sudo, and apt-get, on every node, but ' + '; '.join(problems)


def _tarball_sudo_prefix(orch, sudo_prefix):
    """
    The sudo prefix for the tarball install: ``sudo_prefix`` when every node can use it, else ''.

    The install location is one path for the whole cluster, so ``/opt/rocm/extras-N`` is used
    only when sudo works everywhere. Otherwise every node extracts under ``git_install_path``,
    which needs no privileges, instead of failing on the nodes without sudo.
    """
    if not sudo_prefix:
        return ''
    envs = _probe_package_env(orch)
    problems = [
        f'{node}: {"could not check sudo" if env is None else _privilege_problem(env, sudo_prefix)}'
        for node, env in envs.items()
        if env is None or _privilege_problem(env, sudo_prefix)
    ]
    if not envs:
        problems.append('no node answered the sudo check')
    if not problems:
        return sudo_prefix
    log.warning(
        'Extracting the RVS tarball under git_install_path on every node instead of /opt/rocm, '
        'because that needs sudo on every node: ' + '; '.join(problems)
    )
    return ''


def _apt_install_succeeded(out_dict, what):
    """True when the apt install output shows no failure on at least one node."""
    installed = False
    for node, output in out_dict.items():
        failure = re.search(_APT_FAILURE_RE, output, re.IGNORECASE)
        if failure:
            log.warning(
                f'{what} installation failed on node {node} ("{failure.group(0)}"); will try the tarball install'
            )
        else:
            log.info(f'{what} installation successful on node {node}')
            installed = True
    return installed


def _register_new_apt_repo(orch, sudo_prefix):
    """Register the stable.repo.amd.com RVS apt source. Returns True when every node has it."""
    out_dict = orch.exec('. /etc/os-release && echo "RVS_DISTRO:${ID}$(echo $VERSION_ID | tr -d .)"', timeout=30)
    distro_by_node = {}
    for node, output in out_dict.items():
        match = re.search(r'RVS_DISTRO:(\S+)', output)
        distro_by_node[node] = match.group(1) if match else 'unknown'
    unsupported = {node: distro for node, distro in distro_by_node.items() if distro not in _NEW_REPO_DISTROS}
    if unsupported or not distro_by_node:
        log.warning(f'No RVS apt repository for {unsupported or "this cluster"}; using the tarball install')
        return False
    if len(set(distro_by_node.values())) > 1:
        log.warning(f'Nodes run different distributions {distro_by_node}; using the tarball install')
        return False
    distro = next(iter(distro_by_node.values()))

    source_lines = [
        'X-Repo-Id: amdrocm-rvs',
        'Types: deb',
        f'URIs: {_NEW_REPO_URL}/extras/rvs/packages/{distro}/',
        'Suites: stable',
        'Components: main',
        'Architectures: amd64',
        f'Signed-By: {_NEW_REPO_KEYRING}',
        'Enabled: yes',
    ]
    quoted_lines = ' '.join(shlex.quote(line) for line in source_lines)
    # The key is fetched to a temp file first: in a pipeline a failed wget (an HTTP error) would
    # still let gpg and tee write an empty or bogus keyring and report success.
    register_cmd = (
        'key=$(mktemp) && '
        f'{sudo_prefix}mkdir --parents --mode=0755 /etc/apt/keyrings && '
        f'wget -q -O "$key" {_NEW_REPO_URL}/gpg/packages.gpg && '
        f'gpg --dearmor < "$key" | {sudo_prefix}tee {_NEW_REPO_KEYRING} >/dev/null && '
        f'[ -n "$(gpg --no-default-keyring --keyring {_NEW_REPO_KEYRING} --list-keys 2>/dev/null)" ] && '
        f"printf '%s\\n' {quoted_lines} | {sudo_prefix}tee {_NEW_REPO_SOURCES} >/dev/null && "
        f'test -s {_NEW_REPO_KEYRING} && test -s {_NEW_REPO_SOURCES}; status=$?; rm -f "$key"; echo "RVS_REPO_STATUS:$status"'
    )
    out_dict = orch.exec(register_cmd, timeout=300)
    for node, output in out_dict.items():
        if not re.search(r'RVS_REPO_STATUS:0', output):
            log.warning(f'Could not register the RVS apt repository on node {node}')
            return False
    return True


def _try_apt_install_rvs(orch, config_dict, rocm_path, sudo_prefix, rocm_major=LEGACY_ROCM_MAJOR):
    """Install RVS via apt. Returns (package_installed, rocm_path)."""
    blocker = _package_install_blocker(orch, sudo_prefix)
    if blocker:
        log.warning(f'Using the RVS tarball install instead of the package install: {blocker}')
        return False, rocm_path

    if rocm_major >= _NEW_REPO_FIRST_MAJOR:
        return _try_apt_install_rvs_new_repo(orch, config_dict, rocm_path, sudo_prefix, rocm_major)

    orch.exec(f'{sudo_prefix}apt-get update -y', timeout=600)
    orch.exec(
        f'{sudo_prefix}apt-get install -y libpci3 libpci-dev doxygen unzip cmake git libyaml-cpp-dev',
        timeout=600,
    )
    orch.exec(f'{sudo_prefix}apt-get install -y rocblas rocm-smi-lib', timeout=600)
    out_dict = orch.exec(f'{sudo_prefix}apt-get install -y rocm-validation-suite', timeout=600)

    if not _apt_install_succeeded(out_dict, 'RVS package'):
        return False, rocm_path

    verify_inner = f'which rvs 2>/dev/null || ls {config_dict["path"]} 2>/dev/null'
    verify_bin = orch.exec(verify_inner, timeout=60)
    rvs_bin_found = False
    for node, output in verify_bin.items():
        stripped = output.strip()
        if stripped and 'rvs' in stripped and not re.search('No such file', stripped, re.IGNORECASE):
            rvs_bin_found = True
            if '/opt/rocm/bin/rvs' in stripped and not stripped.startswith(rocm_path):
                actual_rocm = '/opt/rocm'
                log.info(
                    f'RVS installed to {actual_rocm}/bin/rvs; updating rocm_path from {rocm_path} to {actual_rocm}'
                )
                _realign_install_paths(config_dict, rocm_path, actual_rocm)
                rocm_path = actual_rocm
            break
    if not rvs_bin_found:
        log.warning('RVS binary not found after package install, falling back to tarball install')
        return False, rocm_path
    return True, rocm_path


def _try_apt_install_rvs_new_repo(orch, config_dict, rocm_path, sudo_prefix, rocm_major):
    """Install amdrocm<N>-rvs from stable.repo.amd.com. Returns (package_installed, rocm_path)."""
    if not _register_new_apt_repo(orch, sudo_prefix):
        return False, rocm_path

    package = f'amdrocm{rocm_major}-rvs'
    install_root = extras_dir(rocm_major)
    orch.exec(f'{sudo_prefix}apt-get update -y', timeout=600)
    out_dict = orch.exec(f'{sudo_prefix}apt-get install -y {package}', timeout=600)
    if not _apt_install_succeeded(out_dict, f'RVS package {package}'):
        return False, rocm_path

    out_dict = orch.exec(f'test -x {shlex.quote(f"{install_root}/bin/rvs")}', detailed=True, timeout=60)
    if not out_dict or any(info.get('exit_code') != 0 for info in out_dict.values()):
        log.warning(f'{install_root}/bin/rvs not found after installing {package}, falling back to tarball install')
        return False, rocm_path

    log.info(f'RVS installed to {install_root}; updating rocm_path from {rocm_path} to {install_root}')
    _realign_install_paths(config_dict, rocm_path, install_root)
    return True, install_root


def _install_rvs_tarball(orch, config_dict, rocm_path, git_install_path, sudo_prefix, rocm_major=LEGACY_ROCM_MAJOR):
    """Extract the pre-built RVS tarball. Returns the extract root used as rocm_path."""
    new_repo = rocm_major >= _NEW_REPO_FIRST_MAJOR
    default_root = extras_dir(rocm_major) if new_repo else _LEGACY_EXTRAS_DIR
    tarball_prefix = f'amdrocm{rocm_major}-rvs' if new_repo else _LEGACY_TARBALL_PREFIX

    try:
        sudo_prefix = _tarball_sudo_prefix(orch, sudo_prefix)
        install_root = default_root if sudo_prefix else git_install_path.rstrip('/')
        if not sudo_prefix:
            log.info('Extracting RVS tarball under git_install_path=%s (no in-command sudo)', install_root)

        download_dir = shlex.quote(git_install_path)
        out_dict = orch.exec(f'test -d {download_dir}', detailed=True)
        if any(info.get('exit_code') != 0 for info in out_dict.values()):
            orch.exec(f'mkdir -p {download_dir}')

        tarball_sha256 = ''

        if new_repo:
            tarball_url = config_dict.get('tarball_url') or (_DEFAULT_TARBALL_URL if rocm_major == 10 else '')
            if not tarball_url:
                fail_test(f'Set rvs.tarball_url in the health config to install RVS for ROCm {rocm_major}')
                return rocm_path
            latest_tarball = posixpath.basename(urlparse(tarball_url).path)
            if not latest_tarball:
                fail_test(f'rvs.tarball_url {tarball_url} does not name a tarball file')
                return rocm_path
            tarball_sha256 = (config_dict.get('tarball_sha256') or '').strip()
            if tarball_sha256 and not _SHA256_RE.fullmatch(tarball_sha256):
                fail_test('rvs.tarball_sha256 must be 64 hexadecimal characters')
                return rocm_path
            if not tarball_sha256:
                log.warning(
                    'rvs.tarball_sha256 is not set; the RVS tarball will not be verified before it is extracted'
                )
        else:
            list_inner = (
                f"curl -sSL {_LEGACY_TARBALL_INDEX_URL} | grep -oE '{tarball_prefix}-[^\"]+\\.tar\\.gz' "
                '| sort -V -u | tail -1'
            )
            out_dict = orch.exec(list_inner, timeout=60)
            latest_tarball = ''
            for node, output in out_dict.items():
                stripped = output.strip()
                if stripped.endswith('.tar.gz'):
                    latest_tarball = stripped
                    log.info(f'Latest RVS tarball detected on node {node}: {latest_tarball}')
                    break

            if not latest_tarball:
                fail_test(f'Could not determine latest RVS tarball from {_LEGACY_TARBALL_INDEX_URL}')
                return rocm_path
            tarball_url = f'{_LEGACY_TARBALL_INDEX_URL}{latest_tarball}'

        log.info(f'Installing RVS from pre-built tarball {tarball_url}')
        runtime_lib_path = config_dict.get('rocm_runtime_lib_path') or ''
        if new_repo:
            ld_prefix = build_rvs_ld_path(f'{install_root}/bin', rocm_path, runtime_lib_path)
        else:
            tarball_default_libs = '/install/lib:/install/lib/rocm_sysdeps:/install/lib/llvm/lib'
            ld_prefix_parts = [f'{install_root}/lib']
            if runtime_lib_path:
                ld_prefix_parts.append(runtime_lib_path)
            ld_prefix_parts.append(tarball_default_libs)
            ld_prefix = ':'.join(ld_prefix_parts)

        tarball_file = shlex.quote(latest_tarball)
        extract_root = shlex.quote(install_root)
        verify_step = ''
        if tarball_sha256:
            verify_step = f'echo {shlex.quote(f"{tarball_sha256}  {latest_tarball}")} | sha256sum -c - && '
        install_cmd = (
            f'cd {download_dir} && '
            f'rm -f {tarball_prefix}-*.tar.gz && '
            f'wget -q -O {tarball_file} {shlex.quote(tarball_url)} && '
            f'{verify_step}'
            f'{sudo_prefix}mkdir -p {extract_root} && '
            f'{sudo_prefix}tar -xzf {tarball_file} -C {extract_root} && '
            f'export {ld_library_path_assignment(ld_prefix)} && '
            f'ldd {shlex.quote(f"{install_root}/bin/rvs")}; echo "RVS_INSTALL_STATUS:$?"'
        )
        out_dict = orch.exec(install_cmd, timeout=1200)
        for node, output in out_dict.items():
            if not re.search(r'RVS_INSTALL_STATUS:0', output):
                fail_test(f'RVS tarball install failed on node {node}')
    except Exception as exc:
        fail_test(f'RVS tarball install failed: {exc}')
        return rocm_path

    log.info(f'RVS installed via tarball to {install_root}; updating rocm_path from {rocm_path} to {install_root}')
    _realign_install_paths(config_dict, rocm_path, install_root)
    return install_root


@pytest.mark.dependency(name="init")
def test_install_rvs(orch, config_dict):
    """
    Install ROCmValidationSuite (RVS) and verify installation on all nodes.

    Steps:
      - Detect the installed ROCm and its major version
      - Skip the install when rvs and its configs are already present for that ROCm
      - Otherwise install from the apt repo, then fall back to the pre-built tarball.
        ROCm 10 and newer use stable.repo.amd.com (amdrocm<N>-rvs, /opt/rocm/extras-<N>);
        older ROCm uses the legacy repo (rocm-validation-suite, /opt/rocm/extras-7)
      - Resolve the rvs directory and LD_LIBRARY_PATH for that ROCm and check every
        library loads, then check the configuration files are accessible

    Install commands and verification run across all nodes via ``orch.exec(...)``.

    Args:
      orch: Orchestrator instance.
      config_dict (dict): Includes:
        - git_install_path: directory the tarball is downloaded to (and extracted under without sudo)
        - path: directory expected to hold the rvs binary
        - tarball_url: tarball used for ROCm 10 and newer
        - rocm_runtime_lib_path: optional LD_LIBRARY_PATH prefix
    """
    globals.error_list = []

    rocm_path = detect_rocm_path(orch, config_dict.get('rocm_path', ''))
    try:
        rocm_major = detect_rocm_major(orch, rocm_path)
    except RvsEnvError as exc:
        fail_test(f'Cannot choose an RVS install: {exc}')
        update_test_result()
    core_path = rocm_path
    log.info(f"Using ROCm path: {core_path} (ROCm {rocm_major})")

    # Skip the prefix rewrite when the value already starts with rocm_path; otherwise a
    # config like path="/opt/rocm/extras-7/bin" with rocm_path="/opt/rocm/extras-7" would
    # double up to "/opt/rocm/extras-7/extras-7/bin". Replace only the first occurrence
    # so we never touch a `/opt/rocm` segment deeper in the path.
    for key in _RVS_PATH_KEYS:
        if key in config_dict and isinstance(config_dict[key], str):
            value = config_dict[key]
            if not value.startswith(rocm_path):
                value = value.replace('/opt/rocm', rocm_path, 1)
            value = value.replace('<changeme>', rocm_path)
            config_dict[key] = value

    log.info(f"Using config path: default={config_dict.get('config_path_default')}")

    log.info('Testcase install RVS (ROCmValidationSuite)')
    git_install_path = config_dict['git_install_path']
    sudo_prefix = _payload_sudo_prefix(orch)

    user_bin_dirs = [f'{git_install_path.rstrip("/")}/bin']
    rvs_found = False
    config_found = False
    try:
        bin_dir = resolve_rvs_bin_dir(orch, config_dict.get('path'), core_path, rocm_major, user_bin_dirs)
        rvs_found = True
        align_conf_paths(orch, bin_dir, config_dict)
        out_dict = orch.exec(_gst_conf_ls_cmd(config_dict), timeout=30)
        for node, output in out_dict.items():
            if re.search(r'gst_single\.conf', output, re.IGNORECASE):
                log.info(f'RVS configuration files found on node {node}')
                config_found = True
    except RvsEnvError as exc:
        log.info(f'RVS is not installed yet: {exc}')

    if not rvs_found or not config_found:
        package_installed = False
        if is_managed_compute():
            log.warning('Managed Spur/Slurm step: skipping apt install, using RVS tarball')
        else:
            log.warning('RVS not found, attempting to install from the package repo first')
            package_installed, rocm_path = _try_apt_install_rvs(orch, config_dict, rocm_path, sudo_prefix, rocm_major)

        if not package_installed:
            rocm_path = _install_rvs_tarball(orch, config_dict, rocm_path, git_install_path, sudo_prefix, rocm_major)

    try:
        bin_dir = resolve_rvs_bin_dir(orch, config_dict.get('path'), core_path, rocm_major, user_bin_dirs)
        ld_path = build_rvs_ld_path(bin_dir, core_path, config_dict.get('rocm_runtime_lib_path') or '')
        verify_rvs_runtime(orch, bin_dir, ld_path)
        align_conf_paths(orch, bin_dir, config_dict)
    except RvsEnvError as exc:
        fail_test(f'RVS installation verification failed: {exc}')

    out_dict = orch.exec(_gst_conf_ls_cmd(config_dict), timeout=60)
    for node, output in out_dict.items():
        if re.search('No such file', output, re.IGNORECASE):
            fail_test(f'RVS configuration files not found on node {node}')

    log.info('RVS installation and verification completed successfully')
    update_test_result()
