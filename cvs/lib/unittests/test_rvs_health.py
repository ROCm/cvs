"""Unit tests for Spur/container sudo handling in RVS health."""

import importlib.util
import json
import shlex
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from cvs.core.runtimes.docker import DockerRuntime
from cvs.unittests.support import TMP


def _load(name, relative):
    path = Path(__file__).resolve().parents[2] / relative
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rvs = _load('rvs_cvs_under_test', 'tests/health/rvs_cvs.py')
install_rvs = _load('install_rvs_under_test', 'tests/health/install/install_rvs.py')

_GPU_JSON = json.dumps({'gpu_data': [{'asic': {'market_name': 'AMD Instinct MI355X'}}]})


class _HostExec:
    def __init__(self, captured, result):
        self.captured = captured
        self.result = result

    def exec(self, cmd, timeout=None, detailed=False, print_console=True):
        self.captured.append(cmd)
        return self.result


class _ContainerOrch:
    orchestrator_type = 'container'
    hosts = ('host1',)

    def __init__(self, captured, result):
        self.all = _HostExec(captured, result)

    def sudo_prefix(self):
        return 'sudo -n '

    def exec(self, cmd, hosts=None, timeout=None, detailed=False, print_console=True):
        return DockerRuntime(MagicMock(), self).exec('cvs_health', cmd, hosts, timeout, detailed, print_console)


class TestRvsPayloadSudo(unittest.TestCase):
    def test_container_amd_smi_sudo_stays_on_docker_exec(self):
        captured = []
        orch = _ContainerOrch(captured, {'host1': _GPU_JSON})
        device_map = rvs.get_gpu_device_name(orch)
        self.assertEqual(device_map['host1'], 'MI355X')
        rendered = captured[0]
        self.assertTrue(rendered.startswith('sudo -n docker exec cvs_health bash -c '))
        payload = rendered.split(' bash -c ', 1)[1]
        self.assertNotIn('sudo', payload)
        self.assertIn('amd-smi', payload)

    def test_baremetal_amd_smi_uses_sudo_prefix(self):
        orch = MagicMock()
        orch.orchestrator_type = 'baremetal'
        orch.sudo_prefix.return_value = 'sudo -n '
        orch.exec.return_value = {'host1': _GPU_JSON}
        device_map = rvs.get_gpu_device_name(orch)
        self.assertEqual(device_map['host1'], 'MI355X')
        cmd = orch.exec.call_args.args[0]
        self.assertTrue(cmd.startswith('sudo -n amd-smi '))

    def test_build_rvs_cmd_uses_env_for_sudo_ld_path(self):
        cmd = rvs._build_rvs_cmd('/opt/rocm/bin', '-r 4', sudo_prefix='sudo -n ', ld_path='/opt/rocm/lib')
        self.assertTrue(cmd.startswith('sudo -n env LD_LIBRARY_PATH='))
        self.assertNotIn('bash -c', cmd)

    def test_build_rvs_cmd_puts_the_rvs_directory_on_path_through_env_under_sudo(self):
        cmd = rvs._build_rvs_cmd('/opt/rocm/extras-10/bin', '-g', sudo_prefix='sudo -n ', ld_path='/opt/rocm/lib')
        self.assertEqual(
            cmd,
            'sudo -n env LD_LIBRARY_PATH=/opt/rocm/lib' + '"${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" '
            'PATH=/opt/rocm/extras-10/bin:"$PATH" /opt/rocm/extras-10/bin/rvs -g',
        )

    def test_build_rvs_cmd_sets_path_without_sudo_or_ld_path(self):
        cmd = rvs._build_rvs_cmd('/opt/rocm/extras-10/bin', '-g')
        self.assertEqual(cmd, 'PATH=/opt/rocm/extras-10/bin:"$PATH" /opt/rocm/extras-10/bin/rvs -g')

    def test_build_rvs_cmd_sets_ld_path_and_path_without_sudo(self):
        cmd = rvs._build_rvs_cmd('/opt/rocm/extras-10/bin', '-g', ld_path='/opt/rocm/lib')
        self.assertEqual(
            cmd,
            'LD_LIBRARY_PATH=/opt/rocm/lib'
            + '"${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" PATH=/opt/rocm/extras-10/bin:"$PATH" '
            '/opt/rocm/extras-10/bin/rvs -g',
        )

    def test_resolved_ld_path_beats_the_configured_override(self):
        config = {'rocm_runtime_lib_path': '/home/u/lib', 'resolved_ld_library_path': '/home/u/lib:/opt/rocm/lib'}
        self.assertEqual(rvs._rvs_ld_path(config), '/home/u/lib:/opt/rocm/lib')
        self.assertEqual(rvs._rvs_ld_path({'rocm_runtime_lib_path': '/home/u/lib'}), '/home/u/lib')
        self.assertEqual(rvs._rvs_ld_path({}), '')

    def test_build_rvs_cmd_quotes_config_supplied_paths(self):
        cmd = rvs._build_rvs_cmd(
            '/home/u/my rvs/bin', '-g', sudo_prefix='sudo -n ', ld_path='/home/u/$(touch /tmp/x):/opt/rocm/lib'
        )
        tokens = shlex.split(cmd)
        self.assertIn('/home/u/my rvs/bin/rvs', tokens)
        self.assertIn('PATH=/home/u/my rvs/bin:$PATH', tokens)
        self.assertIn("LD_LIBRARY_PATH='/home/u/$(touch /tmp/x):/opt/rocm/lib'", cmd)

    def test_build_rvs_cmd_omits_sudo_when_prefix_empty(self):
        cmd = rvs._build_rvs_cmd('/opt/rocm/bin', '-g', sudo_prefix='', ld_path='/opt/rocm/lib')
        self.assertTrue(cmd.startswith('LD_LIBRARY_PATH='))
        self.assertNotIn('sudo', cmd)


class TestInstallRvsTarball(unittest.TestCase):
    def test_exec_error_is_fail_test_not_uncaught(self):
        orch = MagicMock()
        orch.exec.side_effect = OSError('ssh dropped')
        config = {'rocm_runtime_lib_path': ''}
        with patch.object(install_rvs, 'fail_test') as fail_test:
            result = install_rvs._install_rvs_tarball(orch, config, '/opt/rocm', f'{TMP}/install', '')
        fail_test.assert_called_once()
        self.assertIn('ssh dropped', fail_test.call_args.args[0])
        self.assertEqual(result, '/opt/rocm')


def _router(routes):
    """orch.exec stand-in: the first route whose key appears in the command answers; detailed calls exit 0."""
    orch = MagicMock()
    orch.commands = []

    def run(cmd, **kwargs):
        orch.commands.append(cmd)
        for key, answer in routes:
            if key in cmd:
                return answer
        return {'host1': {'exit_code': 0}} if kwargs.get('detailed') else {'host1': ''}

    orch.exec.side_effect = run
    return orch


def _rvs_config():
    return {
        'path': '/opt/rocm/core-10.0/bin',
        'config_path_mi300x': '/opt/rocm/core-10.0/share/rocm-validation-suite/conf/MI300X',
        'config_path_default': '/opt/rocm/core-10.0/share/rocm-validation-suite/conf',
        'rocm_runtime_lib_path': '',
    }


_PRIVILEGED = ('RVS_PKG_ENV', {'host1': 'RVS_PKG_ENV:root:apt:yes'})
_SUDO_OK = ('RVS_PKG_ENV', {'host1': 'RVS_PKG_ENV:user:apt:yes'})


class TestInstallRvsTarballSources(unittest.TestCase):
    def _install(self, orch, config, rocm_path, rocm_major=None, sudo_prefix='sudo -n '):
        args = (orch, config, rocm_path, f'{TMP}/install', sudo_prefix)
        if rocm_major is None:
            return install_rvs._install_rvs_tarball(*args)
        return install_rvs._install_rvs_tarball(*args, rocm_major=rocm_major)

    def _install_command(self, orch):
        return next(cmd for cmd in orch.commands if 'wget' in cmd)

    def test_rocm10_downloads_the_default_tarball_to_extras_10(self):
        orch = _router([_SUDO_OK, ('wget', {'host1': 'RVS_INSTALL_STATUS:0'})])
        config = _rvs_config()
        with patch.object(install_rvs, 'fail_test') as fail_test:
            root = self._install(orch, config, '/opt/rocm/core-10.0', rocm_major=10)
        fail_test.assert_not_called()
        self.assertEqual(root, '/opt/rocm/extras-10')
        cmd = self._install_command(orch)
        self.assertIn(
            'wget -q -O amdrocm10-rvs-1.7.112-1077-Linux.tar.gz '
            'https://stable.repo.amd.com/rocm/extras/rvs/tarball/amdrocm10-rvs-1.7.112-1077-Linux.tar.gz',
            cmd,
        )
        self.assertIn('sudo -n mkdir -p /opt/rocm/extras-10', cmd)
        self.assertIn('tar -xzf amdrocm10-rvs-1.7.112-1077-Linux.tar.gz -C /opt/rocm/extras-10', cmd)
        self.assertIn(
            'LD_LIBRARY_PATH=/opt/rocm/extras-10/lib:/opt/rocm/core-10.0/lib:/opt/rocm/core-10.0/lib/llvm/lib'
            '"${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"',
            cmd,
        )
        self.assertFalse(any('curl' in c for c in orch.commands))
        self.assertEqual(config['path'], '/opt/rocm/extras-10/bin')
        self.assertEqual(config['config_path_default'], '/opt/rocm/extras-10/share/rocm-validation-suite/conf')

    def test_rocm10_uses_the_configured_tarball_url(self):
        orch = _router([_SUDO_OK, ('wget', {'host1': 'RVS_INSTALL_STATUS:0'})])
        config = _rvs_config()
        config['tarball_url'] = 'https://mirror.example/rvs/amdrocm10-rvs-9.9.9-1-Linux.tar.gz'
        with patch.object(install_rvs, 'fail_test'):
            self._install(orch, config, '/opt/rocm/core-10.0', rocm_major=10)
        cmd = self._install_command(orch)
        self.assertIn(
            'wget -q -O amdrocm10-rvs-9.9.9-1-Linux.tar.gz https://mirror.example/rvs/amdrocm10-rvs-9.9.9-1-Linux.tar.gz',
            cmd,
        )
        self.assertIn('rm -f amdrocm10-rvs-*.tar.gz', cmd)

    def test_rocm10_without_sudo_extracts_under_git_install_path(self):
        orch = _router([_SUDO_OK, ('wget', {'host1': 'RVS_INSTALL_STATUS:0'})])
        with patch.object(install_rvs, 'fail_test'):
            root = self._install(orch, _rvs_config(), '/opt/rocm/core-10.0', rocm_major=10, sudo_prefix='')
        self.assertEqual(root, f'{TMP}/install')
        self.assertIn(f'tar -xzf amdrocm10-rvs-1.7.112-1077-Linux.tar.gz -C {TMP}/install', self._install_command(orch))

    def test_newer_rocm_without_a_tarball_url_fails_before_downloading(self):
        orch = _router([])
        with patch.object(install_rvs, 'fail_test') as fail_test:
            root = self._install(orch, _rvs_config(), '/opt/rocm/core-11.0', rocm_major=11)
        fail_test.assert_called_once()
        self.assertIn('rvs.tarball_url', fail_test.call_args.args[0])
        self.assertEqual(root, '/opt/rocm/core-11.0')
        self.assertFalse(any('wget' in c for c in orch.commands))

    def test_url_with_special_characters_stays_one_argument(self):
        orch = _router([_SUDO_OK, ('wget', {'host1': 'RVS_INSTALL_STATUS:0'})])
        config = _rvs_config()
        url = 'https://mirror.example/rvs/amd rvs&1.tar.gz?token=a&b=1;id'
        config['tarball_url'] = url
        with patch.object(install_rvs, 'fail_test') as fail_test:
            self._install(orch, config, '/opt/rocm/core-10.0', rocm_major=10)
        fail_test.assert_not_called()
        tokens = shlex.split(self._install_command(orch))
        self.assertEqual(tokens[tokens.index('-O') + 1], 'amd rvs&1.tar.gz')
        self.assertEqual(tokens[tokens.index('-O') + 2], url)
        self.assertEqual(tokens[tokens.index('-xzf') + 1], 'amd rvs&1.tar.gz')
        self.assertNotIn('id', tokens)

    def test_git_install_path_with_a_space_stays_one_argument(self):
        orch = _router([('wget', {'host1': 'RVS_INSTALL_STATUS:0'})])
        with patch.object(install_rvs, 'fail_test'):
            install_rvs._install_rvs_tarball(
                orch, _rvs_config(), '/opt/rocm/core-10.0', f'{TMP}/my install', '', rocm_major=10
            )
        tokens = shlex.split(self._install_command(orch))
        self.assertEqual(tokens[tokens.index('cd') + 1], f'{TMP}/my install')
        self.assertEqual(tokens[tokens.index('-C') + 1], f'{TMP}/my install')
        self.assertIn(f'{TMP}/my install/bin/rvs;', tokens)

    def test_runtime_lib_path_cannot_run_commands(self):
        orch = _router([_SUDO_OK, ('wget', {'host1': 'RVS_INSTALL_STATUS:0'})])
        config = _rvs_config()
        config['rocm_runtime_lib_path'] = '/home/u/$(touch /tmp/x)'
        with patch.object(install_rvs, 'fail_test'):
            self._install(orch, config, '/opt/rocm/core-10.0', rocm_major=10)
        self.assertIn("LD_LIBRARY_PATH='/home/u/$(touch /tmp/x):", self._install_command(orch))

    def test_matching_checksum_is_verified_between_download_and_extract(self):
        orch = _router([_SUDO_OK, ('wget', {'host1': 'RVS_INSTALL_STATUS:0'})])
        config = _rvs_config()
        config['tarball_sha256'] = 'ab' * 32
        with patch.object(install_rvs, 'fail_test') as fail_test:
            self._install(orch, config, '/opt/rocm/core-10.0', rocm_major=10)
        fail_test.assert_not_called()
        cmd = self._install_command(orch)
        self.assertIn(f"echo '{'ab' * 32}  amdrocm10-rvs-1.7.112-1077-Linux.tar.gz' | sha256sum -c -", cmd)
        self.assertLess(cmd.index('wget'), cmd.index('sha256sum'))
        self.assertLess(cmd.index('sha256sum'), cmd.index('tar -xzf'))

    def test_checksum_mismatch_fails_the_install_on_that_node(self):
        orch = _router([_SUDO_OK, ('wget', {'host1': 'RVS_INSTALL_STATUS:1'})])
        config = _rvs_config()
        config['tarball_sha256'] = 'ab' * 32
        with patch.object(install_rvs, 'fail_test') as fail_test:
            self._install(orch, config, '/opt/rocm/core-10.0', rocm_major=10)
        self.assertIn('host1', fail_test.call_args.args[0])

    def test_unset_checksum_warns_and_skips_verification(self):
        orch = _router([_SUDO_OK, ('wget', {'host1': 'RVS_INSTALL_STATUS:0'})])
        with self.assertLogs(install_rvs.log.name, level='WARNING') as logs, patch.object(install_rvs, 'fail_test'):
            self._install(orch, _rvs_config(), '/opt/rocm/core-10.0', rocm_major=10)
        self.assertIn('rvs.tarball_sha256 is not set', ' '.join(logs.output))
        self.assertNotIn('sha256sum', self._install_command(orch))

    def test_malformed_checksum_is_rejected_before_downloading(self):
        for value in ('abc', 'zz' * 32, 'ab' * 32 + '; id'):
            with self.subTest(value=value):
                orch = _router([_SUDO_OK])
                config = _rvs_config()
                config['tarball_sha256'] = value
                with patch.object(install_rvs, 'fail_test') as fail_test:
                    root = self._install(orch, config, '/opt/rocm/core-10.0', rocm_major=10)
                fail_test.assert_called_once()
                self.assertIn('tarball_sha256', fail_test.call_args.args[0])
                self.assertEqual(root, '/opt/rocm/core-10.0')
                self.assertFalse(any('wget' in c for c in orch.commands))

    def test_failed_install_reports_the_node(self):
        orch = _router([_SUDO_OK, ('wget', {'host1': 'RVS_INSTALL_STATUS:1'})])
        with patch.object(install_rvs, 'fail_test') as fail_test:
            self._install(orch, _rvs_config(), '/opt/rocm/core-10.0', rocm_major=10)
        self.assertIn('host1', fail_test.call_args.args[0])

    def test_legacy_rocm_scrapes_the_old_index_and_extracts_to_extras_7(self):
        orch = _router(
            [
                _SUDO_OK,
                ('curl', {'host1': 'amdrocm7-rvs-1.2.3-1-Linux.tar.gz\n'}),
                ('wget', {'host1': 'RVS_INSTALL_STATUS:0'}),
            ]
        )
        config = _rvs_config()
        config['path'] = '/opt/rocm/core-7.14/bin'
        with patch.object(install_rvs, 'fail_test') as fail_test:
            root = self._install(orch, config, '/opt/rocm/core-7.14', rocm_major=7)
        fail_test.assert_not_called()
        self.assertEqual(root, '/opt/rocm/extras-7')
        self.assertTrue(any('curl -sSL https://repo.amd.com/rocm/rvs/tarball/' in c for c in orch.commands))
        cmd = self._install_command(orch)
        self.assertIn(
            'wget -q -O amdrocm7-rvs-1.2.3-1-Linux.tar.gz https://repo.amd.com/rocm/rvs/tarball/amdrocm7-rvs-1.2.3-1-Linux.tar.gz',
            cmd,
        )
        self.assertIn('-C /opt/rocm/extras-7', cmd)
        self.assertIn('/install/lib:/install/lib/rocm_sysdeps', cmd)
        self.assertEqual(config['path'], '/opt/rocm/extras-7/bin')

    def test_legacy_rocm_with_no_tarball_in_the_index_fails(self):
        orch = _router([('curl', {'host1': ''})])
        with patch.object(install_rvs, 'fail_test') as fail_test:
            self._install(orch, _rvs_config(), '/opt/rocm/core-7.14', rocm_major=7)
        fail_test.assert_called_once()
        self.assertIn('repo.amd.com/rocm/rvs/tarball', fail_test.call_args.args[0])


def _ran_apt(orch):
    return any('apt-get update' in c or 'apt-get install' in c for c in orch.commands)


class TestTryAptInstallRvs(unittest.TestCase):
    def _new_repo_orch(self, distro='ubuntu2404', install_output='Setting up amdrocm10-rvs'):
        return _router(
            [
                _PRIVILEGED,
                ('/etc/os-release', {'host1': f'RVS_DISTRO:{distro}\n'}),
                ('RVS_REPO_STATUS', {'host1': 'RVS_REPO_STATUS:0'}),
                ('apt-get install', {'host1': install_output}),
            ]
        )

    def test_rocm10_registers_the_new_repo_and_installs_amdrocm10_rvs(self):
        orch = self._new_repo_orch()
        config = _rvs_config()
        installed, root = install_rvs._try_apt_install_rvs(orch, config, '/opt/rocm/core-10.0', 'sudo -n ', 10)
        self.assertTrue(installed)
        self.assertEqual(root, '/opt/rocm/extras-10')
        register = next(c for c in orch.commands if 'RVS_REPO_STATUS' in c)
        self.assertIn('https://stable.repo.amd.com/rocm/gpg/packages.gpg', register)
        self.assertIn('/etc/apt/keyrings/amdrocm.gpg', register)
        self.assertIn('/etc/apt/sources.list.d/amdrocm-rvs.sources', register)
        self.assertIn('URIs: https://stable.repo.amd.com/rocm/extras/rvs/packages/ubuntu2404/', register)
        self.assertIn('sudo -n tee /etc/apt/keyrings/amdrocm.gpg', register)
        self.assertIn('sudo -n apt-get install -y amdrocm10-rvs', orch.commands)
        self.assertFalse(any('rocm-validation-suite' in c for c in orch.commands))
        self.assertEqual(config['path'], '/opt/rocm/extras-10/bin')

    def test_keyring_download_is_checked_before_and_after_dearmor(self):
        orch = self._new_repo_orch()
        install_rvs._try_apt_install_rvs(orch, _rvs_config(), '/opt/rocm/core-10.0', 'sudo -n ', 10)
        register = next(c for c in orch.commands if 'RVS_REPO_STATUS' in c)
        download = register.index('wget -q -O "$key"')
        dearmor = register.index('gpg --dearmor')
        validate = register.index('gpg --no-default-keyring --keyring /etc/apt/keyrings/amdrocm.gpg --list-keys')
        self.assertLess(download, dearmor)
        self.assertLess(dearmor, validate)
        self.assertNotIn('wget -qO-', register)
        self.assertIn('rm -f "$key"', register)

    def test_rocm10_on_an_unsupported_distribution_falls_back_without_installing(self):
        orch = self._new_repo_orch(distro='rhel9')
        installed, root = install_rvs._try_apt_install_rvs(orch, _rvs_config(), '/opt/rocm/core-10.0', 'sudo -n ', 10)
        self.assertFalse(installed)
        self.assertEqual(root, '/opt/rocm/core-10.0')
        self.assertFalse(_ran_apt(orch))

    def test_rocm10_with_nodes_on_different_distributions_falls_back(self):
        orch = _router(
            [
                ('RVS_PKG_ENV', {'n1': 'RVS_PKG_ENV:root:apt:yes', 'n2': 'RVS_PKG_ENV:root:apt:yes'}),
                ('/etc/os-release', {'n1': 'RVS_DISTRO:ubuntu2404', 'n2': 'RVS_DISTRO:ubuntu2204'}),
            ]
        )
        installed, _ = install_rvs._try_apt_install_rvs(orch, _rvs_config(), '/opt/rocm/core-10.0', '', 10)
        self.assertFalse(installed)
        self.assertFalse(_ran_apt(orch))

    def test_rocm10_repo_registration_failure_falls_back(self):
        orch = _router(
            [
                _PRIVILEGED,
                ('/etc/os-release', {'host1': 'RVS_DISTRO:ubuntu2404'}),
                ('RVS_REPO_STATUS', {'host1': 'RVS_REPO_STATUS:1'}),
            ]
        )
        installed, _ = install_rvs._try_apt_install_rvs(orch, _rvs_config(), '/opt/rocm/core-10.0', '', 10)
        self.assertFalse(installed)
        self.assertFalse(_ran_apt(orch))

    def test_rocm10_package_not_found_falls_back(self):
        orch = self._new_repo_orch(install_output='E: Unable to locate package amdrocm10-rvs')
        config = _rvs_config()
        installed, root = install_rvs._try_apt_install_rvs(orch, config, '/opt/rocm/core-10.0', '', 10)
        self.assertFalse(installed)
        self.assertEqual(root, '/opt/rocm/core-10.0')
        self.assertEqual(config, _rvs_config())

    def test_rocm10_install_that_leaves_no_binary_falls_back(self):
        orch = _router(
            [
                _PRIVILEGED,
                ('/etc/os-release', {'host1': 'RVS_DISTRO:ubuntu2404'}),
                ('RVS_REPO_STATUS', {'host1': 'RVS_REPO_STATUS:0'}),
                ('apt-get install', {'host1': 'ok'}),
                ('test -x', {'host1': {'exit_code': 1}}),
            ]
        )
        installed, root = install_rvs._try_apt_install_rvs(orch, _rvs_config(), '/opt/rocm/core-10.0', '', 10)
        self.assertFalse(installed)
        self.assertEqual(root, '/opt/rocm/core-10.0')

    def test_legacy_rocm_installs_rocm_validation_suite_from_the_configured_repo(self):
        orch = _router([_PRIVILEGED, ('which rvs', {'host1': '/opt/rocm/bin/rvs'})])
        config = {'path': '/opt/rocm/core-7.14/bin', 'config_path_mi300x': '', 'config_path_default': ''}
        installed, root = install_rvs._try_apt_install_rvs(orch, config, '/opt/rocm/core-7.14', '', 7)
        self.assertTrue(installed)
        self.assertEqual(root, '/opt/rocm')
        self.assertIn('apt-get install -y rocm-validation-suite', orch.commands)
        self.assertFalse(any(install_rvs._NEW_REPO_URL in c for c in orch.commands))

    def test_apt_permission_errors_count_as_a_failed_install(self):
        for output in (
            'E: Could not open lock file /var/lib/dpkg/lock-frontend - open (13: Permission denied)',
            'E: Unable to acquire the dpkg frontend lock (/var/lib/dpkg/lock-frontend), are you root?',
        ):
            with self.subTest(output=output):
                orch = self._new_repo_orch(install_output=output)
                installed, root = install_rvs._try_apt_install_rvs(orch, _rvs_config(), '/opt/rocm/core-10.0', '', 10)
                self.assertFalse(installed)
                self.assertEqual(root, '/opt/rocm/core-10.0')


class TestPackageInstallBlocker(unittest.TestCase):
    def _blocker(self, answers, sudo_prefix='sudo -n '):
        return install_rvs._package_install_blocker(_router([('RVS_PKG_ENV', answers)]), sudo_prefix)

    def test_root_or_sudo_with_apt_on_every_node_is_not_blocked(self):
        self.assertEqual(self._blocker({'n1': 'RVS_PKG_ENV:root:apt:yes', 'n2': 'RVS_PKG_ENV:user:apt:yes'}), '')

    def test_node_without_root_or_sudo_is_named(self):
        reason = self._blocker({'n1': 'RVS_PKG_ENV:user:apt:yes', 'n2': 'RVS_PKG_ENV:user:apt:no'})
        self.assertIn('n2: passwordless sudo is not available', reason)
        self.assertNotIn('n1', reason)

    def test_without_a_sudo_prefix_a_non_root_node_is_named(self):
        reason = self._blocker({'n1': 'RVS_PKG_ENV:root:apt:no', 'n2': 'RVS_PKG_ENV:user:apt:no'}, sudo_prefix='')
        self.assertIn('n2: not root and no passwordless sudo', reason)
        self.assertNotIn('n1', reason)

    def test_root_without_sudo_is_blocked_when_the_install_uses_a_sudo_prefix(self):
        reason = self._blocker({'n1': 'RVS_PKG_ENV:root:apt:no'})
        self.assertIn('n1: passwordless sudo is not available', reason)

    def test_node_without_apt_get_is_named(self):
        self.assertIn('n1: apt-get is not installed', self._blocker({'n1': 'RVS_PKG_ENV:root:none:yes'}))

    def test_sudo_the_install_will_not_use_does_not_count(self):
        reason = self._blocker({'n1': 'RVS_PKG_ENV:user:apt:yes'}, sudo_prefix='')
        self.assertIn('n1: has passwordless sudo, but the cluster-wide sudo check found none', reason)

    def test_root_needs_no_sudo_prefix(self):
        self.assertEqual(self._blocker({'n1': 'RVS_PKG_ENV:root:apt:no'}, sudo_prefix=''), '')

    def test_node_that_cannot_be_checked_blocks(self):
        self.assertIn('n1: could not check', self._blocker({'n1': ''}))

    def test_no_answers_block(self):
        self.assertIn('no node answered', self._blocker({}))

    def test_blocked_install_falls_back_with_the_reason_and_runs_no_package_command(self):
        orch = _router([('RVS_PKG_ENV', {'host1': 'RVS_PKG_ENV:user:apt:no'})])
        with self.assertLogs(install_rvs.log.name, level='WARNING') as logs:
            installed, root = install_rvs._try_apt_install_rvs(orch, _rvs_config(), '/opt/rocm/core-10.0', '', 10)
        self.assertFalse(installed)
        self.assertEqual(root, '/opt/rocm/core-10.0')
        self.assertFalse(_ran_apt(orch) or any('tee' in c for c in orch.commands))
        message = ' '.join(logs.output)
        self.assertIn('RVS tarball install instead of the package install', message)
        self.assertIn('host1: not root and no passwordless sudo', message)

    def test_blocked_legacy_install_also_falls_back(self):
        orch = _router([('RVS_PKG_ENV', {'host1': 'RVS_PKG_ENV:root:none:yes'})])
        installed, _ = install_rvs._try_apt_install_rvs(orch, _rvs_config(), '/opt/rocm/core-7.14', '', 7)
        self.assertFalse(installed)
        self.assertFalse(any('apt-get install' in c for c in orch.commands))


class TestTarballSudoPrefix(unittest.TestCase):
    def _prefix(self, answers, sudo_prefix='sudo -n '):
        orch = _router([('RVS_PKG_ENV', answers)])
        return install_rvs._tarball_sudo_prefix(orch, sudo_prefix), orch

    def test_sudo_prefix_is_kept_when_every_node_has_sudo(self):
        prefix, _ = self._prefix({'n1': 'RVS_PKG_ENV:user:apt:yes', 'n2': 'RVS_PKG_ENV:root:none:yes'})
        self.assertEqual(prefix, 'sudo -n ')

    def test_one_node_without_sudo_drops_the_prefix_for_the_whole_cluster(self):
        with self.assertLogs(install_rvs.log.name, level='WARNING') as logs:
            prefix, _ = self._prefix({'n1': 'RVS_PKG_ENV:user:apt:yes', 'n2': 'RVS_PKG_ENV:user:apt:no'})
        self.assertEqual(prefix, '')
        message = ' '.join(logs.output)
        self.assertIn('under git_install_path on every node', message)
        self.assertIn('n2: passwordless sudo is not available', message)
        self.assertNotIn('n1:', message)

    def test_a_node_that_cannot_be_checked_drops_the_prefix(self):
        prefix, _ = self._prefix({'n1': 'RVS_PKG_ENV:user:apt:yes', 'n2': ''})
        self.assertEqual(prefix, '')

    def test_no_answers_drop_the_prefix(self):
        prefix, _ = self._prefix({})
        self.assertEqual(prefix, '')

    def test_no_prefix_means_no_probe(self):
        prefix, orch = self._prefix({'n1': 'RVS_PKG_ENV:root:apt:yes'}, sudo_prefix='')
        self.assertEqual(prefix, '')
        orch.exec.assert_not_called()

    def test_tarball_install_goes_to_git_install_path_everywhere_when_one_node_lacks_sudo(self):
        orch = _router(
            [
                ('RVS_PKG_ENV', {'n1': 'RVS_PKG_ENV:user:apt:yes', 'n2': 'RVS_PKG_ENV:user:apt:no'}),
                ('wget', {'n1': 'RVS_INSTALL_STATUS:0', 'n2': 'RVS_INSTALL_STATUS:0'}),
            ]
        )
        config = _rvs_config()
        with patch.object(install_rvs, 'fail_test') as fail_test:
            root = install_rvs._install_rvs_tarball(
                orch, config, '/opt/rocm/core-10.0', f'{TMP}/install', 'sudo -n ', rocm_major=10
            )
        fail_test.assert_not_called()
        self.assertEqual(root, f'{TMP}/install')
        install_cmd = next(c for c in orch.commands if 'wget' in c)
        self.assertNotIn('sudo', install_cmd)
        self.assertIn(f'-C {TMP}/install', install_cmd)
        self.assertEqual(config['path'], f'{TMP}/install/bin')


class TestInstallRvsMixedRocmMajors(unittest.TestCase):
    def test_nodes_on_different_majors_fail_the_install_before_any_install_step(self):
        orch = _router([('.info/version', {'n1': '10.0.0\n', 'n2': '7.2.0\n'})])
        config = _rvs_config()
        config['rocm_path'] = '/opt/rocm'
        with (
            patch.object(install_rvs, 'fail_test') as fail_test,
            patch.object(install_rvs, 'update_test_result', side_effect=RuntimeError('stop')),
            self.assertRaises(RuntimeError),
        ):
            install_rvs.test_install_rvs(orch, config)
        fail_test.assert_called_once()
        self.assertIn('different ROCm major versions', fail_test.call_args.args[0])
        self.assertFalse(any('wget' in c or 'apt-get' in c for c in orch.commands))
