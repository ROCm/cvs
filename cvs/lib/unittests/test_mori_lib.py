'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.
'''

# Unit tests for cvs/lib/mori_lib.py: inline env from the config, command bounds
# (remote timeout beats the CVS timeout), baremetal safety, and the I/O
# launch/poll/kill flow against a recording fake orch.

import os
import re
import shutil
import socket
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from cvs.lib import globals
from cvs.lib.mori_lib import (
    CHECK_DONE,
    IO_EXIT_MARKER,
    MORI_IN_DIR,
    REMOTE_TIMEOUT_MARKER,
    MoriBenchmark,
    apt_packages,
    build_cmd,
    built_commit,
    checkout_cmd,
    deps_check_cmd,
    env_mori_check_cmd,
    io_initiator,
    io_target,
    parse_missing,
    parse_pretty_tables_multi_rank,
    storage_layout,
    verify_build_cmd,
)
from cvs.unittests.support import run_trusted


def _table(avg_bw_header='Avg Bw (GB/s)', avg_bw='44.00', avg_lat='1525.20'):
    sep = '+-------------+-----------+----------------+---------------+---------------+--------------+--------------+'
    return '\n'.join(
        [
            'RDMA Benchmark: Initiator Rank 0',
            sep,
            f'| MsgSize (B) | BatchSize | TotalSize (MB) | Max BW (GB/s) | {avg_bw_header} | Min Lat (us) | Avg Lat (us) |',
            sep,
            f'|    524288   |    128    |     67.11      |     48.00     |     {avg_bw}     |   1398.10    |   {avg_lat}    |',
            sep,
        ]
    )


def _mori_dict(**overrides):
    d = {
        'master_addr': '',
        'master_port': '1234',
        'mori_dir': '/sgl-workspace/mori',
        'env': {
            'NCCL_SOCKET_IFNAME': 'eno0',
            'GLOO_SOCKET_IFNAME': 'eno0',
            'MORI_RDMA_DEVICES': 'rdma0,rdma1',
            'LD_LIBRARY_PATH': '/torch/lib:$LD_LIBRARY_PATH',
        },
        'log_dir': '/home/u/LOGS/mori',
        'expected_results': {'ibgda_write': {}, 'io_read': {}, 'io_write': {}},
    }
    d.update(overrides)
    return d


def _default_responder(cmd, host):
    if 'ibv_devinfo' in cmd:
        return 'hca_id: rdma0\nhca_id: rdma1\n'
    if IO_EXIT_MARKER in cmd and 'grep' in cmd:
        return f'{IO_EXIT_MARKER}0'
    if cmd.startswith('cat '):
        return _table()
    if 'shmem/test_api.py' in cmd:
        return '5 PASSED'
    if 'concurrent_put' in cmd:
        return 'PASSED'
    if 'dist_write' in cmd:
        return 'Index Size(B) bw(GB) Time(ms) Rate(Mpps)\n0 33554432 46.10 0.73 0.01'
    return ''


class _BaremetalFakeOrch:
    """Records commands. Like BaremetalOrchestrator, ``exec_cmd_list`` goes through the ``all`` host handle."""

    orchestrator_type = 'baremetal'

    def __init__(self, hosts=('n0', 'n1'), responder=None, exit_code=0):
        self.hosts = list(hosts)
        self.head_node = self.hosts[0]
        self.responder = responder or _default_responder
        self.exit_code = exit_code
        self.exec_calls = []
        self.cmd_list_calls = []
        self.all = MagicMock()
        self.all.exec_cmd_list.side_effect = self._run_cmd_list

    def exec(self, cmd, hosts=None, timeout=None, detailed=False, print_console=True):
        self.exec_calls.append({'cmd': cmd, 'hosts': hosts, 'timeout': timeout})
        out = {}
        for host in hosts or self.hosts:
            text = self.responder(cmd, host)
            out[host] = {'output': text, 'exit_code': self.exit_code} if detailed else text
        return out

    def exec_cmd_list(self, cmd_list, timeout=None, print_console=True):
        return self.all.exec_cmd_list(cmd_list, timeout=timeout, print_console=print_console)

    def _run_cmd_list(self, cmd_list, timeout=None, print_console=True):
        self.cmd_list_calls.append({'cmds': list(cmd_list), 'timeout': timeout})
        return {host: self.responder(cmd, host) for host, cmd in zip(self.hosts, cmd_list)}

    def all_commands(self):
        cmds = [c['cmd'] for c in self.exec_calls]
        for call in self.cmd_list_calls:
            cmds.extend(call['cmds'])
        return cmds


class _ContainerFakeOrch(_BaremetalFakeOrch):
    orchestrator_type = 'container'

    def exec_cmd_list(self, cmd_list, timeout=None, print_console=True):
        return self._run_cmd_list(cmd_list, timeout=timeout, print_console=print_console)


_FAKE_DNS = {'a': '10.0.0.1', 'b': '10.0.0.2', 'n0': '10.0.1.0', 'n1': '10.0.1.1', 'n2': '10.0.1.2', 'n3': '10.0.1.3'}


def _fake_gethostbyname(host):
    if host not in _FAKE_DNS:
        raise socket.gaierror(-2, 'Name or service not known')
    return _FAKE_DNS[host]


class _MoriBenchCase(unittest.TestCase):
    """Resets ``globals.error_list`` and patches out ``time.sleep`` and DNS around each test."""

    def setUp(self):
        globals.error_list = []
        self._sleep = patch('cvs.lib.mori_lib.time.sleep')
        self.sleep = self._sleep.start()
        self._dns = patch('cvs.lib.mori_lib.socket.gethostbyname', side_effect=_fake_gethostbyname)
        self.dns = self._dns.start()

    def tearDown(self):
        self._dns.stop()
        self._sleep.stop()
        globals.error_list = []

    def _run_every_step(self, bench):
        bench.create_run_log_dir()
        bench.check_ibv_devices()
        bench.install_packages()
        bench.run_shmem_apitest()
        bench.run_concurrent_put_threads()
        bench.run_concurrent_put_imm_threads()
        bench.run_concurrent_put_signal_thread()
        bench.run_ibgda_dist_write()
        bench.run_mori_torch_io_test(op_type='read', buffer_size=16384, transfer_batch_size=128)
        # fail_test() doesn't raise, so without this a step that stopped passing would go unnoticed.
        self.assertEqual(globals.error_list, [])


class TestIoInitiator(unittest.TestCase):
    def test_master_addr_wins_and_empty_falls_back_to_head_node(self):
        orch = _BaremetalFakeOrch(hosts=('n0', 'n1'))
        for value, expected in (('n1', 'n1'), ('', 'n0'), (None, 'n0')):
            with self.subTest(master_addr=value):
                self.assertEqual(io_initiator({'master_addr': value}, orch), expected)
        self.assertEqual(io_initiator({}, orch), 'n0')

    def test_benchmark_launches_rank_zero_on_the_initiator(self):
        orch = _BaremetalFakeOrch(hosts=('n0', 'n1'))
        bench = MoriBenchmark(orch, _mori_dict(master_addr='n1'))
        self.assertEqual(bench.master_addr, 'n1')
        self.assertEqual(bench.io_rank_hosts(), ['n1', 'n0'])


class TestIoTarget(unittest.TestCase):
    def test_io_target_is_the_host_after_the_initiator(self):
        hosts = ['n0', 'n1', 'n2', 'n3']
        for initiator, target in (('n0', 'n1'), ('n1', 'n2'), ('n3', 'n0')):
            with self.subTest(initiator=initiator):
                self.assertEqual(io_target(hosts, initiator), target)

    def test_io_target_is_none_without_a_pair(self):
        for hosts, initiator in ((['n0', 'n1'], 'other'), (['n0'], 'n0'), ([], 'n0')):
            with self.subTest(hosts=hosts, initiator=initiator):
                self.assertIsNone(io_target(hosts, initiator))


class TestEnvPrefix(unittest.TestCase):
    def _run(self, prefix):
        env = {'PATH': '/usr/bin:/bin', 'PYTHONPATH': '/pre', 'LD_LIBRARY_PATH': '/ld'}
        script = (
            prefix + 'printf "%s|%s|%s|%s" "$PYTHONPATH" "$LD_LIBRARY_PATH" "$MORI_RDMA_DEVICES" "$GLOO_SOCKET_IFNAME"'
        )
        return run_trusted(['bash', '-c', script], env=env, capture_output=True, text=True, check=True).stdout

    def _bench(self, mori_dir, env):
        return MoriBenchmark(_BaremetalFakeOrch(), _mori_dict(mori_dir=mori_dir, env=env))

    def test_config_env_expands_in_the_executing_shell(self):
        # $PYTHONPATH / $LD_LIBRARY_PATH must stay literal until the remote shell runs the command.
        env = {
            'LD_LIBRARY_PATH': '/torch/lib:$LD_LIBRARY_PATH',
            'MORI_RDMA_DEVICES': 'rdma0,rdma1',
            'GLOO_SOCKET_IFNAME': 'eno0',
        }
        prefix = self._bench('/opt/mori dir', env).env_prefix
        self.assertEqual(self._run(prefix), '/opt/mori dir/site:/opt/mori dir:/pre|/torch/lib:/ld|rdma0,rdma1|eno0')

    def test_code_adds_only_pythonpath(self):
        prefix = self._bench('/m', {}).env_prefix
        self.assertEqual(self._run(prefix), '/m/site:/m:/pre|/ld||')
        self.assertEqual(re.findall(r'export (\w+)=', prefix), ['PYTHONPATH'])

    def test_site_comes_first_and_stacks_on_env_pythonpath(self):
        prefix = self._bench('/m', {'PYTHONPATH': '/x:$PYTHONPATH'}).env_prefix
        self.assertEqual(self._run(prefix).split('|')[0], '/m/site:/m:/x:/pre')

    def test_missing_env_block_still_builds_a_runnable_prefix(self):
        d = _mori_dict()
        del d['env']
        bench = MoriBenchmark(_BaremetalFakeOrch(), d)
        self.assertEqual(self._run(bench.env_prefix), '/sgl-workspace/mori/site:/sgl-workspace/mori:/pre|/ld||')


def _bash(script, env=None, cwd=None):
    return run_trusted(['bash', '-c', script], env=env, cwd=cwd, capture_output=True, text=True)


class TestParseMissing(unittest.TestCase):
    def test_missing_lines_are_read_per_node(self):
        out = {
            'n0': f'{CHECK_DONE}\n',
            'n1': f'MISSING:git\nMISSING:verbs.h\n{CHECK_DONE}',
        }
        self.assertEqual(parse_missing(out), {'n0': [], 'n1': ['git', 'verbs.h']})

    def test_node_whose_check_did_not_finish_counts_as_failed(self):
        self.assertEqual(
            parse_missing({'n0': '', 'n1': None, 'n2': 'MISSING:git'}), {'n0': None, 'n1': None, 'n2': None}
        )

    def _missing_with_files(self, *present):
        # A shell function named test shadows the builtin, so the check sees only these files.
        exists = ' || '.join(f'[ "$2" = {path} ]' for path in present) or 'false'
        out = _bash(f'test() {{ [ "$1" = -f ] && {{ {exists}; }}; }}; ' + deps_check_cmd()).stdout
        return parse_missing({'n0': out})['n0']

    def test_pci_header_in_either_include_dir_is_found(self):
        for path in ('/usr/include/pci/pci.h', '/usr/include/x86_64-linux-gnu/pci/pci.h'):
            with self.subTest(path=path):
                self.assertNotIn('pci.h', self._missing_with_files(path))

    def test_pci_header_in_neither_include_dir_is_missing(self):
        self.assertIn('pci.h', self._missing_with_files('/usr/include/numa.h'))

    def test_deps_check_prints_done_after_its_checks(self):
        out = _bash('export PATH=/nonexistent ROCM_PATH=/nonexistent; ' + deps_check_cmd()).stdout
        missing = parse_missing({'n0': out})['n0']
        self.assertIn('git', missing)
        self.assertIn('hipcc', missing)
        self.assertTrue(out.rstrip().endswith(CHECK_DONE))


class TestAptPackages(unittest.TestCase):
    def test_only_missing_items_are_installed(self):
        self.assertEqual(apt_packages(['mpicc', 'verbs.h']), ['libibverbs-dev', 'libopenmpi-dev'])

    def test_rocm_torch_python_and_nic_items_are_never_mapped(self):
        self.assertEqual(apt_packages(['hipcc', 'hip-lang', 'torch', 'pip', 'libibverbs']), [])

    def test_nothing_missing_installs_nothing(self):
        self.assertEqual(apt_packages([]), [])


class TestStorageLayout(unittest.TestCase):
    def test_every_node_seeing_the_marker_is_shared(self):
        self.assertEqual(storage_layout({'n0': True, 'n1': True, 'n2': True}, 'n0'), 'shared')

    def test_only_the_head_seeing_it_is_local(self):
        self.assertEqual(storage_layout({'n0': True, 'n1': False, 'n2': False}, 'n0'), 'local')

    def test_some_nodes_seeing_it_raises_naming_the_others(self):
        with self.assertRaises(ValueError) as ctx:
            storage_layout({'n0': True, 'n1': True, 'n2': False, 'n3': False}, 'n0')
        self.assertIn('n2, n3', str(ctx.exception))
        self.assertNotIn('n1', str(ctx.exception))

    def test_head_not_seeing_its_own_marker_raises(self):
        with self.assertRaises(ValueError) as ctx:
            storage_layout({'n0': False, 'n1': False}, 'n0')
        self.assertIn('n0', str(ctx.exception))

    def test_single_node_is_shared(self):
        self.assertEqual(storage_layout({'n0': True}, 'n0'), 'shared')


class _TmpDirCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)


class TestEnvMoriGuard(_TmpDirCase):
    def _check(self, pythonpath):
        mori_dir = os.path.join(self.tmp, 'mori')
        os.makedirs(os.path.join(mori_dir, 'python', 'mori'))
        open(os.path.join(mori_dir, 'python', 'mori', '__init__.py'), 'w').close()
        os.makedirs(os.path.join(self.tmp, 'other', 'mori'))
        open(os.path.join(self.tmp, 'other', 'mori', '__init__.py'), 'w').close()
        env = {'PATH': os.environ['PATH'], 'PYTHONPATH': pythonpath.format(tmp=self.tmp)}
        result = _bash(env_mori_check_cmd(mori_dir), env=env, cwd=os.path.join(mori_dir, 'python'))
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def test_mori_under_mori_dir_trips_the_guard(self):
        self.assertIn(MORI_IN_DIR, self._check('{tmp}/mori/python'))

    def test_mori_elsewhere_passes(self):
        self.assertNotIn(MORI_IN_DIR, self._check('{tmp}/other'))

    def test_no_mori_passes_even_from_inside_mori_dir(self):
        self.assertNotIn(MORI_IN_DIR, self._check(''))

    def test_namespace_package_mori_is_found_by_its_search_location(self):
        for where, trips in (('ns_in', True), ('ns_out', False)):
            with self.subTest(where=where):
                root = os.path.join(self.tmp, 'mori' if trips else 'elsewhere', where)
                os.makedirs(os.path.join(root, 'mori'))
                out = self._check(root)
                self.assertEqual(MORI_IN_DIR in out, trips, out)
                shutil.rmtree(os.path.join(self.tmp, 'mori'))
                shutil.rmtree(os.path.join(self.tmp, 'other'))

    def test_spec_with_no_origin_or_search_location_reports_no_location(self):
        # importlib lets a finder return a bare spec; the guard must still print instead of raising.
        hook = os.path.join(self.tmp, 'hook')
        os.makedirs(hook)
        with open(os.path.join(hook, 'sitecustomize.py'), 'w') as f:
            f.write(
                'import importlib.machinery, sys\n'
                'class _Bare:\n'
                '    def find_spec(self, name, path=None, target=None):\n'
                '        return importlib.machinery.ModuleSpec(name, None) if name == "mori" else None\n'
                'sys.meta_path.insert(0, _Bare())\n'
            )
        self.assertIn('MORI_AT=None', self._check('{tmp}/hook'))


class TestCheckoutCmd(_TmpDirCase):
    def setUp(self):
        super().setUp()
        self.repo = os.path.join(self.tmp, 'repo')
        git = 'git -c user.name=t -c user.email=t@example.com'
        result = _bash(
            f'git init -q {self.repo} && cd {self.repo} && git checkout -q -b main && '
            f'echo 1 > f && git add f && {git} commit -qm one && git tag v1 && '
            f'echo 2 > f && {git} commit -qam two'
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.mori_dir = os.path.join(self.tmp, 'mori')
        self.missing_repo = os.path.join(self.tmp, 'no-such-repo')

    def _checkout(self, ref, url=None):
        result = _bash(checkout_cmd(self.mori_dir, url or self.repo, ref))
        self.assertEqual(result.returncode, 0, result.stderr)
        with open(os.path.join(self.mori_dir, 'f')) as f:
            return f.read().strip()

    def test_corrected_git_url_recovers_after_a_failed_first_clone(self):
        self.assertNotEqual(_bash(checkout_cmd(self.mori_dir, self.missing_repo, 'main')).returncode, 0)
        self.assertEqual(self._checkout('main'), '2')

    def test_rerun_fetches_new_commits_and_tags(self):
        self._checkout('main')
        git = 'git -c user.name=t -c user.email=t@example.com'
        _bash(f'cd {self.repo} && echo 3 > f && {git} commit -qam three && git tag v3')
        self.assertEqual(self._checkout('main'), '3')
        self.assertEqual(self._checkout('v1'), '1')
        self.assertEqual(self._checkout('v3'), '3')

    def test_unreachable_remote_falls_back_to_the_existing_checkout(self):
        self._checkout('main')
        self.assertEqual(self._checkout('v1', url=self.missing_repo), '1')

    def test_clones_a_missing_directory_at_the_branch_head(self):
        self.assertEqual(self._checkout('main'), '2')

    def test_clones_into_a_directory_holding_only_the_storage_marker(self):
        os.makedirs(self.mori_dir)
        open(os.path.join(self.mori_dir, '.cvs_storage_probe'), 'w').close()
        self.assertEqual(self._checkout('v1'), '1')

    def test_existing_checkout_switches_to_the_ref(self):
        self._checkout('main')
        self.assertEqual(self._checkout('v1'), '1')
        self.assertEqual(self._checkout('main'), '2')


class TestBuildCmd(_TmpDirCase):
    def setUp(self):
        super().setUp()
        fake_bin = os.path.join(self.tmp, 'bin')
        os.makedirs(fake_bin)
        self.pip_ran = os.path.join(self.tmp, 'pip_ran')
        with open(os.path.join(fake_bin, 'python3'), 'w') as f:
            f.write(f'#!/bin/sh\ntouch {self.pip_ran}\necho "BUILD_EXAMPLES=$BUILD_EXAMPLES $*"\nexit 3\n')
        os.chmod(os.path.join(fake_bin, 'python3'), 0o700)
        self.mori_dir = os.path.join(self.tmp, 'mori')
        os.makedirs(self.mori_dir)
        self.env = {'PATH': f'{fake_bin}:{os.environ["PATH"]}'}

    def _sh(self, cmd):
        # On managed compute the HTTP agent runs commands through /bin/sh, which is dash on Ubuntu.
        return run_trusted(['sh', '-c', cmd], env=self.env, capture_output=True, text=True)

    def test_builds_examples_into_site_and_tees_to_the_log_under_sh(self):
        log_dir = os.path.join(self.tmp, 'logs')
        result = self._sh(build_cmd(self.mori_dir, log_dir))
        self.assertEqual(result.returncode, 3, result.stderr)
        (log_name,) = os.listdir(log_dir)
        self.assertTrue(log_name.startswith('install_mori_') and log_name.endswith('.log'), log_name)
        with open(os.path.join(log_dir, log_name)) as f:
            logged = f.read()
        self.assertIn(f'BUILD_EXAMPLES=ON -m pip install --upgrade --target {self.mori_dir}/site .', logged)
        self.assertIn('MoRI commit', logged)

    def test_log_dir_that_cannot_be_created_stops_before_the_build(self):
        not_a_dir = os.path.join(self.tmp, 'file')
        open(not_a_dir, 'w').close()
        result = self._sh(build_cmd(self.mori_dir, os.path.join(not_a_dir, 'logs')))
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(os.path.exists(self.pip_ran))


class TestVerifyBuildCmd(_TmpDirCase):
    def test_reports_each_missing_example_and_the_site_import(self):
        mori_dir = os.path.join(self.tmp, 'mori')
        os.makedirs(os.path.join(mori_dir, 'build', 'examples'))
        for name in ('dist_write', 'concurrent_put_thread', 'concurrent_put_imm_thread'):
            path = os.path.join(mori_dir, 'build', 'examples', name)
            open(path, 'w').close()
            os.chmod(path, 0o700)
        out = _bash(verify_build_cmd(mori_dir), env={'PATH': os.environ['PATH']}).stdout
        self.assertEqual(parse_missing({'n0': out})['n0'], ['build/examples/concurrent_put_signal_thread', 'site/mori'])

    def test_complete_build_reports_nothing(self):
        mori_dir = os.path.join(self.tmp, 'mori')
        os.makedirs(os.path.join(mori_dir, 'build', 'examples'))
        for name in (
            'dist_write',
            'concurrent_put_thread',
            'concurrent_put_imm_thread',
            'concurrent_put_signal_thread',
        ):
            path = os.path.join(mori_dir, 'build', 'examples', name)
            open(path, 'w').close()
            os.chmod(path, 0o700)
        os.makedirs(os.path.join(mori_dir, 'site', 'mori'))
        open(os.path.join(mori_dir, 'site', 'mori', '__init__.py'), 'w').close()
        for spelling in (mori_dir, mori_dir + '/', os.path.join(self.tmp, '.', 'mori')):
            with self.subTest(mori_dir=spelling):
                out = _bash(verify_build_cmd(spelling), env={'PATH': os.environ['PATH']}).stdout
                self.assertEqual(parse_missing({'n0': out})['n0'], [])


class TestBuiltCommit(unittest.TestCase):
    def _orch(self, out):
        orch = MagicMock()
        orch.exec_on_head.return_value = {'n0': out}
        return orch

    def test_returns_the_head_nodes_short_commit(self):
        orch = self._orch('38dbdd8f\n')
        self.assertEqual(built_commit(orch, '/m dir'), '38dbdd8f')
        self.assertIn("git -C '/m dir' rev-parse --short HEAD", orch.exec_on_head.call_args.args[0])

    def test_not_a_checkout_returns_none(self):
        for out in ('', 'fatal: not a git repository'):
            with self.subTest(out=out):
                self.assertIsNone(built_commit(self._orch(out), '/m'))


class TestParsePrettyTables(unittest.TestCase):
    def test_both_avg_bw_header_spellings_parse(self):
        for header in ('Avg Bw (GB/s)', 'Avg BW (GB/s)'):
            rows = parse_pretty_tables_multi_rank(_table(avg_bw_header=header))['ranks'][0]['rows']
            self.assertEqual(rows[0]['Avg_BW_GBps'], 44.0)
            self.assertEqual(rows[0]['MsgSize_B'], 524288)

    def test_unknown_header_still_raises(self):
        with self.assertRaises(KeyError):
            parse_pretty_tables_multi_rank(_table(avg_bw_header='Mean BW (GB/s)'))


class TestMoriBenchmarkCommands(_MoriBenchCase):
    def test_no_command_uses_docker_in_either_mode(self):
        # Container mode must go through orch.exec (which wraps docker exec itself), never a hand-built wrapper.
        for orch in (_ContainerFakeOrch(), _BaremetalFakeOrch()):
            self._run_every_step(MoriBenchmark(orch, _mori_dict()))
            for cmd in orch.all_commands():
                self.assertNotIn('docker', cmd)
                self.assertNotIn('mori_env_script', cmd)

    def test_baremetal_never_installs_packages_or_touches_host_ibverbs(self):
        orch = _BaremetalFakeOrch()
        bench = MoriBenchmark(orch, _mori_dict())
        self.assertFalse(bench.install_packages())
        self.assertEqual(orch.exec_calls, [])
        self._run_every_step(bench)
        for cmd in orch.all_commands():
            self.assertNotIn('pip', cmd)
            self.assertNotIn('libbnxt', cmd)
            self.assertNotIn('sudo', cmd)

    def test_container_installs_prettytable_inside_container(self):
        orch = _ContainerFakeOrch()
        self.assertTrue(MoriBenchmark(orch, _mori_dict()).install_packages())
        self.assertEqual(len(orch.exec_calls), 1)
        self.assertIn('pip3 install prettytable', orch.exec_calls[0]['cmd'])

    def test_every_exec_has_a_timeout(self):
        orch = _ContainerFakeOrch()
        self._run_every_step(MoriBenchmark(orch, _mori_dict()))
        self.assertTrue(orch.exec_calls)
        for call in orch.exec_calls + orch.cmd_list_calls:
            self.assertIsNotNone(call['timeout'], call)

    def test_benchmark_commands_carry_env_cd_and_per_host_log(self):
        orch = _ContainerFakeOrch()
        bench = MoriBenchmark(orch, _mori_dict())
        bench.run_shmem_apitest()
        cmd = orch.exec_calls[0]['cmd']
        self.assertTrue(cmd.startswith(bench.env_prefix))
        self.assertIn('cd /sgl-workspace/mori && ', cmd)
        self.assertIn('pytest -vvv ./tests/python/shmem/test_api.py', cmd)
        # Per-host log names keep hosts from overwriting each other on a shared log_dir.
        self.assertTrue(cmd.endswith(f' 2>&1 | tee {bench.run_log_dir}/shmem_api_$(hostname).log'))
        self.assertTrue(bench.run_log_dir.startswith('/home/u/LOGS/mori/'))

    def test_remote_bound_expires_before_cvs_timeout(self):
        # A CVS-side timeout alone leaves the remote command running (seen with the baremetal shmem pytest).
        orch = _ContainerFakeOrch()
        self._run_every_step(MoriBenchmark(orch, _mori_dict()))
        bounded = {}
        for call in orch.exec_calls:
            m = re.search(r'timeout -k (\d+) (\d+) bash -c', call['cmd'])
            if m:
                kill_after, remote = int(m.group(1)), int(m.group(2))
                self.assertLess(remote + kill_after, call['timeout'], call['cmd'][:120])
                bounded[call['cmd']] = remote
        for name in (
            'shmem/test_api.py',
            'concurrent_put_thread',
            'concurrent_put_imm_thread',
            'concurrent_put_signal_thread',
            'dist_write',
            'pip3 install prettytable',
        ):
            self.assertTrue(any(name in cmd for cmd in bounded), name)

    def test_timeout_not_above_margin_is_rejected(self):
        # Otherwise the remote bound could outlive the CVS-side timeout it exists to beat.
        bench = MoriBenchmark(_ContainerFakeOrch(), _mori_dict())
        for bad in (0, 5, MoriBenchmark.REMOTE_TIMEOUT_MARGIN):
            with self.assertRaises(ValueError):
                bench._bounded('true', bad)

    def test_log_dir_mkdir_failure_is_reported_per_node(self):
        orch = _ContainerFakeOrch(exit_code=1)
        MoriBenchmark(orch, _mori_dict()).create_run_log_dir()
        self.assertEqual(len(globals.error_list), 2)
        self.assertIn('node n0', globals.error_list[0])

    def test_missing_ibv_device_fails_with_node(self):
        orch = _ContainerFakeOrch(
            responder=lambda cmd, host: 'hca_id: rdma0' if host == 'n1' else 'hca_id: rdma0 rdma1'
        )
        MoriBenchmark(orch, _mori_dict()).check_ibv_devices()
        self.assertEqual(len(globals.error_list), 1)
        self.assertIn('rdma1', globals.error_list[0])
        self.assertIn('node n1', globals.error_list[0])

    def test_unset_mori_rdma_devices_fails_without_running_ibv_devinfo(self):
        # An empty device list would otherwise pass the check vacuously.
        orch = _ContainerFakeOrch()
        MoriBenchmark(orch, _mori_dict(env={'NCCL_SOCKET_IFNAME': 'eno0'})).check_ibv_devices()
        self.assertEqual(len(globals.error_list), 1)
        self.assertIn('MORI_RDMA_DEVICES', globals.error_list[0])
        self.assertEqual(orch.exec_calls, [])


class TestRemoteBoundInBash(unittest.TestCase):
    """Runs the generated command in a real bash to prove the bound kills the whole tree."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.tmp, 'mori'))
        self.bench = MoriBenchmark(
            _BaremetalFakeOrch(),
            _mori_dict(mori_dir=os.path.join(self.tmp, 'mori'), log_dir=os.path.join(self.tmp, 'logs'), env={}),
        )
        os.makedirs(self.bench.run_log_dir)
        self.tag = f'{os.getpid()}{id(self) % 100000}'

    def tearDown(self):
        run_trusted(['pkill', '-9', '-f', f'[s]leep 300.{self.tag}'], check=False)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _run(self, inner, timeout):
        cmd = self.bench._mori_cmd(inner, timeout=timeout, log_name='probe')
        return run_trusted(['bash', '-c', cmd], capture_output=True, text=True, check=False).stdout

    def _alive(self):
        out = run_trusted(['pgrep', '-f', f'[s]leep 300.{self.tag}'], capture_output=True, text=True).stdout
        return out.split()

    def test_expired_bound_kills_children_and_keeps_output(self):
        # A child and a detached grandchild in the same process group, like pytest's spawned ranks.
        # Their fds are redirected so a regression fails fast instead of holding the tee open.
        inner = f'echo started; (sleep 300.{self.tag} >/dev/null 2>&1 &) ; sleep 300.{self.tag} >/dev/null 2>&1'
        margin = MoriBenchmark.REMOTE_TIMEOUT_MARGIN
        out = self._run(inner, timeout=margin + 1)
        self.assertIn('started', out)
        self.assertIn(f'{REMOTE_TIMEOUT_MARKER}1s rc=124', out)
        self.assertEqual(self._alive(), [])
        logs = os.listdir(self.bench.run_log_dir)
        self.assertEqual(len(logs), 1)
        with open(os.path.join(self.bench.run_log_dir, logs[0])) as fp:
            self.assertIn(REMOTE_TIMEOUT_MARKER, fp.read())

    def test_command_within_bound_is_unmarked(self):
        out = self._run('echo PASSED', timeout=600)
        self.assertIn('PASSED', out)
        self.assertNotIn(REMOTE_TIMEOUT_MARKER, out)


class TestMoriIoLaunch(_MoriBenchCase):
    def test_master_addr_defaults_to_head_node(self):
        bench = MoriBenchmark(_ContainerFakeOrch(hosts=['a', 'b']), _mori_dict(master_addr=''))
        self.assertEqual(bench.master_addr, 'a')
        self.assertEqual(bench.io_rank_hosts(), ['a', 'b'])

    def test_launch_cmds_in_host_order_with_master_as_rank_zero(self):
        # exec_cmd_list maps by position, so cmd i must target hosts[i] while master gets node_rank 0.
        bench = MoriBenchmark(_ContainerFakeOrch(hosts=['a', 'b']), _mori_dict(master_addr='b'))
        cmd_list, log_paths = bench.build_io_launch_cmds('io_read_1_2_3', '--x')
        self.assertEqual(len(cmd_list), 2)
        self.assertIn('--node_rank=1', cmd_list[0])
        self.assertIn('--host=10.0.0.1 ', cmd_list[0])
        self.assertIn('--node_rank=0', cmd_list[1])
        self.assertIn('--host=10.0.0.2 ', cmd_list[1])
        for cmd in cmd_list:
            self.assertIn('--nnodes=2', cmd)
            self.assertIn('--master_addr=b --master_port=1234', cmd)
        self.assertTrue(log_paths['a'].endswith('/io_read_1_2_3_node1.log'))
        self.assertTrue(log_paths['b'].endswith('/io_read_1_2_3_node0.log'))

    def test_io_pair_is_master_addr_and_the_next_host(self):
        # benchmark.py asserts WORLD_SIZE == 2, so the pair stays 2 nodes whatever no_of_nodes says.
        hosts = ['n0', 'n1', 'n2', 'n3']
        for master, pair in (('', ['n0', 'n1']), ('n1', ['n1', 'n2']), ('n3', ['n3', 'n0'])):
            with self.subTest(master_addr=master):
                bench = MoriBenchmark(_ContainerFakeOrch(hosts=hosts), _mori_dict(master_addr=master, no_of_nodes='4'))
                self.assertEqual(bench.io_rank_hosts(), pair)

    def test_launch_cmds_run_torchrun_only_on_the_pair(self):
        orch = _ContainerFakeOrch(hosts=['n0', 'n1', 'n2', 'n3'])
        bench = MoriBenchmark(orch, _mori_dict(master_addr='n2'))
        cmd_list, log_paths = bench.build_io_launch_cmds('case', '--x')
        self.assertEqual(sorted(log_paths), ['n2', 'n3'])
        self.assertEqual(len(cmd_list), 4)
        self.assertEqual([cmd_list[0], cmd_list[1]], ['true', 'true'])
        self.assertIn('--node_rank=0', cmd_list[2])
        self.assertIn('--host=10.0.1.2 ', cmd_list[2])
        self.assertIn('--node_rank=1', cmd_list[3])
        self.assertIn('--host=10.0.1.3 ', cmd_list[3])
        for idx in (2, 3):
            self.assertIn('--nnodes=2 ', cmd_list[idx])
            self.assertIn('export NNODES=2 ', cmd_list[idx])

    def test_io_run_on_four_nodes_passes_and_polls_only_the_pair(self):
        orch = _ContainerFakeOrch(hosts=['n0', 'n1', 'n2', 'n3'])
        MoriBenchmark(orch, _mori_dict(master_addr='n1')).run_mori_torch_io_test()
        self.assertEqual(globals.error_list, [])
        launch, poll = orch.cmd_list_calls[0]['cmds'], orch.cmd_list_calls[1]['cmds']
        self.assertEqual([launch[0], launch[3]], ['true', 'true'])
        self.assertEqual(['torchrun' in c for c in launch[1:3]], [True, True])
        self.assertEqual([poll[0], poll[3]], ['true', 'true'])
        self.assertEqual([IO_EXIT_MARKER in c for c in poll[1:3]], [True, True])

    def test_poll_ignores_hosts_outside_the_io_run(self):
        # A host outside the I/O run never writes a marker, so it must not hold the poll open.
        orch = _ContainerFakeOrch(hosts=['n0', 'n1', 'n2', 'n3'])
        bench = MoriBenchmark(orch, _mori_dict(master_addr='n0'))
        _, log_paths = bench.build_io_launch_cmds('case', '--x')
        with patch('cvs.lib.mori_lib.time.monotonic', side_effect=[0, 0, 0, 700]):
            self.assertEqual(bench.poll_io_completion(log_paths, timeout=600, interval=1), {'n0': 0, 'n1': 0})
        self.assertEqual(len(orch.cmd_list_calls), 1)
        self.sleep.assert_not_called()

    def test_single_node_cluster_fails_without_launching(self):
        orch = _ContainerFakeOrch(hosts=['n0'])
        MoriBenchmark(orch, _mori_dict()).run_mori_torch_io_test()
        self.assertEqual(len(globals.error_list), 1)
        self.assertIn('needs 2 nodes', globals.error_list[0])
        self.assertEqual(orch.all_commands(), [])

    def test_unresolvable_io_host_fails_without_launching(self):
        orch = _ContainerFakeOrch(hosts=['n0', 'ghost'])
        MoriBenchmark(orch, _mori_dict()).run_mori_torch_io_test()
        self.assertEqual(len(globals.error_list), 1)
        self.assertIn('ghost', globals.error_list[0])
        self.assertEqual(orch.all_commands(), [])

    def test_loopback_resolution_fails_without_launching(self):
        # On Ubuntu a node's own hostname resolves to 127.0.1.1 there; peers cannot reach that address.
        orch = _ContainerFakeOrch(hosts=['n0', 'n1'])
        self.dns.side_effect = lambda h: '127.0.1.1' if h == 'n0' else _fake_gethostbyname(h)
        MoriBenchmark(orch, _mori_dict()).run_mori_torch_io_test()
        self.assertEqual(len(globals.error_list), 1)
        self.assertIn('127.0.1.1', globals.error_list[0])
        self.assertEqual(orch.all_commands(), [])

    def test_launch_cmd_detaches_and_records_exit_code(self):
        bench = MoriBenchmark(_ContainerFakeOrch(), _mori_dict())
        cmd_list, log_paths = bench.build_io_launch_cmds('case', '--x')
        cmd = cmd_list[0]
        self.assertIn(f'> {log_paths["n0"]} 2>&1 < /dev/null &', cmd)
        self.assertIn(f"echo {IO_EXIT_MARKER}$?", cmd)

    def test_master_addr_outside_hosts_fails_without_launching(self):
        orch = _ContainerFakeOrch()
        MoriBenchmark(orch, _mori_dict(master_addr='10.0.0.9')).run_mori_torch_io_test()
        self.assertEqual(len(globals.error_list), 1)
        self.assertIn('10.0.0.9', globals.error_list[0])
        self.assertEqual(orch.all_commands(), [])

    def test_baremetal_runs_cmd_list_through_orchestrator(self):
        orch = _BaremetalFakeOrch()
        with patch.object(orch, 'exec_cmd_list', wraps=orch.exec_cmd_list) as exec_cmd_list:
            MoriBenchmark(orch, _mori_dict()).run_mori_torch_io_test()
        self.assertTrue(exec_cmd_list.called)
        self.assertEqual(exec_cmd_list.call_count, orch.all.exec_cmd_list.call_count)
        self.assertEqual(globals.error_list, [])

    def test_poll_waits_until_every_host_reports(self):
        polls = {'n': 0}

        def responder(cmd, host):
            if host == 'n0':
                return f'{IO_EXIT_MARKER}0'
            polls['n'] += 1
            return f'{IO_EXIT_MARKER}3' if polls['n'] >= 2 else ''

        bench = MoriBenchmark(_ContainerFakeOrch(responder=responder), _mori_dict())
        codes = bench.poll_io_completion({'n0': '/l0', 'n1': '/l1'}, timeout=600, interval=7)
        self.assertEqual(codes, {'n0': 0, 'n1': 3})
        self.sleep.assert_called_once_with(7)

    def test_poll_times_out_with_partial_result(self):
        responder = lambda cmd, host: f'{IO_EXIT_MARKER}0' if host == 'n0' else ''  # noqa: E731
        bench = MoriBenchmark(_ContainerFakeOrch(responder=responder), _mori_dict())
        # Clock reads: deadline, then before and after each poll.
        with patch('cvs.lib.mori_lib.time.monotonic', side_effect=[0, 0, 5, 5, 700]):
            codes = bench.poll_io_completion({'n0': '/l0', 'n1': '/l1'}, timeout=600, interval=1)
        self.assertEqual(codes, {'n0': 0})
        self.sleep.assert_called_once_with(1)

    def _virtual_clock(self):
        clock = {'t': 0.0}
        self.sleep.side_effect = lambda s: clock.__setitem__('t', clock['t'] + s)
        monotonic = patch('cvs.lib.mori_lib.time.monotonic', side_effect=lambda: clock['t'])
        monotonic.start()
        self.addCleanup(monotonic.stop)
        return clock

    def test_hung_poll_near_the_deadline_is_clamped_to_the_remaining_budget(self):
        # Over SSH a hung host's poll runs for its whole read timeout; a full SETUP_TIMEOUT
        # there used to overrun a 600s budget by 120s per hung host.
        clock = self._virtual_clock()
        polls = []

        class HangingOrch(_ContainerFakeOrch):
            def exec_cmd_list(self, cmd_list, timeout=None, print_console=True):
                polls.append((clock['t'], timeout))
                if clock['t'] >= 595:
                    clock['t'] += timeout
                return {'n0': f'{IO_EXIT_MARKER}0', 'n1': ''}

        bench = MoriBenchmark(HangingOrch(), _mori_dict())
        codes = bench.poll_io_completion({'n0': '/l0', 'n1': '/l1'}, timeout=600, interval=10)
        self.assertEqual(codes, {'n0': 0})
        for start, timeout in polls:
            self.assertLessEqual(timeout, MoriBenchmark.SETUP_TIMEOUT)
            self.assertLessEqual(timeout, max(MoriBenchmark.IO_POLL_MIN_TIMEOUT, 600 - start), (start, timeout))
        self.assertEqual(polls[0][1], MoriBenchmark.SETUP_TIMEOUT)
        self.assertLessEqual(clock['t'], 600 + MoriBenchmark.IO_POLL_MIN_TIMEOUT)

    def test_sleep_never_runs_past_the_deadline(self):
        clock = self._virtual_clock()
        bench = MoriBenchmark(_ContainerFakeOrch(responder=lambda cmd, host: ''), _mori_dict())
        codes = bench.poll_io_completion({'n0': '/l0', 'n1': '/l1'}, timeout=25, interval=10)
        self.assertEqual(codes, {})
        self.assertEqual([c.args[0] for c in self.sleep.call_args_list], [10, 10, 5])
        self.assertEqual(clock['t'], 25)

    def test_unfinished_host_fails_and_processes_are_killed(self):
        responder = lambda cmd, host: '' if IO_EXIT_MARKER in cmd else _default_responder(cmd, host)  # noqa: E731
        orch = _ContainerFakeOrch(responder=responder)
        with patch.object(MoriBenchmark, 'IO_POLL_TIMEOUT', 0):
            MoriBenchmark(orch, _mori_dict()).run_mori_torch_io_test()
        self.assertTrue(any('did not finish' in e and 'n0' in e for e in globals.error_list))
        self.assertTrue(any('pkill' in c for c in orch.all_commands()))

    def test_processes_killed_even_if_poll_raises(self):
        orch = _ContainerFakeOrch()
        bench = MoriBenchmark(orch, _mori_dict())
        with patch.object(MoriBenchmark, 'poll_io_completion', side_effect=RuntimeError('ssh lost')):
            with self.assertRaises(RuntimeError):
                bench.run_mori_torch_io_test()
        self.assertIn('pkill', orch.exec_calls[-1]['cmd'])

    def test_kill_failure_does_not_mask_the_poll_error(self):
        # A lost connection typically breaks both the poll and the kill that follows it.
        bench = MoriBenchmark(_ContainerFakeOrch(), _mori_dict())
        with patch.object(MoriBenchmark, 'poll_io_completion', side_effect=RuntimeError('ssh lost')):
            with patch.object(MoriBenchmark, 'kill_io_processes', side_effect=OSError('container gone')):
                with self.assertRaises(RuntimeError) as ctx:
                    bench.run_mori_torch_io_test()
        self.assertEqual(str(ctx.exception), 'ssh lost')
        self.assertEqual(globals.error_list, ['could not kill MORI-IO processes: container gone'])

    def test_kill_failure_after_a_clean_run_fails_the_test(self):
        bench = MoriBenchmark(_ContainerFakeOrch(), _mori_dict())
        with patch.object(MoriBenchmark, 'kill_io_processes', side_effect=OSError('container gone')):
            bench.run_mori_torch_io_test()
        self.assertEqual(globals.error_list, ['could not kill MORI-IO processes: container gone'])

    def test_nonzero_exit_code_fails(self):
        def responder(cmd, host):
            if IO_EXIT_MARKER in cmd:
                return f'{IO_EXIT_MARKER}1' if host == 'n1' else f'{IO_EXIT_MARKER}0'
            return _default_responder(cmd, host)

        MoriBenchmark(_ContainerFakeOrch(responder=responder), _mori_dict()).run_mori_torch_io_test()
        self.assertEqual(len(globals.error_list), 1)
        self.assertIn('exited with code 1 on node n1', globals.error_list[0])

    def test_results_read_from_master_log_and_gated(self):
        # Only the master's (rank 0) log has the table; reading any other host's log must fail.
        def responder(cmd, host):
            if cmd.startswith('cat '):
                return _table(avg_bw='44.00', avg_lat='1525.20') if host == 'n1' else ''
            return _default_responder(cmd, host)

        expected = {
            'ibgda_write': {},
            'io_read': {
                'BUFF_SIZE:16384,TRANSFER_SIZE:128,QP_COUNT:1': {'524288': {'max_bw': '45.0', 'avg_lat': '1500'}}
            },
            'io_write': {},
        }
        orch = _ContainerFakeOrch(responder=responder)
        MoriBenchmark(orch, _mori_dict(master_addr='n1', expected_results=expected)).run_mori_torch_io_test(
            op_type='read', buffer_size=16384, transfer_batch_size=128
        )
        cat_call = [c for c in orch.exec_calls if c['cmd'].startswith('cat ')][0]
        self.assertEqual(cat_call['hosts'], ['n1'])
        self.assertTrue(cat_call['cmd'].endswith('_node0.log'))
        self.assertEqual(len(globals.error_list), 2)
        self.assertIn('BW is lower than expected', globals.error_list[0])
        self.assertIn('Latency is higher than expected', globals.error_list[1])

    def test_op_type_and_qp_count_reach_benchmark(self):
        # Without these, test_io_write ran reads and the 8-QP cases repeated the 1-QP ones.
        orch = _ContainerFakeOrch()
        MoriBenchmark(orch, _mori_dict()).run_mori_torch_io_test(
            op_type='write', buffer_size=32768, transfer_batch_size=256, no_of_qp_per_transfer=8
        )
        launch = orch.cmd_list_calls[0]['cmds']
        for cmd in launch:
            self.assertIn('--op-type write ', cmd)
            self.assertIn('--num-qp-per-transfer 8 ', cmd)
            self.assertNotIn('--op-type read', cmd)
            self.assertIn('io_write_32768_256_8_node', cmd)

    def test_buffer_size_caps_the_sweep(self):
        # Without --sweep-max-size, --all sweeps to benchmark.py's 1 MiB default whatever the buffer size.
        for buffer_size in (131072, 4194304):
            with self.subTest(buffer_size=buffer_size):
                orch = _ContainerFakeOrch()
                MoriBenchmark(orch, _mori_dict()).run_mori_torch_io_test(
                    op_type='read', buffer_size=buffer_size, transfer_batch_size=128
                )
                for cmd in orch.cmd_list_calls[0]['cmds']:
                    self.assertIn('--all ', cmd)
                    self.assertEqual(re.findall(r'--buffer-size (\d+)', cmd), [str(buffer_size)])
                    self.assertEqual(re.findall(r'--sweep-max-size (\d+)', cmd), [str(buffer_size)])

    def test_kill_patterns_match_benchmark_but_not_the_kill_shell(self):
        # pkill -f would otherwise kill the bash running it (docker exec / ssh), losing the result.
        orch = _ContainerFakeOrch()
        MoriBenchmark(orch, _mori_dict()).kill_io_processes()
        cmd = orch.exec_calls[0]['cmd']
        patterns = re.findall(r"pkill -9 -f '([^']+)'", cmd)
        self.assertEqual(len(patterns), 2)
        benchmark_proc = (
            'python3 /usr/local/bin/torchrun --nnodes=2 --node_rank=0 --master_port=1234 '
            '/sgl-workspace/mori/tests/python/io/benchmark.py --host=n0 --all'
        )
        for pattern in patterns:
            self.assertIsNone(re.search(pattern, cmd), pattern)
            self.assertIsNotNone(re.search(pattern, benchmark_proc), pattern)


class TestResultCapture(_MoriBenchCase):
    def test_ibgda_run_returns_parsed_metrics_per_node(self):
        def responder(cmd, host):
            if 'dist_write' in cmd and host == 'n0':
                return (
                    'Blocks: 2, Threads: 256, Iterations: 1, QPs: 4\n'
                    'Index Size(B) bw(GB) Time(ms) Rate(Mpps)\n0 33554432 46.10 0.73 0.01'
                )
            return ''

        result = MoriBenchmark(_ContainerFakeOrch(responder=responder), _mori_dict()).run_ibgda_dist_write(
            no_of_procs=2, ctas=2, threads=256, qp_count=4, iters=1
        )
        self.assertEqual(
            {k: v for k, v in result.items() if k != 'nodes'},
            {'operation': 'ibgda_write', 'processes': 2, 'ctas': 2, 'threads': 256, 'qp_count': 4, 'iterations': 1},
        )
        # A node without a result table fails the test and contributes no rows.
        self.assertEqual(list(result['nodes']), ['n0'])
        self.assertEqual(result['nodes']['n0']['metadata']['qps'], 4)
        self.assertEqual(
            result['nodes']['n0']['rows'],
            [{'size_bytes': 33554432, 'bandwidth_gb': 46.1, 'time_ms': 0.73, 'rate_mpps': 0.01}],
        )
        self.assertEqual(len(globals.error_list), 1)
        self.assertIn('node n1', globals.error_list[0])

    def test_io_run_returns_rank_metrics_with_effective_parameters(self):
        result = MoriBenchmark(_ContainerFakeOrch(), _mori_dict()).run_mori_torch_io_test(
            op_type='write', buffer_size=16384, transfer_batch_size=128, no_of_qp_per_transfer=4
        )
        self.assertEqual(result['operation'], 'io_write')
        self.assertEqual(result['buffer_size'], 16384)
        self.assertEqual(result['transfer_batch_size'], 128)
        self.assertEqual(result['qp_count'], 4)
        self.assertEqual(result['ranks'][0]['rows'][0]['Avg_BW_GBps'], 44.0)
        self.assertEqual(globals.error_list, [])


if __name__ == '__main__':
    unittest.main()
