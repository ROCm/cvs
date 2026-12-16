'''
Copyright 2025 Advanced Micro Devices, Inc.
All rights reserved.
'''

import os
import shlex
import subprocess
import tempfile
import unittest

from cvs.lib.agfhc_results import REMOTE_TIMEOUT_MARKER
from cvs.unittests.support import run_trusted
from cvs.lib.agfhc_cmd import (
    RECIPE_NAMES,
    _ROCM_PATH_PROBE_LINES,
    agfhc_command,
    install_command,
    probe_is_writable,
    recipe_timeout,
    resolve_agfhc_env,
    rootless_install,
    stop_command,
    uses_output_dir,
    validate_recipe_timeouts,
)


class TestAgfhcCmd(unittest.TestCase):
    def test_container_is_not_rootless(self):
        self.assertFalse(rootless_install('container', ''))

    def test_baremetal_without_sudo_is_rootless(self):
        self.assertTrue(rootless_install('baremetal', ''))

    def test_baremetal_with_sudo_is_not_rootless(self):
        self.assertFalse(rootless_install('baremetal', 'sudo -n '))

    def test_non_opt_path_uses_output_dir_even_with_sudo(self):
        self.assertTrue(uses_output_dir('baremetal', 'sudo -n ', '/home/user/INSTALL/agfhc/prefix/agfhc'))
        self.assertFalse(uses_output_dir('baremetal', 'sudo -n ', '/opt/amd/agfhc'))
        self.assertTrue(uses_output_dir('container', '', '/home/user/INSTALL/agfhc/prefix/agfhc'))

    def test_sudo_install_to_opt_keeps_sudo_and_omits_output_dir(self):
        cmd = install_command('sudo -n ', 'baremetal', '/home/user/INSTALL/agfhc', '/opt/amd/agfhc')
        self.assertTrue(cmd.startswith('sudo -n bash -c '))
        self.assertIn('./install --rocm-tar', cmd)
        self.assertNotIn(' -o ', cmd)

    def test_sudo_install_to_home_drops_sudo(self):
        cmd = install_command(
            'sudo -n ', 'baremetal', '/home/user/INSTALL/agfhc', '/home/user/INSTALL/agfhc/prefix/agfhc'
        )
        self.assertNotIn('sudo', cmd)
        self.assertIn('-o /home/user/INSTALL/agfhc/prefix', cmd)
        self.assertTrue(cmd.startswith('bash -c '))

    def test_container_opt_install_omits_sudo_and_output_dir(self):
        cmd = install_command('', 'container', '/home/user/INSTALL/agfhc', '/opt/amd/agfhc')
        self.assertNotIn('sudo', cmd)
        self.assertNotIn(' -o ', cmd)
        self.assertIn('./install --rocm-tar', cmd)

    def test_rootless_install_extracts_to_parent_of_path(self):
        cmd = install_command('', 'baremetal', '/home/user/INSTALL/agfhc', '/home/user/INSTALL/agfhc/prefix/agfhc')
        self.assertIn('-o /home/user/INSTALL/agfhc/prefix', cmd)
        self.assertNotIn('sudo', cmd)

    def test_install_command_quotes_the_shell_script(self):
        cmd = install_command('', 'baremetal', '/home/user/INSTALL/agfhc', '/opt/amd/agfhc')
        self.assertIn("bash -c 'cd ", cmd)

    def test_opt_run_exports_derived_companion_env(self):
        cmd = agfhc_command('sudo -n ', '/opt/amd/agfhc', '-r hbm')
        self.assertTrue(cmd.startswith('sudo -n bash -c '))
        self.assertIn('TXB_PATH=/opt/amd/transferbench', cmd)
        self.assertIn('MINIHPL_PATH=/opt/amd/minihpl', cmd)
        self.assertIn('MEMROCKER_PATH=/opt/amd/memrocker', cmd)
        self.assertIn('FIREXS_PATH=/opt/amd/firexs2', cmd)
        self.assertIn('AFIDSAG_PATH=/opt/amd/agfhc/sag', cmd)
        self.assertIn('FIREXS2_APP_PATH=/opt/amd/firexs2/usr/lib/firexs2', cmd)
        self.assertIn('LD_LIBRARY_PATH=/opt/amd/firexs2/usr/lib', cmd)
        self.assertIn('exec /opt/amd/agfhc/agfhc -r hbm', cmd)

    def test_env_overrides_fall_back_to_derived_values(self):
        cmd = agfhc_command(
            '',
            '/home/user/INSTALL/agfhc/prefix/agfhc',
            '-r hbm',
            {'TXB_PATH': '/custom/transferbench', 'FIREXS_PATH': ''},
        )
        self.assertIn('TXB_PATH=/custom/transferbench', cmd)
        self.assertIn('FIREXS_PATH=/home/user/INSTALL/agfhc/prefix/firexs2', cmd)
        self.assertIn('FIREXS2_APP_PATH=/home/user/INSTALL/agfhc/prefix/firexs2/usr/lib/firexs2', cmd)
        self.assertIn('MINIHPL_PATH=/home/user/INSTALL/agfhc/prefix/minihpl', cmd)
        self.assertNotIn('sudo', cmd)

    def _script(self, env=None):
        return shlex.split(agfhc_command('sudo -n ', '/opt/amd/agfhc', '-r hbm', env))[-1]

    def test_rocm_path_is_detected_on_the_node_and_gated_on_ldconfig(self):
        script = self._script()
        for line in _ROCM_PATH_PROBE_LINES:
            self.assertIn(line, script)
        self.assertIn('ldconfig -p', script)
        self.assertIn('override with agfhc.env.ROCM_PATH', script)
        self.assertIn('export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$ROCM_PATH/lib"', script)
        self.assertLess(script.index('export ROCM_PATH'), script.index('export LD_LIBRARY_PATH='))

    def test_configured_rocm_path_is_exported_unconditionally_without_probing(self):
        script = self._script({'ROCM_PATH': '/opt/rocm/core-7.14/'})
        self.assertIn('export ROCM_PATH=/opt/rocm/core-7.14;', script)
        self.assertIn(
            'export LD_LIBRARY_PATH=/opt/amd/firexs2/usr/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}":$ROCM_PATH/lib"',
            script,
        )
        self.assertNotIn('/opt/rocm/core-*/lib/libamdhip64.so.7', script)
        self.assertNotIn('ldconfig -p', script)

    def test_rocm_path_probe_verifies_libamdhip64_skips_broken_symlinks_and_preserves_env(self):
        # Run _ROCM_PATH_PROBE_LINES in bash against a scratch tree so the shell logic itself is exercised.
        def run_probe(root, inherited=None):
            env = {k: v for k, v in os.environ.items() if k != 'ROCM_PATH'}
            if inherited is not None:
                env['ROCM_PATH'] = inherited
            script = '; '.join(_ROCM_PATH_PROBE_LINES).replace('/opt/rocm', root) + '; printf %s "$ROCM_PATH"'
            proc = run_trusted(['bash', '-c', script], capture_output=True, text=True, check=True, env=env)
            return proc.stdout

        with tempfile.TemporaryDirectory() as tmp:
            # core-7.14 has libamdhip64.so.7; core-7.20 has a broken symlink; core-10.0 has only .so.10
            for rel in ('core-7.9/lib', 'core-7.14/lib', 'core-7.20/lib', 'core-10.0/lib'):
                os.makedirs(f'{tmp}/{rel}')
            open(f'{tmp}/core-7.9/lib/libamdhip64.so.7', 'w', encoding='utf-8').close()
            open(f'{tmp}/core-7.14/lib/libamdhip64.so.7', 'w', encoding='utf-8').close()
            os.symlink('/nonexistent/libamdhip64.so.7', f'{tmp}/core-7.20/lib/libamdhip64.so.7')
            open(f'{tmp}/core-10.0/lib/libamdhip64.so.10', 'w', encoding='utf-8').close()
            self.assertEqual(run_probe(tmp), f'{tmp}/core-7.14')
            self.assertEqual(run_probe(tmp, inherited='/custom/rocm'), '/custom/rocm')

            # Without valid .so.7 (only dangling symlink remains), falls back to newest valid .so*
            os.remove(f'{tmp}/core-7.9/lib/libamdhip64.so.7')
            os.remove(f'{tmp}/core-7.14/lib/libamdhip64.so.7')
            os.makedirs(f'{tmp}/core-10.1/lib')
            self.assertEqual(run_probe(tmp), f'{tmp}/core-10.0')

            # Without any valid libamdhip64.so*, falls back to /opt/rocm (here: tmp/empty)
            os.makedirs(f'{tmp}/empty/core-7.14/lib')
            os.symlink('/nonexistent/libamdhip64.so.7', f'{tmp}/empty/core-7.14/lib/libamdhip64.so.7')
            self.assertEqual(run_probe(f'{tmp}/empty'), f'{tmp}/empty')

    def test_ldconfig_gate_preserves_system_linker_and_appends_when_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_bin = os.path.join(tmp, 'bin')
            os.makedirs(fake_bin)
            tool = os.path.join(tmp, 'agfhc')
            with open(tool, 'w', encoding='utf-8') as handle:
                handle.write(
                    '#!/bin/bash\nprintf "ROCM_PATH=%s\\nLD_LIBRARY_PATH=%s\\n" "$ROCM_PATH" "$LD_LIBRARY_PATH"\n'
                )
            os.chmod(tool, 0o700)
            ldconfig_stub = os.path.join(fake_bin, 'ldconfig')

            def run_agfhc(ldconfig_out, env_override=None):
                with open(ldconfig_stub, 'w', encoding='utf-8') as handle:
                    handle.write(f'#!/bin/bash\nprintf %s {shlex.quote(ldconfig_out)}\n')
                os.chmod(ldconfig_stub, 0o700)
                cmd = agfhc_command('', tmp, '-r dma_lvl1', env=env_override)
                proc_env = {k: v for k, v in os.environ.items() if k not in ('ROCM_PATH', 'LD_LIBRARY_PATH')}
                proc_env['PATH'] = f'{fake_bin}:{proc_env.get("PATH", "")}'
                proc_env['ROCM_PATH'] = '/opt/rocm/core-7.14'
                proc_env['LD_LIBRARY_PATH'] = '/inherited/lib'
                return run_trusted(['bash', '-c', cmd], capture_output=True, text=True, check=True, env=proc_env)

            # System linker already provides libamdhip64.so.7: leave LD_LIBRARY_PATH unchanged.
            has_sys = run_agfhc('\tlibamdhip64.so.7 (libc6,x86-64) => /opt/rocm/lib/libamdhip64.so.7\n')
            self.assertIn('ROCM_PATH=/opt/rocm/core-7.14', has_sys.stdout)
            self.assertIn('/inherited/lib', has_sys.stdout)
            self.assertNotIn('/opt/rocm/core-7.14/lib', has_sys.stdout)
            self.assertIn('libamdhip64.so.7 in ldconfig; LD_LIBRARY_PATH unchanged', has_sys.stderr)

            # System linker lacks libamdhip64.so.7: append $ROCM_PATH/lib after inherited LD_LIBRARY_PATH.
            no_sys = run_agfhc('')
            self.assertIn('/inherited/lib:/opt/rocm/core-7.14/lib', no_sys.stdout)
            self.assertIn('appended /opt/rocm/core-7.14/lib to LD_LIBRARY_PATH', no_sys.stderr)

            # Explicit agfhc.env.ROCM_PATH always appends even when ldconfig has libamdhip64.so.7.
            explicit = run_agfhc(
                '\tlibamdhip64.so.7 (libc6,x86-64) => /opt/rocm/lib/libamdhip64.so.7\n',
                env_override={'ROCM_PATH': '/custom/rocm/'},
            )
            self.assertIn('ROCM_PATH=/custom/rocm', explicit.stdout)
            self.assertIn('/inherited/lib:/custom/rocm/lib', explicit.stdout)

    def test_config_defaults_override_derived_afidsag(self):
        env = {
            'TXB_PATH': '/opt/amd/transferbench',
            'MINIHPL_PATH': '/opt/amd/minihpl',
            'MEMROCKER_PATH': '/opt/amd/memrocker',
            'FIREXS_PATH': '/opt/amd/firexs2',
            'AFIDSAG_PATH': '/opt/amd/afid',
        }
        resolved = resolve_agfhc_env('/opt/amd/agfhc', env)
        self.assertEqual(resolved['AFIDSAG_PATH'], '/opt/amd/afid')
        self.assertEqual(resolve_agfhc_env('/opt/amd/agfhc', {})['AFIDSAG_PATH'], '/opt/amd/agfhc/sag')

    def test_dotted_home_is_quoted(self):
        cmd = agfhc_command('', '/home/first.last/prefix/agfhc', '-v')
        self.assertIn("TXB_PATH=/home/first.last/prefix/transferbench", cmd)
        self.assertIn("exec /home/first.last/prefix/agfhc/agfhc -v", cmd)

    def test_probe_is_writable(self):
        self.assertTrue(probe_is_writable('writable'))
        self.assertFalse(probe_is_writable('not-writable'))
        self.assertFalse(probe_is_writable(''))


class TestRecipeTimeout(unittest.TestCase):
    def test_default_when_not_configured(self):
        self.assertEqual(recipe_timeout({}, 'hbm_lvl5', 100), 100)
        self.assertEqual(recipe_timeout({'recipe_timeouts': {}}, 'hbm_lvl5', 100), 100)
        self.assertEqual(recipe_timeout({'recipe_timeouts': None}, 'hbm_lvl5', 100), 100)

    def test_configured_value_wins_for_its_recipe_only(self):
        config = {'recipe_timeouts': {'hbm_lvl5': 7200}}
        self.assertEqual(recipe_timeout(config, 'hbm_lvl5', 100), 7200)
        self.assertEqual(recipe_timeout(config, 'minihpl', 100), 100)

    def test_invalid_value_raises_naming_the_key(self):
        for bad in (0, -5, 30, 20, 'abc', '3600', True, [1]):
            with self.assertRaises(ValueError) as ctx:
                recipe_timeout({'recipe_timeouts': {'hbm_lvl5': bad}}, 'hbm_lvl5', 100)
            self.assertIn('agfhc.recipe_timeouts.hbm_lvl5', str(ctx.exception))


class TestAgfhcCommandTimeout(unittest.TestCase):
    def test_no_timeout_leaves_the_launch_unbounded(self):
        cmd = agfhc_command('', '/opt/amd/agfhc', '-r all_lvl5')
        self.assertNotIn('timeout -k', cmd)
        self.assertIn('exec /opt/amd/agfhc/agfhc -r all_lvl5', cmd)

    def test_bound_expires_before_the_transport_timeout(self):
        cmd = agfhc_command('', '/opt/amd/agfhc', '-r all_lvl5', timeout=3600)
        self.assertIn('timeout -k 10 3570 bash -c', cmd)
        self.assertIn(REMOTE_TIMEOUT_MARKER, cmd)

    def test_bound_runs_inside_the_sudo_shell_so_it_can_signal_root_tools(self):
        cmd = agfhc_command('sudo -n ', '/opt/amd/agfhc', '-r all_lvl5', timeout=3600)
        self.assertTrue(cmd.startswith('sudo -n bash -c '))
        script = shlex.split(cmd)[-1]
        self.assertTrue(script.index('timeout -k') > script.index('export TXB_PATH'))
        self.assertNotIn('timeout -k', cmd.split('bash -c ', 1)[0])

    def test_timeout_inside_the_margin_is_rejected(self):
        with self.assertRaises(ValueError):
            agfhc_command('', '/opt/amd/agfhc', '-v', timeout=30)

    def test_expired_run_is_killed_and_reports_the_marker(self):
        with tempfile.TemporaryDirectory() as root:
            tool = os.path.join(root, 'agfhc')
            with open(tool, 'w') as handle:
                handle.write('#!/bin/bash\nsleep 60\n')
            os.chmod(tool, 0o700)
            cmd = agfhc_command('', root, '-r hbm', timeout=31)
            result = subprocess.run(['bash', '-c', cmd], capture_output=True, text=True, check=False)
        self.assertIn(f'{REMOTE_TIMEOUT_MARKER}1s rc=', result.stdout)


class TestValidateRecipeTimeouts(unittest.TestCase):
    def test_absent_or_empty_is_valid(self):
        validate_recipe_timeouts({})
        validate_recipe_timeouts({'recipe_timeouts': None})
        validate_recipe_timeouts({'recipe_timeouts': {}})

    def test_every_known_recipe_accepts_a_good_value(self):
        validate_recipe_timeouts({'recipe_timeouts': {name: 43200 for name in RECIPE_NAMES}})

    def test_unknown_recipe_name_is_rejected_and_named(self):
        with self.assertRaises(ValueError) as ctx:
            validate_recipe_timeouts({'recipe_timeouts': {'hbm_lvl_5': 3600}})
        self.assertIn('hbm_lvl_5', str(ctx.exception))
        self.assertIn('hbm_lvl5', str(ctx.exception))

    def test_non_mapping_is_rejected(self):
        for bad in ([], [3600], '3600', 3600, True):
            with self.subTest(bad=bad), self.assertRaises(ValueError) as ctx:
                validate_recipe_timeouts({'recipe_timeouts': bad})
            self.assertIn('agfhc.recipe_timeouts', str(ctx.exception))

    def test_bad_value_for_any_recipe_is_rejected_naming_the_key(self):
        for bad in (0, -5, 30, 'abc', '3600', True, [1]):
            with self.subTest(bad=bad), self.assertRaises(ValueError) as ctx:
                validate_recipe_timeouts({'recipe_timeouts': {'hbm_lvl5': 43200, 'all_perf': bad}})
            self.assertIn('agfhc.recipe_timeouts.all_perf', str(ctx.exception))

    def test_null_value_keeps_the_default(self):
        validate_recipe_timeouts({'recipe_timeouts': {'all_perf': None}})

    def test_comment_keys_are_ignored(self):
        validate_recipe_timeouts({'recipe_timeouts': {'_comment': 'seconds per recipe', 'minihpl': 3600}})


class TestStopCommand(unittest.TestCase):
    def test_targets_the_configured_tool_path_without_matching_itself(self):
        cmd = stop_command('', '/opt/amd/agfhc/')
        self.assertTrue(cmd.startswith('bash -c '))
        self.assertIn('[/]opt/amd/agfhc/agfhc', cmd)
        self.assertNotIn('pgrep -f /opt/amd/agfhc/agfhc', cmd)

    def test_kills_children_before_the_parent_and_rescans(self):
        cmd = stop_command('', '/opt/amd/agfhc')
        self.assertIn('pgrep -P', cmd)
        self.assertIn('kill -9', cmd)
        self.assertIn('for round in 1 2 3', cmd)

    def test_sudo_prefix_and_regex_escaping(self):
        cmd = stop_command('sudo -n ', '/home/first.last/agfhc')
        self.assertTrue(cmd.startswith('sudo -n bash -c '))
        self.assertIn(r'[/]home/first\.last/agfhc/agfhc', cmd)


if __name__ == '__main__':
    unittest.main()
