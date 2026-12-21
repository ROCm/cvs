import io
import json
import os
import unittest
from contextlib import redirect_stdout
from unittest import mock

from cvs.core.acceptance import generate as gen
from cvs.core.acceptance import manifest as mf
from cvs.core.acceptance.attempt import Attempt
from cvs.core.acceptance.plan import build_plan
from cvs.core.acceptance.unittests.fixtures import AcceptanceCase, base_manifest, requirement
from cvs.input.generate.suite_config_json import GenerationError, generate_suite_config


class FakeFacts:
    def __init__(self, path):
        self.path = path


def in_process_generator(calls):
    """Stand in for the cvs process by calling the real generator in this process."""

    def run(*args, env=None):
        if (env or {}).get('CVS_BETA') != '1':
            raise AssertionError('cvs generate must run with CVS_BETA=1')
        calls.append(args)
        value = {flag: args[args.index(flag) + 1] for flag in ('--base_json', '--detected_config', '--override_config')}
        try:
            result = generate_suite_config(
                value['--base_json'], value['--detected_config'], value['--override_config'], args[-1]
            )
        except GenerationError:
            return 1
        return 2 if result.unresolved else 0

    return run


class TestTokens(unittest.TestCase):
    def test_expand_tokens(self):
        tokens = {'shared_fs': '/shared', 'n': 2}
        self.assertEqual(gen.expand_tokens('{shared_fs}/x', tokens), '/shared/x')
        self.assertEqual(gen.expand_tokens(['{n}', {'a': '{shared_fs}'}], tokens), ['2', {'a': '/shared'}])
        self.assertEqual(gen.expand_tokens('/home/{user-id}/{run_dir}', tokens), '/home/{user-id}/{run_dir}')
        self.assertEqual(gen.expand_tokens(5, tokens), 5)

    def test_globals_chain(self):
        resolved = gen.resolve_globals(
            {'shared_fs': '/shared', 'hf_token_file': '{shared_fs}/.hf', 'deep': '{hf_token_file}!'}
        )
        self.assertEqual(resolved['deep'], '/shared/.hf!')

    def test_globals_loop(self):
        with self.assertRaises(gen.GenerateError) as ctx:
            gen.resolve_globals({'a': '{b}', 'b': '{a}', 'c': 'fine'})
        self.assertIn('loop: a, b', str(ctx.exception))


class TestGlobalEntries(unittest.TestCase):
    CONFIG = {
        'one': {'rocm_dir': '<changeme>', 'script': '/home/{user-id}/env.sh', 'blank': ''},
        'two': {'rocm_dir': '/opt/rocm', 'blank': '', 'ifaces': ['<changeme>']},
        'block': {'inner': 1},
    }

    def test_fills_placeholders_and_tokens_only(self):
        entries, skipped = gen.global_entries(
            self.CONFIG, {'rocm_dir': '/r', 'script': '/s.sh', 'blank': 'x', 'ifaces': ['e0'], 'absent': 1}, owned=[]
        )
        self.assertEqual(entries, {'one.rocm_dir': '/r', 'one.script': '/s.sh', 'two.ifaces': ['e0']})
        self.assertEqual(
            sorted(skipped), [('blank', 'one.blank'), ('blank', 'two.blank'), ('rocm_dir', 'two.rocm_dir')]
        )

    def test_never_replaces_an_object(self):
        entries, skipped = gen.global_entries(self.CONFIG, {'block': {'inner': 2}}, owned=[])
        self.assertEqual(entries, {})
        self.assertEqual(skipped, [('block', 'block.inner')])

    def test_suite_owned_fields_are_left_alone(self):
        entries, _ = gen.global_entries(self.CONFIG, {'rocm_dir': '/r'}, owned=[('one', 'rocm_dir')])
        self.assertEqual(entries, {})
        entries, _ = gen.global_entries(self.CONFIG, {'rocm_dir': '/r'}, owned=[('one',)])
        self.assertEqual(entries, {})


class TestConfigLocation(unittest.TestCase):
    def test_shipped_and_site_configs(self):
        shipped = mf.resolve_config_file('cvs/input/config_file/health/health_config.json', '.')
        self.assertEqual(gen.config_location(shipped), os.path.join('health', 'health_config.json'))
        site = gen.config_location('/site/configs/mine.json')
        self.assertEqual((site.split(os.sep)[0], os.path.basename(site)), ('site', 'mine.json'))
        self.assertNotEqual(site, gen.config_location('/other/configs/mine.json'))
        self.assertEqual(site, gen.config_location('/site/configs/mine.json'))


class GenerateCase(AcceptanceCase):
    def setUp(self):
        super().setUp()
        self.write_json('b_config.json', {'b': {'path': '<changeme>', 'image': 'img <changeme>'}})
        self.facts = FakeFacts(self.write_json('facts.json', {}))
        self.attempt = Attempt.create(os.path.join(self.dir, 'ws'))
        self.attempt.use_config_gen_dir('gen')
        self.calls = []

    def manifest(self):
        data = base_manifest()
        data['acceptance_check_list'] = [{'REQ_ID': rid, 'enabled': True} for rid in ('R-1', 'R-2', 'R-3')]
        data['guide_requirements'] = {
            'R-1': requirement('suite_a', ['test_a']),
            'R-2': requirement('suite_b', ['test_b']),
            'R-3': requirement('rvs_cvs', ['test_rvs_level_config']),
        }
        data['global_config_overrides'] = {'shared': '/shared', 'path': '{shared}/global'}
        data['suite_inputs'] = {
            'suite_a': {'config_file': 'a_config.json', 'config_overrides': {'a.level': 3}},
            'suite_b': {'config_file': 'a_config.json', 'config_overrides': {'b.level': 4}},
            'rvs_cvs': {
                'config_file': 'b_config.json',
                'config_overrides': {'b.image': '<amd-pending: an image>', 'b.path': '{shared}/rvs'},
            },
            'install_rvs': {'config_file': 'b_config.json', 'config_overrides': {}},
        }
        return data

    def generate(self, data=None, runner=None):
        plan = build_plan(self.load(data or self.manifest()))
        out = io.StringIO()
        with mock.patch.object(gen, 'run_cvs', side_effect=runner or in_process_generator(self.calls)):
            with redirect_stdout(out):
                generated = gen.generate_configs(plan, self.attempt, self.facts)
        return plan, generated, out.getvalue()


class TestGenerateConfigs(GenerateCase):
    def test_one_file_per_base_config_with_merged_overrides(self):
        plan, generated, _ = self.generate()
        self.assertEqual(len(generated), 2)
        self.assertEqual(len(self.calls), 2)
        rvs, first = generated
        self.assertEqual(rvs.suites, ['install_rvs', 'rvs_cvs'])
        self.assertEqual(first.suites, ['suite_a', 'suite_b'])
        location = gen.config_location(os.path.join(self.dir, 'a_config.json'))
        self.assertEqual(first.output, os.path.join(self.attempt.config_gen_dir, location))
        with open(first.override_file, encoding='utf-8') as handle:
            self.assertEqual(json.load(handle), {'a.path': '/shared/global', 'a.level': 3, 'b.level': 4})
        for run in plan.runs:
            self.assertIn(run.config, generated)

    def test_suite_override_wins_and_pending_is_not_written(self):
        _, generated, out = self.generate()
        with open(generated[0].override_file, encoding='utf-8') as handle:
            self.assertEqual(json.load(handle), {'b.path': '/shared/rvs'})
        self.assertEqual(generated[0].pending, [('rvs_cvs', 'b.image', '<amd-pending: an image>')])
        self.assertIn('b.image is <amd-pending: an image>; the shipped value is used', out)

    def test_command_line(self):
        _, generated, _ = self.generate()
        self.assertEqual(
            self.calls[0],
            (
                'generate',
                'suite_config_json',
                '--base_json',
                os.path.realpath(os.path.join(self.dir, 'b_config.json')),
                '--detected_config',
                self.facts.path,
                '--override_config',
                generated[0].override_file,
                '--output',
                generated[0].output,
            ),
        )

    def test_unresolved_fields_are_listed_by_file(self):
        _, generated, _ = self.generate()
        fields = gen.unresolved_fields(generated)
        self.assertEqual([(os.path.basename(p), k) for p, k, _ in fields], [('b_config.json', 'b.image')])
        text = gen.format_unresolved(fields, generated, self.attempt)
        self.assertIn('1 unresolved field(s) across 1 generated file(s). No suite has run.', text)
        location = gen.config_location(os.path.join(self.dir, 'b_config.json'))
        self.assertIn(os.path.join('gen', location) + '  (config_overrides of install_rvs, rvs_cvs)', text)
        self.assertIn('b.image  <changeme>', text)

    def test_generator_failure_stops(self):
        with self.assertRaises(gen.GenerateError) as ctx:
            self.generate(runner=lambda *args, env=None: 1)
        self.assertIn('failed for b_config.json (exit 1)', str(ctx.exception))

    def test_exit_two_is_not_a_failure(self):
        _, generated, _ = self.generate(runner=lambda *args, env=None: 2)
        self.assertEqual([g.exit_code for g in generated], [2, 2])

    def test_two_spellings_of_one_field_stop_cleanly(self):
        data = self.manifest()
        data['suite_inputs']['suite_b']['config_overrides'] = {'.a.level': 3}
        with self.assertRaises(gen.GenerateError) as ctx:
            self.generate(data)
        self.assertIn('both set a.level', str(ctx.exception))

    def test_site_configs_with_one_name_stay_apart(self):
        os.makedirs(os.path.join(self.dir, 'one'))
        os.makedirs(os.path.join(self.dir, 'two'))
        self.write_json(os.path.join('one', 'cfg.json'), {'x': '<changeme>'})
        self.write_json(os.path.join('two', 'cfg.json'), {'x': 'set'})
        data = self.manifest()
        data['suite_inputs']['suite_a'] = {'config_file': 'one/cfg.json'}
        data['suite_inputs']['suite_b'] = {'config_file': 'two/cfg.json'}
        _, generated, _ = self.generate(data)
        outputs = [g.output for g in generated if g.suites in (['suite_a'], ['suite_b'])]
        self.assertEqual(len(set(outputs)), 2)
        self.assertEqual([k for p, k, _ in gen.unresolved_fields(generated) if p in outputs], ['x'])

    def test_a_token_that_expands_to_a_pending_value_is_not_written(self):
        data = self.manifest()
        data['global_config_overrides'] = {'image': '<amd-pending: an image>', 'path': '<amd-pending: a path>'}
        data['suite_inputs']['rvs_cvs']['config_overrides'] = {'b.image': '{image}'}
        _, generated, _ = self.generate(data)
        rvs = generated[0]
        with open(rvs.override_file, encoding='utf-8') as handle:
            self.assertEqual(json.load(handle), {})
        self.assertEqual(rvs.pending, [('rvs_cvs', 'b.image', '<amd-pending: an image>')])

    def test_threshold_copy_is_scanned(self):
        self.write_json('t_config.json', {'threshold_json': 't_threshold.json', 'x': 1})
        self.write_json('t_threshold.json', {'cell': {'metric': {'value': '<changeme>'}}})
        data = base_manifest()
        data['suite_inputs']['suite_a']['config_file'] = 't_config.json'
        _, generated, _ = self.generate(data)
        self.assertTrue(generated[0].threshold.endswith('t_config_threshold.json'))
        self.assertEqual([k for _, k, _ in gen.unresolved_fields(generated)], ['cell.metric.value'])
        text = gen.format_unresolved(gen.unresolved_fields(generated), generated, self.attempt)
        self.assertIn('t_config_threshold.json  (threshold_overrides of suite_a)', text)


class TestShippedManifest(AcceptanceCase):
    def test_mi325x_leaves_only_site_answers(self):
        shipped = os.path.join(mf.shipped_manifest_dir(), 'mi325x_acceptance_manifest_v1.json')
        plan = build_plan(mf.load_manifest(shipped))
        template_path = os.path.join(os.path.dirname(gen.__file__), '..', '..', 'input', 'generate')
        with open(os.path.join(template_path, 'detected_config_template.json'), encoding='utf-8') as handle:
            template = json.load(handle)

        def answer(node):
            if isinstance(node, dict):
                return {k: answer(v) for k, v in node.items() if not k.startswith('_')}
            if node == '<detect-ambiguous>':
                return '<ambiguous a|b>'
            return 'detected' if node == '<detect>' else node

        facts = FakeFacts(self.write_json('facts.json', answer(template)))
        attempt = Attempt.create(os.path.join(self.dir, 'ws'))
        attempt.use_config_gen_dir('acceptance_configs')
        calls = []
        with mock.patch.object(gen, 'run_cvs', side_effect=in_process_generator(calls)):
            with redirect_stdout(io.StringIO()):
                generated = gen.generate_configs(plan, attempt, facts)
        keys = {key for _, key, _ in gen.unresolved_fields(generated)}
        self.assertEqual(len(generated), 5)
        for answered_by_facts in ('host.rocm_version', 'host.fw_dict.CP_MEC1', 'rvs.path', 'transferbench.rocm_path'):
            self.assertNotIn(answered_by_facts, keys)
        for site_answer in ('container.image', 'preflight.node_check.expected_rocm_version'):
            self.assertIn(site_answer, keys)
        preflight = next(g for g in generated if g.suites == ['preflight_checks'])
        with open(preflight.output, encoding='utf-8') as handle:
            rdma = json.load(handle)['preflight']['connectivity_check']['rdma']
        self.assertEqual(rdma['connectivity_mode'], 'full_mesh')


class FakeInputs:
    def __init__(self, config_overrides=None, threshold_overrides=None, config_file='x.json'):
        self.config_overrides = config_overrides or {}
        self.threshold_overrides = threshold_overrides or {}
        self.config_file = config_file


class FakeRun:
    def __init__(self, suite, **inputs):
        self.suite = suite
        self.inputs = FakeInputs(**inputs)


HOST = {'host': {'rocm_version': '<changeme>', 'bios_version': '<changeme>', 'fw_dict': {'PM': '<changeme>'}}}
PREFLIGHT = {'preflight': {'node_check': {'expected_rocm_version': '<changeme>'}}}


class TestBkc(unittest.TestCase):
    def test_pending_fields(self):
        bkc = {'rocm_version': '<amd-pending: x>', 'sbios': '1.2', 'release': '<amd-pending: y>'}
        self.assertEqual(gen.bkc_pending(bkc), ['release', 'rocm_version'])

    def test_concrete_values_become_expected_values(self):
        bkc = {'rocm_version': '6.4.1', 'sbios': '<amd-pending: s>', 'gpu_firmware': {'PM': '85.1'}}
        entries, notes = gen.bkc_overrides(bkc, 'host_configs_cvs', HOST)
        self.assertEqual(entries, {'host.rocm_version': '6.4.1', 'host.fw_dict.PM': '85.1'})
        self.assertEqual(notes, [])
        entries, _ = gen.bkc_overrides(bkc, 'preflight_checks', PREFLIGHT)
        self.assertEqual(entries, {'preflight.node_check.expected_rocm_version': '6.4.1'})
        self.assertEqual(gen.bkc_overrides(bkc, 'rvs_cvs', HOST), ({}, []))

    def test_field_missing_from_this_cvs_is_noted(self):
        entries, notes = gen.bkc_overrides({'kernel_parameters': ['iommu=pt']}, 'host_configs_cvs', HOST)
        self.assertEqual(entries, {})
        self.assertIn('has no field host.kernel_params.required', notes[0])

    def test_kernel_parameters_become_the_required_tokens_of_the_kernel_params_section(self):
        config = {
            'host': {
                'kernel_params': {
                    'required': ['pci=realloc=off'],
                    'optional': [],
                    'required_intel': [],
                }
            }
        }
        bkc = {
            'kernel_parameters': ['iommu=pt'],
            'kernel_parameters_optional': ['pci=bfsort'],
            'kernel_parameters_intel': ['intel_iommu=on'],
        }
        entries, notes = gen.bkc_overrides(bkc, 'host_configs_cvs', config)
        self.assertEqual(
            entries,
            {
                'host.kernel_params.required': ['iommu=pt'],
                'host.kernel_params.optional': ['pci=bfsort'],
                'host.kernel_params.required_intel': ['intel_iommu=on'],
            },
        )
        self.assertEqual(notes, [])

    def test_gpu_firmware_must_be_a_mapping(self):
        entries, notes = gen.bkc_overrides({'gpu_firmware': '85.1'}, 'host_configs_cvs', HOST)
        self.assertEqual(entries, {})
        self.assertIn('must map firmware ids', notes[0])

    def test_bkc_wins_over_globals_and_rejects_a_suite_override(self):
        runs = [FakeRun('host_configs_cvs')]
        overrides, _, _, _ = gen.build_overrides(HOST, runs, {'rocm_version': '9.9'}, {'rocm_version': '6.4.1'})
        self.assertEqual(overrides, {'host.rocm_version': '6.4.1'})
        runs = [FakeRun('host_configs_cvs', config_overrides={'host.rocm_version': '6.0'})]
        with self.assertRaises(gen.GenerateError) as ctx:
            gen.build_overrides(HOST, runs, {}, {'rocm_version': '6.4.1'})
        self.assertIn('host.rocm_version, which the bkc block sets', str(ctx.exception))

    def test_suite_may_answer_a_field_while_its_bkc_value_is_pending(self):
        runs = [FakeRun('host_configs_cvs', config_overrides={'host.rocm_version': '6.0'})]
        overrides, _, _, _ = gen.build_overrides(HOST, runs, {}, {'rocm_version': '<amd-pending: v>'})
        self.assertEqual(overrides, {'host.rocm_version': '6.0'})


class TestThresholdOverrides(AcceptanceCase):
    def result(self, threshold=True, threshold_json='mine_threshold.json'):
        output = self.write_json('mine.json', {'threshold_json': threshold_json})
        if threshold:
            self.write_json('mine_threshold.json', {'_comment': 'c', 'CELL=1': {'m': {'kind': 'min', 'value': 1}}})
        return gen.GeneratedConfig('mine.json', output, output, None, ['suite_a'])

    def read_threshold(self):
        with open(os.path.join(self.dir, 'mine_threshold.json'), encoding='utf-8') as handle:
            return json.load(handle)

    def test_merged_into_the_copy(self):
        result = self.result()
        runs = [
            FakeRun('suite_a', threshold_overrides={'CELL=1': {'m': {'kind': 'min', 'value': 5}, 'n': {'value': 2}}})
        ]
        gen.apply_threshold_overrides(result, runs)
        self.assertEqual(self.read_threshold()['CELL=1'], {'m': {'kind': 'min', 'value': 5}, 'n': {'value': 2}})

    def test_pending_specs_keep_the_shipped_threshold(self):
        result = self.result()
        runs = [
            FakeRun(
                'suite_a',
                threshold_overrides={'CELL=1': {'m': '<amd-pending: bar>', 'n': {'value': '<amd-pending: n>'}}},
            ),
            FakeRun('suite_b', threshold_overrides={'CELL=1': {'m': {'value': 7}}}),
        ]
        with redirect_stdout(io.StringIO()) as out:
            gen.apply_threshold_overrides(result, runs)
        self.assertEqual(self.read_threshold()['CELL=1']['m'], {'value': 7})
        self.assertNotIn('n', self.read_threshold()['CELL=1'])
        self.assertEqual(
            result.pending_thresholds,
            [
                ('suite_a', 'CELL=1', 'm', '<amd-pending: bar>'),
                ('suite_a', 'CELL=1', 'n', {'value': '<amd-pending: n>'}),
            ],
        )
        self.assertIn('threshold_overrides CELL=1 m is pending', out.getvalue())

    def test_nothing_to_apply_leaves_the_file(self):
        result = self.result()
        gen.apply_threshold_overrides(result, [FakeRun('suite_a')])
        self.assertEqual(self.read_threshold()['CELL=1']['m']['value'], 1)

    def test_unknown_cell(self):
        runs = [FakeRun('suite_a', threshold_overrides={'CELL=2': {'m': {'value': 5}}})]
        with self.assertRaises(gen.GenerateError) as ctx:
            gen.apply_threshold_overrides(self.result(), runs)
        self.assertIn('cells not in mine_threshold.json: CELL=2; its cells are: CELL=1', str(ctx.exception))

    def test_metrics_must_be_a_mapping(self):
        with self.assertRaises(gen.GenerateError):
            gen.apply_threshold_overrides(self.result(), [FakeRun('suite_a', threshold_overrides={'CELL=1': 5})])

    def test_cell_and_file_must_be_objects(self):
        result = self.result()
        self.write_json('mine_threshold.json', {'CELL=1': None})
        runs = [FakeRun('suite_a', threshold_overrides={'CELL=1': {'m': {'value': 5}}})]
        with self.assertRaises(gen.GenerateError) as ctx:
            gen.apply_threshold_overrides(result, runs)
        self.assertIn('cell CELL=1 is not an object of metrics', str(ctx.exception))
        self.write_json('mine_threshold.json', [1])
        with self.assertRaises(gen.GenerateError):
            gen.apply_threshold_overrides(result, runs)

    def test_two_suites_disagree(self):
        runs = [
            FakeRun('suite_a', threshold_overrides={'CELL=1': {'m': {'value': 5}}}),
            FakeRun('suite_b', threshold_overrides={'CELL=1': {'m': {'value': 6}}}),
        ]
        with self.assertRaises(gen.GenerateError) as ctx:
            gen.apply_threshold_overrides(self.result(), runs)
        self.assertIn('suite_a and suite_b share mine.json but set threshold CELL=1 m', str(ctx.exception))

    def test_unanswered_threshold_file_is_left_to_the_gate(self):
        runs = [FakeRun('suite_a', threshold_overrides={'CELL=1': {'m': {'value': 5}}})]
        gen.apply_threshold_overrides(self.result(threshold=False, threshold_json='<changeme>'), runs)

    def test_missing_copy_of_a_named_threshold_file(self):
        runs = [FakeRun('suite_a', threshold_overrides={'CELL=1': {'m': {'value': 5}}})]
        with self.assertRaises(gen.GenerateError) as ctx:
            gen.apply_threshold_overrides(self.result(threshold=False), runs)
        self.assertIn('was not copied beside the config', str(ctx.exception))


if __name__ == '__main__':
    unittest.main()
