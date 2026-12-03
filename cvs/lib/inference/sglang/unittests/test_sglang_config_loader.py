'''Unit tests for cvs/lib/inference/sglang/sglang_config_loader.py.'''

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from cvs.lib.inference.sglang import sglang_common, sglang_config_loader as loader
from cvs.unittests.support import FAKE_CRED

FAKE_CRED_FILE = '/home/user/.hf_token'

_THRESHOLDS = {
    'ISL=1024,OSL=1024,TP=8,PP=1,CONC=64': {
        'output_throughput_per_sec': {'kind': 'min_tok_s', 'value': 900},
        'mean_ttft_ms': {'kind': 'max_ms', 'value': 60000},
        'mfu': {'kind': 'min', 'value': 0.02},
    },
    'ISL=8192,OSL=1024,TP=8,PP=1,CONC=64': {
        'output_throughput_per_sec': {'kind': 'min_tok_s', 'value': 450},
    },
    'ACC_ISL=131072,OSL=1024': {'pass_rate': {'kind': 'min', 'value': 0.95}},
    'BENCH=lm_eval_gsm8k': {'exact_match,flexible-extract': {'kind': 'min', 'value': 0.95}},
}


class TestFlatExpectedFromSpecs(unittest.TestCase):
    def test_unwraps_spec_dicts_and_bare_values(self):
        flat = loader.flat_expected_from_specs(
            {
                'mean_ttft_ms': {'kind': 'max_ms', 'value': 60000},
                'mfu': 0.02,
            }
        )
        self.assertEqual(flat, {'mean_ttft_ms': 60000.0, 'mfu': 0.02})


class TestPerfCellKey(unittest.TestCase):
    def test_builds_key_from_benchmark_params(self):
        bp = {
            'tensor_parallelism': '8',
            'pipeline_parallelism': '1',
            'max_concurrency': '64',
            'inference_tests': {'bench_serv_random': {'input_length': '1024', 'output_length': '1024'}},
        }
        self.assertEqual(loader.perf_cell_key(bp), 'ISL=1024,OSL=1024,TP=8,PP=1,CONC=64')


class TestPerfCellsFromThresholds(unittest.TestCase):
    def test_selects_and_sorts_perf_cells_only(self):
        cells = loader.perf_cells_from_thresholds(_THRESHOLDS)
        self.assertEqual(
            [(c['isl'], c['osl'], c['conc']) for c in cells],
            [('1024', '1024', '64'), ('8192', '1024', '64')],
        )


class TestPerfCellsForVariant(unittest.TestCase):
    def test_selects_runs_and_attaches_overrides(self):
        variant = mock.Mock(
            thresholds=_THRESHOLDS,
            benchmark_params={'tensor_parallelism': '8', 'pipeline_parallelism': '1'},
            sweeps={
                'ISL=8192,OSL=1024,TP=8,PP=1,CONC=64': {
                    'num_prompts': '50',
                }
            },
            sweep={
                'runs': [
                    {
                        'combo': 'ISL=8192,OSL=1024,TP=8,PP=1,CONC=64',
                    }
                ]
            },
        )

        cells = loader.perf_cells_for_variant(variant)

        self.assertEqual(len(cells), 1)
        self.assertEqual(cells[0]['isl'], '8192')
        self.assertEqual(cells[0]['benchmark_overrides'], {'num_prompts': '50'})
        self.assertEqual(cells[0]['benchmark_params']['num_prompts'], '50')

    def test_empty_runs_uses_every_threshold_cell(self):
        variant = mock.Mock(
            thresholds=_THRESHOLDS,
            benchmark_params={'tensor_parallelism': '8', 'pipeline_parallelism': '1'},
            sweeps={},
            sweep={'runs': []},
        )

        cells = loader.perf_cells_for_variant(variant)

        self.assertEqual(
            [cell['cell_key'] for cell in cells],
            ['ISL=1024,OSL=1024,TP=8,PP=1,CONC=64', 'ISL=8192,OSL=1024,TP=8,PP=1,CONC=64'],
        )

    def test_selected_sweep_combo_keys_empty_runs(self):
        threshold_cells = loader.perf_cells_from_thresholds(_THRESHOLDS)
        self.assertEqual(
            loader.selected_sweep_combo_keys({'runs': []}, threshold_cells),
            [cell['cell_key'] for cell in threshold_cells],
        )

    def test_selected_sweep_combo_keys_listed_runs(self):
        threshold_cells = loader.perf_cells_from_thresholds(_THRESHOLDS)
        self.assertEqual(
            loader.selected_sweep_combo_keys(
                {
                    'runs': [
                        {'combo': 'ISL=1024,OSL=1024,TP=8,PP=1,CONC=64'},
                        {'combo': 'ISL=1024,OSL=1024,TP=8,PP=1,CONC=128'},
                    ]
                },
                threshold_cells,
            ),
            [
                'ISL=1024,OSL=1024,TP=8,PP=1,CONC=64',
                'ISL=1024,OSL=1024,TP=8,PP=1,CONC=128',
            ],
        )

    def test_rejects_combo_without_matching_threshold_shape(self):
        variant = mock.Mock(
            thresholds=_THRESHOLDS,
            benchmark_params={'tensor_parallelism': '8', 'pipeline_parallelism': '1'},
            sweeps={},
            sweep={
                'runs': [
                    {
                        'combo': 'ISL=4096,OSL=1024,TP=8,PP=1,CONC=64',
                    }
                ]
            },
        )

        with self.assertRaisesRegex(ValueError, 'no matching threshold cell'):
            loader.perf_cells_for_variant(variant)


class TestPerfSpecsForCell(unittest.TestCase):
    def test_returns_flattened_gates(self):
        self.assertEqual(
            loader.perf_specs_for_cell(_THRESHOLDS, '1024', '1024', '64'),
            {'output_throughput_per_sec': 900.0, 'mean_ttft_ms': 60000.0, 'mfu': 0.02},
        )

    def test_accepts_int_cell_coordinates(self):
        self.assertEqual(loader.perf_specs_for_cell(_THRESHOLDS, 8192, 1024, 64), {'output_throughput_per_sec': 450.0})

    def test_ignores_tp_and_pp_in_cell_key(self):
        thresholds = {'ISL=1024,OSL=1024,TP=16,PP=2,CONC=8': {'mfu': {'kind': 'min', 'value': 0.05}}}
        self.assertEqual(loader.perf_specs_for_cell(thresholds, '1024', '1024', '8'), {'mfu': 0.05})

    def test_unknown_cell_returns_empty(self):
        self.assertEqual(loader.perf_specs_for_cell(_THRESHOLDS, '1024', '1024', '256'), {})

    def test_skips_null_specs(self):
        thresholds = {'ISL=1024,OSL=1024,TP=8,PP=1,CONC=4': {'mfu': None, 'goodput': {'kind': 'min', 'value': 0.99}}}
        self.assertEqual(loader.perf_specs_for_cell(thresholds, '1024', '1024', '4'), {'goodput': 0.99})


class TestResolveBenchmarkVariantKey(unittest.TestCase):
    def setUp(self):
        # The resolver honours SGLANG_BENCHMARK_KEY; pin it empty so the result
        # does not depend on the developer's or CI runner's environment.
        patcher = mock.patch.dict(os.environ, {'SGLANG_BENCHMARK_KEY': ''})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_single_variant_is_selected(self):
        root = {'benchmark_params': {'llama-70b': {}}}
        self.assertEqual(loader.resolve_benchmark_variant_key(root, 'cfg.json'), 'llama-70b')

    def test_multiple_variants_require_explicit_selection(self):
        root = {'benchmark_params': {'a': {}, 'b': {}}}
        with self.assertRaises(ValueError):
            loader.resolve_benchmark_variant_key(root, 'cfg.json')

    def test_missing_benchmark_params_raises(self):
        with self.assertRaises(ValueError):
            loader.resolve_benchmark_variant_key({}, 'cfg.json')


class TestUnifiedRuntimeViews(unittest.TestCase):
    def setUp(self):
        self.raw = {
            'threshold_json': 'threshold.json',
            'paths': {
                'log_dir': '/logs',
                'hf_token_file': FAKE_CRED_FILE,
            },
            'model': {'id': '/models/model'},
            'container': {
                'name': 'sglang',
                'image': 'image',
                'lifetime': 'per_run',
                'runtime': {
                    'name': 'docker',
                    'args': {
                        'shm_size': '128G',
                        'volumes': ['/host:/container', '/host-ro:/container-ro:ro'],
                        'devices': ['/dev/kfd'],
                        'env': {'FROM_RUNTIME': '1'},
                    },
                },
            },
            'roles': {
                'server': {
                    'nnodes': '2',
                    'benchmark_serv_node': 'node1',
                    'proxy_router_serv_port': '8000',
                }
            },
            'params': {
                'tensor_parallelism': '8',
                'pipeline_parallelism': '2',
                'add_export_env': ['SGLANG_USE_AITER=1'],
                'inference_tests': {
                    'bench_serv_random': {
                        'enforce_thresholds': False,
                    }
                },
            },
            'accuracy': {
                'tasks': [
                    {
                        'id': 'lm_eval_hellaswag',
                        'tasks': 'hellaswag',
                    }
                ]
            },
            'long_ctx_niah': {
                'num_prompts': '6',
            },
        }
        self.thresholds = {
            'ISL=1024,OSL=1024,TP=8,PP=2,CONC=4': {
                'mfu': {'kind': 'min', 'value': 0.1},
            },
            'BENCH=lm_eval_hellaswag': {
                'acc_norm,none': {'kind': 'min', 'value': 0.23},
            },
        }

    def test_sglang_cli_section_reaches_the_controller_dict(self):
        self.raw['sglang_cli'] = {
            'split_cuda_graph_flags': False,
            'router_binary': 'sglang_router.launch_router',
            'benchmark_module': 'sglang.bench_serving',
        }
        inference, _params, _server = loader._unified_runtime_views(self.raw, self.thresholds)
        self.assertEqual(inference['sglang_cli'], self.raw['sglang_cli'])

    def test_missing_sglang_cli_section_is_left_out_of_the_controller_dict(self):
        inference, _params, _server = loader._unified_runtime_views(self.raw, self.thresholds)
        self.assertNotIn('sglang_cli', inference)

    def test_invalid_sglang_cli_section_fails_at_load(self):
        self.raw['sglang_cli'] = {'split_cuda_graph_flags': True}
        with self.assertRaisesRegex(ValueError, 'sglang_cli requires'):
            loader._unified_runtime_views(self.raw, self.thresholds)

    def test_builds_existing_controller_dicts(self):
        inference, params, server = loader._unified_runtime_views(self.raw, self.thresholds)

        self.assertEqual(inference['container_name'], 'sglang')
        self.assertEqual(inference['nnodes'], '2')
        self.assertEqual(inference['container_config']['volume_dict']['/host-ro'], '/container-ro:ro')
        self.assertEqual(params['model'], '/models/model')
        self.assertEqual(params['inference_tests']['lm_eval_hellaswag']['tasks'], 'hellaswag')
        self.assertEqual(params['inference_tests']['long_ctx_niah']['num_prompts'], '6')
        self.assertEqual(
            params['inference_tests']['lm_eval_hellaswag']['expected_results']['hellaswag'],
            {'acc_norm,none': 0.23},
        )
        self.assertEqual(server['env']['SGLANG_USE_AITER'], '1')
        self.assertIn('SGLANG_USE_AITER=1', params['add_export_env'])
        self.assertIn('FROM_RUNTIME=1', params['add_export_env'])

    def test_hf_token_is_not_copied_into_logged_env(self):
        self.raw['container']['runtime']['args']['env']['HF_TOKEN'] = FAKE_CRED
        self.raw['params']['add_export_env'].append(f'HF_TOKEN={FAKE_CRED}')

        inference, params, server = loader._unified_runtime_views(self.raw, self.thresholds)

        self.assertNotIn('HF_TOKEN', server['env'])
        self.assertNotIn('HF_TOKEN', inference['container_config']['env_dict'])
        self.assertFalse(any(str(entry).startswith('HF_TOKEN=') for entry in params['add_export_env']))
        self.assertNotIn(FAKE_CRED, str(server['env']))
        self.assertNotIn(FAKE_CRED, str(params['add_export_env']))

    def test_duplicate_accuracy_task_ids_raise(self):
        self.raw['accuracy']['tasks'].append(
            {
                'id': 'lm_eval_hellaswag',
                'tasks': 'hellaswag',
            }
        )

        with self.assertRaisesRegex(ValueError, 'duplicate accuracy task id'):
            loader._unified_runtime_views(self.raw, self.thresholds)

    def test_builds_controller_views_from_server_and_benchmark_blocks(self):
        raw = {
            'enforce_thresholds': False,
            'threshold_json': 'threshold.json',
            'paths': {
                'log_dir': '/logs',
                'hf_token_file': FAKE_CRED_FILE,
            },
            'container': {
                'name': 'sglang',
                'image': 'image',
                'lifetime': 'per_run',
                'runtime': {
                    'name': 'docker',
                    'args': {
                        'volumes': ['/host:/container'],
                        'devices': ['/dev/kfd'],
                        'env': {
                            'NCCL_IB_HCA': 'rdma0',
                            'SGLANG_USE_AITER': '1',
                        },
                    },
                },
            },
            'server_params': {
                'model': '/models/model',
                'tensor_parallelism': '8',
                'pipeline_parallelism': '2',
                'server_node_list': ['node1', 'node2'],
                'benchmark_serv_node': 'node1',
            },
            'benchmark_params': {
                'backend': 'sglang',
                'num_prompts': '25',
                'model_num_params': '671000000000',
            },
            'accuracy': {'tasks': []},
        }

        inference, params, server = loader._unified_runtime_views(raw, self.thresholds)

        self.assertEqual(inference['nccl_ib_hca'], 'rdma0')
        self.assertEqual(inference['server_node_list'], ['node1', 'node2'])
        self.assertEqual(params['model'], '/models/model')
        self.assertEqual(params['tensor_parallelism'], '8')
        self.assertEqual(params['inference_tests']['bench_serv_random']['num_prompts'], '25')
        self.assertFalse(params['inference_tests']['bench_serv_random']['enforce_thresholds'])
        self.assertEqual(params['add_export_env'], ['SGLANG_USE_AITER=1'])
        self.assertEqual(server['env']['NCCL_IB_HCA'], 'rdma0')
        self.assertEqual(server['env']['SGLANG_USE_AITER'], '1')
        self.assertEqual(inference['hsa_force_fine_grain_pcie'], '1')
        self.assertEqual(server['env']['HSA_FORCE_FINE_GRAIN_PCIE'], '1')
        self.assertNotIn('ADD_EXPORT_ENV', server['env'])
        for key, value in server['env'].items():
            self.assertNotIn(' ', value, f'{key} carries an unquotable space: {value!r}')

    def test_hsa_force_fine_grain_pcie_comes_from_runtime_env(self):
        raw = {
            'threshold_json': 'threshold.json',
            'paths': {
                'log_dir': '/logs',
                'hf_token_file': FAKE_CRED_FILE,
            },
            'container': {
                'name': 'sglang',
                'image': 'image',
                'runtime': {
                    'args': {
                        'env': {
                            'NCCL_DEBUG': 'ERROR',
                            'HSA_FORCE_FINE_GRAIN_PCIE': '0',
                        },
                    },
                },
            },
            'server_params': {
                'model': '/models/model',
                'tensor_parallelism': '8',
            },
            'benchmark_params': {'num_prompts': '25'},
        }

        inference, params, server = loader._unified_runtime_views(raw, self.thresholds)

        self.assertEqual(inference['hsa_force_fine_grain_pcie'], '0')
        self.assertEqual(server['env']['HSA_FORCE_FINE_GRAIN_PCIE'], '0')
        self.assertNotIn('HSA_FORCE_FINE_GRAIN_PCIE=0', params.get('add_export_env') or [])


class TestAddExportEnvFromRuntime(unittest.TestCase):
    def test_extra_scalar_env_becomes_export_lines(self):
        self.assertEqual(
            loader._add_export_env_from_runtime(
                {
                    'NCCL_DEBUG': 'ERROR',
                    'SGLANG_USE_AITER': '1',
                    'GPU_ARCHS': 'gfx942',
                    'HSA_FORCE_FINE_GRAIN_PCIE': '0',
                }
            ),
            ['SGLANG_USE_AITER=1', 'GPU_ARCHS=gfx942'],
        )

    def test_legacy_add_export_env_list_merges_without_duplicates(self):
        self.assertEqual(
            loader._add_export_env_from_runtime(
                {
                    'ADD_EXPORT_ENV': ['SGLANG_USE_AITER=1', 'GPU_ARCHS=gfx942'],
                    'SGLANG_USE_AITER': '1',
                },
                ['SGLANG_USE_AITER=1'],
            ),
            ['SGLANG_USE_AITER=1', 'GPU_ARCHS=gfx942'],
        )


class TestUnifiedPackagedConfigs(unittest.TestCase):
    @staticmethod
    def _replace_changeme(value):
        if isinstance(value, str):
            return value.replace('<changeme>', 'node1')
        if isinstance(value, list):
            return [TestUnifiedPackagedConfigs._replace_changeme(item) for item in value]
        if isinstance(value, dict):
            return {key: TestUnifiedPackagedConfigs._replace_changeme(item) for key, item in value.items()}
        return value

    def test_all_sglang_workload_configs_load(self):
        config_dir = Path(__file__).resolve().parents[4] / 'input' / 'config_file' / 'inference' / 'sglang'
        config_paths = []
        for prefix in ('mi3xx', 'mi35x'):
            config_paths += sorted(config_dir.glob(f'{prefix}_sglang_*_single.json'))
            config_paths += sorted(config_dir.glob(f'{prefix}_sglang_*_distributed.json'))
            config_paths += sorted(config_dir.glob(f'{prefix}_sglang_*_disaggregated.json'))
        self.assertEqual(
            {path.name for path in config_paths},
            {
                'mi35x_sglang_deepseek_r1_0528_disaggregated.json',
                'mi35x_sglang_deepseek_r1_0528_distributed.json',
                'mi35x_sglang_deepseek_r1_0528_single.json',
                'mi35x_sglang_deepseek_v4_flash_disaggregated.json',
                'mi35x_sglang_deepseek_v4_flash_distributed.json',
                'mi35x_sglang_deepseek_v4_flash_single.json',
                'mi35x_sglang_llama_70b_disaggregated.json',
                'mi35x_sglang_llama_70b_distributed.json',
                'mi35x_sglang_llama_70b_single.json',
                'mi35x_sglang_qwen35_397b_disaggregated.json',
                'mi35x_sglang_qwen35_397b_distributed.json',
                'mi35x_sglang_qwen35_397b_single.json',
                'mi3xx_sglang_deepseek_r1_0528_disaggregated.json',
                'mi3xx_sglang_deepseek_r1_0528_distributed.json',
                'mi3xx_sglang_deepseek_r1_0528_single.json',
                'mi3xx_sglang_deepseek_v4_flash_disaggregated.json',
                'mi3xx_sglang_deepseek_v4_flash_distributed.json',
                'mi3xx_sglang_deepseek_v4_flash_single.json',
                'mi3xx_sglang_llama_70b_disaggregated.json',
                'mi3xx_sglang_llama_70b_distributed.json',
                'mi3xx_sglang_llama_70b_single.json',
                'mi3xx_sglang_qwen35_397b_disaggregated.json',
                'mi3xx_sglang_qwen35_397b_distributed.json',
                'mi3xx_sglang_qwen35_397b_single.json',
            },
        )

        for config_path in config_paths:
            with self.subTest(config=config_path.name):
                raw = self._replace_changeme(json.loads(config_path.read_text(encoding='utf-8')))
                raw['threshold_json'] = str((config_dir / raw['threshold_json']).resolve())
                with tempfile.TemporaryDirectory() as tmp:
                    temp_config = Path(tmp) / config_path.name
                    temp_config.write_text(json.dumps(raw), encoding='utf-8')
                    variant = loader.load_variant(str(temp_config), {'username': 'test'})

                self.assertEqual(variant.framework, 'sglang')
                self.assertEqual(len(variant.accuracy.tasks), 2)
                expected_tests = {'bench_serv_random', 'lm_eval_hellaswag', 'lm_eval_gsm8k'}
                if raw.get('long_ctx_niah'):
                    expected_tests.add('long_ctx_niah')
                self.assertEqual(
                    set(variant.benchmark_params['inference_tests']),
                    expected_tests,
                )
                self.assertEqual(
                    set(variant.params.inference_tests),
                    expected_tests,
                )
                self.assertEqual(variant.params.add_flags, raw['server_params'].get('add_flags') or [])
                self.assertFalse(variant.enforce_thresholds)
                self.assertEqual(variant.model.id, raw['server_params']['model'])
                self.assertEqual(
                    variant.benchmark_params['tensor_parallelism'],
                    raw['server_params']['tensor_parallelism'],
                )
                self.assertEqual(
                    variant.benchmark_params['inference_tests']['bench_serv_random']['num_prompts'],
                    raw['benchmark_params']['num_prompts'],
                )
                if variant.topology == 'single':
                    self.assertNotIn('benchmark_serv_node', raw['server_params'])
                    self.assertNotIn('proxy_router_serv_port', raw['server_params'])
                    self.assertEqual(variant.inference['proxy_router_serv_port'], '8000')
                    self.assertNotIn('benchmark_serv_node', variant.inference)
                elif variant.topology == 'distributed':
                    self.assertNotIn('server_node_list', raw['server_params'])
                    self.assertNotIn('benchmark_serv_node', raw['server_params'])
                    self.assertNotIn('dist_init_port', raw['server_params'])
                    self.assertNotIn('proxy_router_serv_port', raw['server_params'])
                    self.assertEqual(
                        variant.inference['proxy_router_serv_port'],
                        str(raw['server_params'].get('serve_port') or '8000'),
                    )
                    self.assertEqual(variant.inference['dist_init_port'], '40001')
                    self.assertEqual(str(variant.inference['nnodes']), '2')
                    self.assertNotIn('benchmark_serv_node', variant.inference)
                    self.assertNotIn('server_node_list', variant.inference)
                elif variant.topology == 'disaggregated':
                    for key in (
                        'prefill_node_list',
                        'decode_node_list',
                        'proxy_router_node',
                        'benchmark_serv_node',
                        'prefill_serv_port',
                        'decode_serv_port',
                        'proxy_router_port',
                        'prefill_coordinator_addr',
                        'decode_coordinator_addr',
                        'prefill_coordinator_port',
                        'decode_coordinator_port',
                        'proxy_router_serv_port',
                    ):
                        self.assertNotIn(key, raw['server_params'])
                    self.assertEqual(str(variant.inference['nnodes']), '2')
                    self.assertEqual(
                        variant.inference['proxy_router_serv_port'],
                        str(raw['server_params'].get('serve_port') or '8000'),
                    )
                    self.assertEqual(
                        variant.inference['proxy_router_port'],
                        str(raw['server_params'].get('serve_port') or '8000'),
                    )
                    self.assertEqual(variant.inference['prefill_serv_port'], '30001')
                    self.assertEqual(variant.inference['decode_serv_port'], '30002')
                    self.assertEqual(variant.inference['prefill_coordinator_port'], '40001')
                    self.assertEqual(variant.inference['decode_coordinator_port'], '40002')
                    self.assertNotIn('prefill_node_list', variant.inference)
                    self.assertNotIn('benchmark_serv_node', variant.inference)
                else:
                    self.fail(f'unexpected topology {variant.topology!r}')
                self.assertEqual(
                    variant.inference['nccl_debug'],
                    raw['container']['runtime']['args']['env']['NCCL_DEBUG'],
                )
                runtime_env = raw['container']['runtime']['args']['env']
                container = loader.orchestrator_container_from_variant(variant)
                self.assertEqual(container['env']['NCCL_DEBUG'], variant.inference['nccl_debug'])
                self.assertEqual(container['env']['SGLANG_USE_AITER'], '1')
                for env_key in ('AMDGCN_USE_BUFFER_OPS', 'ROCM_QUICK_REDUCE_QUANTIZATION', 'GPU_ARCHS'):
                    if env_key in runtime_env:
                        self.assertEqual(container['env'][env_key], runtime_env[env_key])
                self.assertNotIn('env', container['runtime']['args'])
                self.assertIn('volumes', container['runtime']['args'])
                self.assertNotIn('ADD_EXPORT_ENV', container['env'])
                self.assertIn('SGLANG_USE_AITER=1', variant.params.add_export_env)
                perf_cells = loader.perf_cells_for_variant(variant)
                self.assertEqual(
                    [cell['cell_key'] for cell in perf_cells],
                    [run['combo'] for run in raw['sweep']['runs']],
                )

                if 'llama_70b_distributed' in config_path.name:
                    self.assertEqual(
                        variant.params.inference_tests['bench_serv_random']['num_prompts'],
                        '100',
                    )
                if 'GPU_ARCHS' in runtime_env:
                    self.assertIn(f"GPU_ARCHS={runtime_env['GPU_ARCHS']}", variant.params.add_export_env)
                if raw.get('long_ctx_niah'):
                    self.assertEqual(variant.params.inference_tests['long_ctx_niah']['num_prompts'], '6')
                    self.assertIs(variant.params.inference_tests['long_ctx_niah']['enable_thinking'], False)
                if variant.topology == 'disaggregated':
                    self.assertEqual(variant.params.prefill_policy, 'cache_aware')
                    self.assertEqual(variant.params.decode_policy, 'cache_aware')

    def test_missing_topology_role_fails_during_load(self):
        config_dir = Path(__file__).resolve().parents[4] / 'input' / 'config_file' / 'inference' / 'sglang'
        config_path = config_dir / 'mi3xx_sglang_llama_70b_distributed.json'
        raw = self._replace_changeme(json.loads(config_path.read_text(encoding='utf-8')))
        raw['threshold_json'] = str((config_dir / raw['threshold_json']).resolve())
        raw['topology'] = 'distributed'
        del raw['server_params']['nnodes']

        with tempfile.TemporaryDirectory() as tmp:
            temp_config = Path(tmp) / config_path.name
            temp_config.write_text(json.dumps(raw), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'nnodes'):
                loader.load_variant(str(temp_config), {'username': 'test'})

    def test_single_selects_first_host_from_cluster(self):
        config_dir = Path(__file__).resolve().parents[4] / 'input' / 'config_file' / 'inference' / 'sglang'
        config_path = config_dir / 'mi3xx_sglang_llama_70b_single.json'
        raw = self._replace_changeme(json.loads(config_path.read_text(encoding='utf-8')))
        raw['threshold_json'] = str((config_dir / raw['threshold_json']).resolve())
        cluster = {
            'username': 'test',
            'node_dict': {
                'node-a': {'mgmt_ip': 'node-a'},
                'node-b': {'mgmt_ip': 'node-b'},
            },
        }

        with tempfile.TemporaryDirectory() as tmp:
            temp_config = Path(tmp) / config_path.name
            temp_config.write_text(json.dumps(raw), encoding='utf-8')
            variant = loader.load_variant(str(temp_config), cluster)

        self.assertEqual(variant.topology, 'single')
        self.assertEqual(variant.inference['_execution_hosts'], ['node-a'])
        self.assertEqual(variant.inference['benchmark_serv_node'], 'node-a')
        self.assertEqual(variant.inference['sglang_cli'], raw['sglang_cli'])

    def test_every_packaged_config_names_the_newer_cli_forms(self):
        config_dir = Path(__file__).resolve().parents[4] / 'input' / 'config_file' / 'inference' / 'sglang'
        configs = [path for path in sorted(config_dir.glob('*_sglang_*.json')) if 'threshold' not in path.name]
        self.assertTrue(configs)
        for path in configs:
            with self.subTest(path.name):
                section = json.loads(path.read_text(encoding='utf-8'))['sglang_cli']
                self.assertEqual(sglang_common.parse_sglang_cli_config(section), sglang_common.SGLANG_CLI_LATEST)

    def test_packaged_config_with_older_sglang_cli_reaches_the_variant(self):
        config_dir = Path(__file__).resolve().parents[4] / 'input' / 'config_file' / 'inference' / 'sglang'
        config_path = config_dir / 'mi3xx_sglang_llama_70b_single.json'
        raw = self._replace_changeme(json.loads(config_path.read_text(encoding='utf-8')))
        raw['threshold_json'] = str((config_dir / raw['threshold_json']).resolve())
        raw['sglang_cli'] = {
            'split_cuda_graph_flags': False,
            'router_binary': 'sglang_router.launch_router',
            'benchmark_module': 'sglang.bench_serving',
        }
        cluster = {'username': 'test', 'node_dict': {'node-a': {'mgmt_ip': 'node-a'}}}

        with tempfile.TemporaryDirectory() as tmp:
            temp_config = Path(tmp) / config_path.name
            temp_config.write_text(json.dumps(raw), encoding='utf-8')
            variant = loader.load_variant(str(temp_config), cluster)

        self.assertEqual(variant.inference['sglang_cli'], raw['sglang_cli'])

    def test_distributed_selects_first_nnodes_from_cluster(self):
        config_dir = Path(__file__).resolve().parents[4] / 'input' / 'config_file' / 'inference' / 'sglang'
        config_path = config_dir / 'mi3xx_sglang_llama_70b_distributed.json'
        raw = self._replace_changeme(json.loads(config_path.read_text(encoding='utf-8')))
        raw['threshold_json'] = str((config_dir / raw['threshold_json']).resolve())
        cluster = {
            'username': 'test',
            'node_dict': {
                'node-a': {'mgmt_ip': 'node-a'},
                'node-b': {'mgmt_ip': 'node-b'},
                'node-c': {'mgmt_ip': 'node-c'},
            },
        }

        with tempfile.TemporaryDirectory() as tmp:
            temp_config = Path(tmp) / config_path.name
            temp_config.write_text(json.dumps(raw), encoding='utf-8')
            variant = loader.load_variant(str(temp_config), cluster)

        self.assertEqual(variant.inference['_execution_hosts'], ['node-a', 'node-b'])
        self.assertEqual(variant.inference['benchmark_serv_node'], 'node-a')
        self.assertEqual(variant.inference['server_node_list'], ['node-a', 'node-b'])

    def _load_v4_flash(self, prefix='mi35x', drop=(), **server_overrides):
        config_dir = Path(__file__).resolve().parents[4] / 'input' / 'config_file' / 'inference' / 'sglang'
        config_path = config_dir / f'{prefix}_sglang_deepseek_v4_flash_distributed.json'
        raw = self._replace_changeme(json.loads(config_path.read_text(encoding='utf-8')))
        raw['threshold_json'] = str((config_dir / raw['threshold_json']).resolve())
        raw['server_params'].update(server_overrides)
        for key in drop:
            raw['server_params'].pop(key, None)

        with tempfile.TemporaryDirectory() as tmp:
            temp_config = Path(tmp) / config_path.name
            temp_config.write_text(json.dumps(raw), encoding='utf-8')
            return loader.load_variant(str(temp_config), {'username': 'test'})

    def test_v4_flash_config_runs_wide_ep_on_the_distributed_topology(self):
        for prefix in ('mi35x', 'mi3xx'):
            with self.subTest(prefix):
                variant = self._load_v4_flash(prefix)
                self.assertEqual(variant.topology, 'distributed')
                self.assertTrue(sglang_common.wide_ep_enabled(variant.inference))
                self.assertEqual(variant.benchmark_params['expert_parallelism'], '16')
                self.assertEqual(variant.benchmark_params['attn_data_parallelism'], '16')
                self.assertIn('--moe-a2a-backend mori', variant.benchmark_params['add_flags'])

    def test_wide_ep_flag_accepts_a_string(self):
        variant = self._load_v4_flash(enable_wideEP='true')
        self.assertTrue(sglang_common.wide_ep_enabled(variant.inference))

    def test_missing_or_false_flag_loads_as_plain_distributed(self):
        for kwargs in ({'enable_wideEP': 'false'}, {'enable_wideEP': False}, {'drop': ('enable_wideEP',)}):
            with self.subTest(kwargs):
                variant = self._load_v4_flash(**kwargs)
                self.assertEqual(variant.topology, 'distributed')
                self.assertFalse(sglang_common.wide_ep_enabled(variant.inference))

    def test_false_flag_skips_the_wide_ep_layout_checks(self):
        variant = self._load_v4_flash(enable_wideEP='false', expert_parallelism='8', attn_data_parallelism='4')
        self.assertFalse(sglang_common.wide_ep_enabled(variant.inference))

    def test_wide_ep_rejects_an_invalid_flag_value(self):
        with self.assertRaisesRegex(ValueError, 'enable_wideEP must be true or false'):
            self._load_v4_flash(enable_wideEP='yes')

    def test_wide_ep_requires_the_distributed_topology(self):
        with self.assertRaisesRegex(ValueError, 'only supported by the distributed topology'):
            self._load_v4_flash(nnodes='1', tensor_parallelism='8', expert_parallelism='8', attn_data_parallelism='8')

    def test_wide_ep_rejects_expert_size_that_differs_from_tensor_parallel(self):
        with self.assertRaisesRegex(ValueError, 'expert_parallelism == tensor_parallelism'):
            self._load_v4_flash(expert_parallelism='8')

    def test_wide_ep_rejects_tensor_parallel_that_does_not_split_across_nnodes(self):
        with self.assertRaisesRegex(ValueError, 'split evenly across nnodes'):
            self._load_v4_flash(nnodes='3')

    def test_wide_ep_rejects_add_flags_that_override_the_layout(self):
        with self.assertRaisesRegex(ValueError, '--ep-size'):
            self._load_v4_flash(add_flags=['--moe-a2a-backend mori', '--ep-size 8'])

    def test_wide_ep_rejects_unknown_deepep_mode(self):
        with self.assertRaisesRegex(ValueError, 'deepep_mode in'):
            self._load_v4_flash(deepep_mode='fast')

    def test_distributed_fails_when_cluster_is_smaller_than_nnodes(self):
        config_dir = Path(__file__).resolve().parents[4] / 'input' / 'config_file' / 'inference' / 'sglang'
        config_path = config_dir / 'mi3xx_sglang_llama_70b_distributed.json'
        raw = self._replace_changeme(json.loads(config_path.read_text(encoding='utf-8')))
        raw['threshold_json'] = str((config_dir / raw['threshold_json']).resolve())
        cluster = {
            'username': 'test',
            'node_dict': {'node-a': {'mgmt_ip': 'node-a'}},
        }

        with tempfile.TemporaryDirectory() as tmp:
            temp_config = Path(tmp) / config_path.name
            temp_config.write_text(json.dumps(raw), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'requests 2 nodes'):
                loader.load_variant(str(temp_config), cluster)

    def test_distributed_fails_when_nnodes_less_than_2(self):
        config_dir = Path(__file__).resolve().parents[4] / 'input' / 'config_file' / 'inference' / 'sglang'
        config_path = config_dir / 'mi3xx_sglang_llama_70b_distributed.json'
        raw = self._replace_changeme(json.loads(config_path.read_text(encoding='utf-8')))
        raw['threshold_json'] = str((config_dir / raw['threshold_json']).resolve())
        raw['server_params']['nnodes'] = '1'
        raw['topology'] = 'distributed'

        with tempfile.TemporaryDirectory() as tmp:
            temp_config = Path(tmp) / config_path.name
            temp_config.write_text(json.dumps(raw), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'nnodes >= 2'):
                loader.load_variant(str(temp_config), {'username': 'test'})

    def test_disagg_assigns_equal_prefill_decode_from_cluster(self):
        config_dir = Path(__file__).resolve().parents[4] / 'input' / 'config_file' / 'inference' / 'sglang'
        config_path = config_dir / 'mi3xx_sglang_llama_70b_disaggregated.json'
        raw = self._replace_changeme(json.loads(config_path.read_text(encoding='utf-8')))
        raw['threshold_json'] = str((config_dir / raw['threshold_json']).resolve())
        raw['server_params']['nnodes'] = '4'
        cluster = {
            'username': 'test',
            'node_dict': {
                'n0': {'mgmt_ip': 'n0'},
                'n1': {'mgmt_ip': 'n1'},
                'n2': {'mgmt_ip': 'n2'},
                'n3': {'mgmt_ip': 'n3'},
            },
        }

        with tempfile.TemporaryDirectory() as tmp:
            temp_config = Path(tmp) / config_path.name
            temp_config.write_text(json.dumps(raw), encoding='utf-8')
            variant = loader.load_variant(str(temp_config), cluster)

        self.assertEqual(variant.topology, 'disaggregated')
        self.assertEqual(variant.inference['prefill_node_list'], ['n0', 'n2'])
        self.assertEqual(variant.inference['decode_node_list'], ['n1', 'n3'])
        self.assertEqual(variant.inference['proxy_router_node'], 'n0')
        self.assertEqual(variant.inference['benchmark_serv_node'], 'n0')
        self.assertEqual(variant.inference['prefill_coordinator_addr'], 'n0')
        self.assertEqual(variant.inference['decode_coordinator_addr'], 'n1')

    def test_disagg_odd_nnodes_fails_during_load(self):
        config_dir = Path(__file__).resolve().parents[4] / 'input' / 'config_file' / 'inference' / 'sglang'
        config_path = config_dir / 'mi3xx_sglang_llama_70b_disaggregated.json'
        raw = self._replace_changeme(json.loads(config_path.read_text(encoding='utf-8')))
        raw['threshold_json'] = str((config_dir / raw['threshold_json']).resolve())
        raw['server_params']['nnodes'] = '3'

        with tempfile.TemporaryDirectory() as tmp:
            temp_config = Path(tmp) / config_path.name
            temp_config.write_text(json.dumps(raw), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'even nnodes'):
                loader.load_variant(str(temp_config), {'username': 'test'})

    def test_disagg_fails_when_cluster_has_fewer_than_two_hosts(self):
        config_dir = Path(__file__).resolve().parents[4] / 'input' / 'config_file' / 'inference' / 'sglang'
        config_path = config_dir / 'mi3xx_sglang_llama_70b_disaggregated.json'
        raw = self._replace_changeme(json.loads(config_path.read_text(encoding='utf-8')))
        raw['threshold_json'] = str((config_dir / raw['threshold_json']).resolve())
        cluster = {
            'username': 'test',
            'node_dict': {'n0': {'mgmt_ip': 'n0'}},
        }

        with tempfile.TemporaryDirectory() as tmp:
            temp_config = Path(tmp) / config_path.name
            temp_config.write_text(json.dumps(raw), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'at least 2 cluster.json hosts'):
                loader.load_variant(str(temp_config), cluster)

    def test_disagg_fails_when_cluster_is_smaller_than_nnodes(self):
        config_dir = Path(__file__).resolve().parents[4] / 'input' / 'config_file' / 'inference' / 'sglang'
        config_path = config_dir / 'mi3xx_sglang_llama_70b_disaggregated.json'
        raw = self._replace_changeme(json.loads(config_path.read_text(encoding='utf-8')))
        raw['threshold_json'] = str((config_dir / raw['threshold_json']).resolve())
        raw['server_params']['nnodes'] = '4'
        cluster = {
            'username': 'test',
            'node_dict': {
                'n0': {'mgmt_ip': 'n0'},
                'n1': {'mgmt_ip': 'n1'},
            },
        }

        with tempfile.TemporaryDirectory() as tmp:
            temp_config = Path(tmp) / config_path.name
            temp_config.write_text(json.dumps(raw), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'requests 4 nodes'):
                loader.load_variant(str(temp_config), cluster)
