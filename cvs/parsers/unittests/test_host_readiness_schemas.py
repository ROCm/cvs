'''Unit tests for the host readiness configuration models in cvs.parsers.schemas.'''

import json
import unittest
from pathlib import Path

import cvs
from pydantic import ValidationError

from cvs.lib.utils_lib import omit_doc_config_keys
from cvs.parsers.schemas import (
    HOST_READINESS_SECTION_MODELS,
    HostEnvConfig,
    HostIdleStateConfig,
    HostInventoryConfig,
    HostKernelParamsConfig,
    HostOsTuningConfig,
    HostPlatformExtrasConfig,
)

_SAMPLE = Path(cvs.__file__).parent / 'input' / 'config_file' / 'platform' / 'host_config.json'


def _message(error):
    return str(error.exception)


class TestSectionDefaults(unittest.TestCase):
    def test_every_section_defaults_to_enabled_and_failing_on_mismatch(self):
        for name, model in HOST_READINESS_SECTION_MODELS.items():
            section = model()
            self.assertIs(section.enabled, True, name)
            self.assertEqual(section.on_mismatch, 'fail', name)

    def test_drift_defaults_to_warn_where_the_section_has_peers_to_compare(self):
        for model in (HostKernelParamsConfig, HostOsTuningConfig, HostEnvConfig, HostInventoryConfig):
            self.assertEqual(model().drift, 'warn')
        self.assertFalse(hasattr(HostIdleStateConfig(), 'drift'))
        self.assertFalse(hasattr(HostPlatformExtrasConfig(), 'drift'))

    def test_registry_names_the_documented_sections(self):
        self.assertEqual(
            sorted(HOST_READINESS_SECTION_MODELS),
            ['env', 'idle_state', 'inventory', 'kernel_params', 'os_tuning', 'platform_extras'],
        )

    def test_documented_defaults(self):
        idle = HostIdleStateConfig()
        self.assertEqual((idle.samples, idle.interval_sec, idle.gfx_util_max_pct), (3, 2, 5))
        self.assertEqual(idle.temp_max_c.hotspot, 85)
        self.assertEqual(idle.allowed_procs, 'gpuagent,rocm-smi-daemon,amd-smi,dcgm-exporter')
        extras = HostPlatformExtrasConfig()
        self.assertEqual(extras.limits.nofile_min, 1048576)
        self.assertEqual(extras.rdma_modules, ['ib_core', 'ib_uverbs', 'rdma_ucm', 'rdma_cm'])
        self.assertFalse(extras.rocm_lib_deps.enabled)
        kernel = HostKernelParamsConfig()
        self.assertEqual(kernel.required, ['pci=realloc=off', 'iommu=pt', 'numa_balancing=disable'])
        self.assertEqual(kernel.optional, ['pci=bfsort', 'modprobe.blacklist=amdgpu'])
        self.assertEqual(kernel.required_intel, ['intel_iommu=on'])
        for key in ('BOOT_IMAGE', 'BOOTIF', 'ip', 'root'):
            self.assertIn(key, kernel.drift_ignore)
        tuning = HostOsTuningConfig()
        self.assertEqual(
            (tuning.disable_idle_states_from, tuning.max_cstate_params, tuning.cpu_governor), (2, [], None)
        )
        env = HostEnvConfig()
        self.assertEqual(env.required, {'HIP_FORCE_DEV_KERNARG': '1', 'HSA_OVERRIDE_CPU_AFFINITY_DEBUG': '0'})
        self.assertEqual((env.optional, env.sources, env.check_session), ({}, ['/etc/environment'], True))

    def test_defaults_are_not_shared_between_instances(self):
        first, second = HostKernelParamsConfig(), HostKernelParamsConfig()
        first.required.append('x')
        self.assertNotIn('x', second.required)
        first_env, second_env = HostEnvConfig(), HostEnvConfig()
        first_env.required['X'] = '1'
        first_env.optional['Y'] = '1'
        self.assertNotIn('X', second_env.required)
        self.assertNotIn('Y', second_env.optional)


class TestStrictness(unittest.TestCase):
    def test_a_misspelled_key_is_rejected_in_every_section(self):
        for name, model in HOST_READINESS_SECTION_MODELS.items():
            with self.assertRaises(ValidationError, msg=name) as error:
                model(typo=1)
            self.assertIn('Extra inputs are not permitted', _message(error))

    def test_nested_objects_are_strict_too(self):
        with self.assertRaises(ValidationError):
            HostIdleStateConfig(temp_max_c={'hotspott': 1})
        with self.assertRaises(ValidationError):
            HostPlatformExtrasConfig(limits={'memlok': 'unlimited'})
        with self.assertRaises(ValidationError):
            HostPlatformExtrasConfig(rocm_lib_deps={'depth': 2})
        with self.assertRaises(ValidationError):
            HostInventoryConfig(sku_profiles=[{'name': 'a', 'cpus': 2}])

    def test_enabled_must_be_a_real_boolean(self):
        for value in ('false', 0, 'no'):
            with self.assertRaises(ValidationError, msg=repr(value)):
                HostKernelParamsConfig(enabled=value)

    def test_on_mismatch_and_drift_accept_only_the_documented_words(self):
        with self.assertRaises(ValidationError):
            HostKernelParamsConfig(on_mismatch='ignore')
        with self.assertRaises(ValidationError):
            HostKernelParamsConfig(drift='error')
        for value in ('warn', 'fail', 'off'):
            self.assertEqual(HostKernelParamsConfig(drift=value).drift, value)

    def test_comment_keys_are_dropped_before_validation(self):
        cleaned = omit_doc_config_keys({'_comment': 'x', 'enabled': True, 'required': [], '_example_required': ['a']})
        self.assertEqual(HostKernelParamsConfig(**cleaned).required, [])


class TestIdleState(unittest.TestCase):
    def test_null_temperature_ignores_all_sensors_and_a_null_sensor_ignores_one(self):
        self.assertIsNone(HostIdleStateConfig(temp_max_c=None).temp_max_c)
        self.assertIsNone(HostIdleStateConfig(temp_max_c={'mem': None}).temp_max_c.mem)

    def test_ranges(self):
        for bad in ({'samples': 0}, {'interval_sec': -1}, {'gfx_util_max_pct': 101}, {'temp_max_c': {'edge': -1}}):
            with self.assertRaises(ValidationError, msg=str(bad)):
                HostIdleStateConfig(**bad)


class TestTokens(unittest.TestCase):
    def test_a_token_with_whitespace_or_a_leading_equals_is_rejected(self):
        for token in ('iommu pt', '=pt', ''):
            with self.assertRaises(ValidationError, msg=repr(token)) as error:
                HostKernelParamsConfig(required=[token])
            self.assertIn('is not a kernel parameter token', _message(error))

    def test_the_same_rule_applies_to_every_token_list(self):
        for field in ('required_intel', 'required_amd', 'optional', 'forbidden'):
            with self.assertRaises(ValidationError, msg=field):
                HostKernelParamsConfig(**{field: ['a b']})


class TestOsTuning(unittest.TestCase):
    def test_idle_state_index_may_be_zero_or_null_but_not_negative(self):
        self.assertEqual(HostOsTuningConfig(disable_idle_states_from=0).disable_idle_states_from, 0)
        self.assertIsNone(HostOsTuningConfig(disable_idle_states_from=None).disable_idle_states_from)
        with self.assertRaises(ValidationError):
            HostOsTuningConfig(disable_idle_states_from=-1)

    def test_max_cstate_params_use_the_token_rule(self):
        with self.assertRaises(ValidationError) as error:
            HostOsTuningConfig(max_cstate_params=['processor.max_cstate 1'])
        self.assertIn('is not a kernel parameter token', _message(error))

    def test_an_empty_governor_is_rejected(self):
        with self.assertRaises(ValidationError):
            HostOsTuningConfig(cpu_governor='')


class TestEnv(unittest.TestCase):
    def test_a_number_is_read_as_text_but_a_boolean_is_not(self):
        self.assertEqual(HostEnvConfig(required={'A': 1, 'B': 0.5}).required, {'A': '1', 'B': '0.5'})
        with self.assertRaises(ValidationError):
            HostEnvConfig(required={'A': True})

    def test_a_name_that_is_not_an_environment_variable_is_rejected_in_both_maps(self):
        for field in ('required', 'optional'):
            for name in ('1A', 'A-B', 'A B', ''):
                with self.assertRaises(ValidationError, msg=f'{field} {name!r}') as error:
                    HostEnvConfig(**{field: {name: '1'}})
                self.assertIn('is not a valid environment variable name', _message(error))

    def test_a_source_must_be_a_plain_absolute_path(self):
        for path in ('etc/environment', '/etc/a b', '/etc/$HOME', '/etc/a;b'):
            with self.assertRaises(ValidationError, msg=path) as error:
                HostEnvConfig(sources=[path])
            self.assertIn('must be an absolute path', _message(error))

    def test_a_name_cannot_be_both_required_and_optional(self):
        with self.assertRaises(ValidationError) as error:
            HostEnvConfig(required={'A': '1'}, optional={'A': '2'})
        self.assertIn('A cannot be in both required and optional', _message(error))

    def test_check_session_must_be_a_real_boolean(self):
        with self.assertRaises(ValidationError):
            HostEnvConfig(check_session='yes')


class TestInventory(unittest.TestCase):
    def test_empty_profiles_and_no_default_are_valid(self):
        config = HostInventoryConfig()
        self.assertEqual(config.sku_profiles, [])
        self.assertTrue(config.export_json)
        self.assertIsNone(config.default_profile)

    def test_a_profile_sets_only_the_fields_it_checks(self):
        profile = HostInventoryConfig(sku_profiles=[{'name': 'gpu', 'cpu_sockets': 2}]).sku_profiles[0]
        self.assertEqual(profile.cpu_sockets, 2)
        self.assertIsNone(profile.dimm_count)
        self.assertEqual(profile.nodes, [])

    def test_duplicate_profile_names_are_rejected(self):
        with self.assertRaises(ValidationError) as error:
            HostInventoryConfig(sku_profiles=[{'name': 'a'}, {'name': 'b'}, {'name': 'a'}])
        self.assertIn('sku_profiles has duplicate profile name(s): a', _message(error))

    def test_a_node_in_two_profiles_is_rejected(self):
        with self.assertRaises(ValidationError) as error:
            HostInventoryConfig(sku_profiles=[{'name': 'a', 'nodes': ['n1']}, {'name': 'b', 'nodes': ['n1']}])
        self.assertIn('node n1 is listed in profiles a and b', _message(error))

    def test_a_node_may_repeat_inside_one_profile(self):
        HostInventoryConfig(sku_profiles=[{'name': 'a', 'nodes': ['n1', 'n1']}])

    def test_default_profile_must_name_a_profile(self):
        with self.assertRaises(ValidationError) as error:
            HostInventoryConfig(default_profile='ghost', sku_profiles=[{'name': 'a'}])
        self.assertIn("default_profile 'ghost' does not name a profile in sku_profiles", _message(error))
        self.assertEqual(
            HostInventoryConfig(default_profile='a', sku_profiles=[{'name': 'a'}]).default_profile,
            'a',
        )

    def test_a_profile_needs_a_name_and_no_negative_counts(self):
        with self.assertRaises(ValidationError):
            HostInventoryConfig(sku_profiles=[{'name': ''}])
        with self.assertRaises(ValidationError):
            HostInventoryConfig(sku_profiles=[{'name': 'a', 'dimm_count': -1}])


class TestPlatformExtras(unittest.TestCase):
    def test_limits_can_be_skipped_whole_or_per_field(self):
        self.assertIsNone(HostPlatformExtrasConfig(limits=None).limits)
        limits = HostPlatformExtrasConfig(limits={'memlock': None}).limits
        self.assertIsNone(limits.memlock)
        self.assertEqual(limits.nofile_min, 1048576)

    def test_memlock_accepts_only_unlimited(self):
        with self.assertRaises(ValidationError):
            HostPlatformExtrasConfig(limits={'memlock': 65536})

    def test_cwsr_is_optional_and_never_negative(self):
        self.assertIsNone(HostPlatformExtrasConfig().cwsr_enable)
        self.assertEqual(HostPlatformExtrasConfig(cwsr_enable=0).cwsr_enable, 0)
        with self.assertRaises(ValidationError):
            HostPlatformExtrasConfig(cwsr_enable=-1)

    def test_module_names_and_rocm_path_are_checked_because_they_reach_a_shell_command(self):
        with self.assertRaises(ValidationError) as error:
            HostPlatformExtrasConfig(rdma_modules=['ib_core;reboot'])
        self.assertIn('is not a kernel module name', _message(error))
        with self.assertRaises(ValidationError) as error:
            HostPlatformExtrasConfig(rocm_path='opt/rocm')
        self.assertIn('rocm_path must be an absolute path', _message(error))
        self.assertEqual(HostPlatformExtrasConfig(rocm_path='/opt/rocm-7.0.2').rocm_path, '/opt/rocm-7.0.2')

    def test_library_dependency_scan_is_off_by_default_and_bounded(self):
        with self.assertRaises(ValidationError):
            HostPlatformExtrasConfig(rocm_lib_deps={'max_depth': 0})
        with self.assertRaises(ValidationError):
            HostPlatformExtrasConfig(rocm_lib_deps={'timeout_sec': 0})

    def test_the_booleans_must_be_real_booleans(self):
        for field in ('large_bar', 'atomic_ops'):
            with self.assertRaises(ValidationError, msg=field):
                HostPlatformExtrasConfig(**{field: 'yes'})


class TestShippedSample(unittest.TestCase):
    def setUp(self):
        raw = json.loads(_SAMPLE.read_text())
        self.host = omit_doc_config_keys(raw['host'])

    def test_sample_declares_every_section_at_the_top_of_host(self):
        for name in HOST_READINESS_SECTION_MODELS:
            self.assertIn(name, self.host)
        self.assertNotIn('host_readiness', self.host)

    def test_sample_validates_and_states_exactly_the_documented_defaults(self):
        for name, model in HOST_READINESS_SECTION_MODELS.items():
            shipped = model(**self.host[name]).model_dump()
            defaults = model().model_dump()
            self.assertEqual(shipped, defaults, name)

    def test_sample_ships_no_cluster_specific_hardware_profile(self):
        inventory = HostInventoryConfig(**self.host['inventory'])
        self.assertEqual(inventory.sku_profiles, [])
        self.assertIsNone(inventory.default_profile)

    def test_sample_sections_have_no_unresolved_placeholder(self):
        sections = {name: self.host[name] for name in HOST_READINESS_SECTION_MODELS}
        self.assertNotIn('<changeme>', json.dumps(sections))

    def test_sample_ships_the_pci_realloc_value_the_kernel_check_requires(self):
        self.assertEqual(self.host['pci_realloc'], 'off')
        self.assertIn('pci=realloc=off', self.host['kernel_params']['required'])


if __name__ == '__main__':
    unittest.main()
