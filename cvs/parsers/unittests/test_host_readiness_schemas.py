'''Unit tests for the host readiness configuration models in cvs.parsers.schemas.'''

import json
import unittest
from pathlib import Path

import cvs
from pydantic import ValidationError

from cvs.lib.utils_lib import omit_doc_config_keys
from cvs.parsers.schemas import (
    HOST_READINESS_SECTION_MODELS,
    HostKernelParamsConfig,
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
        for model in (HostKernelParamsConfig,):
            self.assertEqual(model().drift, 'warn')

    def test_registry_names_the_documented_sections(self):
        self.assertEqual(
            sorted(HOST_READINESS_SECTION_MODELS),
            ['kernel_params'],
        )

    def test_documented_defaults(self):
        kernel = HostKernelParamsConfig()
        self.assertEqual(kernel.required, ['pci=realloc=off', 'iommu=pt', 'numa_balancing=disable'])
        self.assertEqual(kernel.optional, ['pci=bfsort', 'modprobe.blacklist=amdgpu'])
        self.assertEqual(kernel.required_intel, ['intel_iommu=on'])
        for key in ('BOOT_IMAGE', 'BOOTIF', 'ip', 'root'):
            self.assertIn(key, kernel.drift_ignore)

    def test_defaults_are_not_shared_between_instances(self):
        first, second = HostKernelParamsConfig(), HostKernelParamsConfig()
        first.required.append('x')
        self.assertNotIn('x', second.required)


class TestStrictness(unittest.TestCase):
    def test_a_misspelled_key_is_rejected_in_every_section(self):
        for name, model in HOST_READINESS_SECTION_MODELS.items():
            with self.assertRaises(ValidationError, msg=name) as error:
                model(typo=1)
            self.assertIn('Extra inputs are not permitted', _message(error))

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

    def test_sample_sections_have_no_unresolved_placeholder(self):
        sections = {name: self.host[name] for name in HOST_READINESS_SECTION_MODELS}
        self.assertNotIn('<changeme>', json.dumps(sections))

    def test_sample_ships_the_pci_realloc_value_the_kernel_check_requires(self):
        self.assertEqual(self.host['pci_realloc'], 'off')
        self.assertIn('pci=realloc=off', self.host['kernel_params']['required'])


if __name__ == '__main__':
    unittest.main()
