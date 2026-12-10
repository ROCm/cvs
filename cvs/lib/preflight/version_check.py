"""
ROCm Version Checking Module

This module provides functionality for checking ROCm version consistency across cluster nodes.
"""

import json
import re

from cvs.lib.preflight.base import PreflightCheck

_JSON_START = re.compile(r'[\[{]')


class RocmVersionCheck(PreflightCheck):
    """Check ROCm version consistency across cluster nodes."""

    def __init__(self, phdl, expected_version, config_dict=None):
        """
        Initialize ROCm version check.

        Args:
            phdl: Parallel SSH handle for cluster nodes
            expected_version: Expected ROCm version string (e.g., "6.2.0")
            config_dict: Optional configuration dictionary
        """
        super().__init__(phdl, config_dict)
        self.expected_version = expected_version

    @staticmethod
    def _json_documents(output):
        """Yield each JSON document found in output, skipping any other text."""
        decoder = json.JSONDecoder()
        index = 0
        match = _JSON_START.search(output, index)
        while match:
            try:
                document, index = decoder.raw_decode(output, match.start())
            except json.JSONDecodeError:
                index = match.end()
            else:
                yield document
            match = _JSON_START.search(output, index)

    @classmethod
    def _extract_rocm_version(cls, output):
        """Parse ROCm version from amd-smi JSON output.

        The captured output is stdout followed by stderr, so a login shell
        that prints a banner or a warning leaves text around the JSON. The
        first JSON document that carries a ``rocm_version`` is used.
        """
        for document in cls._json_documents(output):
            record = document[0] if isinstance(document, list) and document else document
            if isinstance(record, dict):
                version = record.get('rocm_version')
                if isinstance(version, str) and version.strip():
                    return version.strip()
        return 'NOT_FOUND'

    def run(self):
        """
        Execute ROCm version check across all cluster nodes.

        Returns:
            dict: Results with per-node ROCm version status
        """
        self.log_info(f"Checking ROCm version consistency (expected: {self.expected_version})")

        cmd = """
        if command -v amd-smi >/dev/null 2>&1; then
            amd-smi version --json 2>/dev/null || echo 'NOT_FOUND'
        else
            echo 'NOT_FOUND'
        fi
        """
        self.results = {}
        out_dict = self.orch.all.exec(cmd)

        for node, output in out_dict.items():
            version = self._extract_rocm_version(output)
            self.results[node] = {
                'detected_version': version,
                'expected_version': self.expected_version,
                'status': 'PASS' if version == self.expected_version else 'FAIL',
                'errors': [],
            }

            if version == 'NOT_FOUND':
                self.results[node]['errors'].append("ROCm version not found via amd-smi JSON output")
            elif version != self.expected_version:
                self.results[node]['errors'].append(
                    f"Version mismatch: expected {self.expected_version}, found {version}"
                )

        return self.results
