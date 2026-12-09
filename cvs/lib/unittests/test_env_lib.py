"""
test_env_lib.py

Unit tests for env_lib.build_env_prefix and env_lib.redact_secrets using Python's
built-in unittest framework.
"""

import shlex
import unittest
from unittest.mock import patch

from cvs.lib import env_lib
from cvs.lib.env_lib import ENV_VAR_NAME_RE, build_env_prefix, env_var_problem, redact_secrets
from cvs.unittests.support import FAKE_CRED, TMP


class TestEnvVarNameRe(unittest.TestCase):
    """The TransferBench suites share this pattern, so it must hold under any matcher."""

    def test_rejects_a_trailing_newline_under_every_matcher(self):
        # \A..\Z rather than ^..$: `$` also matches before a final newline, so an
        # anchored `$` pattern accepts "FOO\n" under .match/.search. A caller that
        # reaches for one of those must not get a weaker answer than fullmatch.
        for matcher in (ENV_VAR_NAME_RE.fullmatch, ENV_VAR_NAME_RE.match, ENV_VAR_NAME_RE.search):
            with self.subTest(matcher=matcher.__name__):
                self.assertIsNone(matcher("FOO\n"))
                self.assertIsNotNone(matcher("FOO"))

    def test_rejects_a_name_with_trailing_shell_syntax_under_match(self):
        self.assertIsNone(ENV_VAR_NAME_RE.match("FOO; touch /tmp/pwn #"))


class TestEnvVarProblem(unittest.TestCase):
    """A name cannot be quoted in ``export <name>=value``, so it must be legal."""

    def test_legal_entries_have_no_problem(self):
        for key, value in (("PATH", "/x"), ("_FOO", "1"), ("A1_b2", ""), ("X", "a b;c")):
            with self.subTest(key=key, value=value):
                self.assertIsNone(env_var_problem(key, value))

    def test_injection_name_reported(self):
        problem = env_var_problem("FOO; rm -rf /", "/x")
        self.assertIsNotNone(problem)
        self.assertIn("cannot be quoted", problem)

    def test_other_illegal_names_reported(self):
        # "FOO\n" is the boundary case: a `$`-anchored pattern matches it, since
        # `$` also matches before a final newline, and `export FOO\n=/x` would
        # run `=/x` as its own command.
        for bad in ("FOO BAR", "2FOO", "", "FOO-BAR", "FOO$BAR", "FOO'", "FOO\nBAR", "FOO\n", "\nFOO", 7):
            with self.subTest(bad=bad):
                self.assertIsNotNone(env_var_problem(bad, "v"))

    def test_non_string_value_reported(self):
        for bad in (123, None, ["/x"], {"a": 1}):
            with self.subTest(bad=bad):
                problem = env_var_problem("FOO", bad)
                self.assertIsNotNone(problem)
                self.assertIn("must be a string", problem)


class TestBuildEnvPrefixSkipsUnsafeEntries(unittest.TestCase):
    """Unsafe entries are skipped, never raised and never emitted."""

    def _build(self, env_vars):
        """Build and return (result, number_of_warnings)."""
        with patch.object(env_lib.log, "warning") as warn:
            result = build_env_prefix(env_vars)
        return result, warn.call_count

    def test_injection_key_is_not_emitted(self):
        result, warned = self._build({"FOO; touch /tmp/pwn #": "/x"})
        self.assertEqual(result, "")
        self.assertEqual(warned, 1)

    def test_injection_key_skipped_for_every_value_form(self):
        for value in ("/x", "/x:$FOO", "$FOO:/x"):
            with self.subTest(value=value):
                result, warned = self._build({"FOO; id #": value})
                self.assertEqual(result, "")
                self.assertEqual(warned, 1)

    def test_non_string_value_is_skipped_not_raised(self):
        # Previously an AttributeError escaped from .endswith during orchestrator
        # construction; it must now be a warning and a skip.
        for bad in (123, None, ["/x"]):
            with self.subTest(bad=bad):
                result, warned = self._build({"ROCM_PATH": bad})
                self.assertEqual(result, "")
                self.assertEqual(warned, 1)

    def test_non_mapping_is_skipped_not_raised(self):
        result, warned = self._build(["A=1"])
        self.assertEqual(result, "")
        self.assertEqual(warned, 1)

    def test_good_entries_survive_a_bad_sibling(self):
        result, warned = self._build({"BAD KEY": "1", "GOOD": "2"})
        self.assertEqual(result, "export GOOD=2")
        self.assertEqual(warned, 1)

    def test_nothing_warned_for_a_clean_mapping(self):
        result, warned = self._build({"FOO": "bar"})
        self.assertEqual(result, "export FOO=bar")
        self.assertEqual(warned, 0)


class TestBuildEnvPrefix(unittest.TestCase):
    def test_empty_env_vars(self):
        self.assertEqual(build_env_prefix({}), "")

    def test_literal_env_var(self):
        env = {"FOO": "bar"}
        result = build_env_prefix(env)
        self.assertEqual(result, "export FOO=bar")

    def test_literal_env_var_with_spaces(self):
        env = {"FOO": "hello world"}
        result = build_env_prefix(env)
        self.assertEqual(result, "export FOO='hello world'")

    def test_path_prepend(self):
        env = {"PATH": "/usr/bin:/custom/bin:$PATH"}
        result = build_env_prefix(env)
        self.assertEqual(result, "export PATH=/usr/bin:/custom/bin:$PATH")

    def test_path_append(self):
        env = {"PATH": "$PATH:/custom/bin"}
        result = build_env_prefix(env)
        self.assertEqual(result, "export PATH=$PATH:/custom/bin")

    def test_ld_library_path_prepend(self):
        env = {"LD_LIBRARY_PATH": "/opt/lib:$LD_LIBRARY_PATH"}
        result = build_env_prefix(env)
        self.assertEqual(result, "export LD_LIBRARY_PATH=/opt/lib:$LD_LIBRARY_PATH")

    def test_multiple_env_vars_mixed(self):
        env = {
            "PATH": "/usr/bin:$PATH",
            "FOO": "bar",
            "BAZ": "hello world",
        }
        result = build_env_prefix(env)

        self.assertEqual(result, "export PATH=/usr/bin:$PATH ; export FOO=bar ; export BAZ='hello world'")

    def test_cross_variable_expansion_is_not_allowed(self):
        env = {"FOO": "$PATH"}
        result = build_env_prefix(env)

        # Expansion should be blocked and treated as a literal
        self.assertEqual(result, "export FOO='$PATH'")

    def test_shell_injection_attempt_is_quoted(self):
        env = {"FOO": "$(rm -rf /)"}
        result = build_env_prefix(env)

        # Must be fully quoted to prevent execution
        self.assertEqual(result, "export FOO='$(rm -rf /)'")


class TestRedactSecrets(unittest.TestCase):
    def assertRedacted(self, text, expected):
        result = redact_secrets(text)
        self.assertEqual(result, expected)
        self.assertNotIn(FAKE_CRED, result)

    def test_masks_shell_quoted_values(self):
        nested = f"export SECRET={shlex.quote(FAKE_CRED + ' x')}; run"
        for text, expected in (
            (build_env_prefix({"DB_PASSWORD": f"{FAKE_CRED} x"}) + " ; run", "export DB_PASSWORD=<redacted> ; run"),
            (f'export API_KEY="{FAKE_CRED} x"; run', "export API_KEY=<redacted>; run"),
            (f"bash -c {shlex.quote(nested)}", f"bash -c {shlex.quote('export SECRET=<redacted>; run')}"),
        ):
            with self.subTest(text=text):
                self.assertRedacted(text, expected)

    def test_masks_values_containing_quote_characters(self):
        # shlex.quote splits a value containing ' into adjacent quoted fragments; the secret sits after the split.
        value = f"x'\"{FAKE_CRED} y"
        nested = f"export SECRET={shlex.quote(value)}; run"
        for text, expected in (
            (build_env_prefix({"HF_TOKEN": value}) + " ; run", "export HF_TOKEN=<redacted> ; run"),
            (f'export API_KEY="x\\"{FAKE_CRED} y"; run', "export API_KEY=<redacted>; run"),
            (f"run --hf-token {shlex.quote(value)} --y", "run --hf-token <redacted> --y"),
            (f"run --token={shlex.quote(value)} --y", "run --token=<redacted> --y"),
            (f"docker run -e {shlex.quote('HF_TOKEN=' + value)} img", "docker run -e 'HF_TOKEN=<redacted>' img"),
            (f"bash -c {shlex.quote(nested)}", f"bash -c {shlex.quote('export SECRET=<redacted>; run')}"),
        ):
            with self.subTest(text=text):
                self.assertRedacted(text, expected)

    def test_masks_vllm_env_script_written_through_docker_exec(self):
        env_script = f"export HF_TOKEN={FAKE_CRED}\nexport HF_HUB_CACHE=/models\n"
        inner = f"printf '%s' {shlex.quote(env_script)} > {TMP}/server_env_script.sh"
        result = redact_secrets(f"docker exec c bash -c {shlex.quote(inner)}")
        self.assertNotIn(FAKE_CRED, result)
        self.assertIn("export HF_TOKEN=<redacted>\nexport HF_HUB_CACHE=/models\n", result)

    def test_masks_escaped_ansi_c_and_newline_separated_values(self):
        for text, expected in (
            (f"run --token {FAKE_CRED}\\ x --y", "run --token <redacted> --y"),
            (f"export TOKEN=$'{FAKE_CRED} x'; run", "export TOKEN=<redacted>; run"),
            (f"run --token\n{FAKE_CRED}", "run --token\n<redacted>"),
            (f"run --token \\\n{FAKE_CRED}", "run --token \\\n<redacted>"),
        ):
            with self.subTest(text=text):
                self.assertRedacted(text, expected)

    def test_leaves_non_secrets_unchanged(self):
        for text in (
            "export TOKENIZERS_PARALLELISM=false ; export MAX_NUM_BATCHED_TOKENS=8192",
            "export HF_TOKEN_PATH=/run/secrets/hf ; hf_token_file=/home/u/.hf_token password_file=/p",
            "cat f | docker login --username u --password-stdin",
            "vllm serve m --tokenizer-mode auto --max-tokens 5",
        ):
            with self.subTest(text=text):
                self.assertEqual(redact_secrets(text), text)

    def test_long_identifiers_scan_in_linear_time(self):
        # A nested-quantifier name regex backtracks quadratically here and never finishes.
        name = "TOKEN_" * 100000 + "X"
        self.assertRedacted(f"{name}={FAKE_CRED} ; {name}_PATH=/p", f"{name}=<redacted> ; {name}_PATH=/p")


if __name__ == "__main__":
    unittest.main()
