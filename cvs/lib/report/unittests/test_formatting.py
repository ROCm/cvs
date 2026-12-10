'''Unit tests for report HTML formatting helpers.'''

import unittest

from cvs.lib.report.formatting import link_or_text_html, upper_first


class TestLinkOrTextHtml(unittest.TestCase):
    def test_http_url(self):
        out = link_or_text_html("https://example.com/run", "Upstream")
        self.assertIn('href="https://example.com/run"', out)
        self.assertIn('target="_blank"', out)
        self.assertIn(">Upstream</a>", out)

    def test_local_path_uses_basename(self):
        out = link_or_text_html("/home/user/cvs_results/run.html", "Pytest report")
        self.assertIn('href="run.html"', out)
        self.assertIn(">Pytest report</a>", out)
        self.assertNotIn("target=", out)

    def test_preserves_bundle_relative_path(self):
        out = link_or_text_html("../inferencex_atom_single.html", "Pytest report")
        self.assertIn('href="../inferencex_atom_single.html"', out)

    def test_empty(self):
        self.assertEqual(link_or_text_html("", "Pytest report"), "\u2014")


class TestUpperFirst(unittest.TestCase):
    def test_uppercases_only_the_first_character(self):
        self.assertEqual(upper_first("check"), "Check")

    def test_leaves_the_rest_as_written(self):
        self.assertEqual(upper_first("GPU test"), "GPU test")
        self.assertEqual(upper_first("gPU"), "GPU")

    def test_empty_string(self):
        self.assertEqual(upper_first(""), "")


if __name__ == "__main__":
    unittest.main()
