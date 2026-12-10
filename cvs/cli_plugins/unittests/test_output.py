import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout

import yaml

from cvs.cli_plugins.output import OUTPUT_FORMATS, Printer

ROWS = [{"name": "rccl_perf", "tags": ["a"]}, {"name": "rvs", "tags": []}]
COLUMNS = (("NAME", lambda row: row["name"]), ("TAGS", lambda row: ",".join(row["tags"])))


def render(output_format, rows, empty=None):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        Printer(output_format, "items").render(rows, COLUMNS, empty)
    return out.getvalue(), err.getvalue()


class TestPrinter(unittest.TestCase):
    def test_wide_aligns_columns_and_strips_trailing_space(self):
        out, _ = render("wide", ROWS)
        self.assertEqual(out, "NAME       TAGS\nrccl_perf  a\nrvs\n")

    def test_wide_without_rows_prints_empty_on_stderr(self):
        self.assertEqual(render("wide", [], "nothing"), ("", "nothing\n"))
        self.assertEqual(render("wide", []), ("", ""))

    def test_json_and_yaml_print_every_field_under_the_key(self):
        self.assertEqual(json.loads(render("json", ROWS)[0]), {"items": ROWS})
        self.assertEqual(yaml.safe_load(render("yaml", ROWS)[0]), {"items": ROWS})
        self.assertEqual(json.loads(render("json", [], "nothing")[0]), {"items": []})

    def test_shorten_cuts_long_lists_with_a_count(self):
        self.assertEqual(Printer.shorten(["a", "b"]), "a,b")
        self.assertEqual(Printer.shorten(["aaaa", "bbbb", "cccc"], width=9), "aaaa,bbbb,... (+1 more)")
        self.assertEqual(Printer.shorten(["a" * 20, "b"], width=5), "aaaaaaaaaaaaaaaaaaaa,... (+1 more)")
        self.assertEqual(Printer.shorten([]), "")

    def test_render_selectors(self):
        rows = [
            {"key": "scheduler", "values": ["bare_metal", "slurm"], "aliases": {"baremetal": "bare_metal"}},
            {"key": "model", "values": [f"m{i:02}" for i in range(40)]},
            {"key": "suite", "values": []},
        ]
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            Printer("wide", "selectors").render_selectors(rows)
        lines = out.getvalue().splitlines()
        self.assertEqual(lines[0].split(), ["KEY", "VALUES"])
        self.assertEqual(lines[1].split(), ["scheduler", "bare_metal", "(baremetal),slurm"])
        self.assertTrue(lines[2].endswith(",... (+15 more)"))
        self.assertEqual(lines[3].split(), ["suite", "-"])
        out = io.StringIO()
        with redirect_stdout(out):
            Printer("json", "selectors").render_selectors(rows)
        self.assertEqual(json.loads(out.getvalue()), {"selectors": rows})

    def test_unknown_format(self):
        self.assertEqual(OUTPUT_FORMATS, ("wide", "json", "yaml"))
        with self.assertRaisesRegex(ValueError, "unknown output format 'csv'"):
            Printer("csv", "items")


if __name__ == "__main__":
    unittest.main()
