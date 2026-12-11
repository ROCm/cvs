"""The -o / --output-format printer shared by cvs list and cvs config list."""

import json
import sys

import yaml

OUTPUT_FORMATS = ("wide", "json", "yaml")
VALUES_WIDTH = 100


class Printer:
    """Prints rows in one output format: an aligned table for wide, a document for json and yaml."""

    def __init__(self, output_format, key):
        """``key`` names the row list in json and yaml, e.g. {"suites": [...]}."""
        if output_format not in OUTPUT_FORMATS:
            raise ValueError(f"unknown output format {output_format!r}; formats: {', '.join(OUTPUT_FORMATS)}")
        self.output_format = output_format
        self.key = key

    def render(self, rows, columns, empty=None):
        """Print ``rows``, a list of dicts.

        Args:
            rows: json and yaml print every field of every row.
            columns: (header, cell) pairs for wide; cell(row) returns the text.
            empty: printed on stderr when wide has no rows.
        """
        if self.output_format == "json":
            print(json.dumps({self.key: rows}, indent=2))
        elif self.output_format == "yaml":
            print(yaml.safe_dump({self.key: rows}, sort_keys=False), end="")
        elif rows:
            table = [[header for header, _ in columns]] + [[cell(row) for _, cell in columns] for row in rows]
            widths = [max(len(line[i]) for line in table) for i in range(len(columns))]
            for line in table:
                print("  ".join(text.ljust(width) for text, width in zip(line, widths)).rstrip())
        elif empty:
            print(empty, file=sys.stderr)

    def render_selectors(self, rows):
        """Print -l keys and their values, rows of {"key", "values", optional "aliases": {alias: value}}.

        wide cuts a long value list at VALUES_WIDTH characters; json and yaml keep every value.
        """

        def values(row):
            aliases = {}
            for alias, value in (row.get("aliases") or {}).items():
                aliases.setdefault(value, []).append(alias)
            shown = [f"{value} ({','.join(aliases[value])})" if value in aliases else value for value in row["values"]]
            return self.shorten(shown) or "-"

        self.render(rows, (("KEY", lambda row: row["key"]), ("VALUES", values)))

    @staticmethod
    def shorten(values, width=VALUES_WIDTH):
        """``values`` joined by commas, cut before ``width`` characters with a (+N more) count."""
        text = ""
        for i, value in enumerate(values):
            joined = f"{text},{value}" if text else value
            if text and len(joined) > width:
                return f"{text},... (+{len(values) - i} more)"
            text = joined
        return text
