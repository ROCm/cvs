"""The -o / --output-format printer shared by cvs list and cvs config list."""

import json
import sys

import yaml

OUTPUT_FORMATS = ("wide", "json", "yaml")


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
