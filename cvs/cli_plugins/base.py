import os

PREVIEW_ENV = "CVS_PREVIEW"


def preview_enabled():
    """True when CVS_PREVIEW is 1, ON or TRUE, which shows the preview-only commands."""
    return os.environ.get(PREVIEW_ENV, "").strip().upper() in ("1", "ON", "TRUE")


class SubcommandPlugin:
    """Base class for CLI subcommand plugins."""

    # Hidden unless CVS_PREVIEW is set; drop it from a plugin when its feature ships.
    preview_only = False

    PLUGIN_ORDERS = {
        "monitor": 999,
        "exec": 1000,  # High number to ensure exec appears last
    }

    def get_name(self):
        raise NotImplementedError

    def get_parser(self, subparsers):
        """Register subcommand with argparse subparsers."""
        raise NotImplementedError

    def get_epilog(self):
        """Return examples or help text for this subcommand. Default is empty."""
        return ""

    def get_order(self):
        """Return the display order for this plugin. Lower numbers appear first. Default is 0."""
        return self.PLUGIN_ORDERS.get(self.get_name(), 0)

    def run(self, args):
        """Run the subcommand logic."""
        raise NotImplementedError
