import sys

from cvs.core.feature.status import CLI_STATUSES, STATUS_SWITCHES, cli_status_enabled


class CliStatusMixin:
    """Adds get_cli_status() to the plugins a user reaches from the cvs command line.

    Mixed into SubcommandPlugin (cvs <command>), GeneratorPlugin (cvs generate <name>)
    and MonitorPlugin (cvs monitor <name>).
    """

    def get_cli_status(self):
        """Return this command's status, a key of CLI_STATUSES. Default is "supported".

        A "beta" command is shown only with CVS_BETA set, a "preview" command only with
        CVS_PREVIEW set. A feature ships by removing its override.
        """
        return "supported"


def visible_plugins(plugins, parent):
    """Return the plugins shown under CVS_BETA and CVS_PREVIEW, in their original order.

    ``parent`` is the command the plugins sit under, such as "cvs" or "cvs generate";
    it names the plugin in the error.

    Raises:
        ValueError: A plugin's get_cli_status() is not a key of CLI_STATUSES.
    """
    visible = []
    for plugin in plugins:
        try:
            shown = cli_status_enabled(plugin.get_cli_status())
        except ValueError as e:
            # A subclass inherits the status, so name the class whose method returned it.
            owner = next(cls for cls in type(plugin).__mro__ if "get_cli_status" in vars(cls))
            raise ValueError(
                f"{parent} {plugin.get_name()}: {e} (returned by {owner.__module__}.{owner.__qualname__}.get_cli_status())"
            ) from None
        if shown:
            visible.append(plugin)
    return visible


def warn_if_not_supported(plugin, parent):
    """Print one line on stderr before a beta or preview command runs."""
    status = plugin.get_cli_status()
    if status in STATUS_SWITCHES:
        print(f"{parent} {plugin.get_name()} is a {status} command ({CLI_STATUSES[status]}).", file=sys.stderr)


class SubcommandPlugin(CliStatusMixin):
    """Base class for CLI subcommand plugins."""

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
