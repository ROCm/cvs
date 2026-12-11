'''
Copyright 2025 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.
'''

import shlex
from abc import ABC, abstractmethod


def mpi_rsh_args(ssh_port, identity_file=None):
    """Return the ssh options for mpirun's ``--mca plm_rsh_args``.

    ``-i`` is added whenever an identity file is given, including on port 22:
    mpirun starts its ranks with a plain ssh that, unlike CVS's own SSH, has
    no idea which key the cluster file names.
    """
    args = []
    if identity_file:
        args.append(f'-i {shlex.quote(str(identity_file))}')
    args.extend([f'-p {ssh_port}', '-o StrictHostKeyChecking=no', '-o UserKnownHostsFile=/dev/null'])
    return ' '.join(args)


class Orchestrator(ABC):
    """
    Abstract base class for orchestrator backends.

    Orchestrators handle distributed test execution across cluster nodes.
    Different backends (PSSH, Slurm, K8s) implement this interface to provide
    pluggable execution strategies while maintaining separation from host management.
    """

    def __init__(self, log, config, stop_on_errors=False):
        """
        Initialize orchestrator with configuration.

        Args:
            log: Logger instance
            config: Configuration dictionary containing orchestrator settings
            stop_on_errors: Whether to stop execution on first error
        """
        self.log = log
        self.config = config
        self.stop_on_errors = stop_on_errors

    def close(self):
        """Release any long-lived connections held by this orchestrator.

        Called when the owning fixture tears down. Not abstract: an orchestrator that
        holds nothing beyond the life of a single exec has nothing to do here. Must be
        safe to call more than once.
        """

    @abstractmethod
    def exec(self, cmd, hosts=None, timeout=None, detailed=False, print_console=True):
        """
        Execute command across hosts using the orchestrator's execution strategy.

        This is the primary execution method that handles container vs baremetal
        execution transparently based on orchestrator configuration.

        Args:
            cmd: Command to execute
            hosts: Target hosts (if None, uses all hosts)
            timeout: Command timeout in seconds
            detailed: If True, return detailed execution info including exit_code.
            print_console: If False, return output without logging it. Use for bulk
                data the caller parses itself, such as kernel logs. Implementations
                must accept it.

        Returns:
            Dictionary mapping hosts to execution results
        """
        pass

    @abstractmethod
    def exec_on_host(self, cmd, hosts=None, timeout=None, detailed=False, print_console=True):
        """Execute a command on the host OS, bypassing runtime environments."""
        pass

    def exec_on_host_isolated(self, cmd, hosts, timeout=None, detailed=False, print_console=True):
        """
        Execute on the host OS through a handle built for ``hosts`` alone.

        Reaches every host in ``hosts`` even if the shared handle has pruned it as
        unreachable, and leaves the shared handle's reachable set unchanged. Not abstract:
        an orchestrator that keeps no pooled handles can rely on ``exec_on_host``, which is
        what this default does.
        """
        return self.exec_on_host(cmd, hosts=hosts, timeout=timeout, detailed=detailed, print_console=print_console)

    def exec_cmd_list(self, cmd_list, timeout=None, print_console=True):
        """
        Run different commands on hosts using the orchestrator's execution strategy.

        cmd_list holds one command per host in hosts order, or one per currently
        reachable host (all.reachable_hosts order). Commands for hosts pruned as
        unreachable are not run; those hosts appear in the result as unreachable.

        Not abstract, so subclasses written before it keep working. Default
        implementation raises NotImplementedError.

        Args:
            cmd_list: Commands in configured or reachable host order
            timeout: Command timeout in seconds
            print_console: See exec().

        Returns:
            Dictionary mapping hosts to execution results

        Raises:
            NotImplementedError: If per-host command lists are not supported
        """
        raise NotImplementedError(f"exec_cmd_list not supported by {self.__class__.__name__}")

    @abstractmethod
    def exec_on_head(self, cmd, timeout=None, detailed=False):
        """
        Execute command on head node only.

        Args:
            cmd: Command to execute
            timeout: Command timeout in seconds
            detailed: If True, return detailed execution info including exit_code

        """
        pass

    @abstractmethod
    def upload_to_head(self, local_file, remote_file):
        """Upload a local file to the head node's host filesystem."""
        pass

    @abstractmethod
    def download_from_head(self, remote_file, local_file):
        """Download a file from the head node's host filesystem."""
        pass

    @abstractmethod
    def download_file(self, remote_file, local_file, hosts=None):
        """
        Download a file from selected cluster hosts.

        Args:
            remote_file: Path on each remote host
            local_file: Local destination prefix
            hosts: Target hosts (if None, uses all hosts)

        Returns:
            Dictionary mapping hosts to downloaded local paths
        """
        pass

    @abstractmethod
    def setup_env(self, hosts, env_script=None):
        """
        Set up execution environment on target hosts.

        Args:
            hosts: List of host addresses
            env_script: Optional script to source for environment setup

        Returns:
            True if setup succeeded, False otherwise
        """
        pass

    @abstractmethod
    def cleanup(self, hosts):
        """
        Clean up resources after test execution.

        Args:
            hosts: List of host addresses

        Returns:
            True if cleanup succeeded, False otherwise
        """
        pass

    def distribute_using_mpi(self, rank_cmd, mpi_hosts, ranks_per_host, env_vars, mpi_install_dir, mpi_extra_args=None):
        """
        Distribute MPI job across hosts using the provided arguments.

        This method provides MPI-based distribution for orchestrators that support it.
        Default implementation raises NotImplementedError.

        Args:
            rank_cmd: The command to execute on each MPI rank
            mpi_hosts: List of host IPs/names for MPI hostfile
            ranks_per_host: Number of MPI ranks per host (uniform across hosts)
            env_vars: Dict of environment variables to set
            mpi_install_dir: Path to MPI installation directory
            mpi_extra_args: List of additional mpirun arguments

        Returns:
            Execution results

        Raises:
            NotImplementedError: If MPI distribution is not supported
        """
        raise NotImplementedError(f"MPI distribution not supported by {self.__class__.__name__}")
