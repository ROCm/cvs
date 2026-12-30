'''
Copyright 2025 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.
'''

from cvs.core.orchestrators.baremetal import BaremetalOrchestrator
from cvs.core.scheduler import is_managed_compute
import getpass
import os
import re
from cvs.core.runtimes import RuntimeFactory
from cvs.lib.env_lib import redact_secrets


DEFAULT_SSHD_PORT = 2224


def sshd_port_listen_probe_cmd(port: int = DEFAULT_SSHD_PORT) -> str:
    """Shell probe that prints OK when TCP *port* accepts connections inside the container."""
    return (
        "bash -c '"
        f"(ss -ltn 2>/dev/null | grep -q :{port}) || "
        f"(netstat -ltn 2>/dev/null | grep -q :{port}) || "
        f"(echo >/dev/tcp/127.0.0.1/{port}) "
        "2>/dev/null && echo OK || echo NO'"
    )


def sshd_port_listen_ok(output) -> bool:
    """Return True when a container exec result indicates the sshd port is open."""
    if isinstance(output, dict):
        text = output.get("stdout") or output.get("output", "")
    else:
        text = output
    return "OK" in (text or "")


def ib_device_expansion(dev_dir="/dev/infiniband"):
    """Shell substitution that emits ``--device <node>:<node>`` for each entry in *dev_dir*.

    The shell on each host expands it when ``docker run`` executes, so every
    host passes only the RDMA device nodes it has. The ``-c`` test keeps only
    character devices: a glob that matches nothing stays literal and fails it, and
    so do the ``by-ibdev``/``by-path`` directories, which docker rejects as
    "not a device node".
    """
    return f'$(for dev in {dev_dir}/*; do [ -c "$dev" ] && echo -n "--device $dev:$dev "; done)'


def covered_by_ib_expansion(device, dev_dir="/dev/infiniband"):
    """True when ib_device_expansion() already passes *device* on the hosts that have it.

    That is *dev_dir* itself or an entry directly under it, at the same path in
    the container and with default permissions. Passed as a plain ``--device``
    instead, it would fail a non-privileged launch on a host without it.
    """
    parts = device.split(":")
    host = parts[0]
    if host != dev_dir and os.path.dirname(host) != dev_dir:
        return False
    return len(parts) == 1 or (len(parts) == 2 and parts[1] == host)


# Default container configuration - matches the original docker command
DEFAULT_CONTAINER_ARGS = {
    "devices": [
        "/dev/kfd",  # Kernel Fusion Driver (ROCm)
        "/dev/dri",  # Direct Rendering Infrastructure
    ],
    "capabilities": [
        "SYS_PTRACE",  # Debug processes
        "IPC_LOCK",  # Lock memory for RDMA
        "SYS_ADMIN",  # Administrative operations
    ],
    "security_opts": [
        "seccomp=unconfined",  # Disable seccomp for RDMA
        "apparmor=unconfined",  # Disable apparmor
    ],
    "groups": [
        "video",  # Video group for GPU access
    ],
    "ulimits": [
        "memlock=-1",  # Unlimited memory locking for RDMA
    ],
    "environment": {
        "GPUS": "8",  # Number of GPUs (from original command)
        "MULTINODE": "true",  # Multinode mode
    },
    "network_mode": "host",
    "ipc_mode": "host",
    "privileged": True,
}


class ContainerOrchestrator(BaremetalOrchestrator):
    """
    Container-based orchestrator that extends BaremetalOrchestrator for containerized execution.

    Uses SSH transport (via BaremetalOrchestrator) but executes commands in containers
    on cluster nodes. Supports long-running containers for efficient command execution
    with multiple container runtimes (Docker, Enroot, etc.).

    Container lifecycle is managed through setup_containers() and teardown_containers() methods,
    which should be called explicitly by test code when needed.
    """

    def __init__(self, log, config, stop_on_errors=False):
        """
        Initialize container orchestrator.

        Args:
            log: Logger instance
            config: OrchestratorConfig instance
            stop_on_errors: Whether to stop execution on first error

        Note:
            Containers are not automatically launched. Use setup_containers() for explicit control.
        """
        super().__init__(log, config, stop_on_errors)

        # Set orchestrator type for runtime identification
        self.orchestrator_type = "container"

        # Override SSH port for container SSH daemons; the host key path means nothing inside the container
        self.ssh_port = 2224
        self.ssh_identity_file = None

        # Container-specific initialization
        self.container_config = config.get('container', {})
        if not self.container_config:
            raise ValueError("ContainerOrchestrator requires 'container' config in OrchestratorConfig")

        self.container_id = None  # Track running container ID

        # Initialize container runtime
        runtime_config = self.container_config.get('runtime', {})
        runtime_name = runtime_config.get('name', 'docker')
        self.runtime = RuntimeFactory.create(runtime_name, log, self)
        self.log.info(f"ContainerOrchestrator initialized with runtime: {runtime_name}")

        # Note: Containers are not auto-launched here. Use setup_containers() for explicit control.

    def get_volumes(self):
        """
        Get volume mounts, merging defaults with config.json runtime args.

        Returns:
            list: List of volume mount strings in format "host_path:container_path"
        """
        import getpass

        user = getpass.getuser()

        runtime_config = self.container_config.get('runtime', {})
        runtime_args = runtime_config.get('args', {})

        # The launch user's SSH directory exists so in-container sshd can reach peer
        # ranks on other nodes. A workload that never starts sshd (a single-node run)
        # sets runtime.args.mount_host_ssh=false so the image does not receive the
        # operator's keys.
        volumes = []
        mount_host_ssh = runtime_args.get('mount_host_ssh', True)
        # A string such as "false" is truthy, so it would silently mount the keys.
        if not isinstance(mount_host_ssh, bool):
            raise ValueError(f"runtime.args.mount_host_ssh must be a JSON boolean, got {mount_host_ssh!r}")
        if mount_host_ssh:
            volumes.append(f"/home/{user}/.ssh:/host_ssh")  # SSH keys for multinode

        # Merge with config.json runtime args
        config_volumes = runtime_args.get('volumes', [])
        volumes.extend(config_volumes)

        return volumes

    def get_devices(self):
        """
        Get device passthroughs, merging defaults with config.json runtime args.

        Returns:
            list: List of device paths to passthrough
        """
        devices = list(DEFAULT_CONTAINER_ARGS['devices'])

        # InfiniBand devices are added via shell expansion in docker run command
        # to ensure per-host discovery at runtime

        # Merge with config.json runtime args
        runtime_config = self.container_config.get('runtime', {})
        runtime_args = runtime_config.get('args', {})
        config_devices = runtime_args.get('devices', [])
        devices.extend(dev for dev in config_devices if not covered_by_ib_expansion(dev))

        return devices

    def get_capabilities(self):
        """
        Get Linux capabilities, merging defaults with config.json runtime args.

        Returns:
            list: List of capability names
        """
        # Merge with config.json runtime args
        runtime_config = self.container_config.get('runtime', {})
        runtime_args = runtime_config.get('args', {})
        # Sites whose container policy denies a default (e.g. SYS_ADMIN) can drop it via
        # runtime.args.exclude_default_caps.
        excluded = set(runtime_args.get('exclude_default_caps', []))
        capabilities = [c for c in DEFAULT_CONTAINER_ARGS['capabilities'] if c not in excluded]
        config_capabilities = runtime_args.get('cap_add', [])
        capabilities.extend(config_capabilities)

        return capabilities

    def get_security_opts(self):
        """
        Get security options, merging defaults with config.json runtime args.

        Returns:
            list: List of security option strings
        """
        excluded = set(
            self.container_config.get('runtime', {}).get('args', {}).get('exclude_default_security_opts', [])
        )
        security_opts = [o for o in DEFAULT_CONTAINER_ARGS['security_opts'] if o not in excluded]

        # Merge with config.json runtime args
        runtime_config = self.container_config.get('runtime', {})
        runtime_args = runtime_config.get('args', {})
        config_security_opts = runtime_args.get('security_opt', [])
        security_opts.extend(config_security_opts)

        return security_opts

    def get_groups(self):
        """
        Get group additions, merging defaults with config.json runtime args.

        Returns:
            list: List of group names to add
        """
        groups = list(DEFAULT_CONTAINER_ARGS['groups'])

        # Merge with config.json runtime args
        runtime_config = self.container_config.get('runtime', {})
        runtime_args = runtime_config.get('args', {})
        config_groups = runtime_args.get('group_add', [])
        groups.extend(config_groups)

        return groups

    def get_ulimits(self):
        """
        Get ulimits, merging defaults with config.json runtime args.

        Returns:
            list: List of ulimit strings
        """
        ulimits = list(DEFAULT_CONTAINER_ARGS['ulimits'])

        # Merge with config.json runtime args
        runtime_config = self.container_config.get('runtime', {})
        runtime_args = runtime_config.get('args', {})
        config_ulimits = runtime_args.get('ulimit', [])
        ulimits.extend(config_ulimits)

        return ulimits

    def get_environment(self):
        """
        Get environment variables, merging defaults with config.json.

        Returns:
            dict: Dictionary of environment variable names to values
        """
        environment = dict(DEFAULT_CONTAINER_ARGS['environment'])

        # Merge with config.json container env
        config_env = self.container_config.get('env', {})
        environment.update(config_env)

        return environment

    def get_network_mode(self):
        """
        Get network mode, checking config.json first then defaults.

        Returns:
            str: Network mode string
        """
        runtime_config = self.container_config.get('runtime', {})
        runtime_args = runtime_config.get('args', {})
        return runtime_args.get('network', DEFAULT_CONTAINER_ARGS['network_mode'])

    def get_ipc_mode(self):
        """
        Get IPC mode, checking config.json first then defaults.

        Returns:
            str: IPC mode string
        """
        runtime_config = self.container_config.get('runtime', {})
        runtime_args = runtime_config.get('args', {})
        return runtime_args.get('ipc', DEFAULT_CONTAINER_ARGS['ipc_mode'])

    def is_privileged(self):
        """
        Check if privileged mode should be enabled, checking config.json first then defaults.

        Returns:
            bool: True if containers should run in privileged mode
        """
        runtime_config = self.container_config.get('runtime', {})
        runtime_args = runtime_config.get('args', {})
        return runtime_args.get('privileged', DEFAULT_CONTAINER_ARGS['privileged'])

    def _partition_by_status(self, status):
        """Partition the expected hosts into (running, absent, probe_failed).

        The single source of truth for interpreting a runtime is_running() result.
        Both the persistent setup branch and verify_containers_running consume this
        so they cannot drift apart on what counts as running vs unreachable.

          running      : probe succeeded and the named container is up.
          absent       : probe succeeded and no such container is running.
          probe_failed : the probe cannot be trusted -- non-zero exit_code (an
                         SSH/sudo/docker error or a timeout) OR the host is missing
                         from status entirely (pruned as unreachable by an earlier
                         command). Either way the container's true state is unknown.

        Iterates the expected host set (self.hosts), not status.keys(), so a host
        that dropped out of the probe is surfaced as probe_failed rather than
        silently ignored.
        """
        running, absent, probe_failed = [], [], []
        for host in self.hosts:
            info = status.get(host)
            if info is None or info.get('exit_code') != 0:
                probe_failed.append(host)
            elif info.get('running'):
                running.append(host)
            else:
                absent.append(host)
        return running, absent, probe_failed

    def setup_containers(
        self,
        volumes=None,
        devices=None,
        capabilities=None,
        security_opts=None,
        environment=None,
        groups=None,
        ulimits=None,
    ):
        """
        Set up containers according to the configured container.lifetime policy.

        This method should be called explicitly by tests when they need containers.
        Behavior branches on container.lifetime:
          - 'no_launch'  : verify a container with the configured name is running
                           and set container_id; never starts anything.
          - 'per_run'    : start fresh containers on all hosts.
          - 'persistent' : attach to a container already running on all hosts,
                           otherwise start fresh. Idempotent.

        Args:
            volumes: Optional list of volume mounts (uses standards if not provided)
            devices: Optional list of device passthroughs (uses standards if not provided)
            capabilities: Optional list of Linux capabilities (uses standards if not provided)
            security_opts: Optional list of security options (uses standards if not provided)
            environment: Optional dict of environment variables (uses standards if not provided)
            groups: Optional list of groups to add (uses standards if not provided)
            ulimits: Optional list of ulimits (uses standards if not provided)

        Returns:
            bool: True if containers were set up successfully or no setup needed
        """
        lifetime = self.container_config.get('lifetime', 'per_run')

        image = self.container_config.get('image')
        if not image:
            self.log.error("Container image not specified in config")
            return False
        container_name = self.get_container_name(self.container_config, image, self.log)

        if lifetime == 'no_launch':
            # CVS never launches it: verify only, never start.
            return self.verify_containers_running(container_name)

        if lifetime == 'persistent':
            status = self.runtime.is_running(container_name)
            running_hosts, absent_hosts, probe_failed_hosts = self._partition_by_status(status)

            if probe_failed_hosts:
                # The probe could not be trusted on these hosts (SSH/sudo/docker
                # error, timeout, or the host dropped out). We cannot tell "absent"
                # from "actually running but unreachable", and treating unreachable
                # as absent would let the cold-start path below force-remove a
                # container that is in fact running -- destroying its overlay. Refuse.
                self.log.error(
                    f"Cannot determine state of persistent container '{container_name}' on "
                    f"{probe_failed_hosts} (probe failed: SSH/sudo/docker error, timeout, or "
                    f"host unreachable). Refusing to act on an untrustworthy probe -- resolve "
                    f"host/daemon health and rerun."
                )
                return False

            if running_hosts and not absent_hosts:
                # Running on every host: attach.
                self.container_id = container_name
                self.log.info(f"Attaching to running container '{container_name}'")
                return True

            if running_hosts and absent_hosts:
                # Partial: refuse to auto-relaunch. _launch_containers force-removes
                # the same-named container on ALL hosts before recreating, which would
                # destroy the overlay (installs, clones) on the still-running hosts --
                # the opposite of what 'persistent' promises. Fail loudly and let the
                # user choose: remove on all hosts and rerun (clean rebuild), or
                # restart the container on the missing hosts to reattach.
                self.log.error(
                    f"Persistent container '{container_name}' is running on {running_hosts} "
                    f"but missing on {absent_hosts}. Refusing to auto-relaunch: that would "
                    f"force-remove and rebuild the containers on the still-running hosts, "
                    f"destroying their overlay. Either remove '{container_name}' on all hosts "
                    f"and rerun, or restart it on {absent_hosts} to reattach."
                )
                return False

            # Genuinely absent on every host: legitimate cold start, launch fresh on all.
            self.log.info("Persistent container not running on any host, launching...")
            return self._launch_containers(volumes, devices, capabilities, security_opts, environment, groups, ulimits)

        # 'per_run' (default): always start fresh.
        return self._launch_containers(volumes, devices, capabilities, security_opts, environment, groups, ulimits)

    def _launch_containers(
        self,
        volumes=None,
        devices=None,
        capabilities=None,
        security_opts=None,
        environment=None,
        groups=None,
        ulimits=None,
    ):
        """Start fresh containers on all hosts via the runtime.

        Shared by the 'per_run' path and the 'persistent' path when no container
        is already running. The runtime force-removes any stale same-named
        container before starting.
        """
        self.log.info("Launching containers...")
        container_name = self.get_container_name(self.container_config, self.container_config['image'], self.log)
        self.container_id = container_name

        # Use provided parameters or get standards
        volumes = volumes if volumes is not None else self.get_volumes()
        devices = devices if devices is not None else self.get_devices()
        capabilities = capabilities if capabilities is not None else self.get_capabilities()
        security_opts = security_opts if security_opts is not None else self.get_security_opts()
        environment = environment if environment is not None else self.get_environment()
        groups = groups if groups is not None else self.get_groups()
        ulimits = ulimits if ulimits is not None else self.get_ulimits()

        # Create a modified container config with standard settings
        modified_config = dict(self.container_config)

        # Ensure runtime config exists
        if 'runtime' not in modified_config:
            modified_config['runtime'] = {}
        if 'args' not in modified_config['runtime']:
            modified_config['runtime']['args'] = {}

        # Set standard runtime args if not already set
        runtime_args = modified_config['runtime']['args']
        if 'network' not in runtime_args:
            runtime_args['network'] = self.get_network_mode()
        if 'ipc' not in runtime_args:
            runtime_args['ipc'] = self.get_ipc_mode()
        if 'privileged' not in runtime_args:
            runtime_args['privileged'] = self.is_privileged()

        launched = self.runtime.setup_containers(
            modified_config,
            container_name,
            volumes=volumes,
            devices=devices,
            capabilities=capabilities,
            security_opts=security_opts,
            environment=environment,
            groups=groups,
            ulimits=ulimits,
            device_expansion=ib_device_expansion(),
        )
        return launched

    def _require_container(self):
        """
        Raise unless setup_containers() has registered a running container.

        Raises:
            RuntimeError: If no containers are currently running
        """
        if not self.container_id:
            raise RuntimeError("No containers running. Call setup_containers() first.")

    def setup_sshd(self):
        """
        Setup SSH daemon in containers for passwordless communication.

        This method:
        - Copies SSH keys from /host_ssh mounted volume to /root/.ssh
        - Fixes permissions on SSH directory
        - Starts sshd on port 2224
        - Validates SSH daemon started successfully

        The in-container sshd exists solely so MPI (mpirun's ``plm_rsh_args -p
        2224``) can reach peer ranks on other nodes. A single-node run never
        distributes over MPI -- it execs directly via ``docker exec`` -- so sshd
        is dead weight there. On a single-host cluster this is a no-op, which
        also lets minimal images that ship no ``/usr/sbin/sshd`` run single-node
        without tripping the start/validate steps below.

        Returns:
            bool: True if SSH setup succeeded on all nodes (or was skipped as
            unnecessary for a single-node run), False otherwise

        Raises:
            RuntimeError: If no containers are currently running
        """
        self._require_container()

        if is_managed_compute():
            self.log.info("Managed run: skipping in-container sshd setup; Slurm/SPUR uses srun --mpi=pmix")
            return True

        if len(self.hosts) <= 1:
            self.log.info("Single-node run: skipping in-container sshd setup (no inter-node MPI/SSH needed)")
            return True

        self.log.info(f"Setting up SSH daemon in containers: {self.container_id}")

        # Execute SSH setup commands
        # Note: Commands with shell operators must be wrapped in bash -c for proper execution inside container
        ssh_setup_commands = [
            "mkdir -p /root/.ssh",
            "bash -c 'cp -r /host_ssh/* /root/.ssh/'",  # bash -c ensures glob expands inside container
            "chown -R root:root /root/.ssh",
            "bash -c 'chmod 700 /root/.ssh && chmod 600 /root/.ssh/*'",
            "mkdir -p /run/sshd",  # Create privilege separation directory for sshd
            "/usr/sbin/sshd -p2224",
        ]

        for cmd in ssh_setup_commands:
            result = self.exec(cmd, timeout=10, detailed=True)
            # Check if command succeeded on all hosts
            for hostname, output in result.items():
                if output['exit_code'] != 0:
                    self.log.error(f"SSH setup command failed on {hostname}: {cmd}")
                    return False

        # Wait for sshd to start
        import time

        time.sleep(2)

        # Validate sshd is running by checking process
        check_cmd = "pgrep -f 'sshd.*2224' > /dev/null 2>&1"
        result = self.exec(check_cmd, timeout=10, detailed=True)

        # Check if all hosts have sshd running
        for hostname, output in result.items():
            if output['exit_code'] != 0:
                self.log.error(f"SSH daemon validation failed on {hostname}")
                return False
            else:
                self.log.info(f"SSH daemon started successfully on {hostname}")

        listen_cmd = sshd_port_listen_probe_cmd(self.ssh_port)
        listen_result = self.exec(listen_cmd, timeout=10, detailed=True)
        for hostname, output in listen_result.items():
            if output.get("exit_code") != 0 or not sshd_port_listen_ok(output):
                self.log.error(f"SSH daemon not listening on port {self.ssh_port} on {hostname}")
                return False
            self.log.info(f"SSH daemon listening on port {self.ssh_port} on {hostname}")

        return True

    def verify_containers_running(self, container_name):
        """
        Verify that containers with the given name are running on all hosts.

        Args:
            container_name: Name of the container to check

        Returns:
            bool: True if container is running on all hosts, False otherwise
        """
        self.log.debug(f"Checking if container '{container_name}' is running on all hosts")
        status = self.runtime.is_running(container_name)
        _running, absent_hosts, probe_failed_hosts = self._partition_by_status(status)

        if absent_hosts or probe_failed_hosts:
            self.log.error(
                f"Container '{container_name}' not running on all hosts: "
                f"not running on {absent_hosts}, probe failed on {probe_failed_hosts}"
            )
            return False

        self.container_id = container_name
        self.log.info(f"Verified container '{container_name}' is running on all hosts")
        return True

    def teardown_containers(self):
        """
        Tear down containers according to the configured container.lifetime policy.

        This method should be called explicitly by tests for cleanup. Behavior
        branches on container.lifetime:
          - 'no_launch'  : no-op (CVS does not own a container it did not launch).
          - 'persistent' : no-op (left running for the next run; user removes it
                           explicitly).
          - 'per_run'    : force-remove the container CVS started.

        Returns:
            bool: True if containers were torn down successfully or no teardown needed
        """
        lifetime = self.container_config.get('lifetime', 'per_run')

        if lifetime in ('no_launch', 'persistent'):
            self.log.debug(f"lifetime={lifetime}, leaving containers running")
            return True

        if not self.container_id:
            self.log.debug("No containers running")
            return True

        self.log.info("Tearing down containers...")
        self.log.info(f"Stopping containers: {self.container_id}")
        success = self.runtime.teardown_containers(self.container_id)
        # Keep the id after a failed removal, so a retry targets the same container
        # rather than reporting success for one that is still running.
        if success:
            self.container_id = None
        return success

    @staticmethod
    def sanitize_container_name(image_name):
        """
        Sanitize an image name to create a valid container name.

        Replaces any character that is not alphanumeric or underscore with underscore.

        Args:
            image_name: Docker image name (e.g., "rocm/cvs:latest")

        Returns:
            Sanitized string suitable for container name
        """
        return re.sub(r'[^a-zA-Z0-9_]', '_', image_name)

    @staticmethod
    def get_container_name(container_config, image, log=None):
        """
        Get container name from config or generate default.

        Args:
            container_config: Container configuration dict
            image: Docker image name
            log: Optional logger; told when the name had to be changed for docker

        Returns:
            Container name string
        """
        container_name = container_config.get('name')
        if not container_name:
            # Default: $(whoami)_<sanitize_image_name>
            username = getpass.getuser()
            sanitized_image = ContainerOrchestrator.sanitize_container_name(image)
            container_name = f"{username}_{sanitized_image}"
        valid_name = ContainerOrchestrator.valid_container_name(container_name)
        if log is not None and valid_name != container_name:
            log.info(f"Container name '{container_name}' adjusted to '{valid_name}' for docker")
        return valid_name

    @staticmethod
    def valid_container_name(name):
        """
        Coerce a name into docker's [a-zA-Z0-9][a-zA-Z0-9_.-]+ form.

        User names such as ``first.last+team@example.com`` reach here through
        ``{user-id}`` templates and the default prefix; docker rejects them.
        """
        name = re.sub(r'[^a-zA-Z0-9_.-]', '_', name)
        if len(name) < 2 or not re.match(r'[a-zA-Z0-9]', name):
            name = f"cvs_{name}"
        return name

    def exec(self, cmd, hosts=None, timeout=None, detailed=False, print_console=True):
        """
        Execute command in running containers.

        Args:
            cmd: Command to execute inside container
            hosts: Target hosts (if None, uses all hosts)
            timeout: Command timeout
            detailed: If True, return detailed execution info including exit_code
            print_console: If False, the command's output is returned but not
                logged. Use for bulk data the caller parses itself — a single
                unfiltered dump can otherwise reach hundreds of MB.

        Returns:
            Dictionary mapping hosts to execution results

        Raises:
            RuntimeError: If no containers are currently running
        """
        self._require_container()

        return self.runtime.exec(self.container_id, cmd, hosts, timeout, detailed=detailed, print_console=print_console)

    def exec_cmd_list(self, cmd_list, timeout=None, print_console=True):
        """
        Execute different commands on different hosts inside the container.

        cmd_list holds one command per host in hosts order, or one per currently
        reachable host (all.reachable_hosts order). Commands for hosts pruned as
        unreachable are not run; those hosts appear in the result as unreachable.

        Args:
            cmd_list: Commands in configured or reachable host order
            timeout: Command timeout
            print_console: If False, the commands' output is returned but not
                logged. Use for polling/bulk reads the caller surfaces itself,
                so a repeated log tail is not re-echoed on every poll.

        Returns:
            Dictionary mapping hosts to execution results

        Raises:
            RuntimeError: If no containers are currently running
        """
        self._require_container()

        return self.runtime.exec_cmd_list(self.container_id, cmd_list, timeout, print_console=print_console)

    def exec_on_host(self, cmd, hosts=None, timeout=None, detailed=False, print_console=True):
        """Execute command on the cluster host OS (SSH), not inside the container."""
        return super().exec(
            cmd,
            hosts=hosts,
            timeout=timeout,
            detailed=detailed,
            print_console=print_console,
        )

    def _resolve_mpi_launch_node(self, config):
        """Return the head node: the container backend launches mpirun inside the head node's container."""
        return self.head_node

    def exec_on_head(self, cmd, timeout=None, detailed=False, print_console=True):
        """
        Execute command inside the container on the head node.

        Args:
            cmd: Command to execute on head node
            timeout: Command timeout
            detailed: If True, return detailed execution info including
                exit_code. Mirrors BaremetalOrchestrator.exec_on_head, whose
                build_mpi_cmd path calls this with detailed=True.
            print_console: If False, the command's output is returned but not
                logged. See exec().

        Returns:
            Dictionary mapping head node to execution result

        Raises:
            RuntimeError: If no containers are currently running
        """
        self._require_container()
        return self.runtime.exec_on_head(
            self.container_id, cmd, timeout, detailed=detailed, print_console=print_console
        )

    def distribute_using_mpi(
        self,
        rank_cmd,
        mpi_hosts,
        ranks_per_host,
        env_vars,
        mpi_install_dir,
        mpi_extra_args=None,
        no_of_global_ranks=None,
    ):
        """
        Distribute MPI job across hosts using containers.

        Args:
            rank_cmd: The command to execute on each MPI rank
            mpi_hosts: List of host IPs/names for MPI hostfile
            ranks_per_host: Number of MPI ranks per host (uniform across hosts)
            env_vars: Dict of environment variables to set
            mpi_install_dir: Path to MPI installation directory
            mpi_extra_args: List of additional mpirun arguments
            no_of_global_ranks: Total number of MPI ranks (optional, defaults to len(mpi_hosts) * ranks_per_host)

        Returns:
            Execution results
        """
        try:
            full_mpi_cmd = super().build_mpi_cmd(
                rank_cmd, mpi_hosts, ranks_per_host, env_vars, mpi_install_dir, mpi_extra_args, no_of_global_ranks
            )

            self.log.info("Launching MPI job in containers")
            self.log.debug(f"MPI command: {redact_secrets(full_mpi_cmd)}")

            return self.exec_on_head(full_mpi_cmd, timeout=600)
        finally:
            self.release_mpi_hostfiles()

    def cleanup(self, hosts):
        """
        Clean up container resources after test execution.

        Args:
            hosts: List of host addresses

        Returns:
            True if cleanup succeeded, False otherwise
        """
        if self.container_id:
            self.log.info("Tearing down containers")
            success = self.runtime.teardown_containers(self.container_id)
            if success:
                self.container_id = None
            return success
        return True
