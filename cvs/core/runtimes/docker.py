'''
Copyright 2025 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.
'''

import shlex

from cvs.lib.env_lib import redact_secrets


def container_start_command(sudo_prefix, container_name, args_str, image, entrypoint=None):
    """docker run line for the long-running container.

    runtime.args.entrypoint unset keeps the image's own entrypoint with
    ``sleep infinity`` as the command, as before. Images whose entrypoint is the
    server itself (the official vLLM images run ``vllm serve``) would turn that
    command into server arguments and exit at once; for them the config sets
    ``entrypoint`` to ``""`` (docker's way to clear it so ``sleep infinity`` is
    PID 1). Any other value is a wrapper that must run first and gets
    ``sleep infinity``.
    """
    if entrypoint is None:
        tail = f"{shlex.quote(image)} sleep infinity"
    else:
        tail = f"--entrypoint {shlex.quote(entrypoint)} {shlex.quote(image)} sleep infinity"
    return f"{sudo_prefix}docker run -d --name {shlex.quote(container_name)} {args_str} {tail}"


class DockerRuntime:
    """Docker container runtime implementation."""

    def __init__(self, log, orchestrator):
        self.log = log
        self.orchestrator = orchestrator  # Reference to orchestrator for SSH execution
        self.last_setup_error = None  # dict with 'image' and 'failed_hosts' from the last setup_containers() failure

    def check_image_exists(self, image_name):
        """Check if the Docker image exists on all nodes."""
        cmd = f"{self.orchestrator.sudo_prefix()}docker images --format '{{{{.Repository}}}}:{{{{.Tag}}}}' | grep -q '^{image_name}$'"
        result = self.orchestrator.all.exec(cmd, timeout=30, detailed=True)
        # If grep succeeds (exit 0), image exists; if not, not found
        return all(res.get('exit_code') == 0 for res in result.values())

    def registry_login(self, registry_config):
        """Log in to a Docker registry on all nodes ahead of a pull.

        Args:
            registry_config: dict with ``username`` and ``password_file`` (path
                to a file on each remote host containing the password/token) and
                optional ``server`` (registry hostname; omit for Docker Hub).
                The password is piped via stdin (``--password-stdin``) so it
                never appears in a command line, process list, or log line.

        Returns:
            bool: True if login succeeded on every host.
        """
        username = registry_config.get('username')
        password_file = registry_config.get('password_file')
        if not username or not password_file:
            self.log.error("registry_login requires 'username' and 'password_file'")
            return False

        server = registry_config.get('server', '')
        # `docker login` (the stage that needs sudo for daemon-socket access) is
        # the SECOND stage of this pipe, so wrap the whole pipeline in `sh -c`
        # and prefix that so sudo applies to all of it, not just the first token.
        inner = (
            f"cat {shlex.quote(password_file)} | docker login {shlex.quote(server)} "
            f"--username {shlex.quote(username)} --password-stdin"
        )
        cmd = f"{self.orchestrator.sudo_prefix()}sh -c {shlex.quote(inner)}"
        result = self.orchestrator.all.exec(cmd, timeout=30, print_console=False, detailed=True)
        success = all(res.get('exit_code') == 0 for res in result.values())
        if not success:
            failed = [host for host, res in result.items() if res.get('exit_code') != 0]
            self.log.error(f"docker login failed on hosts: {failed}")
        return success

    def setup_containers(
        self,
        container_config,
        container_name,
        volumes=None,
        devices=None,
        capabilities=None,
        security_opts=None,
        environment=None,
        groups=None,
        ulimits=None,
        device_expansion=None,
    ):
        """Set up long-running Docker containers on all nodes.

        AMD GPU passthrough is provided by the device flags auto-injected from
        ``DEFAULT_CONTAINER_ARGS`` (``/dev/kfd``, ``/dev/dri``). CVS is
        AMD-only, so no NVIDIA-style ``--gpus all`` flag is emitted.

        Args:
            container_config: Container configuration dictionary. Recognized
                top-level keys include ``image``, ``runtime`` (with nested
                ``args``), and ``env``.
            container_name: Name to assign to the containers
            volumes: Optional list of volume mounts (overrides config)
            devices: Optional list of device passthroughs (overrides config)
            capabilities: Optional list of Linux capabilities (overrides config)
            security_opts: Optional list of security options (overrides config)
            environment: Optional dict of environment variables (overrides config)
            groups: Optional list of groups to add (overrides config)
            ulimits: Optional list of ulimits (overrides config)
            device_expansion: Optional shell expansion string for dynamic device discovery
        """
        self.last_setup_error = None
        if not container_config or not container_config.get('image'):
            self.log.warning("No container config or image specified, skipping container start")
            self.last_setup_error = {
                'image': None,
                'failed_hosts': [],
                'reason': 'no container config or image specified',
            }
            return False

        image = container_config['image']

        # Use provided parameters or fall back to config
        volumes = volumes if volumes is not None else container_config.get('volumes', [])
        container_env = environment if environment is not None else container_config.get('env', {})

        # Build docker run command with additional args
        runtime_config = container_config.get('runtime', {})
        runtime_args_config = runtime_config.get('args', {})

        # Override runtime args with provided parameters
        if devices is not None:
            runtime_args_config = dict(runtime_args_config)
            runtime_args_config['devices'] = devices
        if capabilities is not None:
            runtime_args_config = dict(runtime_args_config)
            runtime_args_config['cap_add'] = capabilities
        if security_opts is not None:
            runtime_args_config = dict(runtime_args_config)
            runtime_args_config['security_opt'] = security_opts
        if groups is not None:
            runtime_args_config = dict(runtime_args_config)
            runtime_args_config['group_add'] = groups
        if ulimits is not None:
            runtime_args_config = dict(runtime_args_config)
            runtime_args_config['ulimit'] = ulimits

        # The positional 'volumes' arg is the single source of truth for -v flags
        # (it already merges auto-injected mounts with runtime.args.volumes via
        # ContainerOrchestrator.get_volumes()). Strip from runtime_args_config so
        # _build_runtime_args does not re-emit them, otherwise user-supplied
        # volumes would appear twice in the final docker run command.
        if 'volumes' in runtime_args_config:
            runtime_args_config = dict(runtime_args_config)
            runtime_args_config.pop('volumes', None)

        additional_args = self._build_runtime_args(runtime_args_config)

        # Basic args
        vol_args = ' '.join([f'-v {shlex.quote(v)}' for v in volumes])
        env_args = ' '.join([f'-e {shlex.quote(f"{k}={v}")}' for k, v in container_env.items()])
        network_args = '--network host' if not runtime_args_config.get('network') else ''

        # Combine all arguments
        all_args = [network_args, vol_args, env_args] + additional_args
        if device_expansion:
            all_args.append(device_expansion)
        all_args_str = ' '.join(arg for arg in all_args if arg)

        # Resolve the image once; skip registry login and pull when it is already local
        # (air-gapped / docker load / pre-pulled benchmark images — AIMVT-443).
        image_on_all_hosts = self.check_image_exists(image)

        # Load image from tar if specified
        if 'image_tar' in container_config:
            if not image_on_all_hosts:
                self.log.info(f"Loading image from tar: {container_config['image_tar']}")
                load_result = self.load_image(container_config['image_tar'], timeout=300)
                failed_load = [host for host, res in load_result.items() if res.get('exit_code') != 0]
                if failed_load:
                    for host in failed_load:
                        self.log.error(f"Image tar load failed on {host}: {load_result[host].get('output', '')}")
                    self.last_setup_error = {
                        'image': image,
                        'failed_hosts': failed_load,
                        'reason': 'image tar load failed',
                    }
                    return False
                image_on_all_hosts = self.check_image_exists(image)
            else:
                self.log.info(f"Image {container_config['image']} already exists, skipping tar load")
        elif runtime_args_config.get('registry') and not image_on_all_hosts:
            # No local tar to load: this run needs a registry pull, so log in
            # first for private images (e.g. rocm/ufb-private).
            self.log.info("Logging in to Docker registry before pulling image")
            if not self.registry_login(runtime_args_config['registry']):
                self.last_setup_error = {'image': image, 'failed_hosts': [], 'reason': 'registry login failed'}
                return False

        if not image_on_all_hosts:
            self.log.info(f"Image {image} not present on all hosts; pulling before start")
            pull_result = self.pull_image(image, timeout=600)
            failed_pull = [host for host, res in pull_result.items() if res.get('exit_code') != 0]
            if failed_pull:
                for host in failed_pull:
                    self.log.error(f"Image pull failed on {host}: {pull_result[host].get('output', '')}")
                self.last_setup_error = {'image': image, 'failed_hosts': failed_pull, 'reason': 'image pull failed'}
                return False

        cmd = container_start_command(
            self.orchestrator.sudo_prefix(), container_name, all_args_str, image, runtime_args_config.get('entrypoint')
        )

        self.log.info(f"Starting long-running containers on {len(self.orchestrator.hosts)} nodes: {container_name}")
        self.log.debug(f"Container start command: {redact_secrets(cmd)}")

        # Remove any existing container with the same name
        remove_cmd = f"{self.orchestrator.sudo_prefix()}docker rm -f {container_name} || true"
        self.orchestrator.all.exec(remove_cmd, timeout=30, print_console=False)

        result = self.orchestrator.all.exec(cmd, timeout=120, detailed=True)

        # Check if all hosts started successfully
        success = all(output['exit_code'] == 0 for output in result.values())

        if not success:
            failed = [host for host, output in result.items() if output['exit_code'] != 0]
            for host in failed:
                self.log.error(f"Container startup failed on {host}: {result[host].get('output', '')}")
            self.last_setup_error = {'image': image, 'failed_hosts': failed, 'reason': 'container startup failed'}
            # Clean up partial starts
            self.teardown_containers(container_name)
            return False

        self.log.info(f"Containers started successfully: {container_name}")
        return True

    def is_running(self, container_name):
        """Check whether a container with the given name is running on each host.

        Args:
            container_name: Name of the container to check.

        Returns:
            dict: per-host result with keys 'running' (bool), 'name' (str, the
            actually-running container name found on that host, or empty), and
            'exit_code' (int, exit code of the underlying ``docker ps`` probe).
        """
        cmd = f"{self.orchestrator.sudo_prefix()}docker ps --filter name=^{container_name}$ --filter status=running --format '{{{{.Names}}}}'"
        raw = self.orchestrator.all.exec(cmd, timeout=30, detailed=True)
        out = {}
        for host, res in raw.items():
            exit_code = res.get('exit_code')
            running_name = (res.get('output') or '').strip()
            out[host] = {
                'exit_code': exit_code,
                'running': exit_code == 0 and running_name == container_name,
                'name': running_name,
            }
        return out

    def teardown_containers(self, container_name):
        """Stop and remove Docker containers on all nodes."""
        if not container_name:
            self.log.info("No container to stop")
            return True

        self.log.info(f"Stopping containers: {container_name}")

        cmd = f"{self.orchestrator.sudo_prefix()}docker rm -f {container_name} 2>/dev/null || true"
        result = self.orchestrator.all.exec(cmd, timeout=30, print_console=False, detailed=True)

        success = all(output['exit_code'] == 0 for output in result.values())
        if not success:
            self.log.warning("Container stop had issues on some hosts")

        return success

    def exec(self, container_name, cmd, hosts=None, timeout=None, detailed=False, print_console=True):
        """Execute command in running Docker containers.

        cmd is wrapped in `bash -c` so shell features (cd, ;, &&, |, globs,
        redirects) run inside the container -- docker exec uses execve with
        no implicit shell.

        print_console=False returns the output without logging it; use for bulk
        data the caller parses itself.
        """
        exec_cmd = f"{self.orchestrator.sudo_prefix()}docker exec {container_name} bash -c {shlex.quote(cmd)}"
        if hosts:
            phandle = self.orchestrator._phandle(hosts)
            try:
                return phandle.exec(exec_cmd, timeout=timeout, detailed=detailed, print_console=print_console)
            finally:
                phandle.destroy_clients()

        return self.orchestrator.all.exec(exec_cmd, timeout=timeout, detailed=detailed, print_console=print_console)

    def exec_cmd_list(self, container_name, cmd_list, timeout=None, print_console=True):
        """Execute different commands on different hosts inside the container.

        Each command is wrapped in `docker exec bash -c`. cmd_list holds one
        command per host in hosts order, or one per currently reachable host
        (all.reachable_hosts order). Commands for hosts pruned as unreachable
        are not run; those hosts appear in the result as unreachable.

        Args:
            container_name: Running container name
            cmd_list: Commands in configured or reachable host order
            timeout: Command timeout
            print_console: If False, the commands' output is returned but not
                logged. See exec(); use for polling/bulk reads the caller
                surfaces itself.

        Returns:
            Dictionary mapping hosts to execution results
        """
        sudo_prefix = self.orchestrator.sudo_prefix()
        exec_cmd_list = [f"{sudo_prefix}docker exec {container_name} bash -c {shlex.quote(cmd)}" for cmd in cmd_list]
        return self.orchestrator.all.exec_cmd_list(exec_cmd_list, timeout=timeout, print_console=print_console)

    def exec_on_head(self, container_name, cmd, timeout=None, detailed=False, print_console=True):
        """Execute command directly on head node (container). See exec() for
        the bash -c wrap rationale and the print_console semantics."""
        exec_cmd = f"{self.orchestrator.sudo_prefix()}docker exec {container_name} bash -c {shlex.quote(cmd)}"
        return self.orchestrator.head.exec(exec_cmd, timeout=timeout, detailed=detailed, print_console=print_console)

    @staticmethod
    def _build_runtime_args(runtime_args_config):
        """Build container runtime arguments from configuration."""
        args = []

        if not runtime_args_config:
            return args

        # Volumes
        volumes = runtime_args_config.get('volumes', [])
        for vol in volumes:
            args.extend(['-v', shlex.quote(vol)])

        # Devices
        devices = runtime_args_config.get('devices', [])
        for dev in devices:
            args.extend(['--device', shlex.quote(dev)])

        # Environment variables
        env_vars = runtime_args_config.get('env', {})
        for key, value in env_vars.items():
            args.extend(['-e', shlex.quote(f'{key}={value}')])

        # Capabilities
        cap_add = runtime_args_config.get('cap_add', [])
        for cap in cap_add:
            args.extend(['--cap-add', shlex.quote(cap)])

        # Security options
        security_opt = runtime_args_config.get('security_opt', [])
        for opt in security_opt:
            args.extend(['--security-opt', shlex.quote(opt)])

        # Group add
        group_add = runtime_args_config.get('group_add', [])
        for group in group_add:
            args.extend(['--group-add', shlex.quote(str(group))])

        # Network
        network = runtime_args_config.get('network')
        if network:
            args.extend(['--network', shlex.quote(network)])

        user = runtime_args_config.get('user')
        if user is not None:
            args.extend(['--user', shlex.quote(str(user))])

        # IPC
        ipc = runtime_args_config.get('ipc')
        if ipc:
            args.extend(['--ipc', shlex.quote(ipc)])

        # Shared memory size
        shm_size = runtime_args_config.get('shm_size')
        if shm_size:
            args.extend(['--shm-size', shlex.quote(str(shm_size))])

        # Ulimit
        ulimit = runtime_args_config.get('ulimit', [])
        for ul in ulimit:
            args.extend(['--ulimit', shlex.quote(ul)])

        # Privileged
        if runtime_args_config.get('privileged', False):
            args.append('--privileged')

        return args

    def pull_image(self, image_name, timeout=None):
        """Pull container image on all hosts.

        Uses sudo_prefix() like every other docker call in this class. A
        hardcoded `sudo` would pull as root while registry_login() -- which
        does honor sudo_prefix() -- authenticated as the SSH user, so a private
        image would fail with "pull access denied" on any cluster without
        passwordless sudo. Bare `sudo` also drops the `-n`, letting a password
        prompt block until the timeout instead of failing fast.
        """
        timeout = timeout or 600
        cmd = f"{self.orchestrator.sudo_prefix()}docker pull {shlex.quote(image_name)}"
        self.log.info(f"Pulling image on all hosts: {image_name}")
        return self.orchestrator.all.exec(cmd, timeout=timeout, detailed=True)

    def load_image(self, tar_path, timeout=None):
        """Load container image from tar file on all hosts."""
        cmd = f"{self.orchestrator.sudo_prefix()}docker load < {tar_path}"
        timeout = timeout or 600  # Default 10 minutes

        # Load on all hosts for image distribution
        result = self.orchestrator.all.exec(cmd, timeout=timeout, detailed=True)
        return result
