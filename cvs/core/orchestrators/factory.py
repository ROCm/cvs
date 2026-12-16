'''
Copyright 2025 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.
'''

from cvs.core.orchestrators.baremetal import BaremetalOrchestrator
from cvs.core.orchestrators.container import ContainerOrchestrator


VALID_CONTAINER_LIFETIMES = ("no_launch", "per_run", "persistent")


def _resolve_container_lifetime(container):
    """Normalize a container config block to a single resolved ``lifetime`` key.

    The legacy two-axis schema (``enabled`` + ``launch``) is removed in favor of
    one tri-valued ``container.lifetime``. Mutates and returns the passed dict.

    Resolution rules (first match wins):
      - ``enabled`` present (any value) -> ``ValueError`` (removed field).
      - ``launch`` present (any value)  -> ``ValueError`` (removed field). Both
        removed fields fail loudly rather than being silently mapped, so a stale
        flag can never quietly override an explicit ``lifetime``.
      - ``lifetime`` present            -> validated, kept as-is.
      - none of the above               -> default ``per_run``.

    An empty/absent container block is returned untouched (baremetal path).
    """
    if not container:
        return container

    if 'enabled' in container:
        raise ValueError(
            "container.enabled is removed; delete the field and set "
            "container.lifetime to one of 'no_launch', 'per_run', 'persistent'"
        )

    if 'launch' in container:
        raise ValueError(
            "container.launch is removed; delete the field and set "
            "container.lifetime ('launch: true' -> 'per_run', "
            "'launch: false' -> 'no_launch')"
        )

    if 'lifetime' in container:
        lifetime = container['lifetime']
        if lifetime not in VALID_CONTAINER_LIFETIMES:
            raise ValueError(f"container.lifetime must be one of {VALID_CONTAINER_LIFETIMES}, got {lifetime!r}")
        return container

    container['lifetime'] = 'per_run'
    return container


class OrchestratorConfig:
    """
    Configuration for orchestrator creation.

    Contains only the configuration keys required by orchestrators.

    Expected keys in cluster_config.json or <testsuite>_config.json:
    - orchestrator: Type of orchestrator ('baremetal', 'container', etc.) [optional, default: 'baremetal']
    - node_dict: List/dict of cluster nodes [required, no default]
    - username: SSH username for node access [required, no default]
    - priv_key_file: Path to SSH private key file [required, no default]
    - password: Optional SSH password (if not using key-based auth) [default: None]
    - head_node_dict: Optional head node configuration with 'mgmt_ip' key [default: {}]
    - agent_token_file: Optional path to the managed HTTP agent token [default: None]
    - container: Optional container configuration for docker orchestrator [default: {}]
          Example container configuration:
          ```json
          "container": {
            "lifetime": "per_run",
            "runtime": {
              "name": "docker",
              "args": {
                "volumes": ["/host/path:/container/path:ro"],
                "devices": ["/dev/kfd", "/dev/dri"],
                "env": {"GPUS": "8", "MULTINODE": "true"},
                "cap_add": ["SYS_PTRACE"],
                "security_opt": ["apparmor=unconfined", "seccomp=unconfined"],
                "group_add": ["video"],
                "network": "host",
                "ipc": "host",
                "ulimit": ["memlock=-1"],
                "privileged": true,
                "registry": {"username": "myuser", "password_file": "/home/myuser/.docker_token"}
              }
            },
            "image": "rocm/cvs:latest",
            "name": "myuser_rocm_cvs_latest"
          }
          ```
          lifetime: Container lifecycle policy [default: 'per_run']
            - 'no_launch'  : CVS never launches the container. Setup verifies a
                             container with the configured name is already running
                             on every host; teardown is a no-op.
            - 'per_run'    : start at setup, remove at teardown (the default).
            - 'persistent' : start if absent / attach if present; never torn down
                             by the run. Pin container.name explicitly under this
                             mode (the default <user>_<image> name shifts on tag bumps).
    """

    def __init__(self, **kwargs):
        """
        Initialize orchestrator configuration.

        Args:
            **kwargs: Required orchestrator configuration keys

        Raises:
            ValueError: If any required key (orchestrator, node_dict, username,
                priv_key_file) is missing.
        """
        required = ('orchestrator', 'node_dict', 'username', 'priv_key_file')
        missing = [k for k in required if k not in kwargs]
        if missing:
            raise ValueError(f"OrchestratorConfig missing required keys: {missing}")

        self.orchestrator = kwargs['orchestrator']
        self.node_dict = kwargs['node_dict']
        self.username = kwargs['username']
        self.priv_key_file = kwargs['priv_key_file']
        self.password = kwargs.get('password')
        self.head_node_dict = kwargs.get('head_node_dict', {})
        self.agent_token_file = kwargs.get('agent_token_file')
        # Keep pre-orchestrator Pssh(env_vars=cluster_dict['env_vars']) on orch.head / orch.all.
        self.env_vars = kwargs.get('env_vars')
        # Normalize here (not in from_configs) so direct construction is validated too.
        self.container = _resolve_container_lifetime(kwargs.get('container', {}))
        parallel_handle = kwargs.get('parallel_handle') or {}
        if not isinstance(parallel_handle, dict):
            raise ValueError("parallel_handle must be an object")
        self.parallel_handle = parallel_handle

    def get(self, key, default=None):
        """Get configuration value with default."""
        return getattr(self, key, default)

    @classmethod
    def from_configs(cls, cluster_config, testsuite_config=None, overrides=None):
        """
        Create config from multiple configuration sources.

        Merges cluster config, then testsuite config, then ``overrides``. Later sources win on
        overlapping top-level keys. Before merging, the cluster_config is run through
        cvs.lib.utils_lib.resolve_cluster_config_placeholders to substitute {user-id} and enforce
        the <changeme> guard on cluster-portion fields (username, priv_key_file, container.*) --
        unresolved <changeme> tokens in the cluster portion trigger sys.exit(1) at this boundary.
        testsuite_config is then merged in verbatim; testsuite subsections (transferbench, rvs,
        agfhc, ...) are resolved later by per-test fixtures (resolve_test_config_placeholders),
        scoped to the subsection the test actually consumes.

        Args:
            cluster_config: Cluster configuration (dict or path to cluster_config.json)
                           Required keys: orchestrator, node_dict, username, priv_key_file
                           Optional keys: container, head_node_dict, password,
                           agent_token_file, env_vars (defaults provided for missing optional keys)
                           Container structure: {lifetime: 'no_launch'|'per_run'|'persistent', runtime: {name: str, args: dict}, image: str, name: str, ...}
            testsuite_config: Test suite specific configuration (dict or path to <testsuite>_config.json)
                            Can override any keys from cluster_config
            overrides: Optional in-memory dict applied after the two config files. Suite fixtures
                       use this for runtime handle settings such as parallel_handle.

        Returns:
            OrchestratorConfig instance with extracted orchestrator keys
        """
        # Handle file paths or dicts
        if isinstance(cluster_config, str):
            import json  # Lazy import - only loaded when reading config files

            with open(cluster_config) as f:
                cluster_config = json.load(f)

        if isinstance(testsuite_config, str):
            import json  # Lazy import - only loaded when reading config files

            with open(testsuite_config) as f:
                testsuite_config = json.load(f)

        # Resolve {user-id} on the CLUSTER PORTION ONLY, before merging. from_configs only
        # consumes cluster-portion keys (orchestrator, node_dict, username, priv_key_file,
        # password, head_node_dict, container, env_vars). Testsuite subsections (transferbench, rvs,
        # agfhc, ...) belong to per-test fixtures which do their own subsection-scoped
        # resolution via resolve_test_config_placeholders. Resolving the merged dict here
        # would walk testsuite subsections that use <changeme> as a legitimate auto-detect
        # sentinel (e.g. transferbench.rocm_path), causing cross-subsection guard trips on
        # tests that don't even use that subsection.
        from cvs.lib.utils_lib import (
            resolve_cluster_config_placeholders,
        )  # Lazy: avoids core->lib import at module load

        cluster_config = resolve_cluster_config_placeholders(cluster_config)

        if overrides is not None and not isinstance(overrides, dict):
            raise ValueError("overrides must be an object")

        merged_config = cluster_config.copy()
        if testsuite_config:
            merged_config.update(testsuite_config)
        if overrides:
            merged_config.update(overrides)

        # Extract only required keys for orchestrators
        required_config = {
            'orchestrator': merged_config.get('orchestrator', 'baremetal'),
            'node_dict': merged_config.get('node_dict'),
            'username': merged_config.get('username'),
            'priv_key_file': merged_config.get('priv_key_file'),
            'password': merged_config.get('password'),
            'head_node_dict': merged_config.get('head_node_dict', {}),
            'agent_token_file': merged_config.get('agent_token_file'),
            'env_vars': merged_config.get('env_vars'),
            'container': merged_config.get('container', {}),
            'parallel_handle': merged_config.get('parallel_handle') or {},
        }

        # Validate required keys
        if required_config['node_dict'] is None:
            raise ValueError("node_dict must be provided in configuration")
        # Empty as well as absent: every orchestrator indexes the first node, so
        # an empty set reaches them as an IndexError with nothing naming the cause.
        if not required_config['node_dict']:
            raise ValueError("node_dict must contain at least one node")
        if required_config['username'] is None:
            raise ValueError("username must be provided in configuration")
        if required_config['priv_key_file'] is None:
            raise ValueError("priv_key_file must be provided in configuration")

        return cls(**required_config)


class OrchestratorFactory:
    """
    Factory for creating orchestrator instances based on configuration.

    Provides pluggable architecture for adding new backends without
    modifying existing test code.
    """

    @staticmethod
    def create_orchestrator(log, config, stop_on_errors=False):
        """
        Create orchestrator instance from configuration.

        Args:
            log: Logger instance
            config: OrchestratorConfig instance
            stop_on_errors: Whether to stop execution on first error

        Returns:
            Orchestrator instance

        Raises:
            ValueError: If orchestrator type is unsupported
            TypeError: If config is not OrchestratorConfig instance
        """
        if not isinstance(config, OrchestratorConfig):
            raise TypeError("config must be OrchestratorConfig instance")

        orchestrator_type = config.orchestrator.lower()

        if orchestrator_type == 'baremetal':
            return BaremetalOrchestrator(log, config, stop_on_errors)
        elif orchestrator_type == 'container':
            return ContainerOrchestrator(log, config, stop_on_errors)
        else:
            raise ValueError(f"Unsupported orchestrator type: {orchestrator_type}")

    @staticmethod
    def get_supported_backends():
        """
        Get list of supported orchestrator backends.

        Returns:
            List of backend names
        """
        return ['baremetal', 'container']
