.. meta::
  :description: Run CVS platform host configuration check tests to verify OS, kernel, ROCm, BIOS, PCIe, and GPU firmware versions across AMD Instinct cluster nodes.
  :keywords: CVS, platform, AMD Instinct, ROCm, AMD, GPU, Linux, Ubuntu, BIOS, PCIe, kernel, host configuration

************************************************************************
Run CVS platform host configuration check tests on AMD Instinct clusters
************************************************************************

Platform tests validate host OS configuration, BIOS version, firmware, driver, PCIe settings, and GPU health on each cluster node. Run platform tests before burn-in to catch configuration mismatches early.

.. _platform-set-up-config:

Set up config
=============

1. Copy the platform configuration file:

   .. code:: bash

     cvs config copy platform/host_config.json --output ~/cvs_workspace/platform/host_config.json

2. Edit the file and replace the values with your cluster's actual versions — leave no ``<changeme>`` placeholders:

   - ``os_version``
   - ``kernel_version``
   - ``rocm_version``
   - ``bios_version``
   - ``nic_link_interfaces``
   - ``backend_nic_count``

3. Review the ``host.host_readiness`` block. It has no ``<changeme>`` values and works as shipped, so edit it only to change a threshold or to turn a check off. See :ref:`platform-host-readiness`.

For the complete field reference and expected-value format, see :doc:`/reference/configuration-files/burn-in-diag/platform`.

.. _platform-run-tests:

Run tests
=========

Run host check scripts to validate host-side configurations, such as model load balancing enablement, PCIe checks, kernel version, and ROCm version.

You can list all available host check test cases using the CLI:

.. code:: bash

  cvs list host_configs_cvs

.. code:: text

  Available tests in host_configs_cvs:
    - test_check_os_release
    - test_check_kernel_version
    - test_check_bios_version
    - test_check_rocm_version
    - test_check_gpu_fw_version
    - test_check_pci_realloc
    - test_check_iommu_pt
    - test_check_numa_balancing
    - test_check_online_memory
    - test_check_pci_accelerators
    - test_check_gpu_pcie_speed_width
    - test_check_be_nic_pcie_speed_width
    - test_check_be_nic_link_speed
    - test_check_pci_acs
    - test_check_dmesg_driver_errors
    - test_check_ifoe_sw_details
    - test_gpu_idle_state
    - test_host_kernel_params
    - test_host_os_tuning
    - test_host_persistent_env
    - test_host_inventory
    - test_host_platform_extras

Run the platform host check suite:

.. code:: bash

  cvs run host_configs_cvs \
    --cluster_file ~/cvs_workspace/cluster.json \
    --config_file ~/cvs_workspace/platform/host_config.json \
    --capture=tee-sys -vvv -s

To run only the host readiness checks, name them:

.. code:: bash

  cvs run host_configs_cvs \
    test_gpu_idle_state test_host_kernel_params test_host_os_tuning \
    test_host_persistent_env test_host_inventory test_host_platform_extras \
    --cluster_file ~/cvs_workspace/cluster.json \
    --config_file ~/cvs_workspace/platform/host_config.json \
    --capture=tee-sys -vvv -s

Run on managed compute
~~~~~~~~~~~~~~~~~~~~~~

See :doc:`/how-to/run-on-managed-compute` for guidance on running these platform tests on managed compute.

.. _platform-host-readiness:

Host readiness checks
=====================

The six host readiness tests check that each node is configured for a GPU workload. Each test runs one read-only probe per node and reports every node, so one failing node never stops the others.

.. list-table::
   :widths: 3 7
   :header-rows: 1

   * - Test
     - What it checks
   * - ``test_gpu_idle_state``
     - GPUs are idle: low utilization and VRAM use, temperatures under the limits, and no unexpected process holding a GPU.
   * - ``test_host_kernel_params``
     - The kernel command line has the required parameters, such as ``iommu=pt``, and none of the forbidden ones.
   * - ``test_host_os_tuning``
     - Deep CPU idle states are disabled and, when configured, the CPU governor matches.
   * - ``test_host_persistent_env``
     - Required ROCm environment variables are set persistently, and a new session sees the same value.
   * - ``test_host_inventory``
     - CPU, memory, NVMe and NIC inventory matches the node's hardware profile. The inventory is also written to JSON.
   * - ``test_host_platform_extras``
     - Large BAR, PCIe AtomicOps, the ``amdgpu`` CWSR setting, login limits, RDMA kernel modules and, optionally, ROCm library dependencies.

A test is skipped, and its Run Deck cells show n/a with the reason, when ``host_readiness`` or its section is missing or ``enabled`` is ``false``. A malformed section fails only its own test and names the field.

How a result is decided
~~~~~~~~~~~~~~~~~~~~~~~

- **Mismatch**: the node differs from the configured value. ``on_mismatch`` decides whether it fails the node (``fail``) or is recorded as a warning (``warn``).
- **Error**: the node cannot be read, ``sudo -n`` is refused, or the node is unreachable. An error always fails the node.
- **Drift**: the node differs from the other nodes of the same hardware group. ``drift`` is ``warn`` (default), ``fail`` or ``off``. Nodes are grouped by hardware profile when ``inventory.sku_profiles`` is set, otherwise the whole cluster is one group. A group of one node is not compared.

A warning does not fail a test. The Run Deck cell stays green and shows the first warning.

Privileges
~~~~~~~~~~

Probes run as the SSH user. Hardware inventory (``dmidecode``) and PCIe AtomicOps (``lspci -vvv``) need passwordless ``sudo``; without it the check reports an error naming the command. Set ``platform_extras.atomic_ops`` to ``false`` to skip the AtomicOps check.

Inventory output
~~~~~~~~~~~~~~~~

With ``inventory.export_json`` enabled, ``test_host_inventory`` writes ``host_inventory_<timestamp>/`` in the run directory. It holds one ``<node>.json`` per node and a combined ``host_inventory.json``, each with ``schema_version`` ``1``. The Run Deck cell shows that directory. To build hardware profiles, run once with ``sku_profiles`` empty, then copy the values from ``host_inventory.json``.

Environment checks
~~~~~~~~~~~~~~~~~~

``env.sources`` files are parsed, not sourced. With ``env.check_session`` enabled, the test also reads the value a new SSH session sees. Under SPUR and Slurm that session check is skipped, because job steps do not go through ``pam_env``; the file check still runs. With the container orchestrator, the environment inside the container is checked too.

For every ``host_readiness`` field, see :doc:`/reference/configuration-files/burn-in-diag/platform`. For the report and bundle, see :ref:`pytest-html-report-and-bundle`.
