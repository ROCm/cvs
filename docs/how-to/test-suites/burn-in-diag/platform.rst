.. meta::
  :description: Run CVS platform host configuration check tests to verify OS, kernel, ROCm, BIOS, PCIe, and GPU firmware versions across AMD Instinct cluster nodes.
  :keywords: CVS, platform, AMD Instinct, ROCm, AMD, GPU, Linux, Ubuntu, BIOS, PCIe, kernel, host configuration

************************************************************************
Run CVS platform host configuration check tests on AMD Instinct clusters
************************************************************************

Platform tests validate host OS configuration, BIOS version, firmware, driver, PCIe settings, and GPU health on each cluster node. Run platform tests before burn-in to catch configuration mismatches early.

.. _platform-prerequisites:

Prerequisites
=============

``test_check_dmesg_driver_errors`` reads each node's kernel journal with ``journalctl -k``. The user that runs CVS must be in the ``systemd-journal`` or ``adm`` group, or have passwordless ``sudo`` for ``journalctl -k``. A node where neither works fails the check as denied. A ``sudo`` rule that allows only ``dmesg`` is no longer enough.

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

3. Review ``host.kernel_params``. It has no ``<changeme>`` values. Its ``required`` list is the AMD host readiness list of kernel parameters, so a node missing one of them fails; its ``optional`` list only warns. Remove a token your platform does not need, or turn the check off. ``host.pci_realloc`` ships as ``off`` and must match the ``pci=realloc=`` token. ``host.os_tuning`` and ``host.env`` also have no ``<changeme>`` values: a node fails when a CPU idle state at index 2 or deeper is enabled, or when ``HIP_FORCE_DEV_KERNARG=1`` or ``HSA_OVERRIDE_CPU_AFFINITY_DEBUG=0`` is not set in ``/etc/environment``. ``host.idle_state`` fails a node when a GPU is busy or holds a process that is not allowed. ``host.platform_extras`` needs passwordless ``sudo`` for ``lspci`` on every node; set ``atomic_ops`` to ``false`` if that is not available. ``host.inventory`` ships with no SKU profiles, so on the first run it only records each node's hardware. Change the values or turn a check off if your platform differs. See :ref:`platform-host-readiness`.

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
    test_gpu_idle_state \
    test_host_kernel_params \
    test_host_os_tuning \
    test_host_persistent_env \
    test_host_inventory \
    test_host_platform_extras \
    --cluster_file ~/cvs_workspace/cluster.json \
    --config_file ~/cvs_workspace/platform/host_config.json \
    --capture=tee-sys -vvv -s

Run on managed compute
~~~~~~~~~~~~~~~~~~~~~~

See :doc:`/how-to/run-on-managed-compute` for guidance on running these platform tests on managed compute.

.. _platform-host-readiness:

Host readiness checks
=====================

The host readiness tests check that each node is configured for a GPU workload. Each test runs one read-only probe per node and reports every node, so one failing node never stops the others.

.. list-table::
   :widths: 3 7
   :header-rows: 1

   * - Test
     - What it checks
   * - ``test_gpu_idle_state``
     - Every GPU is idle: low utilization and VRAM use, temperatures under the limits, and no GPU process outside the allowed list. It only reads ``amd-smi`` and starts no workload.
   * - ``test_host_kernel_params``
     - The kernel command line has the required parameters, such as ``iommu=pt``, and none of the forbidden ones.
   * - ``test_host_os_tuning``
     - CPU idle states at index 2 or deeper are disabled, and optionally the CPU governor and C-state parameters match.
   * - ``test_host_persistent_env``
     - The required environment variables, such as ``HIP_FORCE_DEV_KERNARG=1``, are set in ``/etc/environment``, and a new SSH session sees the same values.
   * - ``test_host_inventory``
     - Each node's CPU, memory, DIMM, NVMe and NIC inventory matches its SKU profile, and nodes of the same profile match each other. The inventory of every node is written as JSON to the run directory.
   * - ``test_host_platform_extras``
     - Large BAR, PCIe AtomicOps, persistent ``memlock`` and ``nofile`` limits and the RDMA kernel modules are in place, and optionally every ROCm library resolves its dependencies.

A test is skipped, and its Run Deck cells show n/a with the reason, when its section, such as ``kernel_params``, is missing or ``enabled`` is ``false``. A mistyped section name counts as missing. A malformed section, or one set to ``null``, fails only its own test and names the field.

How a result is decided
~~~~~~~~~~~~~~~~~~~~~~~

- **Mismatch**: the node differs from the configured value. ``on_mismatch`` decides whether it fails the node (``fail``) or is recorded as a warning (``warn``).
- **Optional**: a kernel parameter or environment variable in an ``optional`` entry is missing or different. It is always a warning and never fails the node.
- **Error**: the node cannot be read, a privileged command such as ``sudo -n lspci`` was refused, the node is unreachable, or its probe timed out. An error always fails the node.
- **Drift**: the node differs from the other nodes in the cluster, or from the other nodes of its SKU profile when ``host.inventory.sku_profiles`` is set. ``drift`` is ``warn`` (default), ``fail`` or ``off``. A group of one node is not compared. ``test_gpu_idle_state`` and ``test_host_platform_extras`` do not compare nodes.

A warning does not fail a test. The Run Deck cell stays green and shows the first warning.

For every ``host.idle_state``, ``host.kernel_params``, ``host.os_tuning``, ``host.env``, ``host.inventory`` and ``host.platform_extras`` field, see :doc:`/reference/configuration-files/burn-in-diag/platform`. For the report and bundle, see :ref:`pytest-html-report-and-bundle`.
