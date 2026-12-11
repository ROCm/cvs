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

The host readiness tests need passwordless ``sudo`` for ``lspci`` and ``dmidecode`` (set ``host.platform_extras.atomic_ops`` to ``false`` to skip ``lspci``; DIMMs then fall back to EDAC), ``amd-smi`` on the ``PATH`` or in ``/opt/rocm/bin``, and, when ``nic_link_interfaces`` is empty, the same requirements as ``test_check_be_nic_link_speed``.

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

3. Review ``host.kernel_params``. It has no ``<changeme>`` values. Its ``required`` list is the AMD host readiness list, so a node missing one of them fails; its ``optional`` list only warns. Remove a token your platform does not need, or turn the check off. ``host.pci_realloc`` ships as ``off`` and must match the ``pci=realloc=`` token. ``host.os_tuning`` and ``host.env`` also have no ``<changeme>`` values. ``host.inventory`` ships with no SKU profiles, so the first run only records each node's hardware; copy the values from ``host_inventory.json`` in the run directory into ``sku_profiles`` and list the node names in ``nodes``. See :ref:`platform-host-readiness`.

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
     - Every GPU is idle: low utilization and VRAM, temperatures under the limits, and no GPU process outside the allowed list. It starts no workload.
   * - ``test_host_kernel_params``
     - The kernel command line has the required parameters, such as ``iommu=pt``, and none of the forbidden ones.
   * - ``test_host_os_tuning``
     - CPU idle states at index 2 or deeper are disabled, and optionally the CPU governor and C-state parameters match.
   * - ``test_host_persistent_env``
     - The required environment variables, such as ``HIP_FORCE_DEV_KERNARG=1``, are set in ``/etc/environment``, and a new SSH session sees the same values.
   * - ``test_host_inventory``
     - Each node's hardware matches its SKU profile and its peers. The inventory is written as JSON to the run directory.
   * - ``test_host_platform_extras``
     - Large BAR, PCIe AtomicOps, login limits and RDMA modules are in place, and optionally ROCm libraries resolve their dependencies.

A test is skipped, and its Run Deck cells show n/a with the reason, when its section, such as ``kernel_params``, is missing or ``enabled`` is ``false``. A mistyped section name counts as missing. A malformed section, or one set to ``null``, fails only its own test and names the field.

How a result is decided
~~~~~~~~~~~~~~~~~~~~~~~

- **Mismatch**: the node differs from the configured value. ``on_mismatch`` decides whether it fails the node (``fail``) or is recorded as a warning (``warn``).
- **Optional**: a kernel parameter or environment variable in an ``optional`` entry is missing or different. It is always a warning and never fails the node.
- **Error**: the node cannot be read, a privileged command such as ``sudo -n lspci`` was refused, the node is unreachable, or its probe timed out. An error always fails the node.
- **Drift**: the node differs from the other nodes in the cluster, or from the other nodes of its SKU profile when ``host.inventory.sku_profiles`` is set. ``drift`` is ``warn`` (default), ``fail`` or ``off``. A group of one node is not compared. ``test_gpu_idle_state`` and ``test_host_platform_extras`` do not compare nodes.

A warning does not fail a test. The Run Deck cell stays green and shows the first warning.

For every ``host.idle_state``, ``host.kernel_params``, ``host.os_tuning``, ``host.env``, ``host.inventory`` and ``host.platform_extras`` field, see :doc:`/reference/configuration-files/burn-in-diag/platform`. For the report and bundle, see :ref:`pytest-html-report-and-bundle`.

.. _version-compatibility-check:

Version compatibility
=====================

``version_compatibility_check`` compares component versions across the cluster. Drift checks that every node matches a reference node, the head node unless the config names another host. Drift always runs. Compliance checks each node against an approved row in a version matrix, only when ``version_matrix_file`` is set. The expected-values check compares each node with the values in an expected-values file, only when ``expected_values_file`` is set; a blank value in the file is not checked. These results are separate from the host configuration checks above. Run this suite before training or inference.

BMC firmware, host transceiver firmware, and IFoE firmware need passwordless ``sudo`` for ``ipmitool``, ``ethtool``, and ``afmctl``. Without it those components are recorded as denied and the other components are still checked.

A node that CVS cannot connect to fails ``test_check_version_drift`` and is left out of every comparison. The other nodes are still checked. If the drift reference node is the one that cannot be reached, no node can be compared and drift fails for every node. ``test_check_version_matrix`` and ``test_check_expected_values`` also fail the node when they run.

Set up config
-------------

1. Copy the configuration file:

   .. code:: bash

      cvs config copy version_matrix/version_compatibility_check.json --output ~/cvs_workspace/platform/version_compatibility_check.json

2. The shipped file has a default for every field, so it runs without edits and then runs drift only. Set a field to turn on the matrix or expected-values check, or to change another default:

   - ``version_matrix_file`` — path to a version matrix. Leave blank to skip the matrix check. To use it, copy a blank template with ``cvs config copy version_matrix/mi3xx.json --output ~/cvs_workspace/platform/version_matrix.json`` (or ``mi4xx.json``), fill in the entries for your approved stacks, and set this field to that path. A template that is not filled in fails setup. Keys whose names start with ``_`` in the template are examples and are ignored.
   - ``version_matrix_enforce`` — ``"True"`` fails a node that matches no approved or deprecated entry; a match with a deprecated entry passes with a warning. ``"False"`` records the compliance result without failing. Drift always fails.
   - ``version_drift_reference`` — hostname or IP of the node every other node is compared with. It must be one of the nodes in ``node_dict`` in ``cluster.json``, written as it appears there. Leave blank to use the head node. Drift runs on every invocation.
   - ``expected_values_file`` — path to an expected-values file. Leave blank to skip the expected-values check. To use it, copy the template with ``cvs config copy version_matrix/expected_values.json --output ~/cvs_workspace/platform/expected_values.json``, set the values you want enforced, and set this field to that path. A blank value in the file is not checked. A set value must match on every node.

``test_check_version_matrix`` is skipped when ``version_matrix_file`` is blank or the matrix has no rows. ``test_check_expected_values`` is skipped when ``expected_values_file`` is blank or every value in it is blank. Drift still runs. For the matrix and expected-value fields, see :doc:`/reference/configuration-files/burn-in-diag/platform`.

Run tests
---------

.. code:: bash

   cvs list version_compatibility_check

.. code:: text

   Available tests in version_compatibility_check:
     - test_check_version_drift
     - test_check_version_matrix
     - test_check_expected_values

.. code:: bash

   cvs run version_compatibility_check \
     --cluster_file ~/cvs_workspace/cluster.json \
     --config_file ~/cvs_workspace/platform/version_compatibility_check.json \
     --capture=tee-sys -vvv -s

The suite writes a Run Deck. ``test_check_version_matrix`` is skipped when no matrix is set. ``test_check_expected_values`` is skipped when no expected values are set.

Run on managed compute
~~~~~~~~~~~~~~~~~~~~~~

See :doc:`/how-to/run-on-managed-compute`. Launch one task per node. The drift reference is the scheduler's rank 0 host unless ``version_drift_reference`` names another host in the job.
