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

3. Review the ``host.host_readiness`` block. It has no ``<changeme>`` values. Its ``required`` list is the AMD host readiness list of kernel parameters, so a node missing one of them fails; remove a token your platform does not need, or turn the check off. See :ref:`platform-host-readiness`.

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
    - test_host_kernel_params

Run the platform host check suite:

.. code:: bash

  cvs run host_configs_cvs \
    --cluster_file ~/cvs_workspace/cluster.json \
    --config_file ~/cvs_workspace/platform/host_config.json \
    --capture=tee-sys -vvv -s

To run only the host readiness checks, name them:

.. code:: bash

  cvs run host_configs_cvs \
    test_host_kernel_params \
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
   * - ``test_host_kernel_params``
     - The kernel command line has the required parameters, such as ``iommu=pt``, and none of the forbidden ones.

A test is skipped, and its Run Deck cells show n/a with the reason, when ``host_readiness`` or its section is missing or ``enabled`` is ``false``. A malformed section, or one set to ``null``, fails only its own test and names the field.

How a result is decided
~~~~~~~~~~~~~~~~~~~~~~~

- **Mismatch**: the node differs from the configured value. ``on_mismatch`` decides whether it fails the node (``fail``) or is recorded as a warning (``warn``).
- **Error**: the node cannot be read, is unreachable, or its probe timed out. An error always fails the node.
- **Drift**: the node differs from the other nodes in the cluster. ``drift`` is ``warn`` (default), ``fail`` or ``off``. A cluster of one node is not compared.

A warning does not fail a test. The Run Deck cell stays green and shows the first warning.

For every ``host_readiness`` field, see :doc:`/reference/configuration-files/burn-in-diag/platform`. For the report and bundle, see :ref:`pytest-html-report-and-bundle`.
