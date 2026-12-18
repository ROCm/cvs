.. meta::
  :description: CVS (Cluster Validation Suite) is a collection of test suites that validate AMD ROCm clusters, from single-node burn-in to distributed training and inference.
  :keywords: CVS, ROCm, AMD, cluster validation, GPU, AMD Instinct, test suites, burn-in, inference, training, RCCL, InfiniBand

*************************************************
ROCm Cluster Validation Suite (CVS) documentation
*************************************************

CVS is a collection of test suites that validate AMD ROCm clusters end to end, from single-node burn-in health tests to cluster-wide distributed training and inference.
CVS runs over SSH from a head node, or on managed compute with no SSH between nodes for orchestrator-based suites. Slurm and SPUR are supported; see :doc:`Run on managed compute <how-to/run-on-managed-compute>`.
Rack-scale systems are supported as a beta feature; see :doc:`Use beta features <how-to/use-beta-features>`.

The component public repository is located at `https://github.com/ROCm/cvs <https://github.com/ROCm/cvs>`_.

.. grid:: 2
  :gutter: 3

  .. grid-item-card:: Install

    * :doc:`Quickstart </install/quickstart>`
    * :doc:`Install CVS </install/install>`
    * :doc:`Upgrade CVS </install/upgrade>`
    * :doc:`Uninstall or downgrade CVS </install/uninstall>`

  .. grid-item-card:: How to

    * :doc:`Find suites and configs <how-to/find-suites-and-configs>`
    * :doc:`Configure the cluster file <how-to/configure/cluster-config>`
    * :doc:`Configure test configuration files <how-to/configure/test-suite-config/index>`
    * :doc:`Run test suites <how-to/test-suites/index>`
    * :doc:`Run on managed compute <how-to/run-on-managed-compute>`
    * :doc:`Run cluster commands <how-to/execute-cluster-commands>`
    * :doc:`Copy files to cluster nodes <how-to/copy-to-cluster>`
    * :doc:`Use beta features <how-to/use-beta-features>`
    * :doc:`Monitor cluster health <how-to/monitor/index>`

  .. grid-item-card:: Reference

    * :doc:`Scalability and performance <reference/cvs-at-scale>`
    * :doc:`CVS cluster file <reference/cluster/cluster-file>`
    * :doc:`Run with containers <how-to/run-with-containers>`
    * :doc:`Passwordless SSH <reference/cluster/passwordless-ssh>`
    * :doc:`Configuration files <reference/configuration-files/index>`
    * :doc:`Command-line interface reference <reference/cli/cvs-run>`

To contribute to the documentation, refer to
`Contributing to ROCm <https://rocm.docs.amd.com/en/latest/contribute/contributing.html>`_.

You can find licensing information on the :doc:`License <license>` page.
