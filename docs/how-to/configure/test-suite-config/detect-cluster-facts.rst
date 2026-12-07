.. meta::
  :description: Read the host and hardware facts that CVS config placeholders need from one node with cvs generate detected_config_json.
  :keywords: CVS, ROCm, detected_config_json, cvs generate, placeholders, changeme, config_file, AMD Instinct, GPU, cluster facts

*******************************************************
Detect node facts for test suite configs
*******************************************************

Many ``<changeme>`` fields in a test suite config are facts about your nodes: the OS and kernel, ROCm version, GPU count and firmware, backend NICs, RDMA devices, GID index, and socket interfaces. ``cvs generate detected_config_json`` reads these facts from one node and writes them to ``detected_config_inputs.json``, keyed by the config field each value fills. It only reads; it changes nothing on the node.

Before you begin
================

- A cluster file for the nodes. See :doc:`/how-to/configure/cluster-config`.
- Passwordless SSH from the machine running ``cvs`` to the nodes.
- A node you trust to be configured correctly. Pass it as ``--golden_node``. Without it, the first node in ``node_dict`` is used and the output records that no one vouched for it.

Detect the facts one config needs
=================================

Copy the config you will run, then point ``--config_file`` at it. The template is built from that file alone, so it lists only the facts that config still needs:

.. code:: bash

  cvs config copy platform/host_config.json --output ~/cvs_workspace/host_config.json
  cvs generate detected_config_json \
    --config_file ~/cvs_workspace/host_config.json \
    --template ~/cvs_workspace/host_template.json \
    --cluster_file ~/cvs_workspace/cluster.json \
    --golden_node 192.168.1.11 \
    -o ~/cvs_workspace/host_detected.json

``--template`` names where the new template is written. The run then reads the node and writes ``host_detected.json``. A config with no placeholder left gives an empty template, and the run says so.

Detect the facts every shipped config needs
===========================================

Leave out ``--config_file``. The template is built from every config CVS ships:

.. code:: bash

  cvs generate detected_config_json \
    --template ~/cvs_workspace/detected_config_template.json \
    --cluster_file ~/cvs_workspace/cluster.json \
    --golden_node 192.168.1.11 \
    -o ~/cvs_workspace/detected_config_inputs.json

CVS also ships a ready-made template, ``cvs/input/generate/detected_config_template.json``. Pass its path to ``--template`` to use it as is.

Reuse or edit a template
========================

When ``--template`` names a file that exists, CVS follows it as is and never rewrites it, so you can keep your edits. ``--config_file`` is then ignored. In a template:

- Replace a key's ``<detect>`` or ``<detect-ambiguous>`` with a value to pin it; the value is copied and not read from the node.
- Delete a key to leave its config field for you to fill in.

To write only the template, without reading any node, leave out ``--cluster_file``.

Read the output
===============

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Entry
     - Meaning
   * - ``_provenance``
     - The node the facts came from, whether it was a ``--golden_node``, a checksum of the cluster file, and the time.
   * - Field values
     - Copy each value into the matching field of your config.
   * - ``<ambiguous a|b>``
     - The node gave more than one answer, for example two NIC models with the same count. Choose the right one. ``<ambiguous no-value-measured>`` means it gave none.
   * - ``_measured_only``
     - Readings of fields that state a requirement every node must meet, such as the NIC link speed. Check them; they are not meant to be copied from one node.
   * - ``_unavailable``
     - Facts that could not be read on this node, such as IFoE versions on GPUs without IFoE.
   * - ``_read_errors``
     - Reads that failed, with the error. Fix the cause and rerun, or fill the field yourself.

A config still holding a placeholder stops ``cvs run`` and names every field left to fill.

Options
=======

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Option
     - Description
   * - ``--template PATH``
     - Required. An existing template is followed; at a path with no file, a new template is written there. ``--template`` alone means ``./detected_config_template.json``.
   * - ``--config_file PATH``
     - Build the new template from this config only. Without it, every shipped config is scanned.
   * - ``--cluster_file PATH``
     - The nodes and SSH settings. Without it, only the template is written.
   * - ``--golden_node NODE``
     - The node to read, as named in ``node_dict``.
   * - ``-o``, ``--output PATH``
     - Output file. Default ``./detected_config_inputs.json``.
   * - ``--verbose``
     - Log each command sent to the node.

Next steps
==========

- :doc:`/how-to/configure/test-suite-config/index` — edit the rest of the config.
- :doc:`/how-to/test-suites/index` — run the test suite.
