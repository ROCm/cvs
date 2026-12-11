# Detect node facts and fill test suite configs

> **NOTE: `cvs generate detected_config_json` and `cvs generate suite_config_json` are BETA features. Use them at your own risk.** They are complete but not yet tested end to end, and their options, files and output may change in a later CVS release. `cvs generate` hides them unless `CVS_BETA` is set to `1`, `true`, `yes` or `on`. The CVS documentation describes them in "Detect node facts for test suite configs" (`docs/how-to/configure/test-suite-config/detect-cluster-facts.rst`) and explains beta features in "Use beta features" (`docs/how-to/use-beta-features.rst`).

```bash
export CVS_BETA=1
```

Many `<changeme>` fields in a test suite config are facts about your nodes: the OS and kernel, ROCm version, GPU count and firmware, backend NICs, RDMA devices, GID index, and socket interfaces. `cvs generate detected_config_json` reads these facts from one node and writes them to `detected_config_inputs.json`, keyed by the config field each value fills. It only reads; it changes nothing on the node. `cvs generate suite_config_json` then writes the facts, and your own values, into one config.

## Before you begin

- A cluster file for the nodes, as for `cvs run`.
- Passwordless SSH from the machine running `cvs` to the nodes.
- A node you trust to be configured correctly. Pass it as `--golden_node`. Without it, the first node in `node_dict` is used and the output records that no one vouched for it.

## Detect the facts one config needs

Copy the config you will run, then point `--config_file` at it. The template is built from that file alone, so it lists only the facts that config still needs:

```bash
cvs config copy platform/host_config.json --output ~/cvs_workspace/host_config.json
cvs generate detected_config_json \
  --config_file ~/cvs_workspace/host_config.json \
  --template ~/cvs_workspace/host_template.json \
  --cluster_file ~/cvs_workspace/cluster.json \
  --golden_node 192.168.1.11 \
  -o ~/cvs_workspace/host_detected.json
```

`--template` names where the new template is written. The run then reads the node and writes `host_detected.json`. A config with no placeholder left gives an empty template, and the run says so.

## Detect the facts every shipped config needs

Leave out `--config_file`. The template is built from every config CVS ships:

```bash
cvs generate detected_config_json \
  --template ~/cvs_workspace/detected_config_template.json \
  --cluster_file ~/cvs_workspace/cluster.json \
  --golden_node 192.168.1.11 \
  -o ~/cvs_workspace/detected_config_inputs.json
```

CVS also ships a ready-made template, `cvs/input/generate/detected_config_template.json`. Pass its path to `--template` to use it as is.

## Reuse or edit a template

When `--template` names a file that exists, CVS follows it as is and never rewrites it, so you can keep your edits. `--config_file` is then ignored. In a template:

- Replace a key's `<detect>` or `<detect-ambiguous>` with a value to pin it; the value is copied and not read from the node.
- Delete a key to leave its config field for you to fill in.

To write only the template, without reading any node, leave out `--cluster_file`.

## Read the facts on the node itself (`--local`)

On a cluster reachable only through Slurm or SPUR, there is no SSH path to the nodes. `--local` reads the facts on the node the command runs on instead, so it can run as a job step with one task per node. Write the template first, then run the step:

```bash
cvs generate detected_config_json --template /shared/acc/detected_config_template.json
srun --jobid <job-id> --overlap --ntasks-per-node 1 --mpi=none \
  /shared/cvs/.cvs_venv/bin/cvs generate detected_config_json --local \
  --template /shared/acc/detected_config_template.json --output_dir /shared/acc/facts
```

On SPUR, start the step with `spur run` from inside the allocation instead. Every node writes `<output_dir>/<node>.json`, named as the scheduler names the node. `--local` needs an existing template and takes no `--cluster_file` or `--golden_node`. Its `_provenance` says `"source": "local"`; in a job step it also records the scheduler, the job ID and a SHA-256 of the job's node list, and the facts the cluster file gives in SSH mode (`MASTER_ADDR`, `master_addr`) come from the job's first node.

## Read the output

| Entry | Meaning |
|---|---|
| `_provenance` | The node the facts came from, whether it was a `--golden_node`, a checksum of the cluster file, and the time. |
| Field values | The value for the matching field of your config. `cvs generate suite_config_json` writes them in for you; see [Fill a config with the facts](#fill-a-config-with-the-facts). |
| `<ambiguous a\|b>` | The node gave more than one answer, for example two NIC models with the same count. Choose the right one. `<ambiguous no-value-measured>` means it gave none. |
| `_measured_only` | Readings of fields that state a requirement every node must meet, such as the NIC link speed. Check them; they are not meant to be copied from one node. |
| `_unavailable` | Facts that could not be read on this node, such as IFoE versions on GPUs without IFoE. |
| `_read_errors` | Reads that failed, with the error. Fix the cause and rerun, or fill the field yourself. |

A config still holding a placeholder stops `cvs run` and names every field left to fill.

## Fill a config with the facts

`cvs generate suite_config_json` writes the facts into one config, together with any values you give in an override file, and lists every field still left to fill:

```bash
cvs generate suite_config_json \
  --base_json ~/cvs_workspace/host_config.json \
  --detected_config ~/cvs_workspace/host_detected.json \
  --override_config ~/cvs_workspace/host_overrides.json \
  --output ~/cvs_workspace/generated/host_config.json
```

Pass the result to `cvs run` with `--config_file`. The facts only fill fields that still hold a placeholder, and `_measured_only` readings are never written. A value in the override file is applied first and can also replace a value the config already has.

An override file is a JSON object. Keys starting with `_` are comments:

```json
{
  "_comment": "Values for our nodes",
  "backend_nic_count": "8",
  "host.bios_version": "2.0a",
  "host": { "fw_dict": { "PLDM_BUNDLE": "01.26.01.03" } }
}
```

- A key without dots, such as `backend_nic_count`, sets every field with that name. The output lists each field it set. If the name is a block in one place and a value in another, as `model` is in the ATOM configs, the key is refused; use a dotted key instead. Put a `.` in front of a name to set only the top-level field, as in `.model`.
- A dotted key, such as `host.bios_version` or `container.runtime.args.volumes[1]`, sets exactly one field. A nested object means the same as its dotted path. Use one of these forms for a name such as `image` that means different things in different places: `container.image` is an image, while elsewhere in an inference config `image` can be a count.
- `null` deletes the field. A list replaces the whole list. A key that matches no field stops the run, because it is usually a typo.

A placeholder separated from the rest of its value by a space, as in `"eno0 <changeme>"`, is replaced with the whole value. One that touches other text, as in `"<changeme>/bin"` or `"<changeme-models-mount>:/models:ro"`, is replaced in place and the rest is kept.

When the config names a `threshold_json`, the file is copied beside the output as `<output name>_threshold.json` and the new config points at the copy. Keep the shipped file name for `--output`. The ATOM suite reads the GPU type from it.

The exit status is `0` when nothing is left to fill. It is `2` when the config was written but fields remain. Each one is listed with its path. The path is also an override key that sets only that field; a top-level field whose name occurs again deeper in the config is listed with a leading `.`. The status is `1` when nothing was written, for example after a bad key or a missing file. Without `--output` the base config is rewritten in place. CVS refuses this for the shipped configs under `cvs/input`.

| Option | Description |
|---|---|
| `--base_json PATH` | Required. The config to fill, for example a copy of a shipped config. |
| `--detected_config PATH` | The output of `cvs generate detected_config_json`. |
| `--override_config PATH` | Your values. Give this, `--detected_config`, or both. |
| `-o`, `--output PATH` | Where to write the result. Default: rewrite `--base_json`. |

## Options for detected_config_json

| Option | Description |
|---|---|
| `--template PATH` | Required. An existing template is followed; at a path with no file, a new template is written there. `--template` alone means `./detected_config_template.json`. |
| `--config_file PATH` | Build the new template from this config only. Without it, every shipped config is scanned. |
| `--cluster_file PATH` | The nodes and SSH settings. Without it, only the template is written. |
| `--golden_node NODE` | The node to read, as named in `node_dict`. |
| `-o`, `--output PATH` | Output file. Default `./detected_config_inputs.json`. |
| `--local` | Read the node this runs on instead of one over SSH; needs an existing `--template`. |
| `--output_dir DIR` | With `--local`, write `DIR/<node>.json` instead of `-o`. |
| `--verbose` | Log each command sent to the node. |
