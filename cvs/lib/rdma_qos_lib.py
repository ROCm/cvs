'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved.

RDMA QoS control-plane validation for AINIC, Thor2 (Broadcom), and Mellanox NICs.
NIC type is auto-detected from loaded kernel modules.
'''

from cvs.lib import globals

log = globals.log


def detect_rdma_vendor(phandle):
    out_dict = phandle.exec('lsmod')
    result = {}
    for node, output in out_dict.items():
        if 'ionic_rdma' in (output or ''):
            result[node] = 'ainic'
        elif 'bnxt_re' in (output or ''):
            result[node] = 'thor2'
        elif 'mlx5_core' in (output or ''):
            result[node] = 'mellanox'
        else:
            result[node] = 'unknown'
    return result


def _parse_nicctl_port(output):
    ports = {}
    current_port = None
    for line in (output or '').splitlines():
        line = line.strip()
        if line.startswith('Port') and ':' in line:
            current_port = line.split(':')[0].strip()
            ports[current_port] = {}
        elif current_port and ':' in line:
            key, _, value = line.partition(':')
            ports[current_port][key.strip().lower().replace(' ', '_')] = value.strip()
    return ports


def _parse_nicctl_qos(output):
    parsed = {}
    for line in (output or '').splitlines():
        line = line.strip()
        if ':' in line:
            key, _, value = line.partition(':')
            parsed[key.strip().lower().replace(' ', '_')] = value.strip()
    return parsed


def check_ainic_rdma_qos(phandle, ainic_config):
    pfc_config = ainic_config.get('pfc', {})
    qos_config = ainic_config.get('qos', {})
    dcqcn_config = ainic_config.get('dcqcn', {})

    lsmod_dict = phandle.exec('lsmod')

    port_cmd = 'sudo nicctl show port 2>/dev/null || echo'
    qos_cmd = 'sudo nicctl show qos 2>/dev/null || echo'
    dcqcn_cmd = (
        'for dev in $(ibv_devices 2>/dev/null | awk \'/ionic_/{print $1}\'); do '
        'echo "DCQCN_BEGIN:$dev"; '
        'sudo nicctl show dcqcn -r "$dev" -i 1 2>/dev/null; '
        'echo "DCQCN_END:$dev"; '
        'done'
    )

    port_dict = phandle.exec(port_cmd)
    qos_dict = phandle.exec(qos_cmd)
    dcqcn_dict = phandle.exec(dcqcn_cmd)

    result = {}
    for node, lsmod_output in lsmod_dict.items():
        if 'ionic_rdma' not in (lsmod_output or ''):
            result[node] = {'status': 'SKIPPED', 'vendor': 'ainic', 'errors': []}
            continue

        errors = []

        for line in (port_dict.get(node, '') or '').splitlines():
            line = line.strip()
            if not line or ':' not in line:
                continue
            key, _, value = line.partition(':')
            key = key.strip().lower().replace(' ', '_').replace('-', '_')
            value = value.strip()
            for field in ('pause_type', 'rx_pause', 'tx_pause'):
                if key == field:
                    expected = pfc_config.get(field)
                    if expected is not None and value.lower() != str(expected).lower():
                        errors.append(f'pfc.{field}: expected {expected}, got {value}')

        for line in (qos_dict.get(node, '') or '').splitlines():
            line = line.strip()
            if not line or ':' not in line:
                continue
            key, _, value = line.partition(':')
            key = key.strip().lower().replace(' ', '_').replace('-', '_')
            value = value.strip()
            for field in (
                'cts_dscp',
                'cts_prio',
                'data_dscp',
                'data_prio',
                'default_prio',
                'cnp_dscp',
                'cnp_prio',
                'classification_type',
            ):
                expected = qos_config.get(field)
                if expected is not None and key == field and value != str(expected):
                    errors.append(f'qos.{field}: expected {expected}, got {value}')

        current_device = None
        device_lines = []
        for line in (dcqcn_dict.get(node, '') or '').splitlines():
            line = line.strip()
            if line.startswith('DCQCN_BEGIN:'):
                current_device = line[len('DCQCN_BEGIN:') :]
                device_lines = []
            elif line.startswith('DCQCN_END:') and current_device:
                for dline in device_lines:
                    if ':' not in dline:
                        continue
                    dkey, _, dval = dline.partition(':')
                    dkey = dkey.strip().lower().replace(' ', '_').replace('-', '_')
                    dval = dval.strip()
                    for field in dcqcn_config:
                        if dkey == field:
                            expected = dcqcn_config[field]
                            if expected is not None and dval != str(expected):
                                errors.append(f'{current_device} dcqcn.{field}: expected {expected}, got {dval}')
                current_device = None
                device_lines = []
            elif current_device:
                device_lines.append(line)

        status = 'FAIL' if errors else 'PASS'
        result[node] = {'status': status, 'vendor': 'ainic', 'errors': errors}
    return result


def check_thor2_rdma_qos(phandle, thor2_config):
    qos_config = thor2_config.get('qos', {})
    nvm_config = thor2_config.get('nvm', {})
    configured_indices = thor2_config.get('nic_indices', [])

    sriov_check = 'true' if nvm_config.get('enable_sriov') is not None else 'false'
    configured_str = ' '.join(str(i) for i in configured_indices)

    # One shell script per node:
    # - Checks bnxt_re is loaded
    # - Gets backend NIC indices: uses configured list or auto-detects via ibv_devices+sysfs
    # - For each index runs: qos --ets --show, qos --dscp2prio, qos --listmap --pri2cos, NVM options
    batch_cmd = (
        'if ! lsmod | grep -q "^bnxt_re"; then echo "VENDOR:NOT_THOR2"; exit 0; fi; '
        f'CONFIGURED="{configured_str}"; '
        'if [ -n "$CONFIGURED" ]; then '
        '  INDICES="$CONFIGURED"; '
        'else '
        '  RDMA_PCIS=""; '
        '  for dev in $(ibv_devices 2>/dev/null | awk \'NR>1{print $1}\'); do '
        '    pci=$(basename $(readlink /sys/class/infiniband/$dev/device 2>/dev/null) 2>/dev/null); '
        '    [ -n "$pci" ] && RDMA_PCIS="$RDMA_PCIS $pci"; '
        '  done; '
        '  INDICES=$(sudo niccli --list 2>/dev/null | awk -v rdma="$RDMA_PCIS" \'$1~/^[0-9]+\\)/{idx=substr($1,1,length($1)-1); for(i=1;i<=NF;i++) if($i~/^[0-9a-fA-F]{4}:/ && index(tolower(rdma),tolower($i))>0) print idx}\'); '
        'fi; '
        'if [ -z "$INDICES" ]; then echo "INDICES:NONE"; exit 0; fi; '
        'for IDX in $INDICES; do '
        '  echo "NIC_BEGIN:$IDX"; '
        '  sudo niccli -i "$IDX" qos --ets --show 2>/dev/null; '
        '  echo "DSCP2PRIO_BEGIN"; '
        '  sudo niccli -i "$IDX" qos --dscp2prio 2>/dev/null; '
        '  echo "DSCP2PRIO_END"; '
        '  echo "PRI2COS_BEGIN"; '
        '  sudo niccli -i "$IDX" qos --listmap --pri2cos 2>/dev/null; '
        '  echo "PRI2COS_END"; '
        '  echo "NVM_support_rdma:$(sudo niccli -i $IDX nvm --getoption support_rdma --scope 0 2>/dev/null | awk -F= \'{gsub(/ /,"",$2);print $2}\')"; '
        '  echo "NVM_performance_profile:$(sudo niccli -i $IDX nvm --getoption performance_profile 2>/dev/null | awk -F= \'{gsub(/ /,"",$2);print $2}\')"; '
        '  echo "NVM_pcie_relaxed_ordering:$(sudo niccli -i $IDX nvm --getoption pcie_relaxed_ordering 2>/dev/null | awk -F= \'{gsub(/ /,"",$2);print $2}\')"; '
        f'  if [ "{sriov_check}" = "true" ]; then '
        '    echo "NVM_enable_sriov:$(sudo niccli -i $IDX nvm --getoption enable_sriov 2>/dev/null | awk -F= \'{gsub(/ /,"",$2);print $2}\')"; '
        '  fi; '
        '  echo "NIC_END:$IDX"; '
        'done'
    )

    out_dict = phandle.exec(batch_cmd)
    result = {}

    for node, output in out_dict.items():
        lines = (output or '').splitlines()
        first = lines[0].strip() if lines else ''
        if first == 'VENDOR:NOT_THOR2':
            result[node] = {'status': 'SKIPPED', 'vendor': 'thor2', 'errors': []}
            continue
        if first == 'INDICES:NONE':
            result[node] = {
                'status': 'FAIL',
                'vendor': 'thor2',
                'errors': ['no backend NIC indices found (check nic_indices config or ibv_devices)'],
            }
            continue

        errors = []
        in_nic = False
        current_nic = None
        section = 'ets'
        ets_lines = []
        dscp2prio_lines = []
        pri2cos_lines = []
        nvm_lines = []

        for line in lines:
            stripped = line.strip()
            if stripped.startswith('NIC_BEGIN:'):
                current_nic = stripped[len('NIC_BEGIN:') :]
                section = 'ets'
                ets_lines = []
                dscp2prio_lines = []
                pri2cos_lines = []
                nvm_lines = []
                in_nic = True
            elif stripped.startswith('NIC_END:') and in_nic:
                _validate_thor2_nic(
                    current_nic, ets_lines, dscp2prio_lines, pri2cos_lines, nvm_lines, qos_config, nvm_config, errors
                )
                in_nic = False
                current_nic = None
            elif in_nic:
                if stripped == 'DSCP2PRIO_BEGIN':
                    section = 'dscp2prio'
                elif stripped == 'DSCP2PRIO_END':
                    section = 'ets'
                elif stripped == 'PRI2COS_BEGIN':
                    section = 'pri2cos'
                elif stripped == 'PRI2COS_END':
                    section = 'ets'
                elif stripped.startswith('NVM_'):
                    nvm_lines.append(stripped)
                elif section == 'ets':
                    ets_lines.append(stripped)
                elif section == 'dscp2prio':
                    dscp2prio_lines.append(stripped)
                elif section == 'pri2cos':
                    pri2cos_lines.append(stripped)

        status = 'FAIL' if errors else 'PASS'
        result[node] = {'status': status, 'vendor': 'thor2', 'errors': errors}
    return result


def _validate_thor2_nic(nic_idx, ets_lines, dscp2prio_lines, pri2cos_lines, nvm_lines, qos_config, nvm_config, errors):
    # Validate ETS fields from qos --ets --show
    for field, config_key in (
        ('PRIO_MAP', 'prio_map'),
        ('TC Bandwidth', 'tc_bandwidth'),
        ('TSA_MAP', 'tsa_map'),
        ('TC Rate Limit', 'tc_rate_limit'),
    ):
        expected = qos_config.get(config_key)
        if expected is None:
            continue
        for line in ets_lines:
            if field in line and ':' in line:
                actual = line.split(':', 1)[1].strip()
                if actual != str(expected):
                    errors.append(f'NIC {nic_idx} qos.{config_key}: expected {expected!r}, got {actual!r}')
                break

    pfc_expected = qos_config.get('pfc_enabled')
    if pfc_expected is not None:
        for line in ets_lines:
            if 'PFC enabled' in line and ':' in line:
                actual = line.split(':', 1)[1].strip()
                if actual != str(pfc_expected):
                    errors.append(f'NIC {nic_idx} qos.pfc_enabled: expected {pfc_expected!r}, got {actual!r}')
                break

    expected_tlv = qos_config.get('app_tlv', [])
    if expected_tlv:
        tlv_lines = []
        in_app = False
        for line in ets_lines:
            if 'APP TLV' in line:
                in_app = True
                continue
            if in_app:
                if line:
                    tlv_lines.append(line)
                else:
                    in_app = False
        for entry in expected_tlv:
            prio = str(entry.get('priority', ''))
            sel = str(entry.get('sel', ''))
            if not any(prio in s and sel in s for s in tlv_lines):
                errors.append(f'NIC {nic_idx} qos.app_tlv: missing entry {entry}')

    # Validate DSCP-to-priority mappings from qos --dscp2prio
    dscp2prio_text = '\n'.join(dscp2prio_lines)
    for config_key in ('dscp_roce', 'dscp_cnp'):
        expected = qos_config.get(config_key)
        if expected is not None and expected not in dscp2prio_text:
            errors.append(f'NIC {nic_idx} qos.{config_key}: expected {expected!r} not found in dscp2prio output')

    # Validate priority-to-TC mappings and optimizations from qos --listmap --pri2cos
    pri2cos_text = '\n'.join(pri2cos_lines)
    for config_key in ('pri3_tc1', 'pri7_tc2', 'bidi_optimization'):
        expected = qos_config.get(config_key)
        if expected is not None and expected not in pri2cos_text:
            errors.append(f'NIC {nic_idx} qos.{config_key}: expected {expected!r} not found in pri2cos output')

    # Validate NVM options
    for nvm_field in ('support_rdma', 'performance_profile', 'pcie_relaxed_ordering', 'enable_sriov'):
        expected = nvm_config.get(nvm_field)
        if expected is None:
            continue
        marker = f'NVM_{nvm_field}:'
        for line in nvm_lines:
            if line.startswith(marker):
                actual = line[len(marker) :].strip()
                if actual != str(expected):
                    errors.append(f'NIC {nic_idx} nvm.{nvm_field}: expected {expected!r}, got {actual!r}')
                break


def check_mellanox_rdma_qos(phandle, mellanox_config):
    out_dict = phandle.exec('lsmod')
    result = {}
    for node in out_dict:
        result[node] = {'status': 'SKIPPED', 'vendor': 'mellanox', 'errors': []}
    return result


def check_rdma_qos(phandle, rdma_qos_config):
    vendors = detect_rdma_vendor(phandle)
    ainic_config = rdma_qos_config.get('ainic', {})
    thor2_config = rdma_qos_config.get('thor2', {})
    mellanox_config = rdma_qos_config.get('mellanox', {})

    ainic_enabled = ainic_config.get('enabled', False)
    thor2_enabled = thor2_config.get('enabled', False)

    has_ainic = any(v == 'ainic' for v in vendors.values())
    has_thor2 = any(v == 'thor2' for v in vendors.values())
    has_mellanox = any(v == 'mellanox' for v in vendors.values())

    ainic_results = check_ainic_rdma_qos(phandle, ainic_config) if has_ainic and ainic_enabled else {}
    thor2_results = check_thor2_rdma_qos(phandle, thor2_config) if has_thor2 and thor2_enabled else {}
    mellanox_results = check_mellanox_rdma_qos(phandle, mellanox_config) if has_mellanox else {}

    result = {}
    for node, vendor in vendors.items():
        if vendor == 'ainic' and node in ainic_results:
            result[node] = ainic_results[node]
        elif vendor == 'thor2' and node in thor2_results:
            result[node] = thor2_results[node]
        elif vendor == 'mellanox' and node in mellanox_results:
            result[node] = mellanox_results[node]
        else:
            result[node] = {'status': 'SKIPPED', 'vendor': vendor, 'errors': []}
    return result
