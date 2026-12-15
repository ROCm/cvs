'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved.

RDMA QoS control-plane validation for AINIC, Thor2 (Broadcom), and Mellanox NICs.
NIC type is auto-detected from loaded kernel modules.
'''

import re

from cvs.lib import globals
from cvs.lib.utils_lib import get_passwordless_sudo_status

log = globals.log


def detect_rdma_vendor(phandle):
    out_dict = phandle.exec('lsmod', print_console=False)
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


def _ainic_pfc_summary(pfc_config):
    parts = [f'{f}={pfc_config[f]}' for f in ('pause_type', 'rx_pause', 'tx_pause') if pfc_config.get(f) is not None]
    if pfc_config.get('pfc_priority_bitmap') is not None:
        parts.append(f'bitmap={pfc_config["pfc_priority_bitmap"]}')
    return ', '.join(parts)


def _ainic_qos_summary(qos_config):
    ct = qos_config.get('classification_type')
    return f'classification={ct}' if ct else ''


def _ainic_dscp_summary(qos_config):
    entries = qos_config.get('dscp_to_priority', [])
    return ', '.join(f'dscp{e["dscp"]}→p{e["priority"]}' for e in entries if 'dscp' in e and 'priority' in e)


def _ainic_dcqcn_summary(dcqcn_config):
    labels = {
        'rate_increase_in_ai_phase': 'ai_rate',
        'rate_increase_in_hai_phase': 'hai_rate',
        'token_bucket_size': 'bucket',
    }
    parts = [
        f'{labels.get(k, k)}={v}'
        for k, v in dcqcn_config.items()
        if not k.startswith('_') and v is not None and k in labels
    ]
    return ', '.join(parts)


def _thor2_ets_summary(qos_config):
    parts = []
    if qos_config.get('tc_bandwidth'):
        parts.append(f'tc_bw={qos_config["tc_bandwidth"]}')
    if qos_config.get('pfc_enabled') is not None:
        parts.append(f'pfc={qos_config["pfc_enabled"]}')
    if qos_config.get('tsa_map'):
        tsa_short = '/'.join(p.split(':')[1] for p in qos_config['tsa_map'].split() if ':' in p)
        parts.append(f'tsa={tsa_short}')
    return ', '.join(parts)


def _thor2_dscp_summary(qos_config):
    parts = []
    if qos_config.get('dscp_roce'):
        parts.append(f'roce={qos_config["dscp_roce"]}')
    if qos_config.get('dscp_cnp'):
        parts.append(f'cnp={qos_config["dscp_cnp"]}')
    return ', '.join(parts)


def _thor2_pri2cos_summary(qos_config):
    parts = []
    if qos_config.get('pri3_tc1'):
        parts.append('pri3→tc1')
    if qos_config.get('pri7_tc2'):
        parts.append('pri7→tc2')
    bidi = qos_config.get('bidi_optimization', '')
    if bidi:
        parts.append(f'bidi={"Enabled" if "Enabled" in bidi else "Disabled"}')
    return ', '.join(parts)


def _thor2_nvm_summary(nvm_config):
    parts = [
        f'{f}={nvm_config[f]}'
        for f in ('support_rdma', 'performance_profile', 'pcie_relaxed_ordering')
        if nvm_config.get(f) is not None
    ]
    return ', '.join(parts)


def check_ainic_rdma_qos(phandle, ainic_config, vendors):
    pfc_config = ainic_config.get('pfc', {})
    qos_config = ainic_config.get('qos', {})
    dcqcn_config = ainic_config.get('dcqcn', {})

    port_dict = phandle.exec('sudo nicctl show port 2>/dev/null || echo', print_console=False)
    qos_dict = phandle.exec('sudo nicctl show qos 2>/dev/null || echo', print_console=False)
    dscp_to_priority_dict = phandle.exec(
        'sudo nicctl show qos dscp-to-priority 2>/dev/null || echo', print_console=False
    )
    dcqcn_cmd = (
        'for dev in $(ibv_devices 2>/dev/null | awk \'/ionic_/{print $1}\'); do '
        'echo "DCQCN_BEGIN:$dev"; '
        'sudo nicctl show dcqcn -r "$dev" -i 1 2>/dev/null; '
        'echo "DCQCN_END:$dev"; '
        'done'
    )
    dcqcn_dict = phandle.exec(dcqcn_cmd, print_console=False)

    result = {}
    for node, vendor in vendors.items():
        if vendor != 'ainic':
            result[node] = {'status': 'SKIPPED', 'vendor': 'ainic', 'errors': [], 'sections': {}}
            continue

        pfc_errors = []
        qos_errors = []
        dscp_errors = []
        dcqcn_errors = []

        # Validate port-level PFC settings: nicctl show port (all ports)
        found_pfc_fields = set()
        pfc_error_set = set()
        for line in (port_dict.get(node, '') or '').splitlines():
            line = line.strip()
            if not line or ':' not in line:
                continue
            key, _, value = line.partition(':')
            key = key.strip().lower().replace(' ', '_').replace('-', '_')
            value = value.strip()
            for field in ('pause_type', 'rx_pause', 'tx_pause'):
                if key == field:
                    found_pfc_fields.add(field)
                    expected = pfc_config.get(field)
                    if expected is None:
                        continue
                    match = value.lower() == str(expected).lower()
                    log.debug(
                        '%s ainic pfc.%s: expected %r got %r -> %s',
                        node,
                        field,
                        expected,
                        value,
                        'PASS' if match else 'FAIL',
                    )
                    if not match:
                        pfc_error_set.add(f'pfc.{field}: expected {expected}, got {value}')
        for field in ('pause_type', 'rx_pause', 'tx_pause'):
            if field not in found_pfc_fields and pfc_config.get(field) is not None:
                pfc_error_set.add(f'pfc.{field}: not found in nicctl show port output')
        pfc_errors = sorted(pfc_error_set)

        # Validate PFC priority bitmap: present in nicctl show qos output
        expected_bitmap = pfc_config.get('pfc_priority_bitmap')
        if expected_bitmap is not None:
            qos_pfc_text = qos_dict.get(node, '') or ''
            match = bool(re.search(r'\b' + re.escape(str(expected_bitmap)) + r'\b', qos_pfc_text, re.I))
            log.debug(
                '%s ainic pfc.pfc_priority_bitmap: expected %r -> %s',
                node,
                expected_bitmap,
                'PASS' if match else 'FAIL',
            )
            if not match:
                pfc_errors.append(f'pfc.pfc_priority_bitmap: expected {expected_bitmap!r} not found in qos output')

        # Validate QoS settings: nicctl show qos (all ports)
        _qos_fields = ('classification_type',)
        found_qos_fields = set()
        qos_error_set = set()
        for line in (qos_dict.get(node, '') or '').splitlines():
            line = line.strip()
            if not line or ':' not in line:
                continue
            key, _, value = line.partition(':')
            key = key.strip().lower().replace(' ', '_').replace('-', '_')
            value = value.strip()
            for field in _qos_fields:
                if key == field:
                    found_qos_fields.add(field)
                    expected = qos_config.get(field)
                    if expected is None:
                        continue
                    match = value.lower() == str(expected).lower()
                    log.debug(
                        '%s ainic qos.%s: expected %r got %r -> %s',
                        node,
                        field,
                        expected,
                        value,
                        'PASS' if match else 'FAIL',
                    )
                    if not match:
                        qos_error_set.add(f'qos.{field}: expected {expected}, got {value}')
        for field in _qos_fields:
            if field not in found_qos_fields and qos_config.get(field) is not None:
                qos_error_set.add(f'qos.{field}: not found in nicctl show qos output')
        qos_errors = sorted(qos_error_set)

        # Validate DSCP-to-priority mappings: nicctl show qos dscp-to-priority
        expected_dscp_mappings = qos_config.get('dscp_to_priority', [])
        dscp_text = dscp_to_priority_dict.get(node, '') or ''
        for entry in expected_dscp_mappings:
            dscp = str(entry.get('dscp', ''))
            priority = str(entry.get('priority', ''))
            match = any(
                re.search(r'\b' + re.escape(dscp) + r'\b', line)
                and re.search(r'\b' + re.escape(priority) + r'\b', line)
                for line in dscp_text.splitlines()
            )
            log.debug(
                '%s ainic qos.dscp_to_priority dscp=%s priority=%s -> %s',
                node,
                dscp,
                priority,
                'PASS' if match else 'FAIL',
            )
            if not match:
                dscp_errors.append(f'dscp_to_priority: dscp {dscp} -> priority {priority} not found in output')

        # Validate DCQCN settings: nicctl show dcqcn
        current_device = None
        device_lines = []
        found_any_dcqcn_device = False
        for line in (dcqcn_dict.get(node, '') or '').splitlines():
            line = line.strip()
            if line.startswith('DCQCN_BEGIN:'):
                current_device = line[len('DCQCN_BEGIN:') :]
                device_lines = []
                found_any_dcqcn_device = True
            elif line.startswith('DCQCN_END:') and current_device:
                found_dcqcn_fields = set()
                for dline in device_lines:
                    if ':' not in dline:
                        continue
                    dkey, _, dval = dline.partition(':')
                    dkey = dkey.strip().lower().replace(' ', '_').replace('-', '_')
                    dval = dval.strip()
                    for field in dcqcn_config:
                        if dkey == field:
                            found_dcqcn_fields.add(field)
                            expected = dcqcn_config[field]
                            if expected is None:
                                continue
                            match = dval.lower() == str(expected).lower()
                            log.debug(
                                '%s ainic %s dcqcn.%s: expected %r got %r -> %s',
                                node,
                                current_device,
                                field,
                                expected,
                                dval,
                                'PASS' if match else 'FAIL',
                            )
                            if not match:
                                dcqcn_errors.append(f'{current_device} dcqcn.{field}: expected {expected}, got {dval}')
                for field, val in dcqcn_config.items():
                    if val is not None and field not in found_dcqcn_fields:
                        dcqcn_errors.append(f'{current_device} dcqcn.{field}: not found in nicctl show dcqcn output')
                current_device = None
                device_lines = []
            elif current_device:
                device_lines.append(line)
        if not found_any_dcqcn_device and any(v is not None for v in dcqcn_config.values()):
            dcqcn_errors.append('dcqcn: no RDMA device found in nicctl show dcqcn output')

        all_errors = pfc_errors + qos_errors + dscp_errors + dcqcn_errors
        status = 'FAIL' if all_errors else 'PASS'
        log.debug('%s ainic rdma_qos overall: %s', node, status)
        result[node] = {
            'status': status,
            'vendor': 'ainic',
            'errors': all_errors,
            'sections': {
                'nic_pfc': {
                    'status': 'FAIL' if pfc_errors else 'PASS',
                    'errors': pfc_errors,
                    'summary': _ainic_pfc_summary(pfc_config),
                },
                'nic_qos': {
                    'status': 'FAIL' if qos_errors else 'PASS',
                    'errors': qos_errors,
                    'summary': _ainic_qos_summary(qos_config),
                },
                'nic_dscp': {
                    'status': 'FAIL' if dscp_errors else 'PASS',
                    'errors': dscp_errors,
                    'summary': _ainic_dscp_summary(qos_config),
                },
                'nic_dcqcn': {
                    'status': 'FAIL' if dcqcn_errors else 'PASS',
                    'errors': dcqcn_errors,
                    'summary': _ainic_dcqcn_summary(dcqcn_config),
                },
            },
        }
    return result


# --- Thor2 helpers: one phandle.exec call per check type ---


def _get_thor2_indices(phandle, configured_indices):
    '''Returns {node: list_of_index_strings}, {node: "NOT_THOR2"}, or {node: "NONE"}.'''
    configured_str = ' '.join(str(i) for i in configured_indices)
    cmd = (
        'if ! lsmod | grep -q "^bnxt_re"; then echo "NOT_THOR2"; exit 0; fi; '
        f'CONFIGURED="{configured_str}"; '
        'if [ -n "$CONFIGURED" ]; then echo "$CONFIGURED"; exit 0; fi; '
        'RDMA_PCIS=""; '
        'for dev in $(ibv_devices 2>/dev/null | awk \'NR>1 && $1 !~ /^-+$/{print $1}\'); do '
        '  pci=$(basename $(readlink /sys/class/infiniband/$dev/device 2>/dev/null) 2>/dev/null); '
        '  [ -n "$pci" ] && RDMA_PCIS="$RDMA_PCIS $pci"; '
        'done; '
        'INDICES=$(sudo niccli --list 2>/dev/null | awk -v rdma="$RDMA_PCIS" \'$1~/^[0-9]+\\)/{idx=substr($1,1,length($1)-1); for(i=1;i<=NF;i++) if($i~/^[0-9a-fA-F]{4}:/ && index(tolower(rdma),tolower($i))>0) print idx}\'); '
        'if [ -z "$INDICES" ]; then echo "NONE"; else echo "$INDICES"; fi'
    )
    out_dict = phandle.exec(cmd, print_console=False)
    result = {}
    for node, output in out_dict.items():
        val = (output or '').strip()
        if 'ABORT:' in val:
            result[node] = 'UNREACHABLE'
        elif val in ('NOT_THOR2', 'NONE', ''):
            result[node] = val or 'NONE'
        else:
            tokens = [tok for tok in val.split() if tok.isdigit()]
            result[node] = tokens if tokens else 'NONE'
    return result


def _get_ets_output(phandle, indices_str):
    '''Run niccli -i <idx> qos --ets --show for each index. Returns {node: raw_output}.'''
    cmd = (
        f'for IDX in {indices_str}; do '
        'echo "NIC_BEGIN:$IDX"; '
        'sudo niccli -i "$IDX" qos --ets --show 2>/dev/null; '
        'echo "NIC_END:$IDX"; '
        'done'
    )
    return phandle.exec(cmd, print_console=False)


def _get_dscp2prio_output(phandle, indices_str):
    '''Run niccli -i <idx> qos --dscp2prio for each index. Returns {node: raw_output}.'''
    cmd = (
        f'for IDX in {indices_str}; do '
        'echo "NIC_BEGIN:$IDX"; '
        'sudo niccli -i "$IDX" qos --dscp2prio 2>/dev/null; '
        'echo "NIC_END:$IDX"; '
        'done'
    )
    return phandle.exec(cmd, print_console=False)


def _get_pri2cos_output(phandle, indices_str):
    '''Run niccli -i <idx> qos --listmap --pri2cos for each index. Returns {node: raw_output}.'''
    cmd = (
        f'for IDX in {indices_str}; do '
        'echo "NIC_BEGIN:$IDX"; '
        'sudo niccli -i "$IDX" qos --listmap --pri2cos 2>/dev/null; '
        'echo "NIC_END:$IDX"; '
        'done'
    )
    return phandle.exec(cmd, print_console=False)


def _get_nvm_output(phandle, indices_str):
    '''Run niccli nvm --getoption for each index. Returns {node: raw_output} with NVM_field:value lines.'''
    cmd = (
        f'for IDX in {indices_str}; do '
        'echo "NIC_BEGIN:$IDX"; '
        'echo "NVM_support_rdma:$(sudo niccli -i $IDX nvm --getoption support_rdma --scope 0 2>/dev/null | awk -F= \'NF>1{gsub(/ /,"",$2);print $2}\')"; '
        'echo "NVM_performance_profile:$(sudo niccli -i $IDX nvm --getoption performance_profile 2>/dev/null | awk -F= \'NF>1{gsub(/ /,"",$2);print $2}\')"; '
        'echo "NVM_pcie_relaxed_ordering:$(sudo niccli -i $IDX nvm --getoption pcie_relaxed_ordering 2>/dev/null | awk -F= \'NF>1{gsub(/ /,"",$2);print $2}\')"; '
        'echo "NVM_enable_sriov:$(sudo niccli -i $IDX nvm --getoption enable_sriov 2>/dev/null | awk -F= \'NF>1{gsub(/ /,"",$2);print $2}\')"; '
        'echo "NIC_END:$IDX"; '
        'done'
    )
    return phandle.exec(cmd, print_console=False)


def _extract_nic_section(output, idx):
    '''Extract lines between NIC_BEGIN:<idx> and NIC_END:<idx>.'''
    lines = []
    in_section = False
    for line in (output or '').splitlines():
        stripped = line.strip()
        if stripped == f'NIC_BEGIN:{idx}':
            in_section = True
        elif stripped == f'NIC_END:{idx}':
            break
        elif in_section:
            lines.append(stripped)
    return lines


def check_thor2_rdma_qos(phandle, thor2_config):
    qos_config = thor2_config.get('qos', {})
    nvm_config = thor2_config.get('nvm', {})
    configured_indices = [int(i) for i in thor2_config.get('nic_indices', [])]

    # Step 1: discover which NIC indices to check on each node
    indices_by_node = _get_thor2_indices(phandle, configured_indices)

    result = {}
    nodes_to_check = []
    for node, indices in indices_by_node.items():
        if indices == 'NOT_THOR2':
            result[node] = {'status': 'SKIPPED', 'vendor': 'thor2', 'errors': [], 'sections': {}}
        elif indices == 'UNREACHABLE':
            err = 'node unreachable via SSH'
            result[node] = {
                'status': 'FAIL',
                'vendor': 'thor2',
                'errors': [err],
                'sections': {
                    f'nic_{s}': {'status': 'FAIL', 'errors': [err], 'summary': ''}
                    for s in ('traffic_class', 'dscp', 'pri2cos', 'nvm')
                },
            }
        elif indices == 'NONE':
            err = 'no backend NIC indices found (check nic_indices config or ibv_devices)'
            result[node] = {
                'status': 'FAIL',
                'vendor': 'thor2',
                'errors': [err],
                'sections': {
                    f'nic_{s}': {'status': 'FAIL', 'errors': [err], 'summary': ''}
                    for s in ('traffic_class', 'dscp', 'pri2cos', 'nvm')
                },
            }
        else:
            nodes_to_check.append(node)

    if not nodes_to_check:
        return result

    # Verify all nodes returned the same NIC indices (homogeneous cluster assumption)
    unique_index_sets = {tuple(indices_by_node[n]) for n in nodes_to_check}
    if len(unique_index_sets) > 1:
        err = f'heterogeneous NIC indices across nodes: {dict((n, indices_by_node[n]) for n in nodes_to_check)}'
        log.error('Thor2 RDMA QoS: %s', err)
        for node in nodes_to_check:
            result[node] = {
                'status': 'FAIL',
                'vendor': 'thor2',
                'errors': [err],
                'sections': {
                    f'nic_{s}': {'status': 'FAIL', 'errors': [err], 'summary': ''}
                    for s in ('traffic_class', 'dscp', 'pri2cos', 'nvm')
                },
            }
        return result

    indices_str = ' '.join(str(i) for i in indices_by_node[nodes_to_check[0]])

    # Steps 2-5: separate SSH call per check type
    ets_dict = _get_ets_output(phandle, indices_str)
    dscp2prio_dict = _get_dscp2prio_output(phandle, indices_str)
    pri2cos_dict = _get_pri2cos_output(phandle, indices_str)
    nvm_dict = _get_nvm_output(phandle, indices_str)

    for node in nodes_to_check:
        section_errors = {'traffic_class': [], 'dscp': [], 'pri2cos': [], 'nvm': []}
        for idx in indices_by_node[node]:
            ets_lines = _extract_nic_section(ets_dict.get(node, ''), idx)
            dscp2prio_lines = _extract_nic_section(dscp2prio_dict.get(node, ''), idx)
            pri2cos_lines = _extract_nic_section(pri2cos_dict.get(node, ''), idx)
            nvm_lines = _extract_nic_section(nvm_dict.get(node, ''), idx)
            _validate_thor2_nic(
                str(idx), ets_lines, dscp2prio_lines, pri2cos_lines, nvm_lines, qos_config, nvm_config, section_errors
            )

        all_errors = [e for errs in section_errors.values() for e in errs]
        status = 'FAIL' if all_errors else 'PASS'
        result[node] = {
            'status': status,
            'vendor': 'thor2',
            'errors': all_errors,
            'sections': {
                'nic_traffic_class': {
                    'status': 'FAIL' if section_errors['traffic_class'] else 'PASS',
                    'errors': section_errors['traffic_class'],
                    'summary': _thor2_ets_summary(qos_config),
                },
                'nic_dscp': {
                    'status': 'FAIL' if section_errors['dscp'] else 'PASS',
                    'errors': section_errors['dscp'],
                    'summary': _thor2_dscp_summary(qos_config),
                },
                'nic_pri2cos': {
                    'status': 'FAIL' if section_errors['pri2cos'] else 'PASS',
                    'errors': section_errors['pri2cos'],
                    'summary': _thor2_pri2cos_summary(qos_config),
                },
                'nic_nvm': {
                    'status': 'FAIL' if section_errors['nvm'] else 'PASS',
                    'errors': section_errors['nvm'],
                    'summary': _thor2_nvm_summary(nvm_config),
                },
            },
        }
    return result


def _validate_thor2_nic(
    nic_idx, ets_lines, dscp2prio_lines, pri2cos_lines, nvm_lines, qos_config, nvm_config, section_errors
):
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
                match = actual == str(expected)
                log.debug(
                    'NIC %s qos.%s: expected %r got %r -> %s',
                    nic_idx,
                    config_key,
                    expected,
                    actual,
                    'PASS' if match else 'FAIL',
                )
                if not match:
                    section_errors['traffic_class'].append(
                        f'NIC {nic_idx} qos.{config_key}: expected {expected!r}, got {actual!r}'
                    )
                break
        else:
            section_errors['traffic_class'].append(f'NIC {nic_idx} qos.{config_key}: not found in --ets --show output')

    pfc_expected = qos_config.get('pfc_enabled')
    if pfc_expected is not None:
        for line in ets_lines:
            if 'PFC enabled' in line and ':' in line:
                actual = line.split(':', 1)[1].strip()
                match = actual == str(pfc_expected)
                log.debug(
                    'NIC %s qos.pfc_enabled: expected %r got %r -> %s',
                    nic_idx,
                    pfc_expected,
                    actual,
                    'PASS' if match else 'FAIL',
                )
                if not match:
                    section_errors['traffic_class'].append(
                        f'NIC {nic_idx} qos.pfc_enabled: expected {pfc_expected!r}, got {actual!r}'
                    )
                break
        else:
            section_errors['traffic_class'].append(f'NIC {nic_idx} qos.pfc_enabled: not found in --ets --show output')

    expected_tlv = qos_config.get('app_tlv', [])
    if expected_tlv:
        app_blocks = []
        current_block = {}
        in_app_tlv = False
        for line in ets_lines:
            if 'APP TLV' in line:
                in_app_tlv = True
                continue
            if not in_app_tlv:
                continue
            if line.startswith('APP#'):
                if current_block:
                    app_blocks.append(current_block)
                current_block = {}
            elif ':' in line:
                key, _, val = line.partition(':')
                key = key.strip().lower().replace(' ', '_')
                val = val.strip()
                if key in ('priority', 'sel', 'dscp', 'udp_or_dccp'):
                    try:
                        current_block[key] = int(val)
                    except ValueError:
                        current_block[key] = val
        if current_block:
            app_blocks.append(current_block)

        for entry in expected_tlv:
            matched = any(
                entry.get('priority') == b.get('priority')
                and entry.get('sel') == b.get('sel')
                and ('dscp' not in entry or entry.get('dscp') == b.get('dscp'))
                and ('udp_or_dccp' not in entry or entry.get('udp_or_dccp') == b.get('udp_or_dccp'))
                for b in app_blocks
            )
            log.debug('NIC %s qos.app_tlv entry %s -> %s', nic_idx, entry, 'PASS' if matched else 'FAIL')
            if not matched:
                section_errors['traffic_class'].append(f'NIC {nic_idx} qos.app_tlv: missing entry {entry}')

    dscp2prio_text = '\n'.join(dscp2prio_lines)
    for config_key in ('dscp_roce', 'dscp_cnp'):
        expected = qos_config.get(config_key)
        if expected is None:
            continue
        match = expected in dscp2prio_text
        log.debug(
            'NIC %s qos.%s: expected %r in dscp2prio -> %s', nic_idx, config_key, expected, 'PASS' if match else 'FAIL'
        )
        if not match:
            section_errors['dscp'].append(
                f'NIC {nic_idx} qos.{config_key}: expected {expected!r} not found in dscp2prio output'
            )

    pri2cos_text = '\n'.join(pri2cos_lines)
    for config_key in ('pri3_tc1', 'pri7_tc2', 'bidi_optimization'):
        expected = qos_config.get(config_key)
        if expected is None:
            continue
        match = expected in pri2cos_text
        log.debug(
            'NIC %s qos.%s: expected %r in pri2cos -> %s', nic_idx, config_key, expected, 'PASS' if match else 'FAIL'
        )
        if not match:
            section_errors['pri2cos'].append(
                f'NIC {nic_idx} qos.{config_key}: expected {expected!r} not found in pri2cos output'
            )

    for nvm_field in ('support_rdma', 'performance_profile', 'pcie_relaxed_ordering', 'enable_sriov'):
        expected = nvm_config.get(nvm_field)
        if expected is None:
            continue
        marker = f'NVM_{nvm_field}:'
        for line in nvm_lines:
            if line.startswith(marker):
                actual = line[len(marker) :].strip()
                match = actual == str(expected)
                log.debug(
                    'NIC %s nvm.%s: expected %r got %r -> %s',
                    nic_idx,
                    nvm_field,
                    expected,
                    actual,
                    'PASS' if match else 'FAIL',
                )
                if not match:
                    section_errors['nvm'].append(
                        f'NIC {nic_idx} nvm.{nvm_field}: expected {expected!r}, got {actual!r}'
                    )
                break
        else:
            section_errors['nvm'].append(f'NIC {nic_idx} nvm.{nvm_field}: not found in nvm output')


def check_mellanox_rdma_qos(phandle, mellanox_config):
    out_dict = phandle.exec('lsmod', print_console=False)
    result = {}
    for node in out_dict:
        result[node] = {'status': 'SKIPPED', 'vendor': 'mellanox', 'errors': []}
    return result


def check_rdma_qos(phandle, rdma_qos_config):
    sudo_status = get_passwordless_sudo_status(phandle)
    nodes_without_sudo = [node for node, ok in sudo_status.items() if not ok]
    no_sudo_results = {
        node: {
            'status': 'FAIL',
            'vendor': 'unknown',
            'errors': ['passwordless sudo required for niccli/nicctl'],
            'sections': {},
        }
        for node in nodes_without_sudo
    }
    if nodes_without_sudo:
        log.warning('RDMA QoS check: passwordless sudo not available on %d node(s)', len(nodes_without_sudo))

    vendors = detect_rdma_vendor(phandle)
    ainic_config = rdma_qos_config.get('ainic', {})
    thor2_config = rdma_qos_config.get('thor2', {})
    mellanox_config = rdma_qos_config.get('mellanox', {})

    ainic_enabled = ainic_config.get('enabled', False)
    thor2_enabled = thor2_config.get('enabled', False)

    has_ainic = any(v == 'ainic' for v in vendors.values())
    has_thor2 = any(v == 'thor2' for v in vendors.values())
    has_mellanox = any(v == 'mellanox' for v in vendors.values())

    if ainic_enabled and not has_ainic:
        log.warning('ainic block is enabled in config but no node has ionic_rdma loaded')
    if thor2_enabled and not has_thor2:
        log.warning('thor2 block is enabled in config but no node has bnxt_re loaded')

    ainic_results = check_ainic_rdma_qos(phandle, ainic_config, vendors) if has_ainic and ainic_enabled else {}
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
            result[node] = {'status': 'SKIPPED', 'vendor': vendor, 'errors': [], 'sections': {}}

    result.update(no_sudo_results)
    return result
