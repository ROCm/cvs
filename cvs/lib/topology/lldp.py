"""Collect and normalise LLDP neighbours reported by lldpd."""

import json
import re

from cvs.lib import globals

log = globals.log
LLDPCLI_MISSING = 'CVS_LLDPCLI_MISSING'
LLDPD_HINT = (
    'lldpd is a cluster prerequisite that CVS does not install; install it and run systemctl enable --now lldpd'
)


class LldpError(ValueError):
    """lldpcli output could not be read as neighbour JSON."""


def build_lldpcli_cmd(sudo_prefix):
    """Return a shell snippet that prints neighbour JSON or a missing marker."""
    return (
        'lldpcli_bin="$(command -v lldpcli 2>/dev/null || '
        '{ [ -x /usr/sbin/lldpcli ] && echo /usr/sbin/lldpcli; })"; '
        f'if [ -n "$lldpcli_bin" ]; then {sudo_prefix}"$lldpcli_bin" show neighbors -f json 2>&1; '
        f'else echo {LLDPCLI_MISSING}; fi'
    )


def parse_lldpcli_json(text):
    """Decode the first JSON object in lldpcli output."""
    text = str(text or '')
    for match in re.finditer(r'\{', text):
        try:
            value, _ = json.JSONDecoder().raw_decode(text[match.start() :])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    first = next((line.strip() for line in text.splitlines() if line.strip()), 'empty output')
    raise LldpError(f'lldpcli printed no neighbour JSON: {first}')


def _value(value):
    return str(value.get('value', '') if isinstance(value, dict) else value or '')


def normalize_neighbors(raw):
    """Map netdevs to chassis, port, and management address records."""
    if not isinstance(raw, dict):
        return {}
    lldp = raw.get('lldp') or {}
    if isinstance(lldp, list):
        lldp = next((item for item in lldp if isinstance(item, dict)), {})
    if not isinstance(lldp, dict):
        return {}
    interfaces = lldp.get('interface') or []
    if isinstance(interfaces, dict):
        interfaces = [interfaces]
    result = {}
    for item in interfaces:
        if not isinstance(item, dict):
            continue
        for name, body in item.items():
            if name in result:
                log.warning('%s has more than one LLDP neighbour; using the first', name)
                continue
            if not isinstance(body, dict):
                continue
            chassis = body.get('chassis') or {}
            port = body.get('port') or {}
            if not isinstance(chassis, dict) or not isinstance(port, dict):
                continue
            if 'id' in chassis:
                sysname, info = '', chassis
            else:
                sysname, info = next(((key, val) for key, val in chassis.items() if isinstance(val, dict)), ('', {}))
            if not info or not (sysname or _value(info.get('id'))) or not _value(port.get('id')):
                continue
            mgmt = info.get('mgmt-ip', '')
            if isinstance(mgmt, list):
                mgmt = mgmt[0] if mgmt else ''
            result[name] = {
                'chassis_id': _value(info.get('id')).lower(),
                'sysname': sysname,
                'port_id': _value(port.get('id')),
                'port_descr': str(port.get('descr') or ''),
                'mgmt_ip': str(mgmt or ''),
            }
    return result


def get_lldp_dict(handle):
    """Return raw lldpcli JSON per node for the legacy health monitor."""
    found = handle.exec('which lldpcli')
    if any(not re.search('lldpcli', output) for output in found.values()):
        log.warning('Cannot get LLDP Dict as lldpcli is missing')
        return {}
    log.info('Get LLDP dict')
    return {node: json.loads(output) for node, output in handle.exec('sudo lldpcli show neighbors -f json').items()}
