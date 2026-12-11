'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.

SKU profile resolution shared by the inventory check and the drift groups of the
kernel parameter, OS tuning and env checks.
'''

from cvs.lib import globals
from cvs.parsers.schemas import HostInventoryConfig, ValidationError, validation_problem_lines

log = globals.log

UNMATCHED_GROUP = 'unmatched'


def resolve_profile(node, product_name, profiles, default_profile):
    '''Pick the profile for a node: ``nodes`` first, then ``dmi_product_name``, then ``default_profile``.

    Return the profile dict, or None when nothing matches.
    '''
    for profile in profiles:
        if node in (profile.get('nodes') or []):
            return profile
    product = str(product_name or '').strip().lower()
    if product:
        for profile in profiles:
            dmi = str(profile.get('dmi_product_name') or '').strip().lower()
            if dmi and dmi == product:
                return profile
    if default_profile:
        for profile in profiles:
            if profile.get('name') == default_profile:
                return profile
    return None


def make_group_resolver(profiles, default_profile):
    '''Return ``group_of(node, product_name)``: the profile name, or ``unmatched`` when no profile fits.

    Return None when there are no profiles, so that all nodes are compared as one group.
    '''
    if not profiles:
        return None

    def group_of(node, product_name):
        profile = resolve_profile(node, product_name, profiles, default_profile)
        return profile['name'] if profile else UNMATCHED_GROUP

    return group_of


def group_resolver_from_config(config_dict):
    '''Build the drift grouping from ``host.inventory``, even when the inventory test is disabled.

    A malformed inventory section is reported by the inventory test itself, so here it
    only means the nodes are compared as one group.
    '''
    raw = (config_dict or {}).get('inventory')
    if not isinstance(raw, dict):
        return None
    try:
        settings = HostInventoryConfig.model_validate(raw)
    except ValidationError as exc:
        log.warning('Drift groups ignore host.inventory: %s', '; '.join(validation_problem_lines(exc)))
        return None
    profiles = [profile.model_dump() for profile in settings.sku_profiles]
    return make_group_resolver(profiles, settings.default_profile)
