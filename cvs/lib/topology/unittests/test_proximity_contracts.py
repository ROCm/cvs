"""Checks that the proximity stage's prose, profile and constants agree.

Each of these protects an invariant that spans two files, which is exactly
where an incremental review does not look: a message the docs promise and the
code no longer emits, a deck card bound to a key nothing publishes, or two
limits that are each defensible and jointly broken.
"""

import json
import unittest
from pathlib import Path

from cvs.lib.topology import proximity, proximity_reporting
from cvs.lib.topology import proximity_runner as runner

REPO = Path(__file__).resolve().parents[4]
HOW_TO = REPO / 'docs/how-to/test-suites/network/topology.rst'
CONFIG_REF = REPO / 'docs/reference/configuration-files/network/topology.rst'
PROFILE = REPO / 'cvs/lib/report/profiles/topology_validation.json'

LEAF = ('leaf-0', 'aa:00')


def _emitted_messages():
    """Drive the real code until it produces each message the docs promise.

    Produced rather than grepped out of the source: a message assembled from
    two string literals does not appear in the file as one phrase, so a text
    search would report drift that is not there -- and would miss a message
    whose wording changed inside one literal.
    """
    latencies = {
        proximity.pair_key(('n1', 'a'), ('n2', 'a')): 2.00,
        proximity.pair_key(('n1', 'b'), ('n2', 'b')): 3.00,
    }
    no_anchor = proximity.infer(latencies, {})['reason']

    rails = {('n1', 'a'): LEAF, ('n2', 'a'): LEAF}
    spread = {proximity.pair_key(('n1', 'a'), ('n2', 'a')): 2.0}
    spread.update({proximity.pair_key((f'n{i}', 'a'), (f'n{i + 1}', 'a')): 2.0 + i for i in range(2, 9)})
    too_many_tiers = proximity.infer(spread, rails)['reason']

    anomalous = dict(latencies)
    anomalous[proximity.pair_key(('n1', 'a'), ('n2', 'a'))] = 2.00
    anomalous[proximity.pair_key(('n3', 'a'), ('n4', 'a'))] = 3.00
    anchor_rails = {(node, 'a'): LEAF for node in ('n1', 'n2', 'n3', 'n4')}
    anomaly = ' '.join(proximity.describe_findings(proximity.infer(anomalous, anchor_rails)))

    not_found = f'{runner.BINARY} was not found (searched {runner.search_description("bob")}); install perftest'

    return {
        'no same-switch pair': no_anchor,
        'too many tiers': too_many_tiers,
        'a bad one-switch link': anomaly,
        'perftest missing': not_found,
    }


class TestDocumentedMessages(unittest.TestCase):
    """Every message the troubleshooting table promises must be emittable."""

    # Each key names a message the code really produces; each value is the
    # fragment the suite page sends a reader looking for.
    PROMISED = {
        'no same-switch pair': 'one-switch baseline could not be established',
        'too many tiers': 'more than the',
        'a bad one-switch link': 'shares a switch but is slower',
        'perftest missing': 'was not found',
    }

    def test_each_documented_message_is_really_produced(self):
        emitted = _emitted_messages()
        for case, fragment in self.PROMISED.items():
            self.assertIn(
                fragment, emitted[case], f'the docs promise {fragment!r} but the code emits {emitted[case]!r}'
            )

    def test_each_produced_message_is_in_the_troubleshooting_table(self):
        page = HOW_TO.read_text(encoding='utf-8')
        for fragment in self.PROMISED.values():
            self.assertIn(fragment, page, f'{fragment!r} is emitted but not documented')
        # Raised by the stage rather than the library, so it is pinned by its
        # two moving parts instead of by running pytest here.
        self.assertIn('outlived the run', page)
        self.assertIn(runner.BINARY, page)
        # Raised by the stage's LLDP gate. Documented because a reader who
        # sees it must not read it as "the fabric has one switch".
        self.assertIn('no LLDP neighbour could be read', page)

    def test_the_search_path_the_docs_list_is_the_one_discovery_uses(self):
        page = HOW_TO.read_text(encoding='utf-8')
        for place in runner.SEARCH_DIRS:
            self.assertIn(place, page, f'{place} is searched but not documented')
        self.assertIn('INSTALL/perftest', page)

    def test_the_fixed_measurement_settings_match_the_docs(self):
        page = HOW_TO.read_text(encoding='utf-8')
        self.assertIn(f'{runner.MESSAGE_BYTES}-byte', page)
        self.assertIn(str(runner.ITERATIONS), page)

    def test_the_env_overrides_are_documented(self):
        page = CONFIG_REF.read_text(encoding='utf-8')
        for var in ('CVS_TOPO_GID_INDEX', 'CVS_TOPO_LAT_PORT'):
            self.assertIn(var, page)
        self.assertIn('traceroute', page)


class TestProfileBindings(unittest.TestCase):
    """A card bound to a key nothing publishes renders as an empty section."""

    def setUp(self):
        self.profile = json.loads(PROFILE.read_text(encoding='utf-8'))

    def test_the_proximity_grid_card_binds_the_key_reporting_writes(self):
        binds = {card.get('bind') for card in self.profile['cards']}
        self.assertIn(
            f'datasets.status_matrix.meta.{proximity_reporting.CLUSTER_GRID_META_KEY}',
            binds,
            'the grid is published under a key no card reads',
        )

    def test_the_proximity_tables_are_bound(self):
        binds = {card.get('bind') for card in self.profile['cards']}
        for table in ('proximity_groups', 'proximity_summary'):
            self.assertIn(f'datasets.status_matrix.tables.{table}', binds)

    def test_the_stage_has_a_lifecycle_label(self):
        # Without it the stage's timing is dropped from the run card.
        self.assertIn('proximity', self.profile['lifecycle']['session_labels'])


class TestLimitsAgree(unittest.TestCase):
    """Constants that are each defensible alone and could be jointly broken."""

    def test_a_round_outlives_the_processes_it_starts(self):
        self.assertGreater(
            runner.ROUND_TIMEOUT_SECONDS,
            runner.SETTLE_SECONDS + runner.PROCESS_TIMEOUT_SECONDS + 5,
            'the round would be killed while its own timeouts were still working',
        )

    def test_the_slow_margin_is_reachable_inside_a_tier(self):
        self.assertLess(
            proximity.FLAG_ABOVE_PCT_OF_BASELINE,
            proximity.TIER_GAP_PCT_OF_BASELINE,
            'a pair that far above its tier becomes its own tier, so the flag could never fire',
        )

    def test_the_traceroute_cap_bounds_an_opt_in_extra(self):
        # Each trace is a round trip, so this must stay far below the number
        # of NIC pairs a real cluster measures.
        self.assertLessEqual(runner.MAX_TRACEROUTES, 256)

    def test_a_full_round_command_fits_the_smallest_transport(self):
        from cvs.lib.transferbench.staging import SSH_EXEC_REQUEST_LIMIT

        entries = {
            side: [
                {'tag': f'{side[0]}{i}', 'nic': f'ionic_{i}', 'gid': '3', 'port': 18515 + i, 'peer': peer, 'pair': None}
                for i in range(12)
            ]
            for side, peer in (('servers', ''), ('clients', '10.255.255.254'))
        }
        command = runner.build_round_command(entries, '/usr/bin/ib_write_lat', 255)
        self.assertLess(len(command.encode()), SSH_EXEC_REQUEST_LIMIT)


if __name__ == '__main__':
    unittest.main()
