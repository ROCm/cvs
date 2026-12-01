'''Chart.js 4.4.1 and chartjs-plugin-zoom 2.0.1, inlined into report pages so their charts draw offline.

Both are kept unmodified from their npm packages, with their MIT licenses, in ``cvs/third-party/``.
The Chart.js bundle includes @kurkle/color 0.3.2, also MIT.
'''

from pathlib import Path

import cvs

THIRD_PARTY_DIR = Path(cvs.__file__).with_name("third-party")
CHART_JS = THIRD_PARTY_DIR / "chart.js" / "chart.umd.js"
ZOOM_PLUGIN = THIRD_PARTY_DIR / "chartjs-plugin-zoom" / "chartjs-plugin-zoom.min.js"


def chart_scripts(zoom=False):
    '''Inline ``<script>`` elements for Chart.js and, when ``zoom`` is set, its zoom plugin.'''
    paths = (CHART_JS, ZOOM_PLUGIN) if zoom else (CHART_JS,)
    # A literal "</script" in the library would end its inline element early.
    sources = [path.read_text(encoding="utf-8").replace("</script", "<\\/script") for path in paths]
    return "\n".join("<script>%s</script>" % source for source in sources)
