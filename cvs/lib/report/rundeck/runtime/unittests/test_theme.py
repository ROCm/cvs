'''Tests for the theme shared by Run Decks, viewers, and the consolidated report.'''

import unittest

from cvs.lib.report.rundeck.runtime import theme


class TestTokens(unittest.TestCase):
    def test_dark_tokens_feed_the_page_variables(self):
        css = theme.tokens_css(light=False)
        self.assertIn("--f-canvas: #0A0A0B", css)
        self.assertIn("--panel: var(--f-surface-1)", css)
        self.assertIn("--pass: var(--f-ok)", css)
        self.assertNotIn("data-theme='light'", css)

    def test_light_theme_is_chosen_by_data_theme(self):
        css = theme.tokens_css()
        self.assertIn(":root[data-theme='light']", css)
        self.assertIn("--f-canvas: #FAFAFA", css)


class TestThemeCss(unittest.TestCase):
    def test_deck_theme_has_light_tokens_status_marks_and_print_rules(self):
        css = theme.theme_css("deck")
        self.assertIn(":root[data-theme='light']", css)
        self.assertIn(".status-badge.status-fail::before", css)
        self.assertIn(".cvs-header", css)
        self.assertIn("@media print", css)

    def test_viewer_theme_follows_the_page_theme_and_leaves_deck_components_alone(self):
        css = theme.theme_css("viewer")
        self.assertIn(":root[data-theme='light']", css)
        self.assertIn(".cvs-theme-toggle", css)
        self.assertNotIn(".summary-stat", css)
        self.assertIn(".status-badge.status-fail::before", css)
        self.assertIn(".cvs-header", css)

    def test_viewer_template_gets_the_boot_script_theme_colour_helper_and_header(self):
        page = theme.theme_viewer("<head>__THEME_HEAD__</head><body>__THEME_HEADER__</body>")
        self.assertIn(theme.THEME_BOOT_SCRIPT + "<style>%s</style>" % theme.theme_css("viewer"), page)
        self.assertIn("window.cvsTheme={color:function(name){", page)
        self.assertIn("<body>%s</body>" % theme.header_html("Run Deck viewer", toggle=True), page)
        self.assertNotIn("__THEME_", page)

    def test_deck_stylesheet_ends_with_the_theme(self):
        self.assertTrue(theme.report_css().endswith(theme.theme_css("deck")))


class TestHeader(unittest.TestCase):
    def test_header_has_brand_context_and_the_overview_link_slot(self):
        header = theme.header_html("Run Deck <viewer>")
        self.assertIn("<strong>AMD</strong> Cluster Validation Suite", header)
        self.assertIn('<span class="cvs-context">Run Deck &lt;viewer&gt;</span>', header)
        self.assertIn(theme.OVERVIEW_LINK_MARKER, header)
        self.assertNotIn("cvs-theme-toggle", header)

    def test_toggle_flips_and_stores_the_theme(self):
        header = theme.header_html("Run Deck", toggle=True)
        self.assertIn('class="cvs-theme-toggle"', header)
        handler = header.split('onclick="', 1)[1].split('">', 1)[0]
        self.assertIn("localStorage.setItem('cvs-theme',t)", handler)
        self.assertIn("window.dispatchEvent(new Event('cvs-theme-change'))", handler)
        self.assertNotIn('"', handler)

    def test_boot_script_reads_the_shared_theme_key(self):
        self.assertTrue(theme.THEME_BOOT_SCRIPT.startswith("<script>"))
        self.assertIn("localStorage.getItem('cvs-theme')", theme.THEME_BOOT_SCRIPT)


if __name__ == "__main__":
    unittest.main()
