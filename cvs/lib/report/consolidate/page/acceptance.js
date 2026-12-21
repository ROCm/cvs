var cvsAcceptance = (function () {
  'use strict';

  var h = cvsPage.h, add = cvsPage.add, clear = cvsPage.clear, mark = cvsPage.mark, link = cvsPage.link, safeHref = cvsPage.safeHref;
  var REQUIREMENT_STATUS = {
    passed: ['pass', 'Passed'], failed: ['fail', 'Failed'], skipped: ['unknown', 'Skipped'],
    not_run: ['na', 'Not run'], disabled: ['na', 'Not enabled']
  };
  var TEST_STATUS = { passed: ['pass', 'Passed'], failed: ['fail', 'Failed'], error: ['fail', 'Error'], skipped: ['unknown', 'Skipped'] };
  var FILTERS = [['all', 'All'], ['failed', 'Failed'], ['passed', 'Passed'], ['skipped', 'Skipped'], ['not_run', 'Not run'], ['disabled', 'Not enabled']];

  function statusMark(table, value) {
    var entry = table[value];
    return entry ? mark(entry[0], entry[1]) : mark('unknown', value || 'Unknown');
  }
  function dash(value) { return value === null || value === undefined || value === '' ? '\u2014' : value; }
  function testTotal(c) { return c.passed + c.failed + c.error + c.skipped; }
  function testSummary(c) {
    var total = testTotal(c);
    if (!total) return '\u2014';
    return c.passed + ' / ' + total + (c.skipped ? ' (' + c.skipped + ' skipped)' : '');
  }
  function suiteLink(name, url) {
    var href = safeHref(url);
    return href ? h('a', { href: href }, name) : name || '\u2014';
  }
  function fact(label, value) {
    return h('div', null, h('dt', null, label), h('dd', null, dash(value)));
  }
  function card(label, value, tone) {
    return h('div', { class: 'acc-card' + (tone ? ' acc-card-' + tone : '') }, h('span', { class: 'eyebrow' }, label), h('strong', { class: 'mono' }, value));
  }

  function verdictBlock(a, onJump) {
    var chips = a.failedIds.map(function (id) {
      return h('button', { class: 'acc-chip', type: 'button', onclick: function () { onJump(id); } }, id);
    });
    var guide = [a.guide.title, a.guide.version].filter(Boolean).join(' \u00b7 ');
    return h('div', { class: 'acc-verdict' },
      h('span', { class: 'eyebrow' }, 'Acceptance compliance'),
      h('h2', null, h('span', { class: 'headline-glyph acc-glyph-' + (a.gate ? 'pass' : 'fail'), 'aria-hidden': 'true' }), a.verdict),
      a.readiness ? h('p', null, a.readiness) : null,
      guide ? h('p', { class: 'muted' }, guide) : null,
      a.interrupted ? h('p', { class: 'acc-interrupted' }, 'This run was interrupted, so the results are partial.') : null,
      chips.length ? h('div', { class: 'acc-chips', 'aria-label': 'Failed requirements' }, chips) : null);
  }
  function cards(a) {
    var c = a.counts;
    var list = [card('Passed', c.passed, 'pass'), card('Failed', c.failed, c.failed ? 'fail' : ''), card('Not enabled', c.disabled)];
    if (c.skipped) list.push(card('Skipped', c.skipped));
    if (c.notRun) list.push(card('Not run', c.notRun));
    list.push(card('Readiness', c.readinessPct === null ? '\u2014' : c.readinessPct + '%'));
    return h('div', { class: 'acc-cards' }, list);
  }

  function testList(req) {
    var skipReason = {};
    req.skips.forEach(function (s) { skipReason[s.test] = s.text; });
    return h('ul', { class: 'acc-tests' }, req.tests.map(function (t) {
      return h('li', null, statusMark(TEST_STATUS, t.status), h('span', { class: 'mono' }, t.name),
        skipReason[t.name] ? h('span', { class: 'muted' }, skipReason[t.name]) : null);
    }));
  }
  function detailRow(req, columns) {
    var facts = [
      fact('Kind', req.kind), fact('Pass criterion', req.criterion), fact('Minimum run time', req.minRunTime),
      h('div', null, h('dt', null, 'Test suite'), h('dd', null, suiteLink(req.suite, req.suiteUrl))),
      fact('Run time', req.runTimeS === null ? '' : req.runTimeS + ' s'), fact('Bundle', req.bundle)
    ];
    var cell = h('td', { colspan: columns },
      h('dl', { class: 'acc-facts' }, facts),
      req.reason ? h('p', { class: 'acc-reason' }, h('strong', null, 'Reason '), req.reason) : null,
      req.tests.length ? h('div', null, h('span', { class: 'eyebrow' }, 'Tests'), testList(req)) : null,
      req.failures.length ? h('div', null, h('span', { class: 'eyebrow' }, 'Failure messages'),
        req.failures.map(function (f) { return h('pre', { class: 'acc-message' }, f.test ? f.test + ': ' + f.text : f.text); })) : null);
    return h('tr', { class: 'acc-detail' }, cell);
  }

  function requirementsTable(a, refs, state, update) {
    var head = ['Requirement', 'Category', 'Title', 'Test suite', 'Tests', 'Status'];
    var body = h('tbody');
    refs.body = body;
    refs.toggles = {};
    function render() {
      clear(body);
      var query = state.query.toLowerCase();
      var shown = a.requirements.filter(function (r) {
        if (state.filter !== 'all' && r.status !== state.filter) return false;
        return !query || [r.id, r.title, r.category, r.suite, r.reason].join(' ').toLowerCase().indexOf(query) >= 0;
      });
      shown.forEach(function (r) {
        var open = !!state.open[r.id];
        var toggle = h('button', {
          class: 'acc-toggle mono', type: 'button', 'aria-expanded': open ? 'true' : 'false',
          onclick: function () { state.open[r.id] = !state.open[r.id]; render(); refs.toggles[r.id].focus(); }
        }, h('span', { class: 'acc-caret', 'aria-hidden': 'true' }, '\u25B8'), r.id);
        refs.toggles[r.id] = toggle;
        add(body, h('tr', { class: 'acc-row acc-row-' + r.status },
          h('td', null, toggle), h('td', { class: 'acc-text' }, r.category), h('td', { class: 'acc-text acc-title' }, r.title),
          h('td', null, suiteLink(r.suite, r.suiteUrl)), h('td', null, r.status === 'disabled' ? '\u2014' : testSummary(r.counts)),
          h('td', null, statusMark(REQUIREMENT_STATUS, r.status))));
        if (open) add(body, detailRow(r, head.length));
      });
      if (!shown.length) add(body, h('tr', null, h('td', { colspan: head.length, class: 'empty-state' }, 'No requirement matches.')));
      clear(refs.count);
      add(refs.count, shown.length + ' of ' + a.requirements.length);
      Object.keys(refs.filters).forEach(function (key) { refs.filters[key].setAttribute('aria-pressed', state.filter === key ? 'true' : 'false'); });
    }
    update.render = render;
    return h('div', { class: 'acc-scroll table-scroll' },
      h('table', { class: 'acc-table' }, h('thead', null, h('tr', null, head.map(function (x) { return h('th', null, x); }))), body));
  }
  function toolbar(a, refs, state, update) {
    var counts = { all: a.requirements.length };
    a.requirements.forEach(function (r) { counts[r.status] = (counts[r.status] || 0) + 1; });
    refs.filters = {};
    var buttons = FILTERS.filter(function (f) { return f[0] === 'all' || counts[f[0]] || ['failed', 'passed', 'disabled'].indexOf(f[0]) >= 0; })
      .map(function (f) {
        var button = h('button', {
          class: 'acc-filter', type: 'button', 'aria-pressed': 'false',
          onclick: function () { state.filter = f[0]; update.render(); }
        }, f[1] + ' ', h('span', { class: 'mono' }, counts[f[0]] || 0));
        refs.filters[f[0]] = button;
        return button;
      });
    refs.count = h('span', { class: 'inventory-count mono' });
    var search = h('input', { type: 'search', placeholder: 'Search requirements', 'aria-label': 'Search requirements' });
    search.addEventListener('input', function () { state.query = search.value; update.render(); });
    return h('div', { class: 'acc-toolbar' },
      h('div', { class: 'acc-filters', role: 'group', 'aria-label': 'Filter requirements by status' }, buttons),
      h('label', { class: 'search-field' }, h('span', { 'aria-hidden': 'true' }, '\u2315'), search), refs.count);
  }

  function suitesTable(a) {
    if (!a.suites.length) return null;
    var head = ['Suite', 'Run status', 'Tests', 'Requirements', 'Bundle'];
    return h('div', { class: 'acc-block' },
      h('h3', null, 'Suite coverage'),
      h('div', { class: 'table-scroll' }, h('table', { class: 'acc-table' },
        h('thead', null, h('tr', null, head.map(function (x) { return h('th', null, x); }))),
        h('tbody', null, a.suites.map(function (s) {
          var reqs = Object.keys(REQUIREMENT_STATUS).filter(function (k) { return s.requirements[k]; })
            .map(function (k) { return s.requirements[k] + ' ' + REQUIREMENT_STATUS[k][1].toLowerCase(); }).join(', ');
          return h('tr', null, h('td', null, suiteLink(s.suite, s.suiteUrl)), h('td', null, statusMark(REQUIREMENT_STATUS, s.status)),
            h('td', null, testSummary(s.tests)), h('td', { class: 'acc-text' }, dash(reqs)), h('td', null, dash(s.bundle)));
        })))));
  }

  function simpleTable(head, rows) {
    return h('div', { class: 'table-scroll' }, h('table', { class: 'acc-table' },
      h('thead', null, h('tr', null, head.map(function (x) { return h('th', null, x); }))),
      h('tbody', null, rows.map(function (r) { return h('tr', null, r.map(function (c) { return h('td', { class: 'acc-text' }, dash(c)); })); }))));
  }
  function deviations(a) {
    var d = a.deviations, run = a.run;
    var runFacts = [
      fact('Started', run.startedAt), fact('Finished', run.finishedAt), fact('Duration', run.duration), fact('CVS version', run.cvsVersion),
      fact('Nodes', run.nodes.join(', ')), fact('Manifest', run.manifest), fact('Manifest SHA-256', run.manifestSha256),
      fact('Configs from', run.configSource ? run.configSource + (run.configVerified ? ' (verified)' : '') : '')
    ];
    return h('details', { class: 'acc-block acc-more' },
      h('summary', null, 'Deviations and run details'),
      h('div', { class: 'acc-more-body' },
        h('section', null, h('h3', null, 'Skipped tests', h('span', { class: 'inventory-count mono' }, d.skippedTests.length)),
          d.skippedTests.length
            ? simpleTable(['Suite', 'Test', 'Requirement', 'Reason'], d.skippedTests.map(function (s) { return [s.suite, s.test, s.requirement, s.reason]; }))
            : h('p', { class: 'muted' }, 'None.')),
        h('section', null, h('h3', null, 'Overrides', h('span', { class: 'inventory-count mono' }, d.overrides.length)),
          d.overrides.length
            ? simpleTable(['Kind', 'Suite', 'Detail'], d.overrides.map(function (o) { return [o.kind, o.suite, o.detail]; }))
            : h('p', { class: 'muted' }, 'None.')),
        d.pending.length ? h('section', null, h('h3', null, 'Values AMD has not supplied yet', h('span', { class: 'inventory-count mono' }, d.pending.length)),
          h('ul', { class: 'acc-pending mono' }, d.pending.map(function (p) { return h('li', null, p); }))) : null,
        h('section', null, h('h3', null, 'Run'), h('dl', { class: 'acc-facts' }, runFacts))));
  }

  function section(a) {
    var refs = {}, state = { filter: 'all', query: '', open: {}, mode: 'official', hidden: false }, update = {};
    // refs.search is set below, once toolbar() has built the input; jump only runs from click handlers, after that.
    function jump(id) {
      state.filter = 'all'; state.query = ''; state.open[id] = true;
      refs.search.value = '';
      update.render();
      var toggle = refs.toggles[id];
      if (toggle) { toggle.scrollIntoView({ block: 'center' }); toggle.focus(); }
    }
    var table = requirementsTable(a, refs, state, update);
    var tools = toolbar(a, refs, state, update);
    refs.search = tools.querySelector('input');
    update.render();

    var modeBadge = h('span', { class: 'acc-mode-badge mono' });
    var modeBtn = h('button', { class: 'acc-action-btn', type: 'button' }, 'Switch Official / Customer');
    var hideBtn = h('button', { class: 'acc-action-btn', type: 'button', 'aria-expanded': 'true' }, 'Hide Acceptance');
    var modeTitle = h('span', { class: 'acc-mode-title' });
    var body = h('div', { class: 'acc-body' },
      a.preview ? h('p', { class: 'acc-preview' }, h('strong', null, 'Preview. '), 'This section shows the output of cvs accept, a preview feature. Its format may change.') : null,
      verdictBlock(a, jump), cards(a),
      h('div', { class: 'acc-block' }, h('h3', null, 'Requirements'), tools, table),
      suitesTable(a), deviations(a),
      h('div', { class: 'acc-links' }, link(a.links.summaryUrl, 'Acceptance summary (JSON)'), link(a.links.manifestUrl, 'Manifest that ran')));

    function syncControls() {
      var isOfficial = state.mode === 'official';
      modeBadge.textContent = isOfficial ? 'OFFICIAL ACCEPTANCE' : 'CUSTOMER ACCEPTANCE';
      modeBadge.className = 'acc-mode-badge mono ' + (isOfficial ? 'acc-mode-official' : 'acc-mode-customer');
      modeTitle.textContent = isOfficial ? 'Official Acceptance Verdict' : 'Customer Acceptance Verdict';
      body.style.display = state.hidden ? 'none' : '';
      hideBtn.textContent = state.hidden ? 'Show Acceptance' : 'Hide Acceptance';
      hideBtn.setAttribute('aria-expanded', state.hidden ? 'false' : 'true');
    }
    modeBtn.addEventListener('click', function () {
      state.mode = state.mode === 'official' ? 'customer' : 'official';
      syncControls();
    });
    hideBtn.addEventListener('click', function () {
      state.hidden = !state.hidden;
      syncControls();
    });
    syncControls();

    var headerBar = h('div', { class: 'acc-controls-bar' },
      h('div', { class: 'acc-controls-left' }, modeBadge, modeTitle),
      h('div', { class: 'acc-controls-actions' }, modeBtn, hideBtn));

    return h('section', { class: 'panel acceptance', 'aria-label': 'Acceptance compliance' },
      headerBar, body);
  }

  return { section: section };
}());
