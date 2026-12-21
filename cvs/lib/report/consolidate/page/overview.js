(function () {
  'use strict';

  var data;
  try {
    data = JSON.parse(document.getElementById('report-data').textContent);
  } catch (err) {
    var failure = document.createElement('p');
    failure.textContent = 'The embedded report data could not be read. Check the report folder for the raw results.';
    document.getElementById('app').appendChild(failure);
    return;
  }
  var summary = data.summary;
  var details = data.details;
  var suites = summary.suites;
  var areas = data.areas;
  var STATUS_ORDER = cvsPage.STATUS_ORDER;
  var STATUS_LABEL = cvsPage.STATUS_LABEL;
  var h = cvsPage.h, add = cvsPage.add, clear = cvsPage.clear, mark = cvsPage.mark, link = cvsPage.link;
  var VERDICT = {
    needs_attention: ['Needs attention', 'At least one suite failed.'],
    incomplete_data: ['Incomplete data', 'Nothing failed, but a report is missing, unreadable, or partial.'],
    evaluation_incomplete: ['Evaluation incomplete', 'Nothing failed, but at least one suite was never judged pass or fail.'],
    all_passed: ['All suites passed', 'Every included suite passed.']
  };
  var REC_MARK = { failed_suite: 'fail', unavailable: 'unknown', record_only: 'record', not_evaluated: 'na', all_passed: 'pass' };
  var REC_ROWS = 5;
  var FAILURE_ROWS = 3;
  var state = { area: 'all', status: 'all', query: '', sort: 'area', desc: false, recsOpen: {} };
  var refs = {};
  var byId = {};
  var manifestById = {};
  suites.forEach(function (s) { byId[s.id] = s; });
  ((summary.manifest || {}).suites || []).forEach(function (m) { manifestById[m.id] = m; });

  function suiteCounts(list) {
    var c = { fail: 0, pass: 0, record: 0, na: 0, unknown: 0 };
    list.forEach(function (s) { c[s.status] += 1; });
    return c;
  }
  function bar(counts) {
    var total = STATUS_ORDER.reduce(function (n, k) { return n + (counts[k] || 0); }, 0);
    var label = STATUS_ORDER.filter(function (k) { return counts[k]; })
      .map(function (k) { return counts[k] + ' ' + STATUS_LABEL[k]; }).join(', ') || 'No outcomes';
    var el = h('div', { class: 'outcome-bar', role: 'img', 'aria-label': label });
    STATUS_ORDER.forEach(function (k) {
      if (!counts[k]) return;
      var seg = h('span', { class: 'segment segment-' + k });
      seg.style.width = (counts[k] / total * 100) + '%';
      el.appendChild(seg);
    });
    return el;
  }
  function areaIndex(area) { var i = areas.indexOf(area); return i < 0 ? areas.length : i; }
  function areaCaption(counts, total) {
    if (!total) return 'No suites';
    if (counts.fail) return counts.fail + ' of ' + total + ' suites failed';
    if (counts.unknown) return 'Report data is incomplete';
    if (counts.record === total) return 'Recorded without pass/fail gates';
    if (counts.na === total) return 'No pass/fail verdict';
    return 'No failed suites';
  }

  function intro() {
    return h('div', { class: 'page-intro' },
      h('div', null, h('div', { class: 'eyebrow' }, 'CVS / Consolidated report'), h('h1', null, 'Cluster Validation')),
      h('div', { class: 'snapshot-time' }, h('span', { class: 'eyebrow' }, 'Runs from'), h('span', { class: 'mono' }, summary.generated)));
  }

  function acceptancePanel() {
    return data.acceptance && typeof cvsAcceptance !== 'undefined' ? cvsAcceptance.section(data.acceptance) : null;
  }

  function summaryPanel() {
    var counts = suiteCounts(suites);
    var verdict = VERDICT[summary.verdict] || [summary.verdict, ''];
    var runs = suites.reduce(function (n, s) { return n + 1 + s.history.length; }, 0);
    var facts = [suites.length + ' suites'].concat(runs !== suites.length ? [runs + ' runs'] : [], ['collection-wide verdict']);
    refs.statusButtons = {};
    var buttons = STATUS_ORDER.filter(function (k) { return k !== 'unknown' || counts.unknown; }).map(function (k) {
      var button = h('button', {
        class: 'status-filter status-filter-' + k, type: 'button', 'aria-pressed': 'false',
        onclick: function () { state.status = state.status === k ? 'all' : k; update(); }
      }, h('strong', { class: 'mono' }, counts[k]), mark(k), h('span', { class: 'status-filter-check', 'aria-hidden': 'true' }));
      refs.statusButtons[k] = button;
      return button;
    });
    return h('section', { class: 'health-summary panel', 'aria-label': 'Collection assessment' },
      h('div', { class: 'health-verdict' },
        h('span', { class: 'eyebrow' }, 'Collection assessment'),
        h('h2', { title: verdict[1] }, h('span', { class: 'headline-glyph verdict-' + summary.verdict, 'aria-hidden': 'true' }), verdict[0]),
        h('p', null, facts.join(' \u00b7 '))),
      h('div', { class: 'health-outcomes' },
        h('p', null, 'Select a status to filter suites'),
        h('div', { class: 'status-filters', role: 'group', 'aria-label': 'Filter suites by status' }, buttons)));
  }

  function recMark(value) {
    return h('span', { class: 'status status-' + value + ' rec-mark', 'aria-hidden': 'true' }, h('span', { class: 'status-glyph' }));
  }
  function hostRec(r) {
    var names = r.failed_in, detail = h('div', { class: 'rec-detail' }, names.slice(0, 3).join(', '));
    if (names.length > 3) {
      var more = h('button', { class: 'rec-more', type: 'button' }, '+' + (names.length - 3) + ' more');
      more.addEventListener('click', function () { clear(detail); add(detail, names.join(', ')); });
      add(detail, [' ', more]);
    }
    return h('li', null,
      h('div', { class: 'rec-line' }, recMark('fail'), h('span', { class: 'rec-name mono' }, r.host),
        h('span', { class: 'rec-meta' }, 'failed in ' + names.length + ' of ' + r.reported_by.length + ' suites')),
      detail);
  }
  function suiteRec(r) {
    var suite = r.suite ? byId[r.suite] : null;
    return h('li', { title: r.message },
      h('div', { class: 'rec-line' }, recMark(REC_MARK[r.kind] || 'unknown'), suite
        ? h('button', { class: 'link-button rec-name', type: 'button', onclick: function () { openDrawer(suite); } }, suite.name)
        : h('span', { class: 'rec-name' }, r.message)),
      suite ? h('div', { class: 'rec-detail' }, r.detail) : null);
  }
  function recGroup(key, label, items, render) {
    var list = h('ul', { class: 'rec-list' });
    var toggle = items.length > REC_ROWS ? h('button', { class: 'text-button', type: 'button' }) : null;
    function fill() {
      clear(list);
      (state.recsOpen[key] ? items : items.slice(0, REC_ROWS)).forEach(function (item) { list.appendChild(render(item)); });
      if (toggle) { clear(toggle); add(toggle, state.recsOpen[key] ? 'Show fewer' : 'Show all ' + items.length); }
    }
    if (toggle) toggle.addEventListener('click', function () { state.recsOpen[key] = !state.recsOpen[key]; fill(); });
    fill();
    return h('section', { class: 'rec-group', 'aria-label': label },
      h('div', { class: 'rec-group-head' }, h('span', { class: 'eyebrow' }, label), h('span', { class: 'rec-count mono' }, items.length)),
      list, toggle);
  }
  function recommendationsPanel() {
    var recs = summary.recommendations || [];
    var hosts = recs.filter(function (r) { return r.kind === 'repeat_host'; });
    var failed = recs.filter(function (r) { return r.kind === 'failed_suite'; });
    var review = recs.filter(function (r) { return ['unavailable', 'record_only', 'not_evaluated'].indexOf(r.kind) >= 0; });
    var passed = recs.filter(function (r) { return r.kind === 'all_passed'; })[0];
    var count = hosts.length + failed.length + review.length;
    var caption = passed ? 'No action' : count + (count === 1 ? ' item' : ' items');
    var body = passed
      ? h('p', { class: 'rec-all-passed' }, recMark('pass'), passed.message)
      : h('div', { class: 'recs-grid' },
        hosts.length ? recGroup('hosts', 'Hosts failing in 2+ suites', hosts, hostRec) : null,
        failed.length ? recGroup('failed', 'Failed suites', failed, suiteRec) : null,
        review.length ? recGroup('review', 'Needs review', review, suiteRec) : null);
    return h('details', { class: 'panel recs' },
      h('summary', null,
        h('span', { class: 'recs-title', id: 'recs-title' }, 'Recommendations'),
        h('span', { class: 'inventory-count' }, caption)),
      h('div', { class: 'recs-body' },
        h('p', { class: 'recs-note' }, 'Facts from each Run Deck. No thresholds are added.'),
        body));
  }

  function warningsNote() {
    var warnings = summary.warnings || [];
    if (!warnings.length) return null;
    return h('details', { class: 'collection-note' },
      h('summary', null, warnings.length + (warnings.length === 1 ? ' warning' : ' warnings') + ' while reading runs'),
      h('ul', null, warnings.map(function (w) { return h('li', null, h('span', { class: 'mono' }, w.code), ' ', w.message); })));
  }

  function workspace() {
    refs.areaButtons = {};
    var groups = [{ id: 'all', name: 'All suites' }].concat(
      areas.filter(function (a) { return suites.some(function (s) { return s.category === a; }); })
        .map(function (a) { return { id: a, name: a }; }));
    var nav = h('nav', { class: 'assessment-nav', 'aria-label': 'Areas' }, groups.map(function (g) {
      var list = g.id === 'all' ? suites : suites.filter(function (s) { return s.category === g.id; });
      var counts = suiteCounts(list);
      var button = h('button', {
        class: 'area-option', type: 'button', 'aria-pressed': 'false',
        onclick: function () { state.area = g.id; update(); }
      },
        h('span', { class: 'area-option-heading' }, h('strong', null, g.name), h('span', { class: 'mono' }, list.length)),
        h('span', { class: 'area-option-caption' }, areaCaption(counts, list.length)),
        bar(counts));
      refs.areaButtons[g.id] = button;
      return button;
    }));
    var legend = h('div', { class: 'assessment-legend' },
      STATUS_ORDER.filter(function (k) { return suites.some(function (s) { return s.status === k; }); }).map(function (k) { return mark(k); }));
    var areaPanel = h('aside', { class: 'assessment-panel panel', 'aria-labelledby': 'areas-title' },
      h('div', { class: 'assessment-heading' }, h('h2', { id: 'areas-title' }, 'Assessment by area'), h('p', null, 'Select an area to explore')),
      nav, legend);

    refs.title = h('h2', { id: 'suites-title' });
    refs.count = h('span', { class: 'inventory-count mono', role: 'status', 'aria-live': 'polite' });
    refs.search = h('input', {
      type: 'search', 'aria-label': 'Search suites', placeholder: 'Find a suite\u2026',
      oninput: function (e) { state.query = e.target.value; update(); }
    });
    refs.select = h('select', { 'aria-label': 'Filter by status', onchange: function (e) { state.status = e.target.value; update(); } },
      h('option', { value: 'all' }, 'All outcomes'),
      STATUS_ORDER.map(function (k) { return h('option', { value: k }, STATUS_LABEL[k]); }));
    refs.reset = h('button', {
      class: 'reset', type: 'button',
      onclick: function () { state.area = 'all'; state.status = 'all'; state.query = ''; refs.search.value = ''; update(); }
    }, 'Reset');
    refs.tbody = h('tbody');
    refs.headButtons = {};
    var columns = [['name', 'Suite'], ['status', 'Verdict'], ['area', 'Area'], ['fail', 'Failed'], ['pass', 'Passed'], [null, 'Result unit']];
    var thead = h('thead', null, h('tr', null, columns.map(function (c) {
      if (!c[0]) return h('th', { scope: 'col' }, c[1]);
      var button = h('button', {
        type: 'button',
        onclick: function () {
          if (state.sort === c[0]) state.desc = !state.desc;
          else { state.sort = c[0]; state.desc = false; }
          update();
        }
      }, c[1], h('span', { 'aria-hidden': 'true' }));
      refs.headButtons[c[0]] = button;
      return h('th', { scope: 'col' }, button);
    })));
    refs.empty = h('div', { class: 'empty-state', hidden: true }, 'No suites match these filters.');
    var suitesPanel = h('section', { class: 'comparison-panel panel', 'aria-labelledby': 'suites-title' },
      h('div', { class: 'comparison-controls' },
        h('div', { class: 'comparison-heading' }, refs.title, refs.count),
        h('div', { class: 'comparison-toolbar' },
          h('label', { class: 'search-field' }, h('span', { 'aria-hidden': 'true' }, '\u2315'), refs.search),
          refs.select, refs.reset)),
      h('div', { class: 'comparison-scroll', tabindex: '0', role: 'region', 'aria-label': 'Suites' },
        h('table', { class: 'comparison-table' }, thead, refs.tbody), refs.empty),
      h('div', { class: 'comparison-note' },
        'Counts use each suite\u2019s result unit. A suite\u2019s verdict is the overall status its Run Deck reports.'));
    return h('div', { class: 'health-workspace' }, areaPanel, suitesPanel);
  }

  function visibleSuites() {
    var query = state.query.trim().toLowerCase();
    var list = suites.filter(function (s) {
      return (state.area === 'all' || s.category === state.area) &&
        (state.status === 'all' || s.status === state.status) &&
        (!query || (s.name + ' ' + s.category + ' ' + s.id).toLowerCase().indexOf(query) >= 0);
    });
    var dir = state.desc ? -1 : 1;
    list.sort(function (a, b) {
      var c = 0;
      if (state.sort === 'name') c = a.name.localeCompare(b.name);
      else if (state.sort === 'status') c = STATUS_ORDER.indexOf(a.status) - STATUS_ORDER.indexOf(b.status);
      else if (state.sort === 'area') c = areaIndex(a.category) - areaIndex(b.category);
      else if (state.sort === 'fail') c = a.counts.fail - b.counts.fail;
      else if (state.sort === 'pass') c = a.counts.pass - b.counts.pass;
      return dir * c || a.name.localeCompare(b.name);
    });
    return list;
  }

  function row(s) {
    var runs = 1 + s.history.length;
    return h('tr', null,
      h('th', { scope: 'row' },
        h('button', { type: 'button', onclick: function () { openDrawer(s); }, 'aria-label': s.name + ': ' + STATUS_LABEL[s.status] + '. Open details.' },
          h('span', { class: 'suite-name' }, s.name, runs > 1 ? h('span', { class: 'runs-badge mono' }, runs + ' runs') : null),
          h('span', { class: 'row-arrow', 'aria-hidden': 'true' }, '\u2197'))),
      h('td', null, mark(s.status)),
      h('td', { class: 'table-category' }, s.category),
      h('td', { class: s.counts.fail ? 'table-fail' : null }, s.counts.fail),
      h('td', null, s.counts.pass),
      h('td', { class: 'table-unit' }, s.unit + (s.partial ? ' \u00b7 partial' : '')));
  }

  function update() {
    Object.keys(refs.statusButtons).forEach(function (k) {
      var on = state.status === k;
      refs.statusButtons[k].setAttribute('aria-pressed', on ? 'true' : 'false');
      refs.statusButtons[k].querySelector('.status-filter-check').textContent = on ? '\u2713' : '';
    });
    Object.keys(refs.areaButtons).forEach(function (k) {
      refs.areaButtons[k].setAttribute('aria-pressed', state.area === k ? 'true' : 'false');
    });
    refs.select.value = state.status;
    var list = visibleSuites();
    refs.title.textContent = state.area === 'all' ? 'All suites' : state.area;
    refs.count.textContent = list.length + ' of ' + suites.length + ' suites';
    refs.reset.disabled = state.area === 'all' && state.status === 'all' && !state.query;
    Object.keys(refs.headButtons).forEach(function (k) {
      var button = refs.headButtons[k];
      var active = state.sort === k;
      button.parentNode.setAttribute('aria-sort', active ? (state.desc ? 'descending' : 'ascending') : 'none');
      button.lastChild.textContent = active ? (state.desc ? '\u2193' : '\u2191') : '\u2195';
    });
    clear(refs.tbody);
    list.forEach(function (s) { refs.tbody.appendChild(row(s)); });
    refs.empty.hidden = list.length > 0;
  }

  function footer() {
    return h('footer', { class: 'report-footer' },
      h('span', null, 'Built by cvs consolidate-report. summary.json in this folder has the same results.'),
      h('span', { class: 'mono' }, 'CVS ' + data.cvs_version + ' \u00b7 schema_version ' + summary.schema_version + ' \u00b7 built ' + data.built));
  }

  function evidenceItem(e) {
    var metrics = (e.metrics || []).filter(function (m) { return m.status === 'fail'; });
    if (!metrics.length) metrics = (e.metrics || []).slice(0, 4);
    return h('div', { class: 'evidence' },
      h('div', { class: 'evidence-title' }, mark(e.status), h('strong', null, e.subject), h('span', { class: 'check-name' }, e.check)),
      e.message ? h('p', null, e.message) : null,
      metrics.length ? h('div', { class: 'table-scroll' }, h('table', null,
        h('thead', null, h('tr', null, h('th', null, 'Metric'), h('th', null, 'Actual'), h('th', null, 'Target'), h('th', null, 'Unit'))),
        h('tbody', null, metrics.map(function (m) {
          return h('tr', null, h('td', null, m.name), h('td', { class: m.status === 'fail' ? 'table-fail' : null }, m.actual), h('td', null, m.target), h('td', null, m.unit));
        })))) : null);
  }
  function evidenceSection(d) {
    var evidence = d.evidence || [];
    if (!evidence.length) return null;
    var list = h('div', { class: 'evidence-list' });
    evidence.slice(0, FAILURE_ROWS).forEach(function (e) { list.appendChild(evidenceItem(e)); });
    var more = null;
    if (evidence.length > FAILURE_ROWS) {
      more = h('button', { class: 'text-button', type: 'button' }, 'View all ' + evidence.length + ' failures');
      more.addEventListener('click', function () {
        evidence.slice(FAILURE_ROWS).forEach(function (e) { list.appendChild(evidenceItem(e)); });
        more.remove();
      });
    }
    return h('section', { class: 'detail-section' }, h('h3', null, 'Failures to inspect', h('span', null, evidence.length)), list, more);
  }
  function matrixSection(d) {
    var m = d.matrix;
    if (!m || !m.nodes.length || !m.groups.length) return null;
    return h('section', { class: 'detail-section' },
      h('h3', null, 'Node / check outcomes', h('span', null, m.nodes.length + ' \u00d7 ' + m.groups.length)),
      h('div', { class: 'table-scroll' }, h('table', { class: 'grid-table' },
        h('thead', null, h('tr', null, h('th', null, 'Node'), m.groups.map(function (g) { return h('th', null, g.replace(/_/g, ' ')); }))),
        h('tbody', null, m.nodes.map(function (n) {
          return h('tr', null, h('td', null, n), m.groups.map(function (g) {
            var v = (m.grid[n] || {})[g] || 'unknown';
            return h('td', { class: 'cell-' + v }, mark(v));
          }));
        })))));
  }
  function tableSection(d) {
    var t = d.table;
    if (!t || !t.rows.length) return null;
    var rows = t.rows.slice(0, 25);
    return h('section', { class: 'detail-section' },
      h('h3', null, 'Recorded rows', h('span', null, t.rows.length)),
      h('div', { class: 'table-scroll' }, h('table', null,
        h('thead', null, h('tr', null, t.headers.map(function (x) { return h('th', null, x); }))),
        h('tbody', null, rows.map(function (r) { return h('tr', null, r.map(function (c) { return h('td', null, c == null ? '' : c); })); })))),
      t.rows.length > rows.length ? h('p', { class: 'muted' }, 'Showing ' + rows.length + ' of ' + t.rows.length + ' rows. The Run Deck has all of them.') : null);
  }
  function historySection(s) {
    if (!s.history.length) return null;
    return h('section', { class: 'detail-section' },
      h('h3', null, 'Earlier runs', h('span', null, s.history.length)),
      h('ul', { class: 'history-list' }, s.history.map(function (r) {
        return h('li', null, mark(r.status), h('span', { class: 'mono' }, r.generated), link(r.reportUrl, 'Run Deck'));
      })));
  }
  function withinSection(s) {
    var counts = s.counts;
    return h('section', { class: 'within' },
      h('div', { class: 'eyebrow' }, 'Within this report'),
      h('strong', { class: 'within-total' }, s.total ? s.total + ' ' + s.unit : 'No result counts'),
      bar(counts),
      h('div', { class: 'breakdown' }, STATUS_ORDER.filter(function (k) { return counts[k]; }).map(function (k) {
        return h('span', null, h('strong', { class: 'mono' }, counts[k]), mark(k));
      })),
      h('p', { class: 'muted' }, 'These are result counts within this suite, separate from its overall verdict.'));
  }
  function factsRow(s) {
    var facts = [['Cluster', s.cluster || 'Not specified'], ['Reported scope', s.scope || 'Not specified'], ['Generated', s.generated]];
    return h('dl', { class: 'drawer-facts' }, facts.map(function (f) {
      return h('div', null, h('dt', null, f[0]), h('dd', { class: 'mono' }, f[1]));
    }));
  }
  function contextSection(s, d) {
    var inFacts = ['cluster', 'generated'];
    var rows = (d.metadata || []).filter(function (r) { return inFacts.indexOf(String(r[0]).toLowerCase()) < 0; });
    var cvsVersion = (manifestById[s.id] || {}).cvs_version;
    if (cvsVersion && !rows.some(function (r) { return String(r[0]).toLowerCase() === 'cvs version'; })) rows.push(['CVS version', cvsVersion]);
    if (!rows.length) return null;
    return h('section', { class: 'detail-section' },
      h('h3', null, 'Run context'),
      h('dl', { class: 'metadata' }, rows.map(function (r) { return h('div', null, h('dt', null, r[0]), h('dd', null, r[1])); })));
  }

  function openDrawer(s) {
    closeDrawer();
    var d = details[s.id] || { metadata: [], evidence: [] };
    var lastFocus = document.activeElement;
    var closeButton = h('button', { class: 'icon-button', type: 'button', 'aria-label': 'Close details', onclick: closeDrawer }, '\u00d7');
    var body = h('div', { class: 'drawer-body' },
      withinSection(s),
      factsRow(s),
      h('div', { class: 'artifact-actions' },
        s.suiteUrl ? link(s.suiteUrl, 'Open Run Deck', true) : link(s.reportUrl, 'Detailed Run Deck', true),
        s.suiteUrl ? link(s.reportUrl, 'Detailed Run Deck') : null, link(s.viewerUrl, 'Interactive viewer'),
        link(s.pytestUrl, 'Pytest report'), link(s.logUrl, 'Run log'), link(s.jsonUrl, 'Source JSON')),
      s.notes.length ? h('p', { class: 'detail-note' }, s.notes.join(' ')) : null,
      evidenceSection(d), matrixSection(d), tableSection(d), historySection(s), contextSection(s, d));
    var drawer = h('div', { class: 'drawer', role: 'dialog', 'aria-modal': 'true', 'aria-labelledby': 'drawer-title' },
      h('div', { class: 'drawer-header' },
        h('div', null, h('div', { class: 'eyebrow' }, s.category + ' / Run Deck'), h('h2', { id: 'drawer-title' }, s.name)),
        h('div', { class: 'drawer-header-actions' }, mark(s.status), closeButton)),
      body);
    var layer = h('div', { class: 'drawer-layer' }, h('div', { class: 'drawer-backdrop', onclick: closeDrawer }), drawer);
    refs.drawer = { layer: layer, lastFocus: lastFocus };
    document.body.appendChild(layer);
    document.body.classList.add('drawer-open');
    closeButton.focus();
  }
  function closeDrawer() {
    if (!refs.drawer) return;
    var last = refs.drawer.lastFocus;
    refs.drawer.layer.remove();
    refs.drawer = null;
    document.body.classList.remove('drawer-open');
    if (last && last.focus) last.focus();
  }
  document.addEventListener('keydown', function (e) { if (e.key === 'Escape') closeDrawer(); });

  var NODE_GROUP_SIZE = 8;
  var clusterNodes = ((summary.manifest || {}).hosts || []).map(function (x) {
    return { id: x.host, failed: (x.failed_in || []).length > 0, failedIn: x.failed_in || [], reportedBy: x.suites || [] };
  });
  var totalFailedNodes = clusterNodes.filter(function (n) { return n.failed; }).length;
  var totalPassedNodes = clusterNodes.length - totalFailedNodes;
  var snState = { view: 'all', openGroups: {} };

  function openNodeDrawer(n) {
    closeDrawer();
    var lastFocus = document.activeElement;
    var closeButton = h('button', { class: 'icon-button', type: 'button', 'aria-label': 'Close node details', onclick: closeDrawer }, '\u00d7');
    var items = n.reportedBy.map(function (sName) {
      var isFail = n.failedIn.indexOf(sName) >= 0;
      var matched = suites.filter(function (x) { return x.name === sName; })[0];
      return h('div', { class: 'ns-drawer-item' },
        h('div', null,
          matched ? h('button', { class: 'link-button mono', type: 'button', onclick: function () { openDrawer(matched); } }, sName) : h('span', { class: 'mono' }, sName),
          h('div', { class: 'muted', style: 'font-size:11px;margin-top:2px' }, isFail ? 'Failed on ' + n.id : 'Passed on ' + n.id)),
        mark(isFail ? 'fail' : 'pass'));
    });
    var drawer = h('div', { class: 'drawer', role: 'dialog', 'aria-modal': 'true', 'aria-labelledby': 'drawer-title' },
      h('div', { class: 'drawer-header' },
        h('div', null, h('div', { class: 'eyebrow' }, 'Node detail'), h('h2', { id: 'drawer-title' }, n.id)),
        h('div', { class: 'drawer-header-actions' }, mark(n.failed ? 'fail' : 'pass'), closeButton)),
      h('div', { class: 'drawer-body' },
        h('p', { class: 'muted' }, n.failedIn.length + ' of ' + n.reportedBy.length + ' suites failed on ' + n.id + '.'),
        items.length ? items : h('p', { class: 'muted' }, 'No suite results recorded for this node.')));
    var layer = h('div', { class: 'drawer-layer' }, h('div', { class: 'drawer-backdrop', onclick: closeDrawer }), drawer);
    refs.drawer = { layer: layer, lastFocus: lastFocus };
    document.body.appendChild(layer);
    document.body.classList.add('drawer-open');
    closeButton.focus();
  }

  function nodeSummaryPanel() {
    if (!clusterNodes.length) return null;
    var failing = clusterNodes.filter(function (n) { return n.failed; });
    var chips = failing.map(function (n) {
      return h('button', {
        class: 'ns-chip mono', type: 'button',
        title: n.failedIn.length + ' of ' + n.reportedBy.length + ' suites failed',
        onclick: function () { openNodeDrawer(n); }
      }, n.id + ' \u00b7 ' + n.failedIn.length + '/' + n.reportedBy.length);
    });
    return h('section', { class: 'panel hm-panel', 'aria-label': 'Cluster node summary' },
      h('div', { class: 'hm-head' },
        h('div', null,
          h('h2', null, 'Cluster Node Summary (' + clusterNodes.length + ' nodes)'),
          h('p', null, 'Healthy vs failing nodes across Health, Network and Infrastructure suites. Click a failing node for its suites.')),
        h('div', { class: 'ns-counts mono' },
          h('span', { class: 'ns-ok' }, totalPassedNodes + ' healthy'),
          h('span', { class: 'ns-bad' }, totalFailedNodes + ' failing'))),
      h('div', { class: 'ns-chips' }, chips.length ? chips : h('span', { class: 'muted' }, 'No failing nodes')));
  }

  function suiteNodeMatrixPanel() {
    if (!clusterNodes.length) return null;
    var rowsSrc = suites.filter(function (s) {
      return (s.nodes || []).length > 0 && ['Training', 'Inference'].indexOf(s.category) < 0;
    });
    if (!rowsSrc.length) return null;
    var failingIds = {};
    rowsSrc.forEach(function (s) { (s.failedNodes || []).forEach(function (x) { failingIds[x] = true; }); });
    var failingCount = Object.keys(failingIds).length;
    var toggles = h('div', { class: 'hm-pills' });
    var table = h('div', { class: 'sn-table' });

    function groupTitle(list) {
      return list[0].id.replace(/^node-/, 'N') + ' \u2013 ' + list[list.length - 1].id.replace(/^node-/, 'N');
    }

    function render() {
      var view = snState.view;
      var cols = clusterNodes.filter(function (n) { return view === 'all' || failingIds[n.id]; });
      var groupMap = {};
      var groups = [];
      cols.forEach(function (n) {
        var g = Math.floor(clusterNodes.indexOf(n) / NODE_GROUP_SIZE);
        if (!groupMap[g]) { groupMap[g] = { key: g, nodes: [], open: !!snState.openGroups[g] }; groups.push(groupMap[g]); }
        groupMap[g].nodes.push(n);
      });
      var units = [];
      groups.forEach(function (gr) {
        if (gr.open) {
          gr.nodes.forEach(function (n) { units.push({ nodes: [n], node: n, groupKey: gr.key }); });
        } else {
          units.push({ nodes: gr.nodes, group: gr });
        }
      });
      var colStyle = 'grid-template-columns: 200px repeat(' + Math.max(units.length, 1) + ', minmax(0, 1fr))';
      clear(table);
      if (!units.length) {
        add(table, h('span', { class: 'muted' }, 'No failing nodes in Health, Network or Infrastructure suites.'));
      } else {
        var head = h('div', { class: 'sn-row', style: colStyle },
          h('span', { class: 'eyebrow' }, 'Suite'),
          units.map(function (u) {
            if (u.group) {
              return h('button', {
                class: 'sn-group mono', type: 'button',
                title: 'Expand ' + groupTitle(u.nodes),
                onclick: function () { snState.openGroups[u.group.key] = true; render(); }
              }, '\u25B8 ' + groupTitle(u.nodes));
            }
            return h('button', {
              class: 'sn-hcell mono', type: 'button',
              title: 'Collapse group',
              onclick: function () { snState.openGroups[u.groupKey] = false; render(); }
            }, u.node.id.replace(/^node-/, 'N'));
          }));
        var rows = rowsSrc.map(function (s) {
          var inRun = {};
          (s.nodes || []).forEach(function (x) { inRun[x] = true; });
          var failed = {};
          (s.failedNodes || []).forEach(function (x) { failed[x] = true; });
          var cells = units.map(function (u) {
            if (u.node) {
              var n = u.node;
              var st = !inRun[n.id] ? 'na' : (failed[n.id] ? 'fail' : 'pass');
              return h('button', {
                class: 'sn-cell ' + st, type: 'button',
                title: s.name + ' \u00b7 ' + n.id + ' \u00b7 ' + (st === 'na' ? 'not run' : st),
                onclick: function () { if (st !== 'na') openNodeDrawer(n); }
              });
            }
            var ran = u.nodes.filter(function (n) { return inRun[n.id]; });
            var bad = u.nodes.filter(function (n) { return failed[n.id]; });
            var gst = !ran.length ? 'na' : (bad.length ? 'fail' : 'pass');
            var glabel = !ran.length ? '' : (bad.length ? bad.length + '/' + ran.length : ran.length + ' ok');
            return h('button', {
              class: 'sn-cell ' + gst, type: 'button',
              title: s.name + ' \u00b7 ' + groupTitle(u.nodes) + ' \u00b7 ' + bad.length + '/' + ran.length + ' failed (click to expand)',
              onclick: function () { snState.openGroups[u.group.key] = true; render(); }
            }, glabel);
          });
          return h('div', { class: 'sn-row', style: colStyle },
            h('button', { class: 'sn-label link-button', type: 'button', onclick: function () { openDrawer(s); } }, s.name),
            cells);
        });
        add(table, [head, rows]);
      }
      clear(toggles);
      add(toggles, [
        h('button', { class: 'hm-pill', type: 'button', 'aria-pressed': String(view === 'all'), onclick: function () { snState.view = 'all'; render(); } }, 'All nodes (' + clusterNodes.length + ')'),
        h('button', { class: 'hm-pill', type: 'button', 'aria-pressed': String(view === 'fail'), onclick: function () { snState.view = 'fail'; render(); } }, 'Failing nodes (' + failingCount + ')')
      ]);
    }
    render();
    return h('section', { class: 'panel hm-panel', 'aria-label': 'Suite by node heat map' },
      h('div', { class: 'hm-head' },
        h('div', null,
          h('h2', null, 'Suite \u00d7 Node Heat Map'),
          h('p', null, 'Red = suite failed on that node. Green = passed. Grey = did not run. Click a group to expand or a node cell for details.')),
        toggles),
      table);
  }

  var app = document.getElementById('app');
  add(app, [cvsPage.siteHeader('Consolidated qualification report'), h('main', { id: 'main', class: 'report', tabindex: '-1' },
    intro(), acceptancePanel(), summaryPanel(), nodeSummaryPanel(), suiteNodeMatrixPanel(), warningsNote(), workspace(), recommendationsPanel(), footer())]);
  update();
}());
