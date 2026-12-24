'use strict';

// Pipeline Health tab: shows whether the latest refresh_all() run had any source errors, and
// a rolling log of past failures (nflhub/refresh.py writes both "pipeline_health" and
// "pipeline_health_log" to the kv table every run -- see that file's step 6). No push/email;
// this page is what you check instead of being notified, per explicit user direction
// (2026-10-12): ntfy email forwarding needs a one-time verification step in ntfy.sh's web
// app the user didn't want to do, so alerting was dropped in favor of just a page to look at.
const PipelineHealth = {
  render(ctx) {
    const el = document.getElementById('pipeline-health');
    if (!el) return;
    const health = ctx.pipelineHealth || { current: null, log: [] };
    const current = health.current;
    const log = health.log || [];

    const statusHtml = !current
      ? `<p class="muted">No health data yet -- the refresh pipeline hasn't recorded a run.</p>`
      : current.ok
      ? `<p><span class="chip good">All sources OK</span> as of ${esc(fmtLocal(current.checked_at))}.</p>`
      : `<p><span class="chip bad">${current.errors.length} source(s) failing</span> as of ${esc(fmtLocal(current.checked_at))}.</p>
         <ul>${current.errors.map(e => `<li class="small">${esc(e)}</li>`).join('')}</ul>`;

    const logRows = log.slice().reverse(); // newest first
    const logHtml = !logRows.length
      ? `<p class="muted small">No failed runs recorded.</p>`
      : `<table>
          <thead><tr><th>When</th><th>Errors</th></tr></thead>
          <tbody>${logRows.map(r => `
            <tr>
              <td class="small">${esc(fmtLocal(r.checked_at))}</td>
              <td class="small">${r.errors.map(esc).join('<br>')}</td>
            </tr>`).join('')}</tbody>
        </table>`;

    // Data integrity (nflhub/integrity.py, once a day): game log vs nflverse, and each completed week's
    // graded-game counts per source -- the same counts as the Model Trends weekly bars.
    const integ = current && current.integrity;
    const weeks = integ ? Object.keys(integ.weeks || {}).map(Number).sort((a, b) => a - b) : [];
    const cell = (c, k, pk) => {
      const expect = c.decided - (pk ? c[pk] : 0);
      const short = c[k] < expect;
      return `<td class="num${short ? ' bad' : ''}">${c[k]}${pk && c[pk] ? ` <span class="muted small">(+${c[pk]} pk)</span>` : ''}</td>`;
    };
    const integrityHtml = !integ
      ? `<p class="muted small">No integrity report yet -- it runs once a day with the refresh.</p>`
      : `<p>${integ.problems.length
          ? `<span class="chip bad">${integ.problems.length} problem(s)</span>`
          : '<span class="chip good">All checks pass</span>'} as of ${esc(fmtLocal(integ.checked_at))}.</p>
        ${integ.problems.length ? `<ul>${integ.problems.map(p => `<li class="small">${esc(p)}</li>`).join('')}</ul>` : ''}
        ${weeks.length ? `<div><table>
          <thead><tr><th>Week</th><th class="num">Decided</th><th class="num">Market</th><th class="num">Power</th>
            <th class="num">ELWAY</th><th class="num">My Gut</th></tr></thead>
          <tbody>${weeks.map(w => { const c = integ.weeks[w]; return `<tr><td>${w}</td><td class="num">${c.decided}</td>
            ${cell(c, 'market', 'market_pickem')}${cell(c, 'power')}${w >= 2 ? cell(c, 'elway', 'elway_pickem') : '<td class="num muted">--</td>'}
            <td class="num">${c.gut}</td></tr>`; }).join('')}</tbody>
        </table></div>
        <p class="muted small">Decided = games that didn't end in a tie. Market, Power and ELWAY should each match it, less
          any pick'em (pk) where that source had no favorite; a short count is red. ELWAY starts in week 2; My Gut counts
          only the games you gut-picked.</p>` : ''}`;

    el.innerHTML = `
      <div class="panel">
        <h2>Data integrity</h2>
        ${integrityHtml}
      </div>
      <div class="panel">
        <h2>Pipeline Health</h2>
        <p class="muted small">Every 10-minute refresh run isolates each source (schedule,
          odds, FantasyPros, team ratings, etc.) in its own try/except -- one failing source
          never blocks the rest. This is the record of which sources errored, and when.</p>
        ${statusHtml}
      </div>
      <div class="panel">
        <h2>Failure log</h2>
        <p class="muted small">Last ${log.length} run(s) that had at least one error, newest first.</p>
        ${logHtml}
      </div>`;
  },
};
