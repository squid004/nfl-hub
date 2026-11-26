'use strict';

// Two modes, both rendered as one card per game (same visual format -- see _renderCards()/
// _renderAtsCards()):
//   'ml'  -> Moneyline Pick'em: pick the outright winner. Market/ELWAY/History/Power Model/
//            Pool-edge stat blocks (pool-leverage only exists for ML, not ATS).
//   'ats' -> Against the Spread: pick the side that covers. Market/ELWAY/History/Power
//            Ranking stat blocks, each stating that source's own spread + O/U instead of a
//            SU winner -- no pool-edge block (that system is ML-only). Power Ranking's
//            spread/O&U comes from team_ratings.py's score-distribution pipeline (research/
//            edge_signal_test_v32/v33_score_distribution*.py) -- each side's own MODE (most
//            likely single score), not its mean, per explicit user direction; the details
//            dropdown plots the full distribution.
const PICK_MODES = {
  ml: {
    id: 'pickem', picksKey: 'pPicks', act: 'pick', setter: 'setPickemPick',
    title: 'Moneyline Pick’em', dogChip: 'upset',
  },
  ats: {
    id: 'atspickem', picksKey: 'aPicks', act: 'atspick', setter: 'setAtsPick',
    title: 'Against the Spread', dogChip: 'dog',
  },
};

// gameId -> { rank, n, taken } for every game in its spread bucket, for the per-game
// "budget dog" chip and narrative — delegates to History.computeBudget so this can never
// disagree with the Upset Budget table itself (same ranking, same data).
function computeBucketRanks(ctx) {
  const budget = History.computeBudget(ctx, 'ml');
  return budget ? budget.rankByGame : {};
}

// True when ELWAY's own favorite is the OTHER team entirely — a full side flip, not just
// a smaller/larger margin in the same direction (which the narrative already covers via
// "ELWAY agrees, projecting ... by about ..."). Shared by the ML cards, the ATS table, and
// the Parlays odds board so the same games get flagged everywhere ELWAY is shown.
function elwayFullDisagree(el, home, away, favTeam) {
  if (!el || el.home_win_prob == null || el.away_win_prob == null || !favTeam) return false;
  const elwayFavTeam = el.home_win_prob > el.away_win_prob ? home : away;
  return elwayFavTeam !== favTeam;
}

// Same "full flip, not just a smaller/larger margin" concept as elwayFullDisagree above, for
// OUR OWN model instead of ELWAY's -- true when the Power Model/Power Ranking's own favorite
// is the OTHER team entirely from the market's. Takes the model's favorite team directly
// (ML passes pm.favorite, ATS passes its spread-favorite's team) since both callers already
// have that derived, unlike ELWAY's raw home/away win-prob pair.
function squidFullDisagree(modelFavTeam, favTeam) {
  return !!modelFavTeam && !!favTeam && modelFavTeam !== favTeam;
}

// Just ELWAY's favorite + its win probability — the two-number "away% / home%" display told
// you nothing extra once you already know who's favored (they're complements), so collapse to
// one, same idea as the Market block's own single `favLabel`.
function elwayFavLabel(el, home, away) {
  if (!el || el.home_win_prob == null || el.away_win_prob == null) return null;
  const team = el.home_win_prob > el.away_win_prob ? home : away;
  const p = Math.max(el.home_win_prob, el.away_win_prob);
  return { team, pct: p };
}

// Worst QB-position entry for a team from ESPN's injury report (kv 'injuries', written by
// refresh.py), or null if that team's QB(s) are all "Active"/unlisted. Ranked so "Out"/"IR"
// always outranks "Doubtful" outranks "Questionable" regardless of report order.
const QB_SEVERITY = { Out: 3, 'Injured Reserve': 3, Doubtful: 2, Questionable: 1 };
function qbFlag(team, injuries) {
  const qbs = ((injuries || {})[team] || []).filter(i => i.position === 'QB' && QB_SEVERITY[i.status]
    // "(coach's decision)" inactives are healthy roster scratches (e.g. emergency #3 QB),
    // not real injuries -- ESPN's feed lumps them into the same report, which would
    // otherwise red-flag a fine backup while saying nothing about the actual starter.
    && !/coach'?s decision/i.test(i.detail || ''));
  if (!qbs.length) return null;
  return qbs.reduce((worst, i) => QB_SEVERITY[i.status] > QB_SEVERITY[worst.status] ? i : worst);
}
// A backup QB's injury only actually matters once he's next in line to play -- i.e. every
// QB ranked ahead of him on the REAL depth chart (kv 'qb_depth_chart', ESPN's own ordered
// depth chart, index 0 = starter) is also hurt. Walk the depth chart in order and stop at
// the first healthy (unflagged) name -- everyone before that point is returned, everyone
// after is irrelevant noise (a deep QB3's unrelated tweak behind two healthy QBs ahead of
// him, e.g.). Matches injuries entries to depth-chart names by exact string equality --
// both come from the same ESPN athlete.displayName field (verified live, suffixes like
// "Jr."/"Sr." included on both sides), unlike elwayStaleQb below which has to fall back to
// last-name matching against ELWAY's sheet (a genuinely different, surname-only source).
// Replaced an earlier heuristic that only had ELWAY's single assumed-starter guess to work
// from, not a real depth chart, and still produced wrong calls.
function starterQbFlags(team, injuries, depthChart) {
  const order = (depthChart || {})[team] || [];
  if (!order.length) return [];
  const flagged = new Map();
  ((injuries || {})[team] || []).forEach(i => {
    if (i.position === 'QB' && QB_SEVERITY[i.status] && !/coach'?s decision/i.test(i.detail || '')) {
      flagged.set(i.player, i);
    }
  });
  const chain = [];
  for (const name of order) {
    const hit = flagged.get(name);
    if (!hit) break;
    chain.push(hit);
  }
  return chain;
}
function qbChip(team, injuries, depthChart) {
  const qbs = starterQbFlags(team, injuries, depthChart);
  if (!qbs.length) return '';
  return qbs.map(qb => {
    const cls = QB_SEVERITY[qb.status] >= 3 ? 'bad' : 'warn';
    return ` <span class="chip ${cls}" title="${esc(qb.detail || '')}">QB: ${esc(qb.player)} (${qb.status})</span>`;
  }).join('');
}

// Both teams' QB-injury chips, away then home (same order they'd read in the matchup line) --
// pulled OUT of that header line into their own row (see venueRowHtml below) so a long
// name/status string doesn't crowd the team names at the top of the card.
function qbInjuryRowHtml(away, home, injuries, depthChart) {
  const chips = `${qbChip(away, injuries, depthChart)}${qbChip(home, injuries, depthChart)}`;
  return chips ? `<span class="qb-injury-chips">${chips}</span>` : '';
}

// True (with details) when ELWAY's "Current Rankings" tab is still evaluating `team` with
// a QB1 who our own live injury feed now shows as Out/Doubtful/Questionable -- i.e. an
// injury that broke after the user's last weekly sheet transcription, which ELWAY's own
// depth-chart tracking can't self-correct for until next update. Matches by last name
// (the sheet only gives a surname) against qbFlag's own worst-QB-entry pick, so this only
// fires when the flagged player IS the QB ELWAY is actually using, not some other backup.
function elwayStaleQb(team, elwayQb1, injuries) {
  const assumed = (elwayQb1 || {})[team];
  if (!assumed) return null;
  const flagged = qbFlag(team, injuries);
  if (!flagged) return null;
  const flaggedLast = flagged.player.trim().split(/\s+/).pop().toLowerCase();
  if (assumed.name.toLowerCase() !== flaggedLast) return null;
  return { assumedName: assumed.name, status: flagged.status, detail: flagged.detail };
}

// Fallback for when the live odds feed has gone blank for a game that's underway or over
// (ESPN's scoreboard odds field frequently does this once a game starts) -- refresh.py now
// freezes the odds table's spread/total/moneyline at kickoff going forward (stops upserting
// once a game leaves "pre"), but that can't recover a game whose live row already got
// overwritten with nulls before that fix existed. For the spread specifically, we don't need
// an outside source to recover it: spread_history already has our own timestamped snapshots,
// so the latest one at or before kickoff IS the frozen pre-game line.
function frozenSpread(rawSpread, rows, kickoff) {
  if (rawSpread != null) return rawSpread;
  if (!rows || !rows.length) return null;
  const ko = Date.parse(kickoff);
  const before = rows.filter(r => Date.parse(r.captured_at) <= ko);
  return (before.length ? before[before.length - 1] : rows[0]).spread_home;
}

// Net spread movement this week from spread_history (ascending list of {spread_home,
// captured_at}), home-spread signed. "steam" = the line has moved >=1.5 pts net in one
// direction since the week's first snapshot — a sharp-money signal distinct from ELWAY.
function lineMovement(rows) {
  if (!rows || rows.length < 2) return null;
  const open = rows[0].spread_home, cur = rows[rows.length - 1].spread_home;
  const deltaHome = cur - open;
  return { open, cur, deltaHome, steam: Math.abs(deltaHome) >= 1.5 };
}

// Every nonzero net move gets a chip now, not just ones that clear the steam threshold --
// green at/above 1.5 pts (the threshold "steam" means something by), plain/colorless below
// it but still shown, so a small move isn't hidden, just not called out as sharp money.
// Shows the signed delta itself (home-spread convention: negative = home favored) rather
// than just a yes/no flag, so the magnitude is visible at a glance. Pinned to the right edge
// of the card header (.line-move-chip, margin-left:auto) via CSS, last in header markup order.
function lineMoveChip(move) {
  if (!move || move.deltaHome === 0) return '';
  const mag = Math.abs(move.deltaHome);
  const label = (move.deltaHome > 0 ? '+' : '') + move.deltaHome.toFixed(1);
  const steam = mag >= 1.5;
  const title = `Line opened ${signed(move.open)}, now ${signed(move.cur)} — a ${mag.toFixed(1)}-point move this week`;
  return ` <span class="chip line-move-chip${steam ? ' good' : ''}" title="${title}">Steam: ${label}</span>`;
}

// EPA ratings + rule-based mismatch callouts for one game, from the team_ratings kv blob
// (nflhub/sources/team_ratings.py -- rush/pass offense+defense EPA/play, garbage time
// excluded). Backtesting in that repo's research/ found this does NOT beat the closing
// market spread, so it's shown as descriptive context alongside the market/ELWAY/history
// blocks, not as its own prediction.
function matchupFor(teamRatings, home, away) {
  if (!teamRatings) return null;
  return (teamRatings.matchups || {})[`${away}@${home}`] || null;
}

// Phase -> [offense metric key, defense-allowed metric key]. Each matchup row pairs ONE
// team's offense directly against the OTHER team's defense in the same cell, since that's
// the actual matchup -- a table of each team's own 4 stats side by side (the old layout)
// made you jump between rows/columns to compare the two numbers that actually face off.
const PHASES = [['pass', 'Pass'], ['rush', 'Rush']];

// Header chip only fires for weather bad enough to matter -- the projected score already
// carries the weather adjustment (and says so) regardless, this is just the at-a-glance flag,
// so merely breezy/damp conditions with no real scoring impact shouldn't earn a chip.
// Thresholds match this project's own weather research (research/weather_scoring_analysis.py /
// edge_signal_test_v10_weather.py).
function isBadWeather(wx) {
  return !!wx && (wx.wind_mph >= 20 || wx.precip_mm >= 10 || wx.cold_flag || wx.snow_in > 0);
}

function weatherChip(wx) {
  if (!isBadWeather(wx)) return '';
  return ` <span class="chip bad" title="${esc(forecastSummary(wx))}">Bad Weather</span>`;
}

// Stadium + "City, ST"/"City, Country" line for the card header, plus a Neutral Site chip
// when nflverse's own location flag (or our manual fallback for games it still mislabels,
// e.g. JAX's London "home" games) says neither side gets a home-field edge -- see
// is_neutral_site()/STADIUM_LOCATIONS in team_ratings.py for how this is derived.
function neutralChipHtml(matchup) {
  return matchup && matchup.neutral_site
    ? ` <span class="chip warn" title="Neither team gets a home-field edge here -- no HFA term applied to the Power Model pick for this game.">Neutral Site</span>`
    : '';
}

function stadiumLineHtml(matchup) {
  if (!matchup || !matchup.stadium) return '';
  const loc = matchup.stadium_location ? `, ${matchup.stadium_location}` : '';
  return `<div class="stadium-line muted small">${esc(matchup.stadium)}${esc(loc)}${neutralChipHtml(matchup)}</div>`;
}

// Venue line + QB-injury chips on the same row -- chips right-aligned (margin-left:auto, CSS)
// into the empty space to the right of the (usually short) venue text, lined up under the
// Steam chip one row up. Renders nothing if both halves are empty, same as stadiumLineHtml
// alone used to.
function venueRowHtml(matchup, away, home, injuries, depthChart) {
  const stadium = stadiumLineHtml(matchup);
  const qb = qbInjuryRowHtml(away, home, injuries, depthChart);
  if (!stadium && !qb) return '';
  return `<div class="venue-row">${stadium}${qb}</div>`;
}

// Replaces the old bare "LIVE" chip once the client-side ESPN poller (App._pollLiveScores)
// has actually landed a clock reading -- g.live_clock is undefined until that first poll
// completes (typically within a second or two of load, not the full 20s interval, see
// _syncLivePolling's immediate first call), so this still falls back to a plain "LIVE" chip
// for that brief window rather than showing nothing. Also doubles as the "Final" indicator,
// which the card never showed explicitly before this -- same field, since ESPN's own
// shortDetail reads "Final" once the game's over.
function liveStateChip(g, live, postGame) {
  if (live) return ` <span class="chip warn">${esc(g.live_clock ? `LIVE · ${g.live_clock}` : 'LIVE')}</span>`;
  if (postGame) return ` <span class="chip muted">${esc(g.live_clock || 'Final')}</span>`;
  return '';
}

// "Who has the ball and where" -- only renders once the poller has a down/distance reading
// for this exact moment (nothing during a kickoff, injury stoppage, or the brief window
// before the first poll lands). Red-zone drives get the same "bad" (attention) chip color
// everything else urgent on this card already uses, not a new color convention.
// Both teams' Power Score and Elo across the season on one chart (Power._drawMatchupTrend), in the
// Moneyline and ATS detail panes. Drawn on show, like the point distribution: Plotly can't size into a
// node that isn't in the page yet. `mode` keeps the two tabs' chart ids apart.
function trendSectionHtml(mode, g) {
  return `<div class="game-card-matchup">
    <div class="stat-label" title="Power Score (solid, left axis) and Elo (dotted, right axis) entering each week, plus the live value, for both teams. Same axis ranges as the Power Rankings tab.">Power Score + Elo trend</div>
    <div id="${mode}-trend-${g.game_id}" class="power-trend-chart"></div>
  </div>`;
}

function drawTrendSection(mode, g, ctx) {
  const el = g && document.getElementById(`${mode}-trend-${g.game_id}`);
  if (el) Power._drawMatchupTrend(el, g.home, g.away, ctx.powerSeries);
}

function liveSituationHtml(g, live) {
  if (!live || !g.live_situation) return '';
  const cls = g.live_red_zone ? 'bad' : 'muted';
  return `<div class="small" style="margin:-2px 0 6px;"><span class="chip ${cls}">${esc(g.live_situation)}</span></div>`;
}

// The game's scoreboard in its detail pane once it has started: a row per team with each
// quarter (from ESPN's linescores, which App._pollLiveScores attaches) and the total. Before the
// first ESPN read lands it is just the two totals.
function scoreboardHtml(g) {
  if (g.state !== 'in' && g.state !== 'post') return '';
  const al = g.away_linescores || [], hl = g.home_linescores || [];
  const periods = Math.max(al.length, hl.length);
  const qName = i => i < 4 ? String(i + 1) : (periods > 5 ? `OT${i - 3}` : 'OT');
  const cells = (ls, i) => ls[i] != null ? ls[i] : '';
  return `<table class="scoreboard small"><thead><tr><th></th>${Array.from({ length: periods }, (_, i) => `<th class="num">${qName(i)}</th>`).join('')}<th class="num">T</th></tr></thead>
    <tbody>${[[g.away, al, g.away_score], [g.home, hl, g.home_score]].map(([team, ls, total]) =>
      `<tr><td>${esc(team)}</td>${Array.from({ length: periods }, (_, i) => `<td class="num">${cells(ls, i)}</td>`).join('')}<td class="num sb-total">${+total || 0}</td></tr>`).join('')}</tbody></table>`;
}

// Full forecast for the card's details layer -- everything fetch_forecast_weather() returns,
// not just the 3 fields the points-prediction adjustment actually uses.
function forecastSummary(wx) {
  if (!wx) return '';
  const parts = [];
  if (wx.conditions) parts.push(wx.conditions);
  if (wx.temp_hi_f != null) parts.push(`${Math.round(wx.temp_lo_f)}–${Math.round(wx.temp_hi_f)}°F`);
  parts.push(`${Math.round(wx.wind_mph)}mph wind`);
  if (wx.precip_mm > 0) parts.push(`${(wx.precip_mm / 25.4).toFixed(2)}in precip${wx.precip_chance != null ? ` (${wx.precip_chance}% chance)` : ''}`);
  else if (wx.precip_chance) parts.push(`${wx.precip_chance}% chance of precip`);
  if (wx.snow_in > 0) parts.push(`${wx.snow_in}in snow`);
  return parts.join(', ');
}

// EPA matchup visual: zero-centered vertical gauges, one column per team's OWN offense vs
// the opponent's defense (Pass above Rush in each column), up/green = offense winning that
// phase, down/red = defense holding -- a fixed rule regardless of which column, so there's
// nothing to re-learn switching sides. Banner states each column's pairing once; the
// opponent's defense is inferred (not spelled out again per row). MAX_SCALE is a fixed
// full-gauge range (not auto-scaled per matchup) so a 25-point mismatch always reads as the
// same bar size on every card, not just relative to that one game's own numbers.
const EPA_VIZ_MAX_SCALE = 50;
function epaMatchupVizHtml(matchup, home, away) {
  if (!matchup) return '<div class="muted small">No rating data yet.</div>';
  const hr = matchup.home_ratings_display || {};
  const ar = matchup.away_ratings_display || {};
  const cols = [[away, ar, home, hr], [home, hr, away, ar]];
  const gauges = cols.map(([offTeam, offR, defTeam, defR]) => {
    const bars = PHASES.map(([phase, label]) => {
      const off = offR[`${phase}_off_epa`], def = defR[`${phase}_def_epa_allowed`];
      if (off == null || def == null) return `<div class="vgauge"><div class="vgauge-track"><div class="vgauge-center"></div></div><div class="vgauge-mag muted">&mdash;</div><div class="vgauge-tag">${label}</div></div>`;
      const diff = off - def;
      const cls = diff >= 0 ? 'good' : 'bad';
      const h = Math.min(50, Math.abs(diff) / EPA_VIZ_MAX_SCALE * 50);
      return `<div class="vgauge" title="${offTeam} ${label.toLowerCase()} offense ${off.toFixed(0)}/100 vs ${defTeam} ${label.toLowerCase()} defense ${def.toFixed(0)}/100">
        <div class="vgauge-track">
          <div class="vgauge-center"></div>
          <div class="vgauge-bar ${cls}" style="height:${h}%;"></div>
        </div>
        <div class="vgauge-mag result-${cls === 'good' ? 'good' : 'bad'}">${diff >= 0 ? '+' : '-'}${Math.abs(diff).toFixed(0)}</div>
        <div class="vgauge-tag">${label}</div>
      </div>`;
    }).join('');
    return `<div class="epa-viz-col"><div class="vgauge-row">${bars}</div></div>`;
  }).join('');
  return `<div class="epa-viz">
    <div class="epa-viz-banner"><div>${away} Offense</div><div>${home} Offense</div></div>
    <div class="epa-viz-grid">${gauges}</div>
  </div>`;
}

// Weather-adjusted projected score + the forecast itself -- an O/U-flavored mechanism (it
// only ever moves the predicted POINT TOTAL, never who's favored). Lives on the Against the
// Spread tab's Details only; the "Bad Weather" CHIP (header-level, see weatherChip() above)
// still shows on Moneyline Pick'em too since that's useful SU context on its own.
function forecastHtml(matchup, home, away) {
  if (!matchup) return '<div class="muted small">No forecast data yet.</div>';
  const ap = matchup.predicted_away_points, hp = matchup.predicted_home_points;
  const wx = matchup.weather;
  const wxNote = wx ? ' (weather adjustment applied)' : '';
  const proj = (ap != null && hp != null)
    ? `<div class="muted small" title="Non-negative L2-regularized regression on own offense vs. opponent defense (same 8 stats), walk-forward validated 2007-2025, plus a separate wind/rain/extreme-cold adjustment (also walk-forward validated, applied only for outdoor stadiums within the ~16-day forecast window) when available. Less accurate than the market total at predicting points -- a second data point, not a replacement.">Projected: ${away} ${ap.toFixed(1)} – ${home} ${hp.toFixed(1)}${wxNote}</div>`
    : '';
  const forecast = wx ? `<div class="muted small">Forecast: ${esc(forecastSummary(wx))}</div>` : '';
  return (forecast + proj) || '<div class="muted small">No forecast data yet.</div>';
}

// Every term that moved delta this matchup -- the 10-stat composite rating (power_model.
// rating_terms, minus turnovers_def_forced, which has never once had a nonzero weighted
// contribution in any matchup frozen this season -- dead weight) plus the 4 additive
// corrections. The pre-snap penalty and Elo rows only appear for matchups computed after they
// shipped (older frozen weeks have no such rating term). Oriented to whichever team is the actual FAVORITE, not home/away: +/green
// always means "helped the favorite win," -/red always means "worked against them" -- so
// e.g. home-field advantage shows red whenever the AWAY team is favored, since that edge is
// then working against the favorite. The caption states whose perspective the breakdown is in
// once, instead of repeating "(favors X)" on every row.
function powerModelBreakdownHtml(matchup, home, away) {
  const pm = matchup && matchup.power_model;
  if (!pm) return '<div class="muted small">No power model data yet.</div>';
  const hr = matchup.home_ratings_display || {};
  const ar = matchup.away_ratings_display || {};
  const rt = pm.rating_terms || {};

  // No favorite only on an exact-0 delta (true pick'em) -- falls back to the home
  // perspective, an arbitrary but consistent choice since there's no favorite to orient to.
  const flip = (pm.favorite ? pm.favorite === home : true) ? 1 : -1;
  const row = (label, rawTerm, detail) => ({ label, term: (rawTerm || 0) * flip, detail });
  const signCls = v => v > 0 ? 'result-good' : v < 0 ? 'result-bad' : 'muted';
  const signed = (v, d) => `${v >= 0 ? '+' : ''}${v.toFixed(d)}`;
  const vs = (key, digits) => `${home} ${(hr[key] ?? 0).toFixed(digits)} vs ${away} ${(ar[key] ?? 0).toFixed(digits)}`;

  const hfaDetail = pm.hfa_term !== 0 ? `${home} gets the standard home-field edge` : 'no home-field term';
  // Each side's gap is independent -- both home_*/away_* can be nonzero at once (e.g. both
  // teams have a flagged-out "primary" passer). Naming the team by truthiness of just one
  // side (the old `cond ? home : away` pattern) silently mislabeled whichever team happened
  // to be checked first whenever the OTHER side's gap was actually the larger, real story.
  const gapPhrase = (homeVal, awayVal, phrase) => {
    const parts = [];
    if (homeVal) parts.push(`${home} ${phrase(homeVal)}`);
    if (awayVal) parts.push(`${away} ${phrase(awayVal)}`);
    return parts.length ? parts.join('; ') : 'Not applied';
  };
  // QB health is EITHER the FantasyPros gap OR the trailing-EPA gap, never both at once
  // (see QB_FANTASY_GAP_WEIGHT's own comment in team_ratings.py) -- describe whichever one
  // pm.qb_health_source says actually drove pm.qb_term, not just the EPA numbers, or the
  // label and the number would describe two different things whenever fantasy's the active
  // source. A source of "epa" here (rather than "fantasy") is itself a signal FantasyPros
  // was unavailable that week -- same thing a pipeline-health view would flag.
  const usingFantasy = pm.qb_health_source === 'fantasy';
  const qbDetail = usingFantasy
    ? gapPhrase(pm.home_fantasy_gap, pm.away_fantasy_gap,
        v => `starting a backup (FantasyPros weekly-projection gap ${v.toFixed(2)})`)
    : gapPhrase(pm.home_qb_gap, pm.away_qb_gap,
        v => `starting a backup (trailing EPA/dropback gap ${v.toFixed(3)} -- FantasyPros not used for this game)`);
  const skillDetail = gapPhrase(pm.home_skill_out, pm.away_skill_out,
    v => `missing skill-position EPA (${v.toFixed(3)} summed)`);
  const streakDetail = pm.home_streak || pm.away_streak
    ? `${home} ${pm.home_streak >= 0 ? pm.home_streak + 'W' : Math.abs(pm.home_streak) + 'L'} streak, ${away} ${pm.away_streak >= 0 ? pm.away_streak + 'W' : Math.abs(pm.away_streak) + 'L'} streak`
    : 'Not applied';

  const caption = pm.favorite
    ? `${pm.favorite} <span class="result-good">+${Math.abs(pm.delta).toFixed(2)}</span>`
    : `Pick&rsquo;em <span class="muted">${pm.delta.toFixed(2)}</span>`;

  // Terms grouped so the pane shows four lines (one per group, with a subtotal bar); each group
  // opens to its terms and their "why".
  const groups = [
    ['Offense', [
      row('Rush Offense', rt.rush_off_epa, vs('rush_off_epa', 0)),
      row('Pass Offense', rt.pass_off_epa, vs('pass_off_epa', 0)),
      row('Points/G', rt.points_off, vs('points_off', 1)),
      row('Turnovers/G', rt.turnovers_off, vs('turnovers_off', 2)),
    ]],
    ['Defense', [
      row('Rush Defense', rt.rush_def_epa_allowed, vs('rush_def_epa_allowed', 0)),
      row('Pass Defense', rt.pass_def_epa_allowed, vs('pass_def_epa_allowed', 0)),
      row('Points Allowed/G', rt.points_def_allowed, vs('points_def_allowed', 1)),
      rt.pen_presnap_yds != null ? row('Pre-snap Pen Yds/G', rt.pen_presnap_yds, vs('pen_presnap_yds', 1)) : null,
    ]],
    ['Team strength', [
      rt.elo != null ? row('Elo rating', rt.elo, vs('elo', 0)) : null,
      pm.momentum_term ? row('Momentum', pm.momentum_term, streakDetail) : null,
    ]],
    ['Adjustments', [
      row('Home-field advantage', pm.hfa_term, hfaDetail),
      row('QB health', pm.qb_term, qbDetail),
      row('Flex Health', pm.skill_term, skillDetail),
    ]],
  ].map(([name, rows]) => {
    const terms = rows.filter(Boolean);
    return { name, terms, sum: terms.reduce((s, t) => s + t.term, 0) };
  }).filter(g => g.terms.length);
  // Bars are scaled to the largest group, half the track each side of zero.
  const maxAbs = Math.max(...groups.map(g => Math.abs(g.sum)), 1e-9);

  return `<div class="power-breakdown small">
    <div class="pb-caption">${caption}</div>
    ${groups.map(g => {
      const w = 50 * Math.abs(g.sum) / maxAbs;
      return `<details class="pb-group"><summary><span class="pb-chev" aria-hidden="true">&rsaquo;</span><span class="pb-name">${g.name}</span>
          <span class="pb-bar"><i class="${g.sum >= 0 ? 'pos' : 'neg'}" style="left:${g.sum >= 0 ? 50 : 50 - w}%;width:${w}%"></i></span>
          <span class="num ${signCls(g.sum)}">${signed(g.sum, 3)}</span></summary>
        <div class="pb-terms">${g.terms.map(t => `<div class="pb-term"><span>${t.label}</span><span class="num ${signCls(t.term)}">${signed(t.term, 4)}</span>
          <span class="pb-why muted">${t.detail}</span></div>`).join('')}</div>
      </details>`;
    }).join('')}
  </div>`;
}

// Scores any selection against the week's stored simulation (kv pool_sim), live in the page, with the same rule the engine
// uses: more correct than the best opponent wins; tied at the top is decided by the closest tiebreak guess (split if equal).
const PoolSim = {
  _decoded: null,
  _bytes(b64) { const s = atob(b64); const a = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) a[i] = s.charCodeAt(i); return a; },
  decode(sim) {
    if (!sim) return null;
    if (this._decoded && this._decoded.generated === sim.generated) return this._decoded;
    const d = { generated: sim.generated, n: sim.n, games: sim.games, home: sim.home, fav: sim.fav, locked: sim.locked,
      bpr: sim.bytes_per_row, out: this._bytes(sim.outcomes), maxOpp: this._bytes(sim.max_opp), dmin: this._bytes(sim.dmin),
      kmin: this._bytes(sim.kmin), total: this._bytes(sim.total) };
    this._decoded = d;
    return d;
  },
  // picks = {game_id: {pick}} (in-app picks). Open games without a pick count as the favorite (and are counted in `unpicked`);
  // a locked game without a pick scores nothing. Returns { pWin, unpicked } or null if the simulation isn't available.
  winChance(sim, picks, guess) {
    const d = this.decode(sim);
    if (!d) return null;
    const G = d.games.length;
    const homePick = new Int8Array(G);          // 1 = picked home, 0 = picked away, -1 = no pick (scores nothing)
    let unpicked = 0;
    for (let g = 0; g < G; g++) {
      const p = (picks[d.games[g]] || {}).pick;
      if (p) homePick[g] = p === d.home[g] ? 1 : 0;
      else if (d.locked[g]) homePick[g] = -1;
      else { homePick[g] = d.fav[g] === d.home[g] ? 1 : 0; unpicked++; }
    }
    let win = 0;
    for (let i = 0; i < d.n; i++) {
      let c = 0;
      const base = i * d.bpr;
      for (let g = 0; g < G; g++) {
        if (homePick[g] < 0) continue;
        const homeWon = (d.out[base + (g >> 3)] >> (7 - (g & 7))) & 1;
        if (homeWon === homePick[g]) c++;
      }
      const mx = d.maxOpp[i];
      if (c > mx) win += 1;
      else if (c === mx) {
        const dist = Math.abs(guess - d.total[i]);
        if (dist < d.dmin[i]) win += 1;
        else if (dist === d.dmin[i]) win += 1 / (d.kmin[i] + 1);
      }
    }
    return { pWin: win / d.n, unpicked };
  },
};

// Summary line for the pool optimizer (nflhub/sources/pool_recommend.py): win chance, dollars, tiebreaker.
// The tiebreaker total you entered for this recommendation's week (kv pool_tiebreak), or null.
function tbEntered(rec, tbStore) {
  const v = tbStore ? tbStore[`${rec.season}-${rec.week}`] : null;
  return v == null ? null : +v;
}

function poolOptimizerSummaryHtml(rec, picks, simPayload, tbStore) {
  const pct = v => (100 * v).toFixed(1) + '%';
  const af = rec.all_favorites || {};
  const ups = Object.values(rec.games || {}).filter(g => g.contrarian && !g.locked);
  const nLocked = Object.values(rec.games || {}).filter(g => g.locked).length;
  // CBS status: compare the CBS picks (from the last live-tab/CBS read) with the picks currently saved in this app.
  const recGames = Object.entries(rec.games || {});
  const cbsCount = recGames.filter(([, g]) => g.cbs_pick).length;
  const mismatched = recGames.filter(([gid, g]) => ((picks[gid] || {}).pick || null) !== (g.cbs_pick || null)).length;
  // Open games where the saved pick differs from the optimizer's: the teams taken instead of the recommendation.
  const instead = recGames.filter(([gid, g]) => !g.locked && (picks[gid] || {}).pick && picks[gid].pick !== g.pick).map(([gid]) => esc(picks[gid].pick));
  const gen = rec.generated ? new Date(rec.generated).toLocaleString([], { weekday: 'short', hour: 'numeric', minute: '2-digit' }) : '';
  // Who can reach the top score, how often they'd be tied with you there, and their Monday-night tiebreak habits.
  const cont = rec.contenders || [];
  const contHtml = cont.length ? `<details class="small" style="margin-top:8px;" open>
      <summary><strong>Contenders</strong> &mdash; you are within one pick of the lead going into the last game day; who else can reach the top score, and how they guess the tiebreaker</summary>
      <table class="small" style="margin-top:4px;"><thead><tr><th>Entrant</th><th class="num">Correct so far</th><th class="num">Chance at the top</th>
        <th class="num">Chance tied with you</th><th>Tiebreaker habit</th></tr></thead><tbody>
        ${cont.map(c => `<tr><td>${esc(c.name)}</td><td class="num">${c.correct_so_far != null ? c.correct_so_far : '&mdash;'}</td>
          <td class="num">${pct(c.p_top)}</td><td class="num">${pct(c.p_tie_me)}</td>
          <td>${c.tiebreak_revealed != null ? `guessed <strong>${c.tiebreak_revealed}</strong>` : esc(c.tiebreak_habit)}</td></tr>`).join('')}
      </tbody></table>
      <div class="muted small">An entrant who repeats the same number most weeks is simulated repeating it. Names are shortened.</div></details>` : '';
  const entered = tbEntered(rec, tbStore);
  const guess = entered != null ? entered : ((rec.selection && rec.selection.tiebreak_used != null) ? rec.selection.tiebreak_used : rec.tiebreak_guess);
  const live = PoolSim.winChance(simPayload, picks, guess);
  const sel = live ? { p_win: live.pWin, unpicked: live.unpicked } : rec.selection;
  const gain = 100 * (rec.p_win - (af.p_win || 0));
  const info = `20,000 simulated weeks from the market odds and this pool's pick tendencies (${rec.inputs.entrants} entrants, ${rec.inputs.history_weeks.length} weeks of history). Optimizes this week's win chance only; the season pot is not considered. Each game's impact is how much the win chance drops if only that pick is switched.${nLocked ? ' Locked games keep your saved pick and their result; only the open games and the tiebreaker are re-optimized.' : ''}`;
  const ups_ = ups.map(g => {
    // green = you've selected this team; red = you've selected the opponent; plain = no selection yet (in-app picks, live)
    const gid = Object.keys(rec.games).find(k => rec.games[k] === g);
    const mine = (picks[gid] || {}).pick;
    const cls = !mine ? '' : (mine === g.pick ? 'result-good' : 'result-bad');
    return `<span class="${cls}" title="${mine ? (mine === g.pick ? 'You have this pick' : 'You have ' + esc(mine) + ' instead') : 'No selection yet'}">${esc(g.pick)}</span>`;
  }).join(', ');
  const tile = (label, value, sub, { tone = '', title = '' } = {}) => `<div class="tile${tone ? ' ' + tone : ''}"${title ? ` title="${esc(title)}"` : ''}>
    <div class="tile-label">${label}</div><div class="tile-value">${value}</div>${sub ? `<div class="tile-sub">${sub}</div>` : ''}</div>`;
  return `<div class="tiles">
      ${tile('Optimizer card', pct(rec.p_win), `${gain >= 0 ? '+' : ''}${gain.toFixed(1)}% vs. all favorites (${pct(af.p_win || 0)})`, { title: info })}
      ${sel ? tile('Your card', pct(sel.p_win), instead.length ? `differs on ${instead.join(', ')}` : (sel.unpicked ? `${sel.unpicked} unpicked count as favorites` : '')) : ''}
      ${tile(ups.length === 1 ? 'Upset pick' : 'Upset picks', ups.length ? ups_ : 'None', ups.length ? 'underdogs to take' : '')}
      ${tile('Tiebreaker', esc(String(rec.tiebreak_guess)), 'total points, last game')}
      ${tile('CBS', cbsCount === 0 ? 'Empty' : mismatched ? 'Mismatch' : 'Match', gen ? `updated ${esc(gen)}` : '', {
        tone: cbsCount === 0 ? 'bad' : mismatched ? 'warn' : 'good',
        title: cbsCount === 0 ? 'No CBS picks read yet' : mismatched ? `${mismatched} game(s) differ between this app and CBS` : 'CBS picks match this app' })}
    </div>
    ${contHtml}`;
}

const Pickem = {
  render(ctx, mode = 'ml') {
    if (mode === 'ml') this._renderCards(ctx);
    else this._renderAtsCards(ctx);
  },

  _renderCards(ctx) {
    const M = PICK_MODES.ml;
    const { week, games, odds, hist } = ctx;
    const picks = ctx[M.picksKey] || {};
    const poolRecWeek = (ctx.poolRec && ctx.poolRec.week === week) ? ctx.poolRec : null;
    const elway = ctx.elway || {};
    const injuries = ctx.injuries || {};
    const spreadHist = ctx.spreadHist || {};
    const elwayQb1 = ctx.elwayQb1 || {};
    const depthChart = ctx.qbDepthChart || {};
    const teamRatings = ctx.teamRatings || null;
    const bucketRanks = computeBucketRanks(ctx);
    const records = (teamRatings && teamRatings.team_records) || {};
    const recordLabel = team => { const r = records[team]; return r ? ` <span class="team-record">(${r.wins}-${r.losses}${r.ties ? '-' + r.ties : ''})</span>` : ''; };

    const gutPicks = ctx.gutPicks || {};

    // The pool's tiebreaker is the total points of the week's last game (Monday night). The optimizer's guess for it
    // is shown as an extra box on that card, mirroring the CBS tiebreaker field.
    const tbGameId = poolRecWeek ? (poolRecWeek.tiebreak_game_id || (games.length ? games[games.length - 1].game_id : null)) : null;
    const items = games.map(g => {
      const o = odds[g.game_id] || {};
      const matchup = matchupFor(teamRatings, g.home, g.away);
      const pm = matchup && matchup.power_model;
      const move = lineMovement(spreadHist[g.game_id]);
      const staleHome = elwayStaleQb(g.home, elwayQb1, injuries);
      const staleAway = elwayStaleQb(g.away, elwayQb1, injuries);
      const elRaw = elway[g.game_id];
      const el = elRaw ? { ...elRaw, _home: g.home, _away: g.away } : null;
      const elwayFav = elwayFavLabel(el, g.home, g.away);
      const effSpread = frozenSpread(o.spread, spreadHist[g.game_id], g.kickoff);
      const hasLine = effSpread != null;
      const favTeam = !hasLine ? null : (effSpread <= 0 ? g.home : g.away);
      const dogTeam = favTeam == null ? null : (favTeam === g.home ? g.away : g.home);
      // Favorite's own line always shown negative (betting convention), regardless of
      // which side it is -- effSpread itself is HOME-spread-signed (negative = home
      // favored), so an away favorite needs the sign flipped here.
      const favLabel = !hasLine ? '—' : (effSpread === 0 ? 'Pick’em' : `${favTeam} ${-Math.abs(effSpread)}`);
      const mine = (picks[g.game_id] || {}).pick;
      const mineIsDog = mine && dogTeam && mine === dogTeam;

      // Gut-pick lock: a game that hasn't started, has no gut pick yet, and has no existing
      // pick shows ONLY teams/records/QB chip/weather chip/venue plus the pick buttons --
      // nothing from the market, ELWAY, History, Power Model, or Details until a team is
      // clicked. That first click is recorded once as the gut pick (never changed again) and
      // also saved as the real pick (changeable as usual). Past weeks, started games, and
      // games already picked before this feature existed are never locked.
      const gut = gutPicks[g.game_id];
      const gutLocked = !ctx.isPastWeek && g.state !== 'in' && g.state !== 'post' && !gut && !mine;
      if (gutLocked) {
        const gutBtn = team => `<button data-act="gutpick" data-week="${week}" data-game="${g.game_id}"
          data-team="${team}" data-home="${g.home}" data-away="${g.away}"
          data-spread="${hasLine ? effSpread : ''}">${team}</button>`;
        // On the slate the gut call takes over the row: the same buttons, big, with the record.
        const bigGutBtn = team => {
          const r = records[team];
          return `<button class="blind-btn" data-act="gutpick" data-week="${week}" data-game="${g.game_id}"
            data-team="${team}" data-home="${g.home}" data-away="${g.away}" data-spread="${hasLine ? effSpread : ''}"
            aria-label="Gut pick: ${team}"><span class="blind-team">${team}</span><span class="blind-rec">${r ? `${r.wins}-${r.losses}${r.ties ? '-' + r.ties : ''}` : ''}</span></button>`;
        };
        return Object.assign(Slate.row({
          id: g.game_id, g, matchupHtml: `${g.away}${recordLabel(g.away)} @ ${g.home}${recordLabel(g.home)}`,
          tags: [matchup ? weatherChip(matchup.weather) : '', neutralChipHtml(matchup)],   // QB injuries: in the pane only
          blind: [bigGutBtn(g.away), bigGutBtn(g.home)],
        }), { pane: `<div class="game-card">
          <div class="game-card-head">
            <span class="muted">${fmtLocal(g.kickoff, false)}</span>
            <span class="matchup">${g.away}${recordLabel(g.away)} @ ${g.home}${recordLabel(g.home)}</span>
            ${matchup ? weatherChip(matchup.weather) : ''}
          </div>
          ${venueRowHtml(matchup, g.away, g.home, injuries, depthChart)}
          <div class="game-card-pick">
            ${gutBtn(g.away)} ${gutBtn(g.home)}
            <span class="game-card-mine muted small">Pick blind to lock in your gut call &mdash; the rest of the card loads once you do.</span>
          </div>
        </div>` });
      }

      // `live` tracks a game currently in progress the SAME way `postGame` tracks a final
      // one -- home_score/away_score are the real live score straight from ESPN regardless
      // of state, so the exact same win/loss math applies, just against a score that can
      // still change. Grading while live is deliberately "as of right now," not a
      // prediction of the final outcome -- a 4th-quarter lead can still flip, same as any
      // live scoreboard. The score-distribution likelihood caption (epaMatchupVizHtml's
      // sibling, see _drawDistChart's `final` param) stays postGame-only on purpose: "how
      // likely was this exact combination" only means something once the combination is
      // actually final, not mid-game.
      const postGame = g.state === 'post';
      const live = g.state === 'in';
      let result = null;
      if (postGame || live) {
        result = g.home_score > g.away_score ? g.home
          : g.away_score > g.home_score ? g.away : 'TIE';
      }
      const stateChip = liveStateChip(g, live, postGame);

      const histCell = hist && hasLine ? History.lookup(hist, Math.abs(effSpread), effSpread <= 0, !!(matchup && matchup.neutral_site)) : null;

      // Grading, once the game is final OR live (null = no verdict -- not started yet, or
      // nothing to compare). A tie/currently-tied grades neither side right nor wrong.
      const elwayHit = (postGame || live) && elwayFav && result !== 'TIE' ? elwayFav.team === result : null;
      const histHit = (postGame || live) && histCell && favTeam && result !== 'TIE' ? favTeam === result : null;
      const pmHit = (postGame || live) && pm && pm.favorite && result !== 'TIE' ? pm.favorite === result : null;
      const pickHit = (postGame || live) && mine && result !== 'TIE' ? mine === result : null;
      const tied = result === 'TIE';
      const resultClass = v => v === true ? 'result-good' : v === false ? 'result-bad' : '';

      const bucketRank = bucketRanks[g.game_id] || null;
      // Prefer the bucket the ranking itself used (computeBudget prefers the cross-book
      // average spread when available) over recomputing from o.spread alone — otherwise
      // the badge could name a different bucket than the rank next to it was computed in.
      const bucketLabel = bucketRank ? bucketRank.lab : (hasLine ? History.bucketLabel(Math.abs(effSpread)) : null);
      // Pool Monte Carlo recommendation for this game (only for the week it was built for)
      const poolRec = (ctx.poolRec && ctx.poolRec.week === week) ? ctx.poolRec : null;
      const mc = poolRec && poolRec.games ? poolRec.games[g.game_id] : null;
      const elwayFlip = hasLine && elwayFullDisagree(el, g.home, g.away, favTeam);
      const squidFlip = hasLine && pm && squidFullDisagree(pm.favorite, favTeam);

      // Highlight your own pick in the matchup: green for the favorite, yellow for an upset
      // (the market underdog). This replaces a separate "upset" chip.
      const teamSpan = team => {
        if (team !== mine) return team;
        return `<span class="${mineIsDog ? 'pick-dog' : 'pick-fav'}">${team}</span>`;
      };

      const btn = team => `<button data-act="${M.act}" data-week="${week}" data-game="${g.game_id}"
        data-team="${team}" data-spread="${hasLine ? effSpread : ''}"
        class="${mine === team ? 'primary' : ''}">${team}</button>`;

      const pts = v => (v < 10 ? v.toFixed(1) : Math.round(v)) + ' pts';
      // Open game: the live recommendation. Once the game has locked: the recommendation frozen from before kickoff,
      // coloured red/green once the game is under way, the same rule as ELWAY / History / Power Model.
      const frozenRec = poolRec && poolRec.frozen ? poolRec.frozen[g.game_id] : null;
      const shown = (mc && mc.locked) ? frozenRec : mc;
      const poolHit = (postGame || live) && shown && result !== 'TIE' ? shown.pick === result : null;
      const edgeChip = shown
        ? `<div class="${resultClass(poolHit)}" style="white-space:nowrap;"
             title="Take ${shown.pick} over ${shown.other}${mc && mc.locked ? ' (frozen from before kickoff)' : ''}. Impact: the simulated weekly win chance is ${pts(shown.impact_pts)} lower if only this pick is switched and every other pick stays optimized. The market gives the favorite ${(shown.p_favorite * 100).toFixed(0)}%; the pool is expected to take the favorite ${(shown.pool_favorite_share * 100).toFixed(0)}% of the time.">
             ${shown.pick} +${pts(shown.impact_pts)}</div>
           <div class="muted small">pool takes ${shown.favorite} ${(shown.pool_favorite_share * 100).toFixed(0)}%</div>`
        : '<span class="muted">&mdash;</span>';
      const mcMineNote = (mc && !mc.locked && mine && mine !== mc.pick)
        ? ` <span class="muted small">(optimizer: ${mc.pick}, +${pts(mc.impact_pts)} win chance vs your side)</span>` : '';
      // CBS is the official record: flag any pick that differs between this app and CBS
      const cbsFlag = !mc || !mc.flag ? '' : ({
        differs: `<span class="chip bad" title="This app has ${esc(mc.app_pick)} but the CBS pool shows ${esc(mc.cbs_pick)}. CBS is the official pick.">CBS has ${esc(mc.cbs_pick)} (app: ${esc(mc.app_pick)})</span>`,
        cbs_only: `<span class="chip warn" title="The CBS pool has a pick for this game that isn't saved in this app.">On CBS: ${esc(mc.cbs_pick)} (not saved here)</span>`,
        missing_on_cbs: `<span class="chip bad" title="This app has ${esc(mc.app_pick)} but the CBS pool shows no pick for this locked game.">No CBS pick!</span>`,
      })[mc.flag] || '';

      const chips = [
        elwayFlip ? `<span class="chip ${mine && mine === dogTeam ? 'good' : 'warn'}" title="ELWAY's avg-points model favors the OTHER team entirely, not just by a smaller or larger margin">ELWAY underdog</span>` : '',
        squidFlip ? `<span class="chip ${mine && mine === dogTeam ? 'good' : 'warn'}" title="The Power Model favors the OTHER team entirely, not just by a smaller or larger margin">Squid Underdog</span>` : '',
        shown && shown.contrarian ? `<span class="chip ${mine && mine === shown.pick ? 'good' : 'warn'}" title="The pool optimizer's pick is the underdog here: ${esc(shown.pick)} over ${esc(shown.other)}${mc && mc.locked ? ' (frozen from before kickoff)' : ''}. A calculated upset pick for the pool, not a market or model underdog flag.">Pool Pick</span>` : '',
        ...[[staleHome, g.home], [staleAway, g.away]].filter(([s]) => s).map(([s, t]) =>
          `<span class="chip bad" title="ELWAY's rating still assumes ${s.assumedName} at QB1 for ${t}, but our injury report lists him ${s.status}: ${esc(s.detail || '')}">ELWAY stale QB (${t})</span>`),
        matchup ? weatherChip(matchup.weather) : '',
      ];
      const matchupHtml = `${teamSpan(g.away)}${recordLabel(g.away)} @ ${teamSpan(g.home)}${recordLabel(g.home)}`;
      const resultCls = tied ? 'result-tie' : pickHit === true ? 'result-win' : pickHit === false ? 'result-loss' : '';
      // Before kickoff, a source leaning to the other team from the market is marked on the slate.
      const lean = team => (!postGame && !live && favTeam && team && team !== favTeam) ? ' dissent' : '';
      const row = Slate.row({
        id: g.game_id, g, matchupHtml, resultCls,
        line: [hasLine ? esc(favLabel) : '', move && move.deltaHome ? `moved ${move.deltaHome > 0 ? '+' : ''}${move.deltaHome.toFixed(1)}` : ''].filter(Boolean).join(' &middot; '),
        // QB injuries stay off the row (they're on the pane's venue line) to keep the slate readable.
        tags: [...chips, neutralChipHtml(matchup),
          cbsFlag,
          poolRecWeek && g.game_id === tbGameId ? '<span class="chip" title="The pool\'s tiebreaker is this game\'s total points; your guess is on its card">Tiebreaker</span>' : ''],
        cells: {
          Market: hasLine ? `${favTeam} ${pct(favTeam === g.home ? o.implied_home : o.implied_away)}` : null,   // frozen at kickoff; the score is in the status cell
          History: histCell ? `<span class="${resultClass(histHit)}">${favTeam} ${pct(histCell.su)}</span>` : null,
          ELWAY: elwayFav ? `<span class="${resultClass(elwayHit)}${lean(elwayFav.team)}">${elwayFav.team} ${pct(elwayFav.pct)}</span>` : null,
          'Power Model': pm && pm.favorite ? `<span class="${resultClass(pmHit)}${lean(pm.favorite)}">${pm.favorite} ${pct(pm.prob)}</span>` : null,
          'Pool optimizer': shown ? `<span class="${resultClass(poolHit)}${lean(shown.pick)}">${shown.pick} +${pts(shown.impact_pts)}</span>` : null,
        },
        pickHtml: `${btn(g.away)} ${btn(g.home)}`,
      });

      return Object.assign(row, { pane: `<div class="game-card">
        <div class="game-card-head">
          <span class="muted">${fmtLocal(g.kickoff, false)}</span>
          <span class="matchup">${matchupHtml}</span>
          ${stateChip}
          ${chips.join('')}
          ${lineMoveChip(move)}
        </div>
        ${scoreboardHtml(g)}
        ${venueRowHtml(matchup, g.away, g.home, injuries, depthChart)}
        ${liveSituationHtml(g, live)}
        ${hasLine ? `<div class="market-line">${esc(o.book ?? 'Market')}: ${favLabel}</div>` : ''}
        <div class="game-card-body">
          <div class="stat-block">
            <div class="stat-label">Market</div>
            <div>${hasLine ? `${favTeam} ${pct(favTeam === g.home ? o.implied_home : o.implied_away)}` : '—'}</div>
            ${move ? `<div class="muted small">opened ${signed(move.open)}</div>` : ''}
          </div>
          <div class="stat-block">
            <div class="stat-label">History</div>
            <div class="${resultClass(histHit)}">${histCell ? `${favTeam} ${pct(histCell.su)}` : '<span class="muted">—</span>'}</div>
            <div class="muted">${bucketLabel ? `${bucketLabel} bucket` : ' '}</div>
          </div>
          <div class="stat-block">
            <div class="stat-label">ELWAY</div>
            <div class="${resultClass(elwayHit)}">${elwayFav ? `${elwayFav.team} ${pct(elwayFav.pct)}` : '<span class="muted">—</span>'}</div>
            <div class="muted">${el && el.spread_home != null ? `implied ${signed(el.spread_home)}` : ' '}</div>
          </div>
          <div class="stat-block">
            <div class="stat-label" title="The Power Rankings composite (9 EPA/points/turnover/penalty stats) applied to this matchup, calibrated into a win probability from backtested accuracy at that confidence level (QB-injury games excluded from calibration). Backtesting found this does NOT beat the market -- a third data point alongside ELWAY/History, not a replacement.">Power Model</div>
            <div class="${resultClass(pmHit)}">${pm && pm.favorite ? `${pm.favorite} ${pct(pm.prob)}` : '<span class="muted">&mdash;</span>'}</div>
            <div class="muted">${pm ? `&Delta; ${pm.delta >= 0 ? '+' : ''}${pm.delta.toFixed(2)}` : ' '}</div>
          </div>
          <div class="stat-block">
            <div class="stat-label" title="The pool Monte Carlo: 20,000 simulated weeks of the market odds and this pool's picks, searching for the card that maximizes your chance of winning this week's prize. The season pot is not considered.">Pool optimizer</div>
            <div>${edgeChip}</div>
          </div>
          ${poolRecWeek && g.game_id === tbGameId ? `<div class="stat-block">
            <div class="stat-label" title="The pool's tiebreaker: the total points of this game. This is the optimizer's guess -- chosen together with the picks to maximize your chance of winning the week, using the posted total, the likely scoring distribution, and where the other entrants tend to guess.">Your tiebreaker: total points</div>
            <div><input type="number" min="0" max="200" step="1" inputmode="numeric" data-act="tb-input" data-week="${week}"
                  value="${tbEntered(poolRecWeek, ctx.poolTb) ?? ''}" placeholder="enter total" style="width:6.5em;"
                  title="Your tiebreaker guess. The win chance above uses this number; blank uses the optimizer's recommendation."></div>
            <div class="muted small">Optimizer recommends <strong>${poolRecWeek.tiebreak_guess}</strong></div>
            <div class="muted small">${poolRecWeek.tiebreak_posted_total != null ? `O/U ${poolRecWeek.tiebreak_posted_total}` : (o.total != null ? `O/U ${o.total}` : ' ')}${poolRecWeek.my_tiebreak != null ? ` &middot; yours on CBS: ${poolRecWeek.my_tiebreak}` : ''}${postGame ? ` &middot; final ${(+g.home_score || 0) + (+g.away_score || 0)}` : ''}</div>
          </div>` : ''}
        </div>
        <div class="game-card-pick">
          ${btn(g.away)} ${btn(g.home)}
          <span class="game-card-mine">${mine ? `Your pick: <strong class="${mineIsDog ? 'pick-dog' : 'pick-fav'}">${mine}</strong>${mcMineNote} ${cbsFlag}` : `<span class="muted">No pick yet</span> ${cbsFlag}`}</span>
        </div>
        <div class="game-card-details">
          <div class="game-card-matchup">
            <div class="stat-label" title="Each side's own offense (0-100 EPA scale) against the OTHER side's defense -- the 9-stat foundation every prediction on this card is built from, before any of the adjustments below.">EPA matchup</div>
            ${epaMatchupVizHtml(matchup, g.home, g.away)}
          </div>
          <div class="game-card-matchup">
            <div class="stat-label" title="Every term that moved delta for this matchup -- the 10-stat composite rating (9 rolling stats plus Elo) plus the 4 additive corrections on top of it -- see the Methodology tab for the full fit/weight for each.">Delta breakdown</div>
            ${powerModelBreakdownHtml(matchup, g.home, g.away)}
          </div>
          ${trendSectionHtml('ml', g)}
          ${hasLine && pm && pm.delta != null ? Agreement.similarHtml(
            (ctx.historicalPower && ctx.historicalPower.backtest_scatter) || [],
            -effSpread, pm.delta, { season: ctx.season, week, home: g.home, away: g.away }) : ''}
          ${gut ? `<div class="small" style="padding-top:8px;">Gut pick: <strong>${esc(gut.pick)}</strong>
            <span class="chip gut">GUT</span>
            <span class="muted"> &mdash; your first pick, made before anything else on this card was visible. It doesn't change even if your pick above does.</span></div>` : ''}
        </div>
      </div>` });
    });

    const made = Object.keys(picks).length;
    // The sidebar's game list reads this (Shell.renderGames).
    this._mlGames = items.map(i => ({ g: i.g, id: i.id, resultCls: i.resultCls }));
    Slate.render(document.getElementById(M.id), 'ml', {
      head: `<h2>${M.title} &mdash; ${made}/${games.length} made</h2>
        ${poolRecWeek ? poolOptimizerSummaryHtml(poolRecWeek, picks, ctx.poolSim, ctx.poolTb) : ''}`,
      columns: ['Market', 'History', 'ELWAY', 'Power Model', 'Pool optimizer'],
      items,
      onShow: id => drawTrendSection('ml', games.find(x => x.game_id === id), ctx),
      foot: `<details>
          <summary class="muted small">Chip legend</summary>
          <ul class="tablefoot muted">
            <li>Your pick is highlighted in the matchup: <span class="pick-fav">green</span> for the favorite, <span class="pick-dog">yellow</span> for an upset.</li>
            <li><strong>Market</strong> is the favorite's de-vigged win chance from the moneyline, frozen at kickoff.</li>
            <li><strong>History</strong> is how often favorites at this spread have won historically.</li>
            <li><strong>ELWAY</strong> is Nate Silver's Silver Bulletin forecasting model, transcribed weekly into a Google Sheet.</li>
            <li><strong>Power Model</strong> is the Power Rankings composite applied to this matchup and calibrated to a win probability; like ELWAY and History, it does not beat the market in backtests.</li>
            <li><strong>Pool optimizer</strong> shows its pick and how much the simulated weekly win chance drops if only that pick is switched.</li>
            <li>A <span class="pick-dog">yellow</span> number means that source picks the other team from the market.</li>
            <li><span class="chip warn">LIVE · Q3 4:12</span> / <span class="chip muted">Final</span>: the game is in progress or over.</li>
            <li><span class="chip muted">1st &amp; 10 at KC 35</span>: who has the ball during a live game, red inside the red zone.</li>
            <li><span class="chip warn">ELWAY underdog</span> / <span class="chip warn">Squid Underdog</span>: ELWAY or our Power Model favors the other team from the market, green if you took that team.</li>
            <li><span class="chip warn">Pool Pick</span>: the pool optimizer recommends the underdog in this game, green if you took it.</li>
            <li><span class="chip">Tiebreaker</span>: the pool's tiebreaker is this game's total points.</li>
            <li><span class="chip bad">CBS has / No CBS pick!</span> / <span class="chip warn">On CBS</span>: your pick here and the official CBS pool disagree, or one side has no pick.</li>
            <li><span class="chip warn">Neutral Site</span>: neither team gets home-field advantage.</li>
            <li><span class="chip warn">QB</span> (in the detail pane): a starting QB on the injury report, red for Out or IR.</li>
            <li><span class="chip bad">ELWAY stale QB</span>: ELWAY still rates that team with a QB1 our injury feed shows hurt.</li>
            <li><span class="chip good">Steam: +1.5</span>: the line has moved 1.5+ points in one direction this week (plain below that).</li>
            <li><span class="chip bad">Bad Weather</span>: the kickoff forecast has 20+ mph wind, 10+ mm precipitation, snow, or a high under 20&deg;F.</li>
            <li><span class="chip gut">GUT</span>: a game's numbers stay hidden until your first click, which is saved once as your gut pick.</li>
            <li>Once a game starts, each source turns <span class="result-good">green</span> or <span class="result-bad">red</span> by whether its side is winning, and the row is tinted by your own pick.</li>
          </ul>
        </details>`,
    });
  },

  // Score-distribution bar chart for one ATS card's details dropdown -- lazy-rendered on
  // first <details> open (not eagerly for all ~14-16 games every reload): Plotly can't size
  // itself correctly into a hidden (closed <details>) container, and there's no reason to
  // pay for charts nobody expands anyway.
  // `final` (optional, {homeScore, awayScore}): once the game's over, highlights the bar
  // matching each side's actual final score and writes a figure caption with (a) the
  // modeled joint likelihood of that exact combination -- home_pct/away_pct are independent
  // by construction (see build_score_distributions()'s own docstring), so that's just each
  // side's own percentage multiplied together, same independence assumption the model
  // itself already makes to get a win probability out of two separate curves -- and (b)
  // where that likelihood RANKS against every other outcome the model considered (the top
  // N% most likely), a more useful "how accurate was this" read than the raw percentage
  // alone, since raw joint probabilities over a ~30x30 grid are small numbers even for the
  // single most likely outcome. Either side's actual score can be absent from its own pct
  // array entirely -- score_dist_to_whole_percentages() only keeps bins that round to >=1%,
  // so a score the model considered a true long shot simply isn't drawn; the caption calls
  // that out explicitly instead of silently reading as "0% chance."
  _drawDistChart(divId, sd, home, away, final) {
    const el = document.getElementById(divId);
    if (!el || el._distDrawn) return;
    el._distDrawn = true;
    const cs = getComputedStyle(document.documentElement);
    const cssVar = name => cs.getPropertyValue(name).trim();
    const colors = { text: cssVar('--text'), dim: cssVar('--dim'), line: cssVar('--line'),
                      panel: cssVar('--panel2'), home: cssVar('--accent'), away: cssVar('--warn'), good: cssVar('--good') };
    // Away mirrored onto negative x, home on positive x -- separates the two curves instead
    // of overlapping them. Points can never actually be negative, so the sign here is purely
    // a left/right layout trick; tickvals/ticktext below relabel every tick back to its real
    // (always non-negative) point value so nothing reads as an actual negative score.
    const trace = (pts, label, mode, color, sign, actualScore) => ({
      name: `${label} (mode ${mode})`,
      x: pts.map(d => sign * d.points), y: pts.map(d => d.pct),
      customdata: pts.map(d => d.points), type: 'bar',
      opacity: pts.map(d => actualScore != null && d.points === actualScore ? 1 : 0.55),
      marker: {
        color: pts.map(d => actualScore != null && d.points === actualScore ? colors.good : color),
        line: { color: colors.text, width: pts.map(d => actualScore != null && d.points === actualScore ? 1.5 : 0) },
      },
      hovertemplate: `${label} %{customdata} pts: %{y}%<extra></extra>`,
    });
    const homeScore = final ? final.homeScore : null, awayScore = final ? final.awayScore : null;
    const maxPts = Math.max(...sd.home_pct.map(d => d.points), ...sd.away_pct.map(d => d.points));
    const tickMax = Math.ceil((maxPts + 1) / 10) * 10;
    const tickvals = [], ticktext = [];
    for (let v = -tickMax; v <= tickMax; v += 10) { tickvals.push(v); ticktext.push(String(Math.abs(v))); }
    Plotly.react(divId, [
      trace(sd.away_pct, away, sd.away_mode, colors.away, -1, awayScore),
      trace(sd.home_pct, home, sd.home_mode, colors.home, 1, homeScore),
    ], {
      autosize: true, margin: { l: 44, r: 12, t: 8, b: 36 },
      paper_bgcolor: 'transparent', plot_bgcolor: 'transparent',
      font: { color: colors.text, size: 11 },
      xaxis: { title: { text: `${away} ←  points  → ${home}` }, gridcolor: colors.line, color: colors.dim,
               tickfont: { size: 10 }, tickvals, ticktext, zeroline: true, zerolinecolor: colors.dim },
      yaxis: { title: { text: '% chance' }, gridcolor: colors.line, color: colors.dim, tickfont: { size: 10 } },
      legend: { orientation: 'h', x: 0, y: 1.15, font: { color: colors.text, size: 11 } },
      hoverlabel: { bgcolor: colors.panel, bordercolor: colors.line, font: { color: colors.text, size: 11 } },
    }, { responsive: true, displaylogo: false, modeBarButtonsToRemove: ['lasso2d', 'select2d'] });

    const captionEl = document.getElementById(`${divId}-caption`);
    if (!captionEl || !final) return;
    const homeHit = sd.home_pct.find(d => d.points === homeScore);
    const awayHit = sd.away_pct.find(d => d.points === awayScore);
    // Full joint grid available from what's actually drawn (the outer product of the two
    // displayed marginals) -- used to rank the actual result against every OTHER outcome
    // the model considered, not just state its own raw probability in isolation. totalMass
    // is always exactly 100 (each side's own pct list already sums to exactly 100 via
    // Hamilton apportionment, see score_dist_to_whole_percentages()) -- kept as a variable
    // rather than a hardcoded 100 only so this stays correct if that guarantee ever changes.
    const jointGrid = [];
    let totalMass = 0;
    sd.home_pct.forEach(h => sd.away_pct.forEach(a => {
      const p = h.pct * a.pct / 100;
      jointGrid.push(p);
      totalMass += p;
    }));
    if (homeHit && awayHit) {
      const joint = homeHit.pct * awayHit.pct / 100;
      const hdrPct = totalMass ? 100 * jointGrid.filter(p => p >= joint).reduce((s, p) => s + p, 0) / totalMass : null;
      captionEl.textContent = `Final ${away} ${awayScore} – ${home} ${homeScore}: modeled likelihood of this ` +
        `exact combination ≈ ${joint < 0.1 ? '<0.1' : joint.toFixed(joint < 1 ? 2 : 1)}% ` +
        `(${away} ${awayScore}: ${awayHit.pct}% × ${home} ${homeScore}: ${homeHit.pct}%)` +
        (hdrPct != null ? ` -- ranked among the model's own top ${hdrPct < 0.1 ? '<0.1' : hdrPct.toFixed(1)}% most likely outcomes ` +
          `(lower = this is close to what the model expected; higher = a real surprise).` : '.');
    } else {
      // Each side's own pct list already sums to exactly 100 (Hamilton apportionment, see
      // score_dist_to_whole_percentages()'s own docstring) -- a point value with NO entry
      // rounded to a true zero, not just "small," so there's no real tail-mass number left
      // to quote here. The honest, still-quantitative version of "how much of a long shot"
      // is relative to what WAS drawn: this fell below every bar the model actually showed.
      const missing = [];
      if (!awayHit) missing.push(`${away}'s ${awayScore}`);
      if (!homeHit) missing.push(`${home}'s ${homeScore}`);
      captionEl.textContent = `Final ${away} ${awayScore} – ${home} ${homeScore}: ` +
        `${missing.join(' and ')} ${missing.length > 1 ? "weren't" : "wasn't"} on the modeled ` +
        `distribution at all -- rounds to a true 0%, rarer than every single outcome the ` +
        `model actually drew for ${missing.length > 1 ? 'either side' : missing[0].split("'")[0]}, ` +
        `not just "too small to see."`;
    }
  },

  _renderAtsCards(ctx) {
    const M = PICK_MODES.ats;
    const { week, games, odds, hist } = ctx;
    const picks = ctx[M.picksKey] || {};
    const elway = ctx.elway || {};
    const injuries = ctx.injuries || {};
    const spreadHist = ctx.spreadHist || {};
    const elwayQb1 = ctx.elwayQb1 || {};
    const depthChart = ctx.qbDepthChart || {};
    const teamRatings = ctx.teamRatings || null;
    const records = (teamRatings && teamRatings.team_records) || {};
    const recordLabel = team => { const r = records[team]; return r ? ` <span class="team-record">(${r.wins}-${r.losses}${r.ties ? '-' + r.ties : ''})</span>` : ''; };

    // Favorite's own line always shown negative (betting convention) -- spreadHome is
    // HOME-spread-signed, so an away favorite needs the sign flipped here.
    const spreadFavLabel = (spreadHome, home, away) =>
      spreadHome == null ? null : { team: spreadHome <= 0 ? home : away, label: spreadHome === 0 ? 'Pick’em' : `${spreadHome <= 0 ? home : away} ${-Math.abs(spreadHome)}` };

    const charts = {};   // game id -> its score-distribution chart, drawn when the game shows in the pane

    const items = games.map(g => {
      const o = odds[g.game_id] || {};
      const matchup = matchupFor(teamRatings, g.home, g.away);
      const sd = matchup && matchup.score_distribution;
      const move = lineMovement(spreadHist[g.game_id]);
      const staleHome = elwayStaleQb(g.home, elwayQb1, injuries);
      const staleAway = elwayStaleQb(g.away, elwayQb1, injuries);
      const elRaw = elway[g.game_id];
      const el = elRaw ? { ...elRaw, _home: g.home, _away: g.away } : null;
      const effSpread = frozenSpread(o.spread, spreadHist[g.game_id], g.kickoff);
      const hasLine = effSpread != null;
      const favTeam = !hasLine ? null : (effSpread <= 0 ? g.home : g.away);
      const dogTeam = favTeam == null ? null : (favTeam === g.home ? g.away : g.home);
      const favLabel = !hasLine ? '—' : (effSpread === 0 ? 'Pick’em' : `${favTeam} ${-Math.abs(effSpread)}`);
      const mine = (picks[g.game_id] || {}).pick;
      const mineIsDog = mine && dogTeam && mine === dogTeam;

      const postGame = g.state === 'post';
      const live = g.state === 'in';
      const stateChip = liveStateChip(g, live, postGame);

      // ATS grading is "did this side COVER the market spread," not who won SU. PUSH grades
      // no side right or wrong, same spirit as SU's TIE handling on the Moneyline cards.
      // Live uses the exact same margin-vs-spread math against the CURRENT score -- "as of
      // right now," not a prediction of the final cover, same as the Moneyline card's own
      // live grading.
      let result = null;
      if ((postGame || live) && hasLine) {
        const favMargin = (effSpread <= 0 ? 1 : -1) * (g.home_score - g.away_score);
        const edge = favMargin - Math.abs(effSpread);
        result = Math.abs(edge) < 1e-9 ? 'PUSH' : (edge > 0 ? favTeam : dogTeam);
      }

      const elwaySf = el ? spreadFavLabel(el.spread_home, g.home, g.away) : null;
      const prSf = sd ? spreadFavLabel(sd.spread, g.home, g.away) : null;
      const histCell = hist && hasLine ? History.lookup(hist, Math.abs(effSpread), effSpread <= 0, !!(matchup && matchup.neutral_site)) : null;

      const elwayHit = (postGame || live) && elwaySf && result !== 'PUSH' ? elwaySf.team === result : null;
      const histHit = (postGame || live) && histCell && favTeam && result !== 'PUSH' ? favTeam === result : null;
      const prHit = (postGame || live) && prSf && result !== 'PUSH' ? prSf.team === result : null;
      const pickHit = (postGame || live) && mine && result !== 'PUSH' ? mine === result : null;
      // A push IS a real resolution (nobody covered), not "not graded yet" -- without this
      // the card looked identical either way. Reuses ATS's own margin-vs-spread result, NOT
      // the raw score (that's the Moneyline card's "tied" concept, a different question --
      // see the earlier decision not to conflate the two).
      const pushed = result === 'PUSH';
      const resultClass = v => v === true ? 'result-good' : v === false ? 'result-bad' : '';

      const ouLabel = postGame && o.total != null
        ? (g.home_score + g.away_score > o.total ? `Over ${o.total}`
           : g.home_score + g.away_score < o.total ? `Under ${o.total}` : `Push ${o.total}`)
        : `O/U ${o.total ?? '—'}`;

      const elwayFlip = hasLine && elwayFullDisagree(el, g.home, g.away, favTeam);
      const squidFlip = hasLine && prSf && squidFullDisagree(prSf.team, favTeam);

      const btn = team => `<button data-act="${M.act}" data-week="${week}" data-game="${g.game_id}"
        data-team="${team}" data-spread="${hasLine ? effSpread : ''}"
        class="${mine === team ? 'primary' : ''}">${team}</button>`;

      const distChartId = `ats-dist-${g.game_id}`;
      if (sd) charts[g.game_id] = {
        id: distChartId, sd, home: g.home, away: g.away,
        final: postGame ? { homeScore: g.home_score, awayScore: g.away_score } : null,
      };

      const chips = [
        elwayFlip ? `<span class="chip ${mine && mine === dogTeam ? 'good' : 'warn'}" title="ELWAY's avg-points model favors the OTHER team entirely, not just by a smaller or larger margin">ELWAY underdog</span>` : '',
        squidFlip ? `<span class="chip ${mine && mine === dogTeam ? 'good' : 'warn'}" title="The Power Ranking favors the OTHER team entirely, not just by a smaller or larger margin">Squid Underdog</span>` : '',
        ...[[staleHome, g.home], [staleAway, g.away]].filter(([s]) => s).map(([s, t]) =>
          `<span class="chip bad" title="ELWAY's rating still assumes ${s.assumedName} at QB1 for ${t}, but our injury report lists him ${s.status}: ${esc(s.detail || '')}">ELWAY stale QB (${t})</span>`),
        matchup ? weatherChip(matchup.weather) : '',
      ];
      const matchupHtml = `${g.away}${recordLabel(g.away)} @ ${g.home}${recordLabel(g.home)}`;
      const lean = team => (!postGame && !live && favTeam && team && team !== favTeam) ? ' dissent' : '';
      const row = Slate.row({
        id: g.game_id, g, matchupHtml,
        resultCls: pushed ? 'result-tie' : pickHit === true ? 'result-win' : pickHit === false ? 'result-loss' : '',
        line: move && move.deltaHome ? `moved ${move.deltaHome > 0 ? '+' : ''}${move.deltaHome.toFixed(1)}` : '',
        // QB injuries stay off the row (they're on the pane's venue line) to keep the slate readable.
        tags: [...chips, neutralChipHtml(matchup),
          mineIsDog ? `<span class="chip warn">${M.dogChip}</span>` : ''],
        cells: {
          Market: hasLine ? esc(favLabel) : null,   // frozen at kickoff; the score is in the status cell
          ELWAY: elwaySf ? `<span class="${resultClass(elwayHit)}${lean(elwaySf.team)}">${esc(elwaySf.label)}</span>` : null,
          History: histCell && histCell.ats != null ? `<span class="${resultClass(histHit)}">${favTeam} ${pct(histCell.ats)}</span>` : null,
          'Power Ranking': prSf ? `<span class="${resultClass(prHit)}${lean(prSf.team)}">${esc(prSf.label)}</span>` : null,
        },
        pickHtml: `${btn(g.away)} ${btn(g.home)}`,
      });

      return Object.assign(row, { pane: `<div class="game-card">
        <div class="game-card-head">
          <span class="muted">${fmtLocal(g.kickoff, false)}</span>
          <span class="matchup">${matchupHtml}</span>
          ${stateChip}
          ${chips.join('')}
          ${lineMoveChip(move)}
        </div>
        ${scoreboardHtml(g)}
        ${venueRowHtml(matchup, g.away, g.home, injuries, depthChart)}
        ${liveSituationHtml(g, live)}
        <div class="game-card-body">
          <div class="stat-block">
            <div class="stat-label">Market</div>
            <div>${favLabel}</div>
            <div class="muted">${ouLabel}</div>
          </div>
          <div class="stat-block">
            <div class="stat-label">ELWAY</div>
            <div class="${resultClass(elwayHit)}">${elwaySf ? elwaySf.label : '<span class="muted">—</span>'}</div>
            <div class="muted">${el && el.total != null ? `O/U ${el.total}` : ' '}</div>
          </div>
          <div class="stat-block">
            <div class="stat-label">History</div>
            <div class="${resultClass(histHit)}">${histCell && histCell.ats != null ? `${favTeam} ${pct(histCell.ats)}` : '<span class="muted">—</span>'}</div>
            <div class="muted">${histCell ? 'covers historically' : ' '}</div>
          </div>
          <div class="stat-block">
            <div class="stat-label" title="Each side's most likely single score from team_ratings.py's score-distribution pipeline (predict_points(), bias-corrected for home/away and favorite/underdog, reshaped to match real historical NFL scoring frequency since the 2015 PAT-distance rule change, and calibrated so its implied win probability matches the Power Model pick exactly). Backtesting found predict_points() does NOT beat the market -- descriptive context, not a replacement. Frozen at kickoff, like the market line.">Power Ranking</div>
            <div class="${resultClass(prHit)}">${prSf ? prSf.label : '<span class="muted">—</span>'}</div>
            <div class="muted">${sd ? `O/U ${sd.total}` : ' '}</div>
          </div>
        </div>
        <div class="game-card-pick">
          ${btn(g.away)} ${btn(g.home)}
          <span class="game-card-mine">${mine ? `Your pick: <strong>${mine}</strong>${mineIsDog ? ` <span class="chip warn">${M.dogChip}</span>` : ''}` : '<span class="muted">No pick yet</span>'}</span>
        </div>
        <div class="game-card-details">
          ${matchup ? `<div class="game-card-matchup">
            <div class="stat-label" title="Each side's own offense (0-100 EPA scale) against the OTHER side's defense -- the 9-stat foundation every prediction on this card is built from.">EPA matchup</div>
            ${epaMatchupVizHtml(matchup, g.home, g.away)}
          </div>` : ''}
          ${matchup ? `<div class="game-card-matchup">
            <div class="stat-label" title="Every term that moved delta for this matchup -- the 10-stat composite rating (9 rolling stats plus Elo) plus the 4 additive corrections on top of it -- see the Methodology tab for the full fit/weight for each.">Delta breakdown</div>
            ${powerModelBreakdownHtml(matchup, g.home, g.away)}
          </div>` : ''}
          ${matchup ? `<div class="game-card-matchup">
            <div class="stat-label" title="Own-offense-vs-opponent-defense point projection plus the live forecast for outdoor stadiums within the ~16-day window. Descriptive context only -- backtesting found neither beats the market total.">Projected Score + Forecast</div>
            ${forecastHtml(matchup, g.home, g.away)}
          </div>` : ''}
          ${sd ? `<div class="game-card-matchup">
            <div class="stat-label" title="Each side's full predicted score distribution -- raw model curve reshaped to match real historical NFL scoring frequency, calibrated so the implied win probability matches the Power Model pick.">Point Distribution</div>
            <div id="${distChartId}" class="dist-chart"></div>
            <div id="${distChartId}-caption" class="muted small dist-caption"></div>
          </div>` : ''}
          ${trendSectionHtml('ats', g)}
        </div>
      </div>` });
    });

    const made = Object.keys(picks).length;
    Slate.render(document.getElementById(M.id), 'ats', {
      head: `<h2>${M.title} &mdash; ${made}/${games.length} made</h2>`,
      columns: ['Market', 'ELWAY', 'History', 'Power Ranking'],
      items,
      // The score-distribution chart needs its node in place and sized, so it's drawn when the
      // game shows in the pane.
      onShow: id => {
        const c = charts[id];
        if (c) this._drawDistChart(c.id, c.sd, c.home, c.away, c.final);
        drawTrendSection('ats', games.find(x => x.game_id === id), ctx);
      },
      foot: `<details>
          <summary class="muted small">Chip legend</summary>
          <ul class="tablefoot muted">
            <li>Market, ELWAY and Power Ranking show each source's own spread; History shows the historical ATS cover rate.</li>
            <li><strong>ELWAY</strong> is Nate Silver's Silver Bulletin forecasting model, transcribed weekly into a Google Sheet.</li>
            <li><strong>Power Ranking</strong> shows each side's most likely single score from the score distribution charted in the detail pane, frozen at kickoff.</li>
            <li>A <span class="pick-dog">yellow</span> number means that source favors the other team from the market.</li>
            <li><span class="chip warn">LIVE · Q3 4:12</span> / <span class="chip muted">Final</span>: the game is in progress or over.</li>
            <li><span class="chip muted">1st &amp; 10 at KC 35</span>: who has the ball during a live game, red inside the red zone.</li>
            <li><span class="chip warn">ELWAY underdog</span> / <span class="chip warn">Squid Underdog</span>: ELWAY or our Power Ranking favors the other team from the market, green if you took that team.</li>
            <li><span class="chip warn">dog</span>: your pick is the market underdog.</li>
            <li><span class="chip warn">Neutral Site</span>: neither team gets home-field advantage.</li>
            <li><span class="chip warn">QB</span> (in the detail pane): a starting QB on the injury report, red for Out or IR.</li>
            <li><span class="chip bad">ELWAY stale QB</span>: ELWAY still rates that team with a QB1 our injury feed shows hurt.</li>
            <li><span class="chip good">Steam: +1.5</span>: the line has moved 1.5+ points in one direction this week (plain below that).</li>
            <li><span class="chip bad">Bad Weather</span>: the kickoff forecast has 20+ mph wind, 10+ mm precipitation, snow, or a high under 20&deg;F.</li>
            <li>Once a game starts, each source turns <span class="result-good">green</span> or <span class="result-bad">red</span> by whether its side is covering (a push grades neither), and the row is tinted by your own pick.</li>
          </ul>
        </details>`,
    });
  },

  async pick(week, gameId, team, spread) {
    try {
      if (Auth.pickerMode()) await DB.setPlayerFinalPick(App._ctx.season, +week, gameId, team, spread);
      else await DB.setPickemPick(+week, gameId, team, spread === '' ? null : spread);
      // show the new selection (card colours, win chance, CBS status) right away; the reload then confirms it from the database
      const ctx = App._ctx;
      if (ctx && ctx.week === +week) {
        ctx.pPicks = { ...(ctx.pPicks || {}), [gameId]: { ...((ctx.pPicks || {})[gameId] || {}), week: +week, game_id: gameId, pick: team } };
        Pickem.render(ctx, 'ml');
      }
      App.reload(true);
    } catch (e) { Toast.show('Could not save pick: ' + e.message, 'bad'); }
  },

  // First click on a locked Moneyline card: record the gut pick (write-once) AND save the
  // same team as the real pick, then reload so the card fills in.
  async gutpick(week, gameId, team, spread, home, away) {
    try {
      if (Auth.pickerMode()) {
        await DB.setPlayerGutPick(App._ctx.season, +week, gameId, team, spread);
      } else {
        await DB.recordGutPick(gameId, { pick: team, week: +week, season: App._ctx ? App._ctx.season : null, home, away });
        await DB.setPickemPick(+week, gameId, team, spread === '' ? null : spread);
      }
      const ctx = App._ctx;
      if (ctx && ctx.week === +week) {
        ctx.pPicks = { ...(ctx.pPicks || {}), [gameId]: { ...((ctx.pPicks || {})[gameId] || {}), week: +week, game_id: gameId, pick: team } };
        ctx.gutPicks = { ...(ctx.gutPicks || {}), [gameId]: { pick: team, week: +week } };
        Pickem.render(ctx, 'ml');
      }
      App.reload(true);
    } catch (e) { Toast.show('Could not save pick: ' + e.message, 'bad'); }
  },

  // Save the tiebreaker total you typed on the Monday card (blank clears it), then show the new win chance at once.
  async setTiebreak(week, raw) {
    const ctx = App._ctx;
    const v = String(raw).trim() === '' ? null : Math.round(+raw);
    if (v != null && !(v >= 0 && v <= 200)) { Toast.show('Enter a total between 0 and 200', 'bad'); return; }
    try {
      await DB.setPoolTiebreak(ctx.season, +week, v);
      ctx.poolTb = { ...(ctx.poolTb || {}) };
      if (v == null) delete ctx.poolTb[`${ctx.season}-${week}`]; else ctx.poolTb[`${ctx.season}-${week}`] = v;
      Pickem.render(ctx, 'ml');
    } catch (err) { Toast.show('Could not save tiebreaker: ' + err.message, 'bad'); }
  },

  async atspick(week, gameId, team, spread) {
    try { await DB.setAtsPick(+week, gameId, team, spread === '' ? null : spread); App.reload(); }
    catch (e) { Toast.show('Could not save pick: ' + e.message, 'bad'); }
  },
};
