"""
Weekly Rankings tab: this app's own week-by-week fantasy-points projection
model (data.weekly_projections), FantasyPros' live weekly projection pulled
straight from their API, a live player-prop-derived market projection
(data.odds_weekly), this app's own L5 recent-form ranking, and (still,
unchanged) an uploaded weekly-rankings export - all lined up on one table
by player.

A weekly ranking answers "who's producing right now" / "who should I start
this week" - a different question than the season-long draft-value ranking
Draft HQ compares against FantasyPros' DRAFT rankings. Keeping the two
comparisons on separate tabs (rather than one tab trying to serve both)
means each one's internal baseline actually matches what it's being
compared against.

The model, the live API pull, the live market projection, and the CSV
upload are four INDEPENDENT sources shown side by side, never blended into
one number - same "show market lines next to this board, don't merge them"
convention Draft HQ already uses.
"""
import datetime
import os

import numpy as np
import pandas as pd
import streamlit as st

from config import (AVAILABLE_SEASONS_WITH_UPCOMING, TEAM_CONFIG, MASTER_TEAMS_LIST, TAB_PLAYER_SEARCH,
                    TAB_DEFENSIVE_YIELD, TAB_DEPTH_CHARTS, abbr_to_pff_team)
from data.draft_board import DEFAULT_SCORING, tier_by_position
from data.transforms import (load_and_merge_data, build_recent_form_rank, build_form_series,
                             score_projected_stats)
from data.rankings import parse_fantasypros_upload, parse_custom_rankings, build_rankings_comparison
from data.utils import calculate_percentile, clean_name_exact, clean_name_for_merge
from data.weekly_projections import season_snap_share, DEFAULT_FEATURES
from data.prediction_ledger import record_board
from data.odds_weekly import weekly_props, weekly_market_projection, weekly_market_book_lines, snapshot_is_for_week
from ui.box_view import (
    NO_SCORE, active_box_view, close_box_view, owner_key as box_owner_key, render_box_view, render_game_table,
    score_entries, score_texts,
)
from data.draft_projections import PROJECTED_STATS as _MARKET_PROJECTED_STATS
from data.fantasypros_availability import canonical_status, FANTASYPROS_INJURY_PATH
from data.pass_capacity_allocator import (
    PASS_CAPACITY_DEADBAND, PASS_CAPACITY_TRUSTED_TIER, PASS_CAPACITY_TRUSTED_TIER_RB)
from data.loaders import load_schedule, refine_snap_pct
from data.weather import resolve_game_weather, resolve_game_precip
from ui import board_session, freshness
from ui.tabs import rankings_games
from data.weekly_median import MEDIAN_STATS, attach_medians
from ui.charts import (sparkline_data_uri, snap_bar_data_uri, render_meter_row, bridge_strip, render_stage_table,
                       C as _CHART_COLORS)
from ui.styling import (style_plain_dataframe, df_auto_height, build_column_help_config,
                        get_diverging_color, get_multiplier_color, get_team_style, COLUMN_HELP)
from ui.components import (position_group_buttons, apply_position_group, skeleton_loader,
                           import_hint, switch_tab, render_weekly_board_uploads, quiet_note)

_MODEL_STAT_COLS = ['passing_yards', 'passing_tds', 'rushing_attempts', 'rushing_yards',
                    'rushing_tds', 'targets', 'receptions', 'receiving_yards', 'receiving_tds']

_BOARD_AGE_NUDGE_HOURS = 3.0


def _median_view(board):
    """The board read as medians: Model Proj Pts and every projected stat replaced by its median (data/weekly_median.py)."""
    out = attach_medians(board)
    for stat in [s for s in MEDIAN_STATS if 'Median ' + s in out.columns]:
        out[stat] = out['Median ' + stat]
    if 'Median Proj Pts' in out.columns:
        out['Model Proj Pts'] = out['Median Proj Pts']
    return out.drop(columns=[c for c in out.columns if c.startswith('Median ')])


def _board_age_caption(built_at, now=None, reprojected=None, reprojected_at=None):
    """When the board on screen was built (and which teams a ruling re-projected since); a nudge to rebuild once it is a
    few hours old."""
    now = now or datetime.datetime.now()
    minutes = max(0, int((now - built_at).total_seconds() // 60))
    age = 'just now' if minutes < 1 else (f'{minutes} min ago' if minutes < 90 else f'{minutes / 60:.1f} h ago')
    again = ''
    if reprojected and reprojected_at is not None:
        again = f" {', '.join(reprojected)} re-projected at {reprojected_at.strftime('%I:%M %p').lstrip('0')} for a ruling."
    text = f"Board built {built_at.strftime('%a %I:%M %p').replace(' 0', ' ')} ({age}).{again} **🧮 Build board** rebuilds it."
    if minutes >= _BOARD_AGE_NUDGE_HOURS * 60:
        st.warning(text + " Rebuild before kickoff for the latest injury and roster news.")
    else:
        st.caption(text)

# The stat line the model projects, shown alongside Model Proj Pts instead
# of just the point total - explicit request, so the number can be read
# rather than taken on faith. Ordered pass -> rush -> catch, the same
# volume-first sequencing the rest of the app's stat displays use. A
# position that doesn't carry a given raw stat (a WR has no passing_yards)
# just shows blank for it - the concat in build_weekly_projections already
# unions every position's columns, so these exist on the merged frame
# whenever ANY position projected that stat this week.
_STAT_DISPLAY_COLS = [
    ('passing_yards', 'Pass Yds'), ('passing_tds', 'Pass TDs'), ('passing_attempts', 'Pass Att'),
    ('passing_completions', 'Pass Cmp'), ('passing_interceptions', 'INT'),
    ('rushing_attempts', 'Rush Att'), ('rushing_yards', 'Rush Yds'), ('rushing_tds', 'Rush TDs'),
    ('targets', 'Tgt'), ('receptions', 'Rec'), ('receiving_yards', 'Rec Yds'), ('receiving_tds', 'Rec TDs'),
]

# Weekly Rankings' own header-truncation and narrow-width requests
# (2026-09-29) - a per-caller override on build_column_help_config, not a
# blanket app-wide "FantasyPros" -> "FP" rule, so a less space-constrained
# table elsewhere keeps the fuller name. Widened once the board actually
# carries FantasyPros' export (FantasyPros Rank/ECR only exist then), so
# this dict just lists every column that COULD need the substitution -
# build_column_help_config only applies an entry that's actually present.
_RANK_PROJ_SHORT_LABELS = {
    'FantasyPros Proj Pts': 'FP Proj', 'Market Proj Pts': 'Market Proj', 'Model Proj Pts': 'Model Proj',
    'FantasyPros Rank': 'FP Rank', 'FantasyPros ECR': 'FP ECR', 'Model vs FantasyPros ECR': 'Model vs FP ECR',
    # Header text only (2026-10-05 request) - the underlying column names stay
    # 'Season Snap %' / 'Injury Status', which the styler, the snap meter and
    # the other tables that share them still key off.
    'Season Snap %': 'Snap Share', 'Injury Status': 'Injury',
}

# Stat columns a position never carries (2026-10-05 request): with one
# position on screen, a block of em dashes for stats it can't produce is just
# width. Keyed by the _STAT_DISPLAY_COLS label. A column is dropped only when
# EVERY position on screen lacks it, so FLEX loses passing but keeps rushing
# and receiving, and SUPERFLEX keeps everything. A position not listed here
# (e.g. K) is treated as using every column.
_PASSING_LABELS = frozenset({'Pass Yds', 'Pass TDs', 'Pass Att', 'Pass Cmp', 'INT'})
_RUSHING_LABELS = frozenset({'Rush Att', 'Rush Yds', 'Rush TDs'})
_RECEIVING_LABELS = frozenset({'Tgt', 'Rec', 'Rec Yds', 'Rec TDs'})
_POSITION_UNUSED_STAT_LABELS = {
    'QB': _RECEIVING_LABELS,
    'RB': _PASSING_LABELS,
    'WR': _PASSING_LABELS | _RUSHING_LABELS,
    'TE': _PASSING_LABELS | _RUSHING_LABELS,
}


def _unused_stat_labels(positions):
    """Stat column labels no position in `positions` projects - safe to hide."""
    unused = None
    for pos in positions or []:
        theirs = _POSITION_UNUSED_STAT_LABELS.get(str(pos).upper(), frozenset())
        unused = set(theirs) if unused is None else unused & theirs
    return unused or set()
# Rank badges ("RB4") and one-decimal point totals never need more than a
# "small" preset column - left to auto-size, the HEADER text (especially
# before the short_labels above shrink it) was the thing actually forcing
# these wide, not the cell content.
_NARROW_COLS = ('Rank', 'FantasyPros Rank', 'Model Rank', 'Market Rank',
                'FantasyPros Proj Pts', 'Market Proj Pts', 'Model Proj Pts', 'Market Coverage',
                'Def Mult', 'Wind', 'Temp', 'Precip', 'Season Snap %')

# Wind/Temp/Precip bucket thresholds for the weather columns - icon-only
# (explicit request, 2026-09-23: the bucket is the useful at-a-glance
# signal, not the exact mph/degrees), so the column stays compact and
# consistent with Precip's own already-icon-first labels. Deliberately
# uncolored (unlike Def Mult right next to it): that column already
# carries this row's one heavy background color, and three more colored
# cells beside it would read as noisy rather than informative for what's
# meant to be a quick glance.
_WIND_CALM_MAX_MPH = 10.0
_WIND_WINDY_MAX_MPH = 20.0
_TEMP_FREEZING_MAX_F = 32.0
_TEMP_COLD_MAX_F = 50.0
_TEMP_HOT_MIN_F = 85.0
# Emoji only, like Wind/Temp (2026-10-05 request) - 'Dry' stays a word since
# it has no emoji of its own (☀️ already means a mild Temp).
_PRECIP_LABELS = {'dry': 'Dry', 'light_rain': '🌦️', 'heavy_rain': '🌧️', 'snow': '🌨️'}


def _weather_cells(is_outdoor, wind_mph, temp_f, precip_bucket):
    """(wind, temp, precip) display strings for one game's weather - a
    single dome emoji in all three when the game isn't outdoors, since wind/
    temp/precip genuinely don't apply there rather than being merely
    unmeasured (a real distinction: an em dash elsewhere on this table means
    "unknown", which a dome game is not)."""
    if not is_outdoor:
        return '🏟️', '🏟️', '🏟️'
    if wind_mph is None:
        wind_s = '—'
    elif wind_mph < _WIND_CALM_MAX_MPH:
        wind_s = '🍃'
    elif wind_mph < _WIND_WINDY_MAX_MPH:
        wind_s = '💨'
    else:
        wind_s = '💨💨'
    if temp_f is None:
        temp_s = '—'
    elif temp_f <= _TEMP_FREEZING_MAX_F:
        temp_s = '🥶'
    elif temp_f <= _TEMP_COLD_MAX_F:
        temp_s = '❄️'
    elif temp_f >= _TEMP_HOT_MIN_F:
        temp_s = '🥵'
    else:
        temp_s = '☀️'
    precip_s = _PRECIP_LABELS.get(precip_bucket, '—')
    return wind_s, temp_s, precip_s

# A fixed number of games, not a user-adjustable window - explicit request.
# "Recent" reads consistently across positions and weeks only if everyone's
# measured over the same trailing sample.
RECENT_FORM_GAMES = 5

# Rendering every skill-position player with a projection (300+ rows, each
# with several percentile-heatmapped columns) was the actual source of a
# real reported slowdown - the Styler recomputes its per-column heatmap over
# every visible row on every rerun. Defaulting to the top 50 (already-sorted
# order, so "top 50" means the 50 most relevant to whatever's currently
# filtered) with a dropdown to widen it keeps the common case fast without
# hiding the full pool from anyone who wants it.
_SHOW_N_OPTIONS = [25, 50, 100, 200, "All"]
_PROJECTION_DETAIL_KEY = 'weekly_rank_projection_detail'
_PLAYER_DETAIL_CACHE_KEY = 'weekly_rank_player_detail_cache'
_PENDING_TAB_JUMP_KEY = 'weekly_rank_pending_tab_jump'


def _switch_tab_from_fragment(tab_label, **context):
    """
    on_click replacement for ui.components.switch_tab, for the cross-tab
    jump buttons that render from INSIDE _render_board's st.fragment (the
    decomposition dialog's "Player Search" / "defense breakdown" / QB1
    buttons - see _render_decomposition_navigation and
    _render_decomposition_audit_body).

    switch_tab itself still does the actual work (writing active_tab, etc.)
    - it just can't be called directly as this button's own on_click
    anymore, and needs an st.rerun() after it that switch_tab still
    correctly doesn't call itself. Two confirmed-live 2026-09-15 facts
    forced this split:

    1. Calling st.rerun() (any scope) from WITHIN a widget callback is
       unconditionally a no-op - Streamlit catches the RerunException
       itself and posts "Calling st.rerun() within a callback is a no-op."
       instead of acting on it. switch_tab's own docstring already
       correctly said this; the mistake here was assuming a fragment
       changed that rule; it does not.
    2. A fragment-nested widget's own IMPLICIT post-callback rerun (the one
       that happens when a callback does NOT call st.rerun()) stays scoped
       to that fragment regardless of what session_state keys the callback
       wrote - it is not "smart" about escaping for a key like active_tab
       that belongs to app.py, outside any fragment. Confirmed by testing
       switch_tab unmodified from here: active_tab was set correctly, and
       the tab never visibly changed, because app.py's own st.tabs() never
       ran again to read it.

    The fix is the fragment's documented escape hatch (see @st.fragment's
    own docstring, its "count_to_five" example): a plain st.rerun() DOES
    force a full app rerun from inside a fragment, but ONLY from PLAIN
    SCRIPT FLOW, never from inside a callback. So this callback only
    stages the request; the drain that calls switch_tab and then
    st.rerun() as ordinary statements - past the callback-dispatch phase,
    where that combination actually works - lives at the top of
    _open_projection_dialog's own _body, not here and not in
    _render_board. See that function's docstring for why it has to be
    there specifically: st.dialog is ITSELF an implicit nested fragment,
    so a button clicked inside the open dialog only ever reruns the
    dialog, never the outer _render_board fragment it's nested in.
    """
    st.session_state[_PENDING_TAB_JUMP_KEY] = (tab_label, context)


def _selected_player_detail(model_meta, detail_config, key):
    """A player's decomposition detail, memoized in st.session_state for the
    rest of THIS session - not just for the current build_weekly_projections
    cache lifetime.

    model_meta['explanations'] itself lives inside a @st.cache_data return
    value, so Streamlit hands back a deep COPY of it on every cache hit (by
    design, so callers can't mutate the canonical cached object) - a plain
    dict lookup there is fresh work every rerun, it just happens to be cheap
    today. Keying by (detail_config, key) here means a player already opened
    once this session is a session_state dict lookup on every later rerun,
    including after the underlying board itself gets rebuilt (TTL expiry, a
    week/scoring/model switch and back, etc.) - explicit request: "once
    loaded...it remains cached for the rest of the session".

    The one thing that MUST bust it is a manual injury override / FantasyPros
    pull for this same week: that rebuilds the board (a new availability
    fingerprint) and can change the decomposition of the injured player and
    everyone whose usage the vacancy redistributes to, while leaving the
    (week, scoring) head of detail_config untouched. detail_config's last
    element is that fingerprint, so a changed feed lands on a fresh cache_key;
    the stale-generation sweep below then drops the pre-injury copies for the
    same board so an affected player is re-resolved from the rebuild rather
    than served the old breakdown. Bug report 2026-08-31: the table restated
    after adding an injured player but the open decompositions did not.
    """
    cache = st.session_state.setdefault(_PLAYER_DETAIL_CACHE_KEY, {})
    cache_key = (detail_config, key)
    if cache_key in cache:
        return cache[cache_key]
    if isinstance(detail_config, tuple) and len(detail_config) > 1:
        head = detail_config[:-1]
        stale = [k for k in cache
                 if isinstance(k[0], tuple) and len(k[0]) == len(detail_config)
                 and k[0][:-1] == head and k[0] != detail_config]
        for k in stale:
            del cache[k]
    detail = model_meta.get('explanations', {}).get(key)
    if detail is not None:
        cache[cache_key] = detail
    return detail


def _render_distribution_chart(distribution, position_label):
    """The boom/bust curve: this player's own KDE-smoothed density (filled,
    theme accent color) plus the unadjusted position/tier baseline (dotted
    outline, 'typical distribution by position' per the explicit ask) drawn
    from the SAME family of curve so the two are visually comparable - a
    tight, narrow player fill next to a wide dotted baseline reads as "more
    consistent than typical", not just as two disconnected numbers.

    Both curves are built the same way: sample_from_band's inverse-transform
    sampling off the fitted percentile ladder, then weekly_distribution.
    kde_curve's hand-rolled Gaussian KDE (no scipy in this project) smooths
    the sample into a plottable density. Colors match .streamlit/config.toml's
    fixed dark theme (base="dark", bg #050921, accent #00fff9) - this app has
    no light-mode toggle to design a second palette for.
    """
    import matplotlib.pyplot as plt
    from data.weekly_distribution import sample_from_band, kde_curve

    player_points, position_points = distribution['points'], distribution['position_points']
    player_samples = sample_from_band(player_points, seed=42)
    position_samples = sample_from_band(position_points, seed=43)
    # Anchored at 0, not at this player's own min minus a margin. The
    # underlying band genuinely differs player to player (verified against
    # real data - a Henry-tier back's median sits well above a streaming
    # back's), but a per-player floating window rescales every curve to
    # fill the same physical chart width, so a low-volume player's narrow,
    # low band and a workhorse's wide, high one end up LOOKING like the
    # same generic hump at a glance. A shared zero start lets magnitude
    # show up as curve POSITION/width, not just axis tick labels.
    #
    # 'axis_max' (this position's real widest band this week, set once by
    # build_weekly_projections) fixes the RIGHT edge too - explicit request,
    # since even a shared-zero start still let matplotlib stretch each
    # player's own curve out to fill the same physical width, which is
    # exactly what made two very differently-sized bands look like the same
    # shape at a glance. Falls back to the old per-player computation only
    # for a distribution dict built before this field existed.
    hi = distribution.get('axis_max') or max(player_samples.max(), position_samples.max()) + 1.0
    grid = np.linspace(0.0, hi, 300)
    player_density = kde_curve(player_samples, grid)
    position_density = kde_curve(position_samples, grid)

    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    fig.patch.set_alpha(0.0)
    ax.patch.set_alpha(0.0)
    ax.fill_between(grid, player_density, color="#00fff9", alpha=0.28, lw=0)
    ax.plot(grid, player_density, color="#00fff9", lw=1.8, label="This player")
    ax.plot(grid, position_density, color="#8891b0", lw=1.3, ls="--",
            label=f"Typical {distribution['tier']} {position_label}")
    for pct in (10, 50, 90):
        ax.axvline(player_points[pct], color="#ffffff", lw=1.0,
                   ls=(":" if pct != 50 else "-"), alpha=0.8 if pct == 50 else 0.5)
    ax.set_yticks([])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#8891b0")
    ax.tick_params(axis="x", colors="#c7cbe0")
    ax.set_xlabel("Fantasy points", color="#c7cbe0", fontsize=9)
    ax.legend(loc="upper right", frameon=False, fontsize=8, labelcolor="#c7cbe0")
    st.pyplot(fig, width="stretch")
    plt.close(fig)

    c1, c2, c3 = st.columns(3)
    c1.metric("Bust (P10)", f"{player_points[10]:.1f}")
    c2.metric("Median (P50)", f"{player_points[50]:.1f}")
    c3.metric("Boom (P90)", f"{player_points[90]:.1f}")
    scale = distribution.get('width_scale', 1.0)
    band_note = (
        "narrower than a typical player at this tier (an established role)" if scale < 0.95 else
        "wider than a typical player at this tier (a less certain role)" if scale > 1.05 else
        "about the same width as a typical player at this tier"
    )
    quiet_note(f"Built from how this model has actually missed for {distribution['tier']} {position_label}s "
        f"in a real out-of-sample backtest (scripts/fit_weekly_distribution.py), not an arbitrary "
        f"+/-%. This player's own band is {band_note}.", "How this range is built")


# Switching a tab inside the projection dialog (the Deep dive stat tabs above all) re-runs the dialog, and the frontend
# empties the tab's panel until the new one arrives, so the dialog momentarily shrinks and the browser clamps its scroll
# position (to 0 on a tall window: the reader lands at the TOP of the breakdown; reproduced 2026-10-07 at a 1500 px
# viewport and again 2026-11-02, where the old restore-after-the-fact script left a visible jump to the top, and gave up
# for good whenever the new tab came back shorter than the old one). Streamlit has no hook for this, so a small script
# freezes the dialog's content at its current height from the click until the new panel has arrived and the DOM has been
# quiet for a second - the dialog never shrinks, so nothing is clamped. As a fallback it still puts the scroll position
# back if it was lost anyway, and gives up on any wheel / touch / key scroll by the reader and after 8 s. It is
# registered once per page and does nothing when no dialog is open.
_DIALOG_SCROLL_KEEP_JS = """
<script>
(function () {
  if (window.__wrDialogHold) return;
  window.__wrDialogHold = true;
  document.addEventListener('click', function (ev) {
    var tab = ev.target && ev.target.closest ? ev.target.closest('[data-testid="stDialog"] [role="tab"]') : null;
    if (!tab) return;
    var box = tab.closest('[data-testid="stDialog"]');
    var body = box && box.firstElementChild;
    if (!body) return;
    var saved = box.scrollTop, started = Date.now(), last = started, moved = false;
    body.style.minHeight = body.offsetHeight + 'px';
    var watcher = new MutationObserver(function () { last = Date.now(); });
    watcher.observe(body, { childList: true, subtree: true, attributes: true, characterData: true });
    var stop = function () { moved = true; };
    ['wheel', 'touchmove', 'keydown'].forEach(function (name) { box.addEventListener(name, stop, { once: true, passive: true }); });
    var timer = setInterval(function () {
      var now = Date.now();
      if (!document.body.contains(box) || now - started > 8000 || (now - started > 500 && now - last > 1000)) {
        clearInterval(timer); watcher.disconnect(); body.style.minHeight = ''; return;
      }
      if (!moved && box.scrollTop < saved - 1 && box.scrollHeight - box.clientHeight >= saved) box.scrollTop = saved;
    }, 40);
  }, true);
})();
</script>
"""


def _close_projection_dialog():
    """Clear the one-shot detail state so a dismissed modal stays closed."""
    st.session_state.pop(_PROJECTION_DETAIL_KEY, None)
    close_box_view()


_DECOMPOSITION_2DP_STATS = {'passing_tds', 'rushing_tds', 'receiving_tds', 'passing_interceptions'}

# A decomposition stat key -> the market/consensus column that prices the
# same thing. Books label rush/pass attempts 'carries'/'attempts' where the
# model calls them 'rushing_attempts'/'passing_attempts'; 'targets' has no
# routine market line, so it maps to a name the consensus frame never
# carries and simply shows a dash. Used for the side-by-side "Market avg"
# column in the decomposition primary table.
_DECOMP_TO_MARKET_STAT = {
    'passing_yards': 'passing_yards', 'passing_tds': 'passing_tds',
    'passing_interceptions': 'passing_interceptions', 'passing_attempts': 'attempts',
    'rushing_yards': 'rushing_yards', 'rushing_tds': 'rushing_tds',
    'rushing_attempts': 'carries', 'carries': 'carries',
    'receptions': 'receptions', 'receiving_yards': 'receiving_yards',
    'receiving_tds': 'receiving_tds', 'targets': 'targets',
}
# The stats data.transforms.score_projected_stats actually assigns points to
# (attempts/carries/targets score nothing), so the only ones that matter
# when backfilling a partial market total with the model's own value.
_MARKET_SCORING_STATS = ('passing_yards', 'passing_tds', 'passing_interceptions',
                         'rushing_yards', 'rushing_tds', 'receptions',
                         'receiving_yards', 'receiving_tds')


def _market_proj_pts_with_backfill(merged_model, consensus_stats, wk_scoring):
    """'Market Proj Pts': the market's own partial total, backfilled with this
    app's projection for every scoring stat the market didn't price for that
    player - so the number is always a complete, like-for-like total instead
    of the truncated sum 'Mkt Market Pts' carries (score_market_lines scores
    an unpriced stat as ZERO, common days out from kickoff, which drags a
    partial total well below the model's and makes the side-by-side
    comparison meaningless).

    REQUEST (2026-09-02) built this fallback. ``merged_model`` must already
    carry ``Mkt Market Pts``, ``Raw Model Proj Pts``, and a ``Mkt {stat}`` /
    ``{stat}`` pair of columns for each name in ``consensus_stats`` (see
    _attach_by_name's 'Mkt ' prefix above). Only ever applied here, on this
    one ranking-table number - never inside the decomposition, which keeps
    the raw partial on 'Mkt Market Pts' for its own honest read.
    """
    priced = [st_ for st_ in _MARKET_SCORING_STATS
             if st_ in consensus_stats and f'Mkt {st_}' in merged_model.columns
             and st_ in merged_model.columns]

    def _model_pts_on_priced(row):
        d = {st_: float(row[st_]) for st_ in priced
             if pd.notna(row.get(f'Mkt {st_}')) and pd.notna(row.get(st_))}
        return score_projected_stats(d, wk_scoring) if d else 0.0

    partial = pd.to_numeric(merged_model.get('Mkt Market Pts'), errors='coerce')
    raw_model_total = pd.to_numeric(merged_model.get('Raw Model Proj Pts'), errors='coerce')
    model_on_priced = merged_model.apply(_model_pts_on_priced, axis=1)
    # NOT clipped at 0 (BUG FIX 2026-09-16): `backfill` is our model's
    # contribution from stats the market did NOT price for this player, and
    # that is legitimately negative for a QB whose passing yards/TDs are
    # priced but whose interceptions (almost never its own market line) are
    # not - the model's real INT penalty lives entirely in `raw_model_total`
    # and nowhere in `model_on_priced`, so raw_model_total can come in BELOW
    # model_on_priced purely because the priced subset omits that penalty.
    # Clipping the difference at 0 silently threw the whole penalty away
    # instead of carrying it into the total - every QB whose book hadn't
    # posted an interceptions line (most weeks, most books) had 'Market Proj
    # Pts' read too high by exactly his projected INT cost. Only the FINAL
    # total is floored at 0 (same convention as Raw Model Proj Pts) - a real
    # player's point total is never negative, but the backfill term feeding
    # it legitimately can be.
    backfill = raw_model_total - model_on_priced
    return (partial + backfill).clip(lower=0.0).round(1)


def _fmt_stat(stat, value, signed=False):
    """Reception/yard/attempt-type stats display at 1 decimal, TD/INT-type
    stats at 2 - explicit request, since a TD/INT rate lives in a much
    smaller numeric range where the extra decimal carries real signal."""
    if value is None:
        return '—'
    try:
        value = float(value)
    except (TypeError, ValueError):
        return '—'
    if not np.isfinite(value):
        return '—'
    decimals = 2 if stat in _DECOMPOSITION_2DP_STATS else 1
    return f"{value:+.{decimals}f}" if signed else f"{value:.{decimals}f}"


def _render_decomposition_navigation(detail):
    """Route out of the Deep Dive into this player's full profile or this
    week's defensive matchup.

    Weekly Rankings is the tab people live in, and until 2026-09-01 it was a
    NAVIGATION DEAD END - the only tab with a player table and no way to
    click through to Player Search, because its own row-select gesture is
    already spent opening this dialog. Putting the jumps here instead of on
    the row keeps that gesture and still makes every player reachable.

    on_click callbacks, not `if st.button(...)`, for the reason every other
    cross-tab jump in this app documents: app.py's st.tabs(key="active_tab")
    is already instantiated by the time a tab body runs, and Streamlit only
    allows assigning to a keyed widget's state from a callback. switch_tab
    also records nav_back_tab, so both destinations offer "Back to Weekly
    Fantasy" once they land.
    """
    player, team = detail.get('player'), detail.get('team')
    opponent, season = detail.get('opponent'), detail.get('season_year')
    if not player:
        return
    left, right = st.columns(2)
    with left:
        kwargs = {'jump_to_player': player}
        if season:
            kwargs['jump_to_year'] = int(season)
        if team:
            kwargs['jump_to_team'] = team
        st.button(f"🔎 {player} in Player Search", key=f"wr_nav_ps_{player}_{team}",
                  width="stretch", help="Full profile: percentiles, game log, career totals.",
                  on_click=_switch_tab_from_fragment, args=(TAB_PLAYER_SEARCH,), kwargs=kwargs)
    with right:
        # Guarded: the destination selectbox raises if handed a value that
        # isn't one of its options, so a missing/unknown opponent offers no
        # button rather than a broken jump.
        if opponent and str(opponent) in TEAM_CONFIG:
            st.button(f"🛡️ {opponent} defense breakdown",
                      key=f"wr_nav_dy_{player}_{opponent}", width="stretch",
                      help=f"How {opponent} defends this position, by scheme and alignment.",
                      on_click=_switch_tab_from_fragment, args=(TAB_DEFENSIVE_YIELD,),
                      kwargs={'radar_opponent': abbr_to_pff_team(opponent)})


def _context_parts(values):
    """The game/role context factors the projection multiplies in AFTER the defense matchup, from one
    stat's explanation dict. Everything that scales the stat between 'Player Projection x Defense
    multiplier' and the pre-vacancy value is here, so the shown Context multiplier reproduces that stage
    (2026-10-06: it used to omit participation, the script-neutral forward factor and weather, so on a
    WR/TE board the stage after it sat a median ~15% below what the shown factors implied).

    'script' is the game-script factor in whichever form this stat uses it - the old per-player backward
    curve, or the forward factor of v2_script_neutral_volume (the other one is 1.0)."""
    def f(key):
        v = values.get(key, 1.0)
        return 1.0 if v is None or pd.isna(v) else float(v)
    parts = {
        'script': f('script_multiplier') * f('script_neutral_multiplier'),
        'participation': f('participation_multiplier'),
        'pace': f('pace_multiplier'),
        'availability': f('availability_multiplier'),
        'environment': f('environment_multiplier'),
        'weather': f('weather_stat_multiplier'),
    }
    parts['combined'] = float(np.prod(list(parts.values())))
    return parts


def _matchup_blend_text(matchup, season_year):
    """How the Matchup rank weighs this season against last: '2026 37% + 2025 63%', or the one season alone."""
    weight = matchup.get('current_weight')
    if weight is None or season_year is None:
        return str(matchup.get('source') or '')
    weight, year = float(weight), int(season_year)
    if weight >= 1.0:
        return f"{year} only"
    if weight <= 0.0:
        return f"{year - 1} only (no {year} games yet)"
    return f"{year} {weight:.0%} + {year - 1} {1.0 - weight:.0%}"


def _render_decomposition_header(detail):
    st.caption(
        f"{detail['position']} · {detail['team']} vs {detail['opponent']} · "
        f"Week {detail['target_week']} using information through Week {detail['as_of_week'] - 1}"
    )
    _render_decomposition_navigation(detail)
    raw, calibrated = detail['raw_points'], detail['calibrated_points']
    status = canonical_status(detail.get('availability', {}).get('status'))

    matchup = detail.get('defense_matchup')
    toughness_rank = of = tier = None
    if matchup:
        allowed_rank, of = matchup['rank'], matchup['of']
        # data.matchup_signals.defense_stat_rank's own rank is 1 = allows
        # the MOST (softest defense) - confirmed against that function's
        # own test, test_defense_stat_rank_computes_per_game_average_
        # and_rank ("the higher (softer) of the two" -> rank 1). Flipped
        # here into a "toughness rank" (1 = toughest) because that is the
        # number a fantasy decision actually wants, and because reading
        # a raw "#1" next to the word "toughest" would otherwise say the
        # opposite of what the underlying number means.
        toughness_rank = of - allowed_rank + 1
        tier = ("toughest" if toughness_rank <= of / 3
               else "easiest" if toughness_rank > 2 * of / 3 else "middling")

    # The matchup rank is its own metric tile, the same size as the point totals (2026-10-18 request: it was a line
    # of body text, small next to the projection numbers and the stat table).
    calibration_on = bool(detail.get('calibration', {}).get('enabled'))
    cols = st.columns(4 if calibration_on else 3)
    if calibration_on:
        cols[0].metric("Raw model", f"{raw:.2f} pts")
        cols[1].metric("Displayed projection", f"{calibrated:.2f} pts")
    else:
        cols[0].metric("Projected points", f"{calibrated:.2f} pts")
    cols[-2].metric("Availability", status.title())
    matchup_help = (f"Where {detail['opponent']}'s defense ranks against {detail['position']}s in fantasy points "
                    "allowed per game: 1 = toughest in the league, the last number = easiest.")
    if matchup:
        cols[-1].metric(
            "Matchup", f"{toughness_rank}/{of}", delta=f"{tier} vs {detail['position']}", delta_arrow='off',
            delta_color={'easiest': 'normal', 'toughest': 'inverse', 'middling': 'off'}[tier], help=matchup_help)
        st.caption(f"{detail['opponent']} defense vs {detail['position']}: #{toughness_rank} of {of} toughest · "
                   f"{_matchup_blend_text(matchup, detail.get('season_year'))}")
    else:
        cols[-1].metric("Matchup", "—", help=matchup_help)
        st.caption("Defense rank: not enough prior weeks of data yet.")


_ALIGNMENT_MIX_STATS = (
    ('targets', 'targets', 'Tgts'),
    ('receptions', 'receptions', 'Rec'),
    ('receiving_yards', 'yards', 'Rec Yds'),
)


def _what_these_mean(text, label="What these mean"):
    """Explanatory text under a decomposition table, behind a quiet dropdown (requested 2026-10-07: a paragraph of
    formula text under each worked-calculation table is only useful to someone who asks, so it stays out of the way
    until opened; 2026-11-02: and without an outline - see ui.components.quiet_note)."""
    quiet_note(text, label)


def _render_alignment_mix(detail, reference_only=False):
    """Player slot/wide/inline alignment mix + the worked calculation behind
    the defense-allowed multiplier that mix produces - WR/TE only, and only
    when a PFF alignment archive is actually loaded for this run.

    reference_only (TE, 2026-09-06): a TE's 'Defense multiplier' is the
    SCHEME (man/zone) blend, not this alignment blend, wherever scheme
    evidence exists - see _render_scheme_mix, rendered just above this for a
    TE. In that mode the alignment table is retained as context only and the
    header/caption say so, rather than claiming it reconciles with the
    primary table (it does not, for a TE, except in the weeks/stats where
    scheme evidence is absent and alignment is the fallback that scored).

    ALWAYS VISIBLE (no expander) as of 2026-08-26, per explicit request -
    this used to be collapsed by default. The table below shows, for each
    alignment this player uses: his own per-game rate at that alignment
    (his overall per-game rate for the stat, split by his own slot/wide/
    inline share - NOT a separately measured per-alignment rate, since a
    single-digit weekly target count per alignment would be noise; see
    _alignment_efficiency's own docstring in data/pff_alignment.py for why
    this app already withholds raw per-alignment efficiency below a minimum
    sample), the defense's allowed-by-alignment multiplier for that
    alignment, and the two multiplied together. The bottom row's multiplier
    is the SHARE-WEIGHTED blend (by this player's own alignment mix, not a
    plain average of the per-alignment multipliers) - the same number
    'Defense multiplier' uses above when this replaces it - so the bottom
    row's Combined value reconciles exactly with that stat's own after-
    defense value in the main table.
    """
    if detail.get('position') not in ('WR', 'TE'):
        return
    role = detail.get('role', {})
    if not role.get('alignment_available'):
        return
    slot = role.get('slot_alignment_rate')
    wide = role.get('wide_alignment_rate')
    inline = role.get('inline_alignment_rate')
    non_slot = role.get('non_slot_alignment_rate')
    if slot is None and wide is None and inline is None:
        return
    st.markdown("**Alignment mix (slot / wide / inline)"
                + (" — reference only**" if reference_only else "**"))
    weeks = role.get('source_week_count')
    source_note = (
        f"**Source:** {role.get('source_kind', 'unknown')}, {weeks if weeks else 0} week(s) "
        f"({role.get('source_weeks', '')}), confidence {role.get('alignment_confidence', 0.0):.2f}. "
        f"{role.get('alignment_semantics', '')}.")
    blend_mode = role.get('alignment_defense_blend_mode', 'slot_non_slot')
    if blend_mode == 'slot_wide_inline':
        aligns = [('slot', 'Slot', slot), ('wide', 'Wide', wide), ('inline', 'Inline', inline)]
    else:
        aligns = [('slot', 'Slot', slot), ('non_slot', 'Non-slot', non_slot)]
    rates = {key: (float(rate) if rate is not None and pd.notna(rate) else 0.0) for key, _, rate in aligns}
    rate_total = sum(rates.values())
    shares = ({key: (rates[key] / rate_total if rate_total > 0 else 0.0) for key, _, _ in aligns}
              if rate_total > 0 else {key: 0.0 for key, _, _ in aligns})
    player_label = detail.get('player', 'Player')
    splits_col = f"{player_label}'s Splits"
    # The mix sits in the table itself: each alignment row carries its share as a bar out of 100 (2026-12-05
    # request; it replaced the stacked bar that sat above the table).
    table_rows = [{splits_col: row_label, 'Snap %': snap_bar_data_uri(shares[key] * 100.0)}
                  for key, row_label, _ in aligns]
    snap_config = {'Snap %': st.column_config.ImageColumn(
        'Snap %', width=130, help="Share of his snaps lined up here (the bar is out of 100).")}
    if not role.get('alignment_defense_candidate_available'):
        st.caption(f"Alignment adjustment is neutral (1.0×) here: "
                   f"{role.get('alignment_defense_reason') or 'not enough comparison evidence'}")
        mix = pd.DataFrame(table_rows)
        st.dataframe(style_plain_dataframe(mix), hide_index=True, width="stretch", height=df_auto_height(len(mix)),
                     column_config=snap_config)
        _what_these_mean(source_note, "Source")
        return

    totals_row = {splits_col: "Blend (all)", 'Snap %': ''}     # blank: the Styler would print a None as "None"
    # Row-position-matched raw ratios for style_plain_dataframe's
    # multiplier_cols - the "Allowed×" columns are formatted display
    # strings ("1.148×"), so they can't drive numeric coloring off their
    # own dtype the way a real float column would.
    multiplier_arrays = {}

    for stat, pff_stat, stat_label in _ALIGNMENT_MIX_STATS:
        # NOTE: the underlying columns are named with pff_alignment.py's own
        # stat vocabulary ('targets'/'receptions'/'yards'), not this app's
        # ('receiving_yards') - use pff_stat for every role.get() lookup
        # here, same fix as _render_defense_allowed_by_alignment's
        # 2026-08-26 bug (found again while building this table: it's easy
        # to repeat since 'targets'/'receptions' happen to be spelled the
        # same in both vocabularies and only 'yards' differs).
        stat_vals = detail.get('stats', {}).get(stat, {})
        blended_rate = stat_vals.get('blended_rate')
        blended_mult = role.get(f'alignment_defense_{pff_stat}_candidate_multiplier')
        # 'Combined' silently folds in the game-context multiplier (script x
        # pace x availability x environment) on top of defense, so it lands on
        # the same scale as the main table's projected value - explicit
        # request 2026-08-29. It still stops SHORT of team-capacity and
        # vacancy (those are team-budget / OUT-teammate adjustments the main
        # table shows as their own deltas), so a small remaining gap to that
        # table's final value is expected, not a bug. The 'Final proj' column
        # this replaced was removed the same day (redundant with the main
        # table, and space-hungry).
        context_mult = _context_parts(stat_vals)['combined']
        per_game_col = f'{stat_label} /Game'
        mult_col = f'{stat_label} Allowed×'
        combined_col = f'{stat_label} Combined'
        mult_vals = []
        for row, (key, row_label, _) in zip(table_rows, aligns):
            ratio = role.get(f'alignment_defense_{pff_stat}_{key}_ratio')
            per_game = (blended_rate * shares[key]) if blended_rate is not None else None
            row[per_game_col] = _fmt_stat(stat, per_game)
            row[mult_col] = f"{ratio:.3f}×" if ratio is not None and pd.notna(ratio) else '—'
            mult_vals.append(float(ratio) if ratio is not None and pd.notna(ratio) else None)
            if per_game is not None and ratio is not None and pd.notna(ratio):
                row[combined_col] = _fmt_stat(stat, per_game * ratio * context_mult)
            else:
                row[combined_col] = '—'
        totals_row[per_game_col] = _fmt_stat(stat, blended_rate)
        totals_row[mult_col] = f"{blended_mult:.3f}×" if blended_mult is not None else '—'
        mult_vals.append(float(blended_mult) if blended_mult is not None and pd.notna(blended_mult) else None)
        multiplier_arrays[mult_col] = mult_vals
        # The bottom row always uses the authoritative season-aggregate
        # blend (blended_rate * blended_mult * context), not a re-sum of the
        # per-row Combined cells above - those can individually show '—' (e.g.
        # one alignment's own comparison evidence is thin) while the aggregate
        # blend that actually scores the projection is still available.
        totals_row[combined_col] = (
            _fmt_stat(stat, blended_rate * blended_mult * context_mult)
            if blended_rate is not None and blended_mult is not None else '—')

    table = pd.DataFrame(table_rows + [totals_row])
    st.dataframe(style_plain_dataframe(table, multiplier_cols=multiplier_arrays), hide_index=True, width="stretch",
                height=df_auto_height(len(table)), column_config=snap_config)
    reconcile_clause = (
        "For a TIGHT END these numbers are CONTEXT ONLY - the primary table's 'Defense multiplier' "
        "uses the scheme (man/zone) blend shown above this, not this alignment blend, wherever scheme "
        "evidence exists. Alignment is the TE fallback only in the weeks/stats where scheme evidence is "
        "absent."
        if reference_only else
        "The bottom row's multiplier is the blend weighted by this player's own alignment mix (not a "
        "plain average) - it REPLACES 'Defense multiplier' in the table above for this stat when active, "
        "not a second adjustment on top of it. 'Combined' matches the primary table's projected value "
        "except for team-capacity, vacancy, top-end yardage and (weeks 1-2) opening-week calibration "
        "adjustments, which still apply downstream there."
    )
    evidence_note = (detail.get('role') or {}).get('alignment_note')
    _what_these_mean(
        "**/Game** = this player's own per-game projected rate for that stat, split by his own alignment "
        "share (not a separately measured per-alignment rate). **Allowed×** = the opponent's allowed-by-"
        "alignment multiplier for that alignment. **Combined** = /Game × Allowed× × game context "
        "(script/pace/availability/environment). " + reconcile_clause
        + (f"\n\n**Evidence:** {evidence_note}" if evidence_note else "")
        + f"\n\n{source_note}"
    )


def _render_scheme_mix(detail):
    """TE only: the man/zone (scheme) worked calculation behind the
    'Defense multiplier' the primary table shows for a tight end.

    Parallel to _render_alignment_mix, but THIS is the table that
    reconciles with the primary table for a TE: v2_scheme_matchup replaces
    the alignment number with this man/zone blend wherever scheme evidence
    exists (SCHEME_MATCHUP_SCORING_POSITIONS == {'TE'}; see the
    scheme_player_factor np.where in data/weekly_projections.py). The
    alignment mix table is still rendered right after this one, in
    reference_only mode, for whoever wants that context.

    Each stat gets a Man row and a Zone row: this player's own per-game
    projected rate for the stat, split by his own man/zone route share (NOT
    a separately measured per-scheme rate, same reasoning as the alignment
    table), times the opponent's allowed-by-scheme ratio for that side,
    times game context. The bottom 'Blend (all)' row is the man/zone-share-
    weighted blend - the same number 'Defense multiplier' uses above when
    scheme is active for that stat.
    """
    if detail.get('position') != 'TE':
        return
    evidence = detail.get('alignment_scheme_evidence', {})
    if not evidence.get('player_scheme_available'):
        return
    man = evidence.get('player_man_route_share')
    zone = evidence.get('player_zone_route_share')
    if man is None or not pd.notna(man):
        return
    man = float(man)
    zone = float(zone) if zone is not None and pd.notna(zone) else max(0.0, 1.0 - man)
    total = man + zone
    man_share = man / total if total > 0 else 0.0
    zone_share = zone / total if total > 0 else 0.0

    st.markdown("**Scheme mix (man / zone)**")
    sample_weight = evidence.get('player_scheme_sample_weight')
    st.caption(
        f"This player's man/zone route split (Man {man:.0%} · Zone {zone:.0%})"
        + (f", sample weight {float(sample_weight):.2f}." if sample_weight is not None and pd.notna(sample_weight)
           else ".")
    )
    if not evidence.get('defense_scheme_candidate_available'):
        st.caption("Scheme adjustment is neutral (1.0×) here: "
                   + (evidence.get('defense_scheme_reason') or 'not enough man/zone comparison evidence')
                   + " - the alignment table below stands in.")
        return

    splits_col = f"{detail.get('player', 'Player')}'s Splits"
    sides = [('man', 'Man', man_share), ('zone', 'Zone', zone_share)]
    table_rows = [{splits_col: f"{label} — {share:.1%}"} for _key, label, share in sides]
    totals_row = {splits_col: "Blend (all)"}
    multiplier_arrays = {}

    for stat, pff_stat, stat_label in _ALIGNMENT_MIX_STATS:
        stat_vals = detail.get('stats', {}).get(stat, {})
        blended_rate = stat_vals.get('blended_rate')
        blended_mult = evidence.get(f'defense_scheme_{pff_stat}_candidate_multiplier')
        context_mult = _context_parts(stat_vals)['combined']
        per_game_col = f'{stat_label} /Game'
        mult_col = f'{stat_label} Allowed×'
        combined_col = f'{stat_label} Combined'
        mult_vals = []
        for row, (key, _label, share) in zip(table_rows, sides):
            ratio = evidence.get(f'defense_scheme_{pff_stat}_{key}_ratio')
            per_game = (blended_rate * share) if blended_rate is not None else None
            row[per_game_col] = _fmt_stat(stat, per_game)
            row[mult_col] = f"{float(ratio):.3f}×" if ratio is not None and pd.notna(ratio) else '—'
            mult_vals.append(float(ratio) if ratio is not None and pd.notna(ratio) else None)
            if per_game is not None and ratio is not None and pd.notna(ratio):
                row[combined_col] = _fmt_stat(stat, per_game * float(ratio) * context_mult)
            else:
                row[combined_col] = '—'
        totals_row[per_game_col] = _fmt_stat(stat, blended_rate)
        totals_row[mult_col] = (f"{float(blended_mult):.3f}×"
                                if blended_mult is not None and pd.notna(blended_mult) else '—')
        mult_vals.append(float(blended_mult) if blended_mult is not None and pd.notna(blended_mult) else None)
        multiplier_arrays[mult_col] = mult_vals
        totals_row[combined_col] = (
            _fmt_stat(stat, blended_rate * float(blended_mult) * context_mult)
            if blended_rate is not None and blended_mult is not None and pd.notna(blended_mult) else '—')

    table = pd.DataFrame(table_rows + [totals_row])
    st.dataframe(style_plain_dataframe(table, multiplier_cols=multiplier_arrays), hide_index=True, width="stretch",
                height=df_auto_height(len(table)))
    _what_these_mean(
        "**/Game** = this player's own per-game projected rate for that stat, split by his own man/zone "
        "route share (not a separately measured per-scheme rate). **Allowed×** = the opponent's allowed-"
        "by-scheme ratio for that side, back-calculated from every offense it faced this season. "
        "**Combined** = /Game × Allowed× × game context (script/pace/availability/environment). The bottom "
        "row's multiplier is the blend weighted by this player's own man/zone mix - it IS 'Defense "
        "multiplier' in the primary table for this stat (v2_scheme_matchup, tight ends), so 'Combined' "
        "matches that table's projected value except for team-capacity and vacancy, which apply "
        "downstream there."
    )


def _render_decomposition_primary_table(detail, market_detail=None):
    """The at-a-glance table: one row per projected stat, left-to-right in
    build order - Previous Avg -> Previous Adj Avg -> [Current Season Avg,
    only in-season] -> Player Projection -> Defense multiplier -> Context
    multiplier -> [Team capacity Δ] -> Vacancy Δ -> Projected value - plus a
    trailing "Fantasy points at this stage" row, inside this SAME table,
    showing what the whole stat line was worth at each checkpoint above.

    A WR/TE 'Defense multiplier' IS the alignment-specific number whenever
    alignment evidence is available (see alignment_player_factor in
    data/weekly_projections.py - it replaces the broad matchup outright, not
    a separate factor multiplied alongside it) - a redundant "Alignment
    residual" column that duplicated this same number was removed
    2026-08-26. The always-visible "Alignment mix" section below this table
    breaks it down by slot/wide/inline for whoever wants that detail.

    RESTRUCTURED 2026-08-25 (second pass) per explicit request to walk the
    columns in build order and fold the points readout into the table
    itself rather than a second one underneath. REORDERED/RENAMED
    2026-09-15 per explicit request: 'Raw Average' -> 'Previous Avg',
    'Season average (adj)' -> 'Previous Adj Avg', 'Weighted average' ->
    'Current Season Avg', and the latter moved next to Player Projection
    (the two real ingredients that build it) rather than trailing it.

    Previous Avg = `raw_prior_rate` - this player's own plain per-game
    history from BEFORE this season, no adjustment of any kind. It is one of
    the two real ingredients Player Projection blends (see the caption
    below for exactly which seasons/weights fed it). Previous Adj Avg = the
    SAME history after removing each past game's own opponent's specific
    strength (`defense_adjusted_prior_rate` - literally the average of the
    per-game "Defense-adj" values the Deep Dive tab already shows) - about
    defenses ALREADY PLAYED, not the upcoming one, so it is deliberately a
    different number from 'Defense multiplier' further right, AND IT IS
    DISPLAY-ONLY: unlike Previous Avg, it never feeds Player Projection (see
    `_defense_adjusted_prior_average`'s own docstring in
    data/weekly_projections.py). Current Season Avg (`current_rate`) is the
    other real ingredient - this player's own rate so far in the CURRENT
    season only, no prior-season data mixed in - and is only ever non-zero
    once real current-season games exist, so it's hidden entirely at cold
    start instead of printing a column of dashes. Player Projection =
    `blended_rate`, Previous Avg after role/snap-share normalization and
    (once Current Season Avg is real) blended with it - not yet adjusted for
    the upcoming matchup or game context."""
    stats = detail.get('stats', {})
    if not stats:
        st.caption("No projected stat line for this player.")
        return
    season_year = detail.get('season_year')
    scoring_mode = detail.get('scoring_mode') or 'Full PPR'
    has_current_season_data = any(
        (values.get('current_games') or 0.0) > 0 for values in stats.values())
    # One market column: the de-vigged, reliability-weighted multi-book
    # consensus ('Market avg' = market_detail['consensus'], which
    # market_stat_lines shifts for vig lean / count-line skew). The raw
    # posted-line median used to sit beside it; per explicit request
    # (2026-09-07) only the de-vigged number is shown here - the per-book
    # posted lines, their O/U odds and each book's own de-vig live on the
    # "Market lines" tab.
    rows = []
    stage_totals = {stage: {} for stage in (
        'raw_average', 'season_adj', 'player_projection', 'after_defense',
        'after_context', 'after_capacity', 'after_budget', 'after_vacancy', 'after_top_end', 'after_opening',
        'after_own_history', 'final')}
    raw_average_notes = set()
    prior2_weights = []
    context_ingredients = None
    weather_by_stat = {}
    for stat, values in stats.items():
        parts = _context_parts(values)
        context_mult = parts['combined']
        weather_by_stat[stat] = parts['weather']
        if context_ingredients is None:
            # Player/game-level, except weather (it pushes pass stats down and rush stats up) - the
            # first stat seen is representative; weather is reported as the range across stats below.
            # Feeds the standalone "thin" table right after this one.
            context_ingredients = dict(parts)
        matchup_mult = float(values.get('matchup_multiplier', 1.0))
        cur_w, cur_games = values.get('current_weight'), values.get('current_games') or 0.0
        if cur_w is None:
            season_note = ''
        elif not cur_games:
            season_note = (f"100% {season_year - 1} season" if season_year else "100% prior season")
        else:
            season_note = (f"{cur_w:.0%} {season_year} ({cur_games:.0f} gm) + {1 - cur_w:.0%} prior"
                          if season_year else f"{cur_w:.0%} this season")
        if season_note:
            raw_average_notes.add(season_note)
        # Independent axis from season_note above - THAT note is current
        # (2026) vs. prior (2025) season weight; this is how much of the
        # "prior" share shown there is itself 2025 blended with 2024. Added
        # 2026-08-25: without this, "100% 2025 season" reads as "0% 2024",
        # when 2024 is very likely blended in underneath it (see
        # data.weekly_projections._blend_with_prior2). NaN for a TD-type
        # stat (those use a separate two-year path) or a player with no
        # usable 2024 read.
        stat_prior2_weight = values.get('prior2_weight')
        if stat_prior2_weight is not None and pd.notna(stat_prior2_weight):
            prior2_weights.append(float(stat_prior2_weight))
        vacancy_raw = float(values.get('vacancy_delta', 0.0) or 0.0)
        # Split 2026-08-24: this used to be one 'vacancy_delta' number that
        # silently conflated two unrelated mechanisms - an OUT teammate's
        # volume actually being redistributed, and apply_pass_capacity_
        # conservation's team-target-budget fit, which runs on every V2 board
        # with 'v2_pass_capacity' on regardless of injuries and can visibly
        # squeeze a low-usage receiver (e.g. a bruising RB) even with nobody
        # out. See data/weekly_projections.py's post_capacity_snapshot
        # comment for the full story - this was a real mislabeling bug.
        capacity_raw = float(values.get('pass_capacity_delta', 0.0) or 0.0)
        # v2_rb_carry_budget (RB rushing stats): its own stage, recorded as carry_budget_delta with
        # pass_capacity_delta 0 - it used to be shown nowhere, so the stages stopped short of the final value.
        budget_raw = float(values.get('carry_budget_delta', 0.0) or 0.0)
        # v2_top_end_yardage (week 3 on) and v2_opening_week_stat_calibration (weeks 1-2): the last stages on the
        # stat line; they never fire in the same week.
        top_end_raw = float(values.get('top_end_delta', 0.0) or 0.0)
        opening_raw = float(values.get('opening_calibration_delta', 0.0) or 0.0)
        # v2_stat_recal_own_history: the very last stage on the stat line (re-predicted from his own history); points unchanged.
        own_raw = float(values.get('own_history_delta', 0.0) or 0.0)

        raw_avg_val = values.get('raw_prior_rate')
        season_adj_val = values.get('defense_adjusted_prior_rate')
        player_proj_val = values.get('blended_rate')
        weighted_avg_val = values.get('current_rate')
        pre_vacancy = values.get('pre_vacancy_projection')
        after_defense_val = (player_proj_val * matchup_mult
                             if player_proj_val is not None else None)
        after_context_val = pre_vacancy if pre_vacancy is not None else (
            after_defense_val * context_mult if after_defense_val is not None else None)
        after_capacity_val = (after_context_val + capacity_raw
                              if after_context_val is not None else None)
        after_budget_val = (after_capacity_val + budget_raw
                            if after_capacity_val is not None else None)
        after_vacancy_val = (after_budget_val + vacancy_raw
                             if after_budget_val is not None else None)
        after_top_end_val = (after_vacancy_val + top_end_raw
                             if after_vacancy_val is not None else None)
        after_opening_val = (after_top_end_val + opening_raw
                             if after_top_end_val is not None else None)
        after_own_val = (after_opening_val + own_raw
                         if after_opening_val is not None else None)
        final_val = values.get('final_projection', values.get('projection'))
        for stage, val in (
            ('raw_average', raw_avg_val), ('season_adj', season_adj_val),
            ('player_projection', player_proj_val), ('after_defense', after_defense_val),
            ('after_context', after_context_val), ('after_capacity', after_capacity_val),
            ('after_budget', after_budget_val),
            ('after_vacancy', after_vacancy_val), ('after_top_end', after_top_end_val),
            ('after_opening', after_opening_val), ('after_own_history', after_own_val), ('final', final_val),
        ):
            if val is not None and pd.notna(val):
                stage_totals[stage][stat] = float(val)

        rows.append({
            'Stat': stat.replace('_', ' ').title(),
            'Previous Avg': _fmt_stat(stat, raw_avg_val),
            'Previous Adj Avg': _fmt_stat(stat, season_adj_val),
            'Current Season Avg': _fmt_stat(stat, weighted_avg_val),
            'Player Projection': _fmt_stat(stat, player_proj_val),
            # 'Defense multiplier' already IS the position-specific residual
            # for a WR/TE row wherever evidence exists - it replaces the
            # broad role/defense matchup outright (2026-08-26 redesign, see
            # the alignment_player_factor / scheme_player_factor np.where in
            # data/weekly_projections.py), not a factor multiplied alongside
            # it. For a WR that residual is the slot/wide/inline (alignment)
            # blend; for a TE it is the man/zone (scheme) blend wherever
            # scheme evidence exists, and the alignment blend only in the
            # weeks/stats where it does not (2026-09-06). The always-visible
            # worked-calc section below breaks this same number down - the
            # scheme mix table for a TE (with the alignment table kept after
            # it as reference), the alignment mix table for a WR.
            'Defense multiplier': f"{matchup_mult:.3f}×",
            'Context multiplier': f"{context_mult:.3f}×",
            'Team capacity Δ': _fmt_stat(stat, capacity_raw, signed=True),
            'Carry budget Δ': _fmt_stat(stat, budget_raw, signed=True),
            'Vacancy Δ': _fmt_stat(stat, vacancy_raw, signed=True),
            'Top-end yardage Δ': _fmt_stat(stat, top_end_raw, signed=True),
            'Opening-week calibration Δ': _fmt_stat(stat, opening_raw, signed=True),
            'Own-history Δ': _fmt_stat(stat, own_raw, signed=True),
            'Projected value': _fmt_stat(stat, final_val),
            # The de-vigged, reliability-weighted multi-book consensus for the
            # SAME stat (data.odds_projections.market_stat_lines). Dashes when
            # no book posted a line; never the model's own value standing in.
            'Market avg': _fmt_stat(stat, (market_detail or {}).get('consensus', {}).get(
                _DECOMP_TO_MARKET_STAT.get(stat, stat))),
            '_vacancy_raw': vacancy_raw,
            '_capacity_raw': capacity_raw,
            '_budget_raw': budget_raw,
            '_top_end_raw': top_end_raw,
            '_opening_raw': opening_raw,
            '_own_raw': own_raw,
            '_defense_mult': matchup_mult,
            '_context_mult': context_mult,
        })
    table = pd.DataFrame(rows)
    vacancy_vals = table['_vacancy_raw'].tolist()
    capacity_vals = table['_capacity_raw'].tolist()
    show_capacity = any(abs(v) > 0.0005 for v in capacity_vals)
    budget_vals = table['_budget_raw'].tolist()
    show_budget = any(abs(v) > 0.0005 for v in budget_vals)
    top_end_vals = table['_top_end_raw'].tolist()
    show_top_end = any(abs(v) > 0.0005 for v in top_end_vals)
    opening_vals = table['_opening_raw'].tolist()
    show_opening = any(abs(v) > 0.0005 for v in opening_vals)
    own_vals = table['_own_raw'].tolist()
    show_own = any(abs(v) > 0.0005 for v in own_vals)
    display_cols = ['Stat', 'Previous Avg', 'Previous Adj Avg']
    if has_current_season_data:
        display_cols.append('Current Season Avg')
    display_cols.append('Player Projection')
    display_cols.append('Defense multiplier')
    display_cols.append('Context multiplier')
    if show_capacity:
        display_cols.append('Team capacity Δ')
    if show_budget:
        display_cols.append('Carry budget Δ')
    display_cols.append('Vacancy Δ')
    if show_top_end:
        display_cols.append('Top-end yardage Δ')
    if show_opening:
        display_cols.append('Opening-week calibration Δ')
    if show_own:
        display_cols.append('Own-history Δ')
    display_cols.append('Projected value')
    show_market = market_detail is not None and (
        market_detail.get('consensus') or market_detail.get('market_points_partial') is not None)
    if show_market:
        display_cols.append('Market avg')

    # Trailing "Fantasy points at this stage" row, inside this same table
    # per explicit request ("not a separate table... it should be within
    # the table"). Only columns that represent an actual running LEVEL of
    # the stat line (not a bare multiplier/ingredient column) get a number -
    # Current Season Avg is a side ingredient already folded into Player
    # Projection, not a sequential checkpoint, so it stays blank here to
    # avoid double-counting.
    stage_by_col = {
        'Previous Avg': 'raw_average', 'Previous Adj Avg': 'season_adj',
        'Player Projection': 'player_projection', 'Defense multiplier': 'after_defense',
        'Context multiplier': 'after_context', 'Team capacity Δ': 'after_capacity', 'Carry budget Δ': 'after_budget',
        'Vacancy Δ': 'after_vacancy', 'Top-end yardage Δ': 'after_top_end',
        'Opening-week calibration Δ': 'after_opening', 'Own-history Δ': 'after_own_history',
        'Projected value': 'final',
    }
    points_row = {'Stat': 'Fantasy points at this stage'}
    stage_points = {}
    for col in display_cols[1:]:
        if col == 'Market avg':
            # The REAL market total - only the stats books actually priced,
            # scored, gaps left out. Deliberately NOT the model-backfilled
            # "full" figure the ranking table shows: inside the
            # decomposition a missing market line reads as a dash, never as
            # the model's number wearing a market label.
            partial = (market_detail or {}).get('market_points_partial')
            points_row[col] = (f"{max(0.0, float(partial)):.1f} pts"
                               if partial is not None and pd.notna(partial) else '—')
            continue
        stage_key = stage_by_col.get(col)
        stat_dict = stage_totals.get(stage_key, {}) if stage_key else {}
        if stat_dict:
            stage_points[col] = max(0.0, score_projected_stats(stat_dict, scoring_mode))
        points_row[col] = f"{stage_points[col]:.1f} pts" if stat_dict else '—'
    display_table = pd.concat([table[display_cols], pd.DataFrame([points_row])], ignore_index=True)
    points_row_idx = len(display_table) - 1

    # Local Styler, not a style_plain_dataframe extension - that helper is
    # shared by every other table in the app, and this coloring rule
    # (multiplier columns centered on 1.0) is specific to this one table.
    # Colors read off the hidden numeric _*  columns (kept alongside the
    # already-formatted display strings above) rather than the display
    # column itself, since every cell in the table is now pre-formatted
    # text - and the trailing points row has no multiplier/delta value at
    # all, so it falls through to '' (no color) via the pd.notna guard.
    def _style_column(col):
        out = []
        for i in range(len(display_table)):
            if i == points_row_idx:
                out.append('font-weight:bold; border-top:2px solid rgba(128,128,128,0.5);')
                continue
            if col == 'Defense multiplier':
                v = table['_defense_mult'].iloc[i]
            elif col == 'Context multiplier':
                v = table['_context_mult'].iloc[i]
            elif col == 'Vacancy Δ':
                v = vacancy_vals[i]
                out.append(f'background-color:{get_diverging_color(v, 2.0)}; color:#ffffff; font-weight:bold;')
                continue
            elif col == 'Team capacity Δ':
                v = capacity_vals[i]
                out.append(f'background-color:{get_diverging_color(v, 2.0)}; color:#ffffff; font-weight:bold;')
                continue
            elif col == 'Carry budget Δ':
                v = budget_vals[i]
                out.append(f'background-color:{get_diverging_color(v, 2.0)}; color:#ffffff; font-weight:bold;')
                continue
            elif col == 'Top-end yardage Δ':
                v = top_end_vals[i]
                out.append(f'background-color:{get_diverging_color(v, 2.0)}; color:#ffffff; font-weight:bold;')
                continue
            elif col == 'Opening-week calibration Δ':
                v = opening_vals[i]
                out.append(f'background-color:{get_diverging_color(v, 2.0)}; color:#ffffff; font-weight:bold;')
                continue
            elif col == 'Own-history Δ':
                v = own_vals[i]
                out.append(f'background-color:{get_diverging_color(v, 2.0)}; color:#ffffff; font-weight:bold;')
                continue
            else:
                out.append('')
                continue
            out.append(f'background-color:{get_multiplier_color(v)}; color:#ffffff; font-weight:bold;'
                       if pd.notna(v) else '')
        return out

    style_grid = pd.DataFrame({col: _style_column(col) for col in display_cols})
    # The points row as a bridge strip under the same columns (2026-12-05 request). Previous Adj Avg is left out:
    # it is context only and never feeds Player Projection, so it is not a step on the way to the final number.
    chain = {col: pts for col, pts in stage_points.items() if col != 'Previous Adj Avg'}
    render_stage_table(display_table, style_grid, bridge_strip(display_cols, chain))

    note_text = " / ".join(sorted(raw_average_notes)) if raw_average_notes else "prior-season history"
    bullets = [
        "**Previous Avg**: plain per-game history before this season, no adjustment.",
        "**Previous Adj Avg**: same history with each past opponent's strength removed — "
        "context only, never fed into Player Projection.",
        "**Current Season Avg**: this player's rate in the current season only; blank until he's played.",
        f"**Player Projection**: Previous Avg (role/snap-normalized) blended with Current Season Avg "
        f"({note_text}) — not yet matchup/context-adjusted.",
        f"**Fantasy points row**: {scoring_mode} scoring applied to the whole stat line at each "
        "checkpoint, a running total. 'Projected value' should match Raw Model Proj Pts.",
    ]
    if show_market:
        bullets.append(
            "**Market avg**: de-vigged multi-book consensus (DraftKings/Pinnacle/Underdog/PrizePicks); "
            "dash = unpriced. See **Market lines** tab for per-book detail. The trailing points row "
            "counts only priced stats, not the full model-backfilled total on the ranking table."
        )
    if prior2_weights:
        lo, hi = min(prior2_weights), max(prior2_weights)
        two_years_back = (season_year - 2) if season_year else "two seasons back"
        weight_text = f"~{lo:.0%}" if abs(hi - lo) < 0.01 else f"{lo:.0%}-{hi:.0%}"
        bullets.append(
            f"**Prior season blend**: that prior-season figure already includes {weight_text} weight "
            f"on {two_years_back} (more if last season was thin/down, less if it was the better read). "
            "TD-type stats use a separate blend — see the Role Audit tab."
        )
    if 'Team capacity Δ' in display_cols:
        bullets.append(
            "**Team capacity Δ**: the team's RB and WR/TE targets (with receptions and yards; receiving TDs are "
            "left as projected) scaled by one uniform factor to a realistic pass-attempt budget — runs even with "
            "nobody hurt. Separate from **Vacancy Δ**, which is only an actual OUT teammate's volume moving."
        )
    if 'Carry budget Δ' in display_cols:
        bullets.append(
            "**Carry budget Δ**: the running-back room's carries (and rushing yards; rushing TDs are left as "
            "projected) scaled by one factor to the team's expected carry budget — runs before Vacancy Δ."
        )
    if 'Own-history Δ' in display_cols:
        bullets.append(
            "**Own-history Δ**: the last step on the stat line — each volume stat re-predicted from this projection "
            "together with the player's own box scores (season to date, last 3 games and last season; last season "
            "alone in weeks 1-2), since a departure from his usual level only partly comes true. The point total is "
            "not re-scored, so 'Projected value' can differ from Raw Model Proj Pts by this column."
        )
    if 'Top-end yardage Δ' in display_cols:
        bullets.append(
            "**Top-end yardage Δ**: projected receiving yards (WR/TE/RB) and RB rushing yards above 60 count only in "
            "part — in 2021-2025 the model's high yardage projections came up well short (100+ projected receiving "
            "yards averaged 84) because a hot stretch of yards per target or carry does not hold. The point "
            "total is scored from the result, then the usual points calibration applies. QBs are not touched."
        )
    if 'Opening-week calibration Δ' in display_cols:
        bullets.append(
            "**Opening-week calibration Δ**: in week 1 (RB/WR/TE) and week 2 (RB) each stat is pulled toward what "
            "players at that projection actually produced in past opening weeks — the model's cold-start lines "
            "run high, most of all in yards and volume. It is the last step on the stat line, and the point total "
            "is scored from the result instead of using the usual points calibration line."
        )
    quiet_note("\n".join(f"- {bullet}" for bullet in bullets), "What these columns mean")

    if context_ingredients is not None:
        _render_context_multiplier_table(context_ingredients, weather_by_stat)


def _render_context_multiplier_table(ingredients, weather_by_stat=None):
    """Standalone "thin" table of the actual numbers behind the Context
    multiplier column - added 2026-08-25 per explicit request ("right in
    that spot include the actual numbers that are being used"). One row:
    script/participation/pace/availability/environment are player/game-level,
    the same for every stat in the line above. Weather is per stat (it pushes
    pass stats down and rush stats up), so it is shown as its range."""
    st.markdown("**Context multiplier - what it's made of**")
    wx = [v for v in (weather_by_stat or {}).values() if v is not None and pd.notna(v)]
    if wx and abs(max(wx) - min(wx)) > 5e-4:
        weather_cell = f"{min(wx):.3f}–{max(wx):.3f}"
    else:
        weather_cell = f"{(wx[0] if wx else ingredients.get('weather', 1.0)):.3f}"
    thin = pd.DataFrame([{
        'Game script ×': f"{ingredients['script']:.3f}",
        'Role / participation ×': f"{ingredients.get('participation', 1.0):.3f}",
        'Pace ×': f"{ingredients['pace']:.3f}",
        'Availability ×': f"{ingredients['availability']:.3f}",
        'Vegas environment ×': f"{ingredients['environment']:.3f}",
        'Weather ×': weather_cell,
        'Combined (Context multiplier) ×': f"{ingredients['combined']:.3f}",
    }])
    st.dataframe(style_plain_dataframe(thin), hide_index=True, width="stretch", height=df_auto_height(1))
    _what_these_mean(
        "**Context multiplier** = Game script × Role / participation × Pace × Availability × Vegas environment × "
        "Weather. **Role / participation** discounts a depth receiver or back who is often active without a "
        "box-score role (1.0 for a starter). **Game script** is this game's forward script factor (the "
        "script-neutral volume curve, or the player's own backward curve for stats that still use it). "
        "**Pace** is the opposing defense's plays-faced against the league average, capped at a 15% weight."
    )


def _team_cell_style(team_code):
    return get_team_style(team_code)


def _style_team_column(df, col):
    """A local Styler coloring one team-code column by TEAM_CONFIG - same
    convention as the Team column elsewhere and the sticky game log's
    opponent cell (ui.styling.render_game_log_html_table), just applied to
    a plain st.dataframe table here instead of that raw-HTML one."""
    grid = pd.DataFrame('', index=df.index, columns=df.columns)
    grid[col] = [_team_cell_style(v) for v in df[col]]
    return df.style.apply(lambda _: grid, axis=None)


def _append_average_row(df, label_col, label, avg_cols, stat=None, avg_mask=None, ratio_cols=None):
    """One trailing row averaging each of ``avg_cols`` - explicit request so
    a Deep Dive table's raw/defense-adjusted (or allowed/baseline) columns
    show their own column average without the reader doing that math.
    ``stat`` (the raw stat key, e.g. 'rushing_tds') picks the same 1-vs-2
    decimal formatting _fmt_stat already uses for that stat's real values,
    so the AVG row's precision matches the rows above it.

    ``ratio_cols`` (optional) are averaged the same way but formatted as a
    plain 3-decimal x-suffixed multiplier ("1.234x"), matching how each
    row's own ratio cell is already formatted - _fmt_stat's stat-specific
    rounding is for a raw stat value, not a ratio, and would both mis-round
    it and fail to parse the trailing "x" back out. Added 2026-08-27 per
    explicit request: the allowed/offense-avg columns already got an AVG row,
    the ratio column next to them silently didn't.

    ``avg_mask`` (optional, same length/index as ``df``) restricts the mean
    to the True rows only - every row still prints in the table above (an
    excluded game is "marked, not hidden", per the caption below this call),
    but a game already labelled "Excluded" in the Included column must not
    also silently pull its own row's average down. Found real 2026-08-25 on
    Jayden Daniels: the unmasked AVG mixed in his 2 QB-split relief games and
    landed at 180.3, vs. 205.6 across only his 5 full-role starts."""
    row = {c: '' for c in df.columns}
    row[label_col] = label
    avg_df = df if avg_mask is None else df[np.asarray(avg_mask, dtype=bool)]
    for col in avg_cols:
        numeric = pd.to_numeric(avg_df[col].astype(str).str.replace('+', '', regex=False), errors='coerce')
        row[col] = _fmt_stat(stat, float(numeric.mean())) if numeric.notna().any() else '—'
    for col in (ratio_cols or ()):
        numeric = pd.to_numeric(avg_df[col].astype(str).str.replace('×', '', regex=False), errors='coerce')
        row[col] = f"{numeric.mean():.3f}×" if numeric.notna().any() else '—'
    # The label column (e.g. Week) is a real int column above this row and
    # a literal "AVG" string on it - cast to str BEFORE concatenating so
    # pandas keeps one consistent dtype throughout, not a numeric column
    # that only turns to mixed-type object once "AVG" lands in it. Arrow
    # serialization tolerates the latter (with a fallback + a noisy
    # traceback logged on every single render) but never actually needs to.
    out = df.copy()
    out[label_col] = out[label_col].astype(str)
    return pd.concat([out, pd.DataFrame([row])], ignore_index=True)


def _style_log_table(df, team_col=None, pct_cols=None, tone_cols=None):
    """A Deep Dive table styled like the rest of the app's tables (ui.styling.style_plain_dataframe), with its
    team-code column in team colours. ``pct_cols``: {column: 0-100 percentile per row} coloured like the board's
    matchup column (green = soft, red = tough, faint at 50); ``tone_cols``: {column: multiplier-like value per row}
    coloured green above 1.0 and red below, like the decomposition's own multiplier columns."""
    styled = style_plain_dataframe(df, centered_pct_cols=pct_cols, multiplier_cols=tone_cols)
    if team_col and team_col in df.columns:
        grid = pd.DataFrame('', index=df.index, columns=df.columns)
        grid[team_col] = [_team_cell_style(v) for v in df[team_col]]
        styled = styled.apply(lambda _: grid, axis=None)
    return styled


def _allowed_tone(allowed, baseline):
    """The colour input for an 'Allowed' cell: 1.0 when the defense allowed exactly that offense's own average, above
    it when it allowed more (green), below it when it allowed less (red). The ratio is squeezed so a 60% swing is full
    colour - get_multiplier_color saturates at +-15%, far too tight for single games."""
    a = pd.to_numeric(pd.Series(list(allowed)), errors='coerce')
    b = pd.to_numeric(pd.Series(list(baseline)), errors='coerce')
    ratio = (a / b.where(b > 0)).clip(0.4, 1.6)
    return [None if pd.isna(r) else 1.0 + 0.25 * (float(r) - 1.0) for r in ratio]


def _context_cell(name, value):
    """A game-log context cell: Snap % is a bar out of 100 with the share at one decimal (an image, see
    ui.charts.snap_bar_data_uri; None leaves the cell blank), the rest a whole number or a dash."""
    if name == 'Snap %':
        return snap_bar_data_uri(value)
    return f"{value:.0f}" if value is not None and pd.notna(value) else '—'


def _result_score(result, score):
    """'W 59-37' from the game's result letter and 'own-opponent' score; the letter is read off the score when the
    schedule gave none. A game with no final yet stays a dash."""
    if not score or score == NO_SCORE:
        return NO_SCORE
    if result in ('W', 'L', 'T'):
        return f"{result} {score}"
    try:
        mine, theirs = (int(x) for x in str(score).split('-'))
    except ValueError:
        return score
    return f"{'W' if mine > theirs else 'L' if mine < theirs else 'T'} {score}"


def _render_defense_allowed_by_alignment(detail, stat, label, log):
    """Slot/wide/inline breakout of the SAME defense-allowed evidence the
    whole-position weekly table just above already shows in aggregate -
    added 2026-08-25 per explicit request ("there should be 'allowed' logs
    for each alignment... it should look exactly as the [whole-position]
    defense - what it's allowed to ___, by week"). WR/TE only (the only
    positions PFF alignment data covers).

    ``log`` is the SEASON-SPECIFIC list the caller already selected via the
    Deep Dive tab's own season radio (`defense_alignment_weekly_log_by_season`
    in data/weekly_projections.py) - added 2026-08-26 to fix this table
    silently never changing when a different season (e.g. 2024) was picked,
    since it used to always read the single season loaded for SCORING
    regardless of the selector.

    This is the RAW pre-shrinkage evidence, not the season-aggregate
    candidate_multiplier shown in the Alignment mix section above - that
    number is heavily shrunk toward 1.0 for any team/stat/alignment combo
    with a thin sample (see data/pff_alignment.py's
    aggregate_alignment_defense_profiles), which is why it can read close to
    1.000 even when the raw per-week numbers below show real spread. The
    Non-slot column was dropped 2026-08-26 (per explicit request) - it only
    exists internally to let the wide/inline split be derived; once that
    split exists, non-slot itself isn't a real alignment a player lines up
    in, unlike slot/wide/inline.
    """
    if detail.get('position') not in ('WR', 'TE'):
        return
    # The log's own 'stat' values come straight from pff_alignment.py's
    # ALIGNMENT_DEFENSE_STATS naming ('targets'/'receptions'/'yards'), not
    # this app's stat keys ('receiving_yards') - targets/receptions happen
    # to be spelled the same in both places, which is exactly why this table
    # silently rendered for those two stats but never for receiving_yards
    # until this mapping was added (found 2026-08-26: matches
    # ALIGNMENT_SCORING_STAT_MAP in data/weekly_projections.py).
    log_stat = {'receiving_yards': 'yards'}.get(stat, stat)
    rows = [r for r in log if r.get('stat') == log_stat]
    if not rows:
        return
    adf = pd.DataFrame(rows)
    index_cols = ['source_week', 'offense_team']
    pivot_obs = adf.pivot_table(index=index_cols, columns='alignment', values='observed_value', aggfunc='mean')
    pivot_exp = adf.pivot_table(index=index_cols, columns='alignment', values='_expected_value', aggfunc='mean')
    week_weight = adf.drop_duplicates('source_week').set_index('source_week')['_recency_weight']
    alignment_cols = [c for c in ('slot', 'wide', 'inline') if c in pivot_obs.columns]
    if not alignment_cols:
        return
    pivot_obs = pivot_obs.reset_index().sort_values('source_week')
    pivot_exp = pivot_exp.reset_index()
    merged = pivot_obs.merge(pivot_exp, on=index_cols, how='left', suffixes=('', '_exp'))
    align_season = (int(pd.to_numeric(adf['source_year'], errors='coerce').dropna().iloc[0])
                    if 'source_year' in adf.columns and pd.to_numeric(adf['source_year'], errors='coerce').notna().any()
                    else detail.get('season_year'))
    align_games = score_entries(merged, align_season, detail['opponent'], 'source_week')
    align_score_col = f"Score ({detail['opponent']} first)"
    display_data = {
        'Week': merged['source_week'].astype(int),
        'Offense faced': merged['offense_team'],
        align_score_col: score_texts(align_games),
    }
    avg_cols = []
    ratio_cols = []
    for col in alignment_cols:
        title = col.title()
        allowed_col, avg_col, ratio_col = f'{title} Allowed', f'{title} Offense Avg', f'{title} Ratio'
        observed = merged[col]
        expected = merged.get(f'{col}_exp', pd.Series(float('nan'), index=merged.index))
        display_data[allowed_col] = [_fmt_stat(stat, v) for v in observed]
        display_data[avg_col] = [_fmt_stat(stat, v) for v in expected]
        ratio = observed / expected.where(expected > 0.0)
        display_data[ratio_col] = [f"{v:.3f}×" if pd.notna(v) else '—' for v in ratio]
        avg_cols.extend([allowed_col, avg_col])
        ratio_cols.append(ratio_col)
    display_data['Recency weight'] = [
        f"{week_weight.get(w, float('nan')):.2f}" if pd.notna(week_weight.get(w, float('nan'))) else '—'
        for w in merged['source_week']
    ]
    display = pd.DataFrame(display_data)
    st.markdown(f"**{detail['opponent']} defense — what it's allowed to {label.lower()}, by alignment, by week**")
    allowed_tones = {}
    for col in alignment_cols:
        observed = pd.to_numeric(merged[col], errors='coerce')
        expected = pd.to_numeric(merged.get(f'{col}_exp', pd.Series(float('nan'), index=merged.index)), errors='coerce')
        allowed_tones[f'{col.title()} Allowed'] = _allowed_tone(list(observed) + [observed.mean()],
                                                                list(expected) + [expected.mean()])
    render_game_table(
        _style_log_table(_append_average_row(display, 'Week', 'AVG', avg_cols, stat=stat, ratio_cols=ratio_cols),
                         'Offense faced', tone_cols=allowed_tones),
        align_games, score_col=align_score_col,
        key=f"wr_box_align_{stat}_{detail['player']}_{detail['team']}_{detail['target_week']}_{align_season}",
        owner=box_owner_key(detail), season=align_season, height=df_auto_height(len(display) + 1))
    quiet_note("Raw per-week evidence, not the shrunk candidate multiplier shown in the Alignment mix section above "
        "- a thin per-alignment sample there gets pulled most of the way back to a neutral 1.000× until more "
        "weeks of PFF data exist, even when the per-week Ratio here shows real spread. 'Offense Avg' is that "
        "SAME offense's own average in its other games that season (not this defense) - the baseline 'Ratio' "
        "is compared against, same convention as the non-alignment table above. 'Recency weight' matches this "
        "app's usual within-season decay for reference; the alignment aggregation itself does not currently "
        "apply it (it weights every included game equally, using game-count shrinkage instead - see "
        "aggregate_alignment_defense_profiles's own shrinkage_weight).", "How to read this")


def _render_stat_deep_dive(detail, stat, game_log_by_season, defense_log_by_season, default_year=None):
    """Per-stat tab, including its OWN season selector - explicit request,
    since a single season control shared across every stat tab meant
    switching season on one stat (e.g. to see last year's rushing yards)
    silently moved every OTHER stat's tab to that season too."""
    values = detail.get('stats', {}).get(stat, {})
    label = stat.replace('_', ' ').title()
    season_years = sorted(set(game_log_by_season) | set(defense_log_by_season), reverse=True)
    if len(season_years) > 1:
        current_year = detail.get('season_year')
        season_labels = {
            yr: (f"{yr} (this season)" if yr == current_year
                 else f"{yr} (last season)" if yr == current_year - 1
                 else f"{yr} (two years back)")
            for yr in season_years
        }
        default_year = default_year if default_year in season_years else season_years[0]
        season_year = st.radio(
            "Season", season_years, index=season_years.index(default_year),
            format_func=lambda yr: season_labels[yr], horizontal=True,
            key=(f"weekly_rank_deepdive_season_{stat}_{detail['player']}_{detail['team']}_"
                f"{detail['target_week']}_{detail['as_of_week']}"),
        )
    else:
        season_year = season_years[0] if season_years else detail.get('season_year')
    game_log = game_log_by_season.get(season_year) or []
    defense_log = defense_log_by_season.get(season_year) or []
    season_label = season_year if season_year is not None else (detail.get('season_year') or 'current')
    # Widget-key stem and owner for the clickable Score cells (ui/box_view.py): one per stat tab, player and season.
    box_key = f"{stat}_{detail['player']}_{detail['team']}_{detail['target_week']}_{season_year}"
    box_owner = box_owner_key(detail)

    player_rows = [g for g in game_log if stat in g]
    if player_rows:
        pgl = pd.DataFrame(player_rows)
        pgl['_week_num'] = pd.to_numeric(pgl.get('week'), errors='coerce')
        pgl = pgl.dropna(subset=['_week_num']).sort_values('_week_num')
        eligible = (pgl['_player_history_eligible'] if '_player_history_eligible' in pgl.columns
                   else pd.Series(True, index=pgl.index))
        reason = (pgl['_player_history_reason'] if '_player_history_reason' in pgl.columns
                 else pd.Series('', index=pgl.index))
        included = [('Yes' if e else f'Excluded — {r}') for e, r in zip(eligible, reason)]
        adj_col = f'_defadj_{stat}'
        team_score = pd.to_numeric(pgl.get('_team_score', pd.Series(dtype=float)), errors='coerce')
        opp_score = pd.to_numeric(pgl.get('_opp_score', pd.Series(dtype=float)), errors='coerce')
        score = [f"{int(t)}-{int(o)}" if pd.notna(t) and pd.notna(o) else '—'
                for t, o in zip(team_score, opp_score)]
        # Each row's game (by game_id, else week + team) for the clickable Score; also fills a score the
        # schedule join above could not.
        player_games = score_entries(pgl, season_year, detail.get('team'), '_week_num', 'game_id')
        score = [s if s != NO_SCORE else fallback for s, fallback in zip(score, score_texts(player_games))]
        result = pgl.get('_result', pd.Series('', index=pgl.index)).fillna('')
        score = [_result_score(r, s) for r, s in zip(result, score)]
        # How soft the defense was for THIS stat (its percentile among the 32), the player's share of his team's
        # snaps, and the plays his offense ran - each only when the log carries it.
        nan_series = pd.Series(np.nan, index=pgl.index)
        matchup_pct = pd.to_numeric(pgl.get(f'_matchup_pct_{stat}', nan_series), errors='coerce')
        snap_pct = pd.to_numeric(pgl.get('weekly_snap_pct', nan_series), errors='coerce').where(lambda s: s > 0)
        if snap_pct.notna().any():          # the stored share is whole percents; the raw counts give the tenths
            snap_pct = pd.Series(refine_snap_pct(detail.get('player'), season_year, pgl['_week_num'].tolist(),
                                                 snap_pct.tolist()), index=pgl.index)
        team_plays = pd.to_numeric(pgl.get('_team_plays', nan_series), errors='coerce')
        context_columns = {}
        if matchup_pct.notna().any():
            context_columns['Matchup %'] = matchup_pct
        if snap_pct.notna().any():
            context_columns['Snap %'] = snap_pct
        if team_plays.notna().any():
            context_columns['Team plays'] = team_plays
        display = {'Week': pgl['_week_num'].astype(int), 'Opponent': pgl.get('opponent_team', ''), 'Score': score}
        for name, values in context_columns.items():
            display[name] = [_context_cell(name, v) for v in values]
        display[f'Raw {label}'] = [_fmt_stat(stat, v) for v in pgl[stat]]
        display[f'Defense-adj {label}'] = [_fmt_stat(stat, v) for v in pgl.get(adj_col, pd.Series(dtype=float))]
        display['Included'] = included
        pgl_display = pd.DataFrame(display)
        spark_values = pd.to_numeric(pgl[stat], errors='coerce').fillna(0.0).tolist()
        season_avg = float(np.mean(spark_values)) if spark_values else None
        st.markdown(
            f"<img src='{sparkline_data_uri(spark_values, season_avg, width=260, height=60)}'>",
            unsafe_allow_html=True,
        )
        pgl_with_avg = _append_average_row(
            pgl_display, 'Week', 'AVG', [f'Raw {label}', f'Defense-adj {label}'], stat=stat,
            avg_mask=eligible)
        eligible_mask = eligible.astype(bool).to_numpy()
        averages = {}
        for name, values in context_columns.items():
            kept = values.to_numpy(dtype=float)[eligible_mask]
            averages[name] = float(np.nanmean(kept)) if np.isfinite(kept).any() else None
            pgl_with_avg.loc[pgl_with_avg.index[-1], name] = _context_cell(name, averages[name])
        pct_cols = ({'Matchup %': [None if pd.isna(v) else float(v) for v in matchup_pct] + [averages['Matchup %']]}
                    if 'Matchup %' in context_columns else None)
        # Each game's raw stat against his own average (the AVG row's number): green above it, red below, faint
        # near it (2026-12-05 request). The AVG row itself stays plain.
        raw_values = pd.to_numeric(pgl[stat], errors='coerce')
        raw_avg = raw_values[eligible_mask].mean()
        raw_tones = {f'Raw {label}': _allowed_tone(raw_values, [raw_avg] * len(raw_values)) + [None]}
        if any(player_games):
            st.caption("Click a game's Score to open its full box score.")
        render_game_table(
            _style_log_table(pgl_with_avg, 'Opponent', pct_cols=pct_cols, tone_cols=raw_tones), player_games,
            score_col='Score',
            key=f"wr_box_player_{box_key}", owner=box_owner, season=season_year,
            height=df_auto_height(len(pgl_with_avg)),
            column_config={
                'Matchup %': st.column_config.Column(
                    help=f"How soft the defense was for {label.lower()} against this position, as a percentile of "
                         "the league's defenses: 100 = the softest, 0 = the toughest."),
                'Snap %': st.column_config.ImageColumn(
                    'Snap %', width=130, help="Share of his team's offensive snaps he played (the bar is out of 100)."),
                'Team plays': st.column_config.Column(help="Plays his team's offense ran that game.")})
        n_excluded = int((~eligible.astype(bool)).sum())
        if n_excluded:
            st.caption(f"{n_excluded} game(s) excluded from this player's rate evidence (marked above, not hidden).")
    else:
        st.caption(f"No {season_label} season games logged yet for {label.lower()}.")

    st.markdown(f"**{detail['opponent']} defense — what it's allowed to {label.lower()}, by week**")
    defense_rows = [g for g in defense_log if stat in g]
    if defense_rows:
        dgl = pd.DataFrame(defense_rows)
        dgl['_week_num'] = pd.to_numeric(dgl.get('_week'), errors='coerce')
        dgl = dgl.dropna(subset=['_week_num']).sort_values('_week_num')
        baseline_col = f'_baseline_{stat}'
        defense_games = score_entries(dgl, season_year, detail['opponent'], '_week_num')
        defense_score_col = f"Score ({detail['opponent']} first)"
        dgl_display = pd.DataFrame({
            'Week': dgl['_week_num'].astype(int),
            'Offense faced': dgl.get('_offense', ''),
            defense_score_col: score_texts(defense_games),
            f'Allowed {label}': [_fmt_stat(stat, v) for v in dgl[stat]],
            "That offense's own average": [_fmt_stat(stat, v) for v in dgl.get(baseline_col, pd.Series(dtype=float))],
            'Recency weight': [f"{v:.2f}" if pd.notna(v) else '—' for v in dgl.get('_weight', pd.Series(dtype=float))],
        })
        dgl_with_avg = _append_average_row(
            dgl_display, 'Week', 'AVG', [f'Allowed {label}', "That offense's own average"], stat=stat)
        allowed_values = pd.to_numeric(dgl[stat], errors='coerce')
        baseline_values = pd.to_numeric(dgl.get(baseline_col, pd.Series(np.nan, index=dgl.index)), errors='coerce')
        allowed_tone = _allowed_tone(list(allowed_values) + [allowed_values.mean()],
                                     list(baseline_values) + [baseline_values.mean()])
        render_game_table(
            _style_log_table(dgl_with_avg, 'Offense faced', tone_cols={f'Allowed {label}': allowed_tone}),
            defense_games, score_col=defense_score_col,
            key=f"wr_box_defense_{box_key}", owner=box_owner, season=season_year,
            height=df_auto_height(len(dgl_with_avg)))
        quiet_note(f"Defense multiplier ({values.get('matchup_multiplier', 1.0):.3f}×): each week above compares what "
            f"{detail['opponent']} allowed to that offense's own average, recency-weighted, then re-centered "
            f"to a league average of 1.0 — this table is that comparison's raw ingredients.", "How the multiplier is built")
    else:
        st.caption(f"No {label.lower()} matchup evidence available for {detail['opponent']} yet.")

    _render_defense_allowed_by_alignment(
        detail, stat, label,
        detail.get('defense_alignment_weekly_log_by_season', {}).get(season_year, []))

    notes = []
    if values.get('prior_source'):
        role_scale = values.get('role_scale')
        notes.append(f"Prior-season source: {values['prior_source']}"
                    + (f" (role scale {role_scale:.3f})" if role_scale is not None else ""))
    if values.get('efficiency_denominator'):
        notes.append(
            f"Efficiency rebuild: projected {values['efficiency_denominator'].replace('_', ' ')} × "
            f"efficiency rate {values.get('efficiency_rate', 0.0):.3f}")
    if values.get('two_year_td_prior'):
        notes.append("Uses a comparable two-year TD prior.")
    if values.get('td_prior_regress'):
        notes.append(
            f"QB TD blend: his prior-season TD rate is regressed {values['td_prior_regress']:.0%} toward the league's "
            f"per-game rate before it is blended with this season's, and this season's rate carries "
            f"{values.get('current_weight', 0.0):.0%} (a slow weight - a QB's TD rate is among the noisiest rates).")
    if values.get('qb1_workload_override') and (values.get('qb_nonstarter_volume_factor') or 1.0) < 0.999:
        notes.append(f"Probable QB1 — {values['qb_nonstarter_volume_factor']:.0%} chance he starts; volume is scaled to "
                     "that chance until a QB1 is selected.")
    elif values.get('qb1_selection_required'):
        notes.append("QB1 selection required — volume held at zero until selected.")
    elif not values.get('qb_projected_starter', True):
        notes.append("Not the expected starter — normal QB volume held at zero.")
    if values.get('rb_segment_status') not in (None, '', 'no_clear_internal_gap'):
        notes.append(f"RB role segment: {values['rb_segment_status']}.")
    if notes:
        st.caption(" · ".join(notes))


def _render_context_deep_dive(detail):
    stats = detail.get('stats', {})
    rows = []
    for stat, values in stats.items():
        parts = _context_parts(values)
        rows.append({
            'Stat': stat.replace('_', ' ').title(),
            'Game script': f"{parts['script']:.3f}×",
            'Role / participation': f"{parts['participation']:.3f}×",
            'Pace': f"{parts['pace']:.3f}×",
            'Availability': f"{parts['availability']:.3f}×",
            'Environment': f"{parts['environment']:.3f}×",
            'Weather': f"{parts['weather']:.3f}×",
        })
    if rows:
        st.dataframe(style_plain_dataframe(pd.DataFrame(rows)), hide_index=True, width="stretch", height=df_auto_height(len(rows)))
    sample = next(iter(stats.values()), {})
    target_margin = sample.get('target_margin')
    opp_pace, league_pace = sample.get('opponent_defensive_pace'), sample.get('league_pace')
    st.caption(
        f"**Game script** ({sample.get('script_status', 'not modeled')}"
        + (f", target margin {target_margin:+.1f}" if target_margin is not None else "")
        + "): this player's own history at similar Vegas-implied point margins. "
        "**Pace**: opponent's plays/game ("
        + (f"{opp_pace:.1f}" if opp_pace is not None else "unavailable") + " vs league "
        + (f"{league_pace:.1f}" if league_pace is not None else "unavailable") + "). "
        "**Role / participation**: discount for a depth player who is often active without a box-score role. "
        "**Availability**: this week's injury/role discount. **Environment**: Vegas-implied team total "
        f"and venue ({sample.get('environment_status', 'feature disabled')}). "
        "**Weather**: wind/cold effect on this stat (down for passing, up for rushing)."
    )
    role = detail.get('role', {})
    if role.get('alignment_available'):
        alignment_bits = []
        for lbl, key in (('Slot', 'slot_alignment_rate'), ('Non-slot', 'non_slot_alignment_rate'),
                         ('Wide', 'wide_alignment_rate'), ('Inline', 'inline_alignment_rate')):
            value = role.get(key)
            if value is not None and pd.notna(value):
                alignment_bits.append(f"{lbl}: {float(value):.0%}")
        if alignment_bits:
            st.markdown("**PFF alignment role**")
            st.caption(" · ".join(alignment_bits))
    # alignment_defense_scoring_active is a dead lower-level flag (always
    # False - see aggregate_alignment_defense_profiles's own hardcoded
    # 'scoring_active': False, a foundation field never actually flipped).
    # candidate_available is the real "is this replacing the general defense
    # multiplier right now" signal since the 2026-08-26 redesign - see the
    # np.where in weekly_projections.py's alignment_player_factor block.
    evidence = detail.get('alignment_scheme_evidence', {})
    _te_scheme_scored = (detail.get('position') == 'TE'
                         and bool(evidence.get('defense_scheme_candidate_available')))
    if role.get('alignment_defense_candidate_available'):
        if _te_scheme_scored:
            quiet_note("PFF alignment-defense residual: computed but SUPERSEDED for this tight end - the "
                      "man/zone (scheme) blend below is what replaces the general defense/role matchup in "
                      "'Defense multiplier'. Alignment is the fallback only where scheme evidence is absent.", "Alignment status")
        else:
            quiet_note("PFF alignment-defense residual: ACTIVE (v2_pff_alignment_matchup) - this player's own "
                      "allowed-by-alignment mix is replacing the general defense/role matchup for this stat, "
                      "not adding to it. See 'Defense multiplier' in the table above and the always-visible "
                      "Alignment mix section for the full breakdown.", "Alignment status")
    elif role.get('alignment_available'):
        quiet_note("PFF alignment-defense residual: no comparison evidence for this defense/stat yet - "
                  "falling back to the general defense/role matchup"
                  + (" (or the scheme blend below, for this tight end)." if _te_scheme_scored else "."), "Alignment status")
    if _te_scheme_scored:
        quiet_note("PFF scheme-defense residual: ACTIVE (v2_scheme_matchup, tight ends) - this player's own "
                  "man/zone route split against the opponent's allowed-by-scheme ratios is what feeds "
                  "'Defense multiplier'. Full breakdown in the Scheme mix table on the Overview tab.", "Scheme status")

    if evidence.get('player_scheme_available'):
        man, zone = evidence.get('player_man_route_share'), evidence.get('player_zone_route_share')
        if man is not None and pd.notna(man):
            st.markdown("**PFF man/zone role**")
            st.caption(f"Man: {float(man):.0%}"
                      + (f" · Zone: {float(zone):.0%}" if zone is not None and pd.notna(zone) else ""))
    # Which residual actually feeds 'Defense multiplier' depends on position:
    # WR -> alignment (slot/wide/inline); TE -> scheme (man/zone) wherever
    # scheme evidence exists, alignment only as the fallback (2026-09-06,
    # v2_scheme_matchup for tight ends). So the "(applied)" tag follows the
    # scored side for this position, not always alignment.
    pos = detail.get('position')
    align_avail = bool(role.get('alignment_defense_candidate_available'))
    scheme_avail = bool(evidence.get('defense_scheme_candidate_available'))
    scheme_scored = pos == 'TE' and scheme_avail
    align_scored = align_avail and not scheme_scored
    defense_bits = []
    if evidence.get('defense_alignment_candidate_available'):
        mult = evidence.get('defense_slot_candidate_multiplier')
        if mult is not None and pd.notna(mult):
            tag = " (applied)" if align_scored else (
                " (reference)" if pos == 'TE' else " (candidate)")
            defense_bits.append(f"slot-weighted {float(mult):.3f}×" + tag)
    if scheme_avail:
        mult = evidence.get('defense_man_candidate_multiplier')
        if mult is not None and pd.notna(mult):
            tag = " (applied)" if scheme_scored else " (candidate)"
            defense_bits.append(f"man-weighted {float(mult):.3f}×" + tag)
    if defense_bits:
        st.markdown("**Opponent alignment/scheme vulnerability**")
        if scheme_scored:
            tail = ("'Applied' (the man/zone blend) is already folded into this stat's Defense "
                    "multiplier above; the slot-weighted number is reference only for a TE.")
        elif align_scored:
            tail = ("'Applied' (the alignment blend) is already folded into this stat's Defense "
                    "multiplier above."
                    + (" 'Candidate' man/zone scheme is audit-only for a WR."
                       if evidence.get('defense_scheme_candidate_available') else ""))
        else:
            tail = "'Candidate' entries are audit-only for this matchup (no evidence has been applied)."
        st.caption(
            f"{detail['opponent']}'s defense, back-calculated from every offense it actually faced this "
            f"season — " + " · ".join(defense_bits) + ". " + tail
        )


def _render_pipeline_diagnostics(model_meta):
    """Run-level data-pipeline notes - NOT about any one player.

    ADDED 2026-08-24 per explicit request. This content used to live inside
    EVERY player's 'Role, audit & data sources' expander via
    _render_contract_field, even though almost all of it - the Ourlads
    import's warnings list, the availability-resolution warnings, QB1
    selection state, role-segment counts, the raw pace/injury/market_script
    mode tags - is identical for all ~900 players in a run: it describes the
    pipeline that built the whole board, not the one row someone opened.
    Shown once here instead, so the per-player panel can stay about that
    player. Reads model_meta['source_contract'], the same dict each
    player's data_contract is a shallow copy of.

    MOVED 2026-08-24 into the last tab of the "Live data pulls" expander
    (previously its own standalone expander right below it) - per explicit
    request, so the page carries one accordion for run-level info instead of
    two back-to-back. No longer opens its own st.expander: the caller
    already provides the surrounding tab."""
    contract = (model_meta or {}).get('source_contract') or {}
    if not contract:
        st.caption("No pipeline notes for this run.")
        return
    st.caption("Applies to every player below - not specific to any one of them.")

    backtest_bits = []
    if contract.get('pace') == 'weekly_box_score_proxy':
        backtest_bits.append("pace uses a same-week box-score proxy")
    if contract.get('injury') == 'disabled_historical':
        backtest_bits.append("injury discount disabled")
    if contract.get('market_script') == 'disabled_historical':
        backtest_bits.append("market script disabled")
    if backtest_bits:
        st.warning("Backtest mode: " + "; ".join(backtest_bits) +
                   " - this run is validating a past week, not projecting a live one.")
    if contract.get('prior_defense_recency'):
        st.caption(f"Prior-season defense recency weighting: {contract['prior_defense_recency']}.")

    ourlads = contract.get('ourlads_preseason_depth_chart')
    if isinstance(ourlads, dict) and ourlads:
        st.markdown("**Ourlads preseason depth chart import**")
        st.caption(
            f"{ourlads.get('status', 'unknown')} — "
            f"{ourlads.get('matched_teams', 0)}/{ourlads.get('snapshot_teams', 0)} teams matched, "
            f"{ourlads.get('matched_players', 0)} players, {ourlads.get('matched_qb1s', 0)} QB1s."
        )
        overlay = ourlads.get('roster_overlay_changes') or []
        if overlay:
            with st.expander(f"Roster overlay changes ({len(overlay)})", expanded=False):
                st.dataframe(style_plain_dataframe(pd.DataFrame(overlay)), hide_index=True, width="stretch")
        issues = ourlads.get('warnings') or []
        if issues:
            with st.expander(f"Depth-chart warnings ({len(issues)})", expanded=False):
                for issue in issues:
                    st.caption(f"• {issue}")

    availability = contract.get('availability')
    if isinstance(availability, dict) and availability:
        st.markdown("**Availability resolution**")
        st.caption(
            f"{availability.get('policy', 'unknown policy')} — "
            f"{availability.get('resolved_profiles', 0)} profiles resolved, "
            f"{availability.get('manual_overrides', 0)} manual override(s) active this week."
        )
        issues = availability.get('warnings') or []
        if issues:
            with st.expander(f"Unmatched availability sources ({len(issues)})", expanded=False):
                for issue in issues:
                    st.caption(f"• {issue}")

    needs_qb1 = contract.get('qb1_selection_required_teams')
    guessed_qb1 = contract.get('qb1_probable_starters') or {}
    if guessed_qb1:
        st.warning(
            "QB1 not confirmed for: " + "; ".join(
                f"{team} ({', '.join(f'{name} {weight:.0%}' for name, weight in players.items())})"
                for team, players in guessed_qb1.items()) +
            " - projected as a probability-weighted guess from games played; select a QB1 to confirm."
        )
    all_needs_qb1 = list(needs_qb1 or [])
    needs_qb1 = [team for team in all_needs_qb1 if team not in guessed_qb1]
    if needs_qb1:
        st.warning(
            "QB1 selection required for: " + ", ".join(needs_qb1) +
            " - those teams' QB rooms receive no normal QB volume until one player is selected."
        )
    if all_needs_qb1:
        # The fix lives on a different tab (Depth Charts' own "Weekly
        # projection QB1 selection" expander) with no other link to it from
        # here - explicit gap report (2026-09-14): "no QB created til
        # selected...how to select?". One jump button per team, same
        # switch_tab(..., **context) pattern _render_decomposition_navigation
        # already uses to hand off a player/opponent - depth_charts.render()
        # reads dc_jump_to_team/dc_jump_to_year to pre-select both the Team
        # and Season pickers before its QB1 expander renders (which then
        # opens itself, since status is still 'selection_required' there).
        jump_year = (model_meta or {}).get('year')
        cols = st.columns(min(len(all_needs_qb1), 4) or 1)
        for i, team in enumerate(all_needs_qb1):
            with cols[i % len(cols)]:
                st.button(
                    f"🏈 Select {team} QB1", key=f"wr_nav_qb1_{team}", width="stretch",
                    on_click=switch_tab, args=(TAB_DEPTH_CHARTS,),
                    kwargs={'dc_jump_to_team': team, 'dc_jump_to_year': jump_year},
                )

    # source_contract['qb1_override_warnings'] is qb1_resolution['warnings']
    # verbatim (data/weekly_projections.py:6453,6463) - populated but never
    # actually rendered anywhere, discovered 2026-09-14 while tracing a
    # report of ATL showing "QB1 selection required" here yet "Manual
    # selection: Tua Tagovailoa" on Depth Charts (that override is real in
    # qb1_overrides.csv, but Tua reads as unavailable for ATL - almost
    # certainly a fat-fingered override, since the actual Tua Tagovailoa
    # plays for Miami). This exact mismatch was already being detected and
    # explained; it just never reached the user. Filtered to "QB1 override"
    # text specifically because this same list is also extended with the
    # Ourlads import's general per-position warnings (:6432-6433, e.g. an
    # RB's lc_red status flag) - those already have their own home in the
    # "Depth-chart warnings" expander above and would be mislabeled here.
    qb1_override_warnings = [
        w for w in (contract.get('qb1_override_warnings') or []) if 'QB1 override' in w
    ]
    if qb1_override_warnings:
        for warning in qb1_override_warnings:
            st.warning(f"QB1 override problem: {warning}")

    segments = contract.get('rb_role_segments')
    if isinstance(segments, dict) and segments:
        quiet_note(f"RB role-segment detector: {segments.get('clear_interrupted_returners', 0)} players credited "
            f"with a clear interrupted/returned or season-ending role, "
            f"{segments.get('teammate_context_rows', 0)} teammate-context rows built.", "About the role-segment detector")

    if contract.get('qb_starter_source'):
        st.caption(f"QB1 selection source: {contract['qb_starter_source']}.")
    if contract.get('preseason_skill_role_policy'):
        st.caption(f"Preseason role policy: {contract['preseason_skill_role_policy']}.")
    if contract.get('partial_game_history_filter'):
        st.caption(f"Partial-game history filter: {contract['partial_game_history_filter']}.")
    exclusions = contract.get('partial_game_history_exclusions')
    if isinstance(exclusions, dict) and exclusions:
        # Confirms the SAME filter above runs on all three inputs, not just
        # the current/prior pair - explicit request 2026-08-25 ("make sure
        # the 2024 season stats are being checked... as the 2025 season
        # currently does"). two_year_prior's count here is exactly
        # (~prior2_annotated['_player_history_eligible']).sum() from
        # weekly_projections.py - the same function call as prior_season's.
        st.dataframe(pd.DataFrame([{
            'This season': exclusions.get('current_season', 0),
            'Prior season': exclusions.get('prior_season', 0),
            'Two years back': exclusions.get('two_year_prior', 0),
        }]), hide_index=True, width="stretch", height=df_auto_height(1))
        quiet_note("Games excluded from rate evidence by the same partial-game filter above, per season - all "
            "three seasons run through the identical eligibility check, so a 2024 QB-split or blowout-rest "
            "game is screened out exactly like a 2025 one would be.", "About excluded games")


def _render_role_confidence_table(role):
    """What role_confidence (data/weekly_projections.py's `_role_confidence`)
    actually read to produce its 0-1 number, and what that number then does
    downstream - added 2026-08-25 per explicit request ("I have no idea
    what is going into this calculation"). The ingredients
    (role_confidence_recent_snap_pct/games_sampled/route_rate/method) are
    audit-only companions computed by `_role_confidence_detail`, a
    deliberate near-duplicate of the real function so a bug here can never
    change a scored value - see that function's own docstring."""
    confidence = role.get('role_confidence')
    if confidence is None or pd.isna(confidence):
        return
    snap_pct = role.get('role_confidence_recent_snap_pct')
    games_sampled = role.get('role_confidence_games_sampled')
    route_rate = role.get('role_confidence_route_rate')
    method = role.get('role_confidence_method') or 'unknown'
    st.markdown("**Role confidence — what fed this number**")
    shares = [float(snap_pct) if snap_pct is not None and pd.notna(snap_pct) else None]
    if route_rate is not None and pd.notna(route_rate):
        shares.append(float(route_rate))
    shares.append(float(confidence))
    ingredient_rows = [{
        'Ingredient': 'Recent snap share',
        'Value': f"{float(snap_pct):.0%}" if snap_pct is not None and pd.notna(snap_pct) else '—',
        'Detail': (f"mean of the last {int(games_sampled)} played game(s) before this week"
                  if games_sampled is not None and pd.notna(games_sampled) and games_sampled > 0
                  else 'no played games available'),
    }]
    if route_rate is not None and pd.notna(route_rate):
        ingredient_rows.append({
            'Ingredient': 'PFF route rate',
            'Value': f"{float(route_rate):.0%}",
            'Detail': 'season-to-date route participation (WR/TE only)',
        })
    ingredient_rows.append({
        'Ingredient': 'Role confidence (used below)',
        'Value': f"{float(confidence):.0%}",
        'Detail': method,
    })
    # Every Value here is a share, so it gets the game log's bar out of 100 (2026-11-16 request).
    frame = pd.DataFrame(ingredient_rows)
    frame['Value'] = [snap_bar_data_uri(v * 100, decimals=0) if v is not None else None for v in shares]
    st.dataframe(style_plain_dataframe(frame), hide_index=True, width="stretch",
                 height=df_auto_height(len(ingredient_rows)),
                 column_config={'Value': st.column_config.ImageColumn('Value', width=130)})


def _render_pass_capacity_room(detail):
    """Who else shares this player's team-capacity budget, and what the
    conservation pass did to each of them - added 2026-08-25 per explicit
    request ("tell what the issue is... and show how each player in that
    room is affected"). `pass_capacity_ledger` (team-level totals) already
    existed; `pass_capacity_room` (the per-player before/after list) is new
    - see apply_pass_capacity_conservation's player_detail .attrs."""
    ledger = detail.get('pass_capacity_ledger', [])
    room = detail.get('pass_capacity_room', [])
    if not ledger and not room:
        return
    st.markdown("**Team pass-capacity room**")
    for entry in ledger:
        group = entry.get('position_group', '')
        capacity = entry.get('capacity')
        trusted = entry.get('trusted_claim')
        tail = entry.get('tail_claim')
        if capacity is None:
            st.caption(f"{group}: {entry.get('reason', 'no capacity signal')}")
            continue
        claimed = (trusted or 0.0) + (tail or 0.0)
        # PASS_CAPACITY_DEADBAND, not a tighter ad-hoc epsilon - that used to
        # read "over budget by 0.1" in the same breath as the backend's own
        # "within 0.5 of budget; left unadjusted" reason right after it,
        # which is a genuine contradiction: this room was NOT actually
        # rescaled at that margin, so it shouldn't be flagged as over here
        # either. Matching the same tolerance the allocator itself used to
        # decide "no-op" keeps the warning reserved for a room that was
        # actually rescaled.
        over_budget = abs(claimed - capacity) > PASS_CAPACITY_DEADBAND
        issue = (f"claimed {claimed:.1f} targets against a {capacity:.1f} budget - "
                f"{'over' if over_budget else 'within'} budget by {abs(claimed - capacity):.1f}")
        (st.warning if over_budget else st.caption)(f"{group} room: {issue}. {entry.get('reason', '')}")
    if room:
        room_df = pd.DataFrame(room)
        room_df['Δ targets'] = (room_df['targets_after'] - room_df['targets_before']).round(3)
        display = room_df.rename(columns={
            'player': 'Player', 'position': 'Pos', 'tier': 'Tier',
            'targets_before': 'Targets before', 'targets_after': 'Targets after',
        })[['Player', 'Pos', 'Tier', 'Targets before', 'Targets after', 'Δ targets']]
        this_player = detail.get('player')
        style_grid = pd.DataFrame('', index=display.index, columns=display.columns)
        highlight_rows = room_df['player'].astype(str).eq(str(this_player))
        style_grid.loc[highlight_rows, :] = 'font-weight:bold; background-color:rgba(127,127,127,0.15);'
        st.dataframe(
            display.style.apply(lambda _: style_grid, axis=None).format(
                {'Targets before': '{:.2f}', 'Targets after': '{:.2f}', 'Δ targets': '{:+.2f}'}),
            hide_index=True, width="stretch", height=df_auto_height(len(display)))
        quiet_note("This player's row is highlighted. Everyone in a group is scaled by the same factor "
                  "(budget ÷ claim) - nobody is protected and nobody is pinned. 'Tier' only labels the eight "
                  "highest-projected pass catchers ('trusted') against the rest ('tail'); it does not change the math. "
                  "Receptions and receiving yards move with targets; receiving TDs are left as projected.", "How the vacancy is shared")


_VACANCY_VOLUME_LABELS = {
    'passing_attempts': 'Pass attempts',
    'rushing_attempts': 'Carries',
    'targets': 'Targets',
}


# A vacated per-game volume at/below this bar is not worth a full
# redistribution table - the OUT player was a bit part in that stat, and the
# reallocation is a fantasy-negligible sliver.  Per explicit request
# 2026-08-31: "only show the true reallocation for injured players that drew
# >1 target or >1 carry per game" (tightening the earlier 1.5-target /
# 3-carry bar; a 0.1-target vacancy was still rendering a full grid row when
# the open player happened to be a recipient).  QB pass attempts have no bar
# - a missing QB is never minor.
_VACANCY_NEGLIGIBLE_PER_GAME = {'targets': 1.0, 'rushing_attempts': 1.0}


def _vacancy_trusted_tier_cutoff(volume_key, source_role):
    """Depth cutoff at/above which a fill-in is worth its own row.  Carries -
    and an RB's vacated targets - use the RB room's tier; a receiver's vacated
    targets use the pass-catcher room's tier.  QB pass attempts (single named
    replacement) are never trimmed."""
    if volume_key == 'rushing_attempts':
        return PASS_CAPACITY_TRUSTED_TIER_RB
    if volume_key == 'targets':
        return (PASS_CAPACITY_TRUSTED_TIER_RB
                if str(source_role or '').upper().startswith('RB')
                else PASS_CAPACITY_TRUSTED_TIER)
    return None


def _summarize_vacancy_entry(entry, this_player):
    """Decide how one vacancy-ledger row should be shown.  Pure (no Streamlit)
    so it is unit-tested directly.  Returns a dict with 'kind':
      'skipped'    - stale provenance / no eligible recipient, nothing vacated
      'negligible' - the OUT player's per-game volume is at/below the
                     show-a-distribution bar (see _VACANCY_NEGLIGIBLE_PER_GAME);
                     collapses to the same informative one-line 'text' as the
                     'full' caption but with NO recipient grid, even for the
                     player whose decomposition this is
      'full'       - normal: 'caption', 'recipients' (table rows kept to the
                     trusted tier), and 'minor' (a one-line remainder summary
                     for the fill-ins that were trimmed, or None)
    In the 'full' case THIS player's own row is always kept, even when small
    or below the tier."""
    volume_key = str(entry.get('volume', '') or '')
    label = _VACANCY_VOLUME_LABELS.get(volume_key, volume_key or 'volume')
    source_player = str(entry.get('source_player', '') or 'OUT teammate')
    vacated = float(entry.get('vacated', 0.0) or 0.0)
    allocated = float(entry.get('allocated', 0.0) or 0.0)
    unallocated = float(entry.get('unallocated', 0.0) or 0.0)
    reason = str(entry.get('reason', '') or '')
    recips = list(entry.get('recipients', []) or [])

    if vacated <= 0 and not recips:
        return {'kind': 'skipped', 'text': f"{source_player} — {label}: {reason}"}

    caption = (f"{source_player} out — {vacated:.1f} {label.lower()} vacated; "
               f"{allocated:.1f} redistributed to active teammates, "
               f"{unallocated:.1f} left unfilled. {reason}").rstrip()

    # Below ~1 vacated target / carry per game the OUT player was a bit part
    # in that stat: keep the informative caption, drop the recipient grid -
    # even when the open player is one of the (tiny) recipients (explicit
    # request 2026-08-31). A missing QB has no bar (passing_attempts absent).
    neg = _VACANCY_NEGLIGIBLE_PER_GAME.get(volume_key)
    if neg is not None and vacated < neg:
        return {'kind': 'negligible', 'text': caption}

    cutoff = _vacancy_trusted_tier_cutoff(volume_key, entry.get('functional_source_role'))
    kept, minor_n, minor_vol = [], 0, 0.0
    for r in recips:
        rank = r.get('team_rank')
        name = str(r.get('player', ''))
        if cutoff is None or rank is None or rank <= cutoff or name == this_player:
            kept.append({
                'Out player': source_player, 'Stat': label,
                'Fills in for them': name,
                'Volume added': round(float(r.get('allocated', 0.0) or 0.0), 2),
            })
        else:
            minor_n += 1
            minor_vol += float(r.get('allocated', 0.0) or 0.0)
    minor = (f"{source_player} — {label}: {minor_n} more fill-in"
             f"{'s' if minor_n != 1 else ''} below the trusted tier absorbed "
             f"{minor_vol:+.2f} combined." if minor_n else None)
    return {'kind': 'full', 'caption': caption, 'recipients': kept, 'minor': minor}


def _render_availability_note(availability):
    """Availability and workload, printed only when it says something: a designation, a playing probability or
    workload under 100%, a FantasyPros read, or a real availability source. A healthy player with no designation
    is "plays 100%, workload 100%" - true for most of the board, so the line was noise (2026-10-07)."""
    def _num(value):
        try:
            number = float(value)
            return number if np.isfinite(number) else None
        except (TypeError, ValueError):
            return None

    status = availability.get('status')
    if str(status or '').strip().lower() in ('', 'no current designation', 'healthy', 'none'):
        status = None          # the builder's own words for "nothing reported"
    plays = _num(availability.get('plays_probability'))
    workload = _num(availability.get('workload_if_active'))
    reported = _num(availability.get('reported_probability'))
    # 'no current availability source' is the sentinel for "nothing to report".
    source = availability.get('source')
    has_source = bool(source) and source != 'no current availability source'
    routine = (not status and not has_source and reported is None
               and (plays is None or plays >= 0.999) and (workload is None or workload >= 0.999))
    if routine:
        return
    st.markdown("**Availability and workload**")
    st.caption(
        f"{status or 'No designation'} — plays {(plays if plays is not None else 1.0):.0%} of the time; "
        f"workload if active {(workload if workload is not None else 1.0):.0%}."
    )
    if reported is not None:
        st.caption(
            f"FantasyPros reported {reported:.0%} chance to play — shown for reference only, "
            "not an input to this projection. Only Out and Doubtful change the model (both → not playing)."
        )
    if has_source:
        availability_note = availability.get('note') or ''
        st.caption(
            f"Source: {source} ({availability.get('match_method', 'not recorded')})"
            f"{f'; {availability_note}' if availability_note else ''}."
        )


def _render_points_path(detail):
    """How the fantasy-point total moves from the raw model number to the one on the board: one small table
    (raw -> calibrated -> season anchor) in place of two paragraphs of captions. A stage that did not fire is not
    listed, and with neither there is nothing to show."""
    calibration = detail.get('calibration', {}) or {}
    anchor = detail.get('season_anchor')
    opening = detail.get('opening_week_calibration')
    questionable = detail.get('questionable_workload')
    stat_cut = detail.get('questionable_stat_cut')          # the same cut on the stat columns (v2_questionable_stat_cut)
    top_end = detail.get('top_end_yardage')
    luck = detail.get('expected_points_luck')
    from_line = detail.get('points_from_stat_line')
    rows = []
    if calibration.get('enabled'):
        raw = float(calibration.get('raw_points', detail['raw_points']))
        calibrated = float(calibration.get('displayed_points', detail['calibrated_points']))
        if top_end:
            # raw is already the re-scored compressed line; show the uncompressed total first
            before = float(top_end['points_before'])
            rows.append({'Stage': 'Raw model', 'Points': f"{before:.2f}", 'Change': '—',
                         'Basis': 'Volume × per-opportunity rates × context, before any calibration.'})
            rows.append({'Stage': 'Top-end yardage', 'Points': f"{raw:.2f}", 'Change': f"{raw - before:+.2f}",
                         'Basis': "High yardage counts in part (see 'Top-end yardage Δ' in the stat table)."})
        else:
            rows.append({'Stage': 'Raw model', 'Points': f"{raw:.2f}", 'Change': '—',
                         'Basis': 'Volume × per-opportunity rates × context, before any calibration.'})
        if opening:
            rows.append({'Stage': 'Calibrated (per stat)', 'Points': f"{calibrated:.2f}",
                         'Change': f"{calibrated - raw:+.2f}",
                         'Basis': (f"Week {opening.get('week', detail.get('target_week'))} opening-week lines: each stat "
                                   "pulled toward what past opening weeks produced (see 'Opening-week calibration Δ' "
                                   "in the stat table), then re-scored. Replaces the position points line.")})
        else:
            rows.append({'Stage': 'Calibrated', 'Points': f"{calibrated:.2f}", 'Change': f"{calibrated - raw:+.2f}",
                         'Basis': (f"Position line fitted on past seasons: "
                                   f"{float(calibration.get('slope', 1.0)):.3f} × raw "
                                   f"+ {float(calibration.get('intercept', 0.0)):.3f}.")})
    if anchor:
        before, after = float(anchor['before']), float(anchor['after'])
        rows.append({'Stage': 'Season anchor', 'Points': f"{after:.2f}", 'Change': f"{after - before:+.2f}",
                     'Basis': (f"Pulled ×{float(anchor['factor']):.2f} of the way toward his own average of "
                               f"{float(anchor['mean']):.1f} pts over {int(anchor['games'])} games this season.")})
    if questionable and not stat_cut:
        before, after = float(questionable['before']), float(questionable['after'])
        rows.append({'Stage': 'Questionable tag', 'Points': f"{after:.2f}", 'Change': f"{after - before:+.2f}",
                     'Basis': (f"Listed Questionable: WRs who then play average "
                               f"{1 - float(questionable['factor']):.0%} below projection (×{float(questionable['factor']):.2f}).")})
    if luck:
        before, after = float(luck['before']), float(luck['after'])
        ahead = float(luck['luck_pg']) > 0
        center = float(luck.get('center', 0.0) or 0.0)
        against = (f" (measured against the average {detail.get('position', 'QB')}'s {center:+.1f})" if center else '')
        rows.append({'Stage': 'Usage vs results', 'Points': f"{after:.2f}", 'Change': f"{after - before:+.2f}",
                     'Basis': (f"Over {int(luck['games'])} earlier games he scored {abs(float(luck['luck_pg'])):.1f} pts per game "
                               f"{'more' if ahead else 'less'} than his usage was worth (nflverse expected points){against}; "
                               f"{abs(float(luck['factor'])):.2f} of that comes back.")})
    if from_line:
        before, after = float(from_line['before']), float(from_line['after'])
        rows.append({'Stage': 'Stat line scored', 'Points': f"{after:.2f}", 'Change': f"{after - before:+.2f}",
                     'Basis': ("The stat line shown, scored" + (" (× Questionable cut)" if questionable and not stat_cut else "")
                               + (" (Questionable cut already in it)" if stat_cut else "")
                               + "; rows above only feed the recal's 3-pt gate.")})
    if not rows:
        return
    st.markdown("**How the point total is built**")
    frame = pd.DataFrame(rows)
    st.dataframe(style_plain_dataframe(frame), hide_index=True, width="stretch", height=df_auto_height(len(frame)))
    if anchor or questionable or top_end or luck or from_line:
        parts = []
        if top_end:
            parts.append(
                "**Top-end yardage**: projected receiving yards and RB rushing yards above 60 count only in "
                "part, because in 2021-2025 the model's high yardage projections came up well short (100+ projected "
                "receiving yards averaged 84). Unlike the steps below it changes the stat line itself, so the yards "
                "in the stat table are the compressed ones.")
        if anchor:
            parts.append(
                "**Calibration** shrinks the raw model total toward the positional mean with a line fitted on past "
                "seasons. **Season anchor** exists because the model's week-to-week departures from a player's own "
                "average run too large, most of all for WR and RB late in the season, so the total is pulled part of "
                "the way back toward his own average. It applies to the point total only, not to the individual stat "
                "lines.")
        if stat_cut:
            cuts = ', '.join(f"{name.replace('receiving_', 'rec ').replace('_', ' ')} ×{after / before:.2f}"
                             for name, (before, after) in stat_cut.items() if before)
            who = ("a running back listed Questionable on the final injury report who then played got fewer carries "
                   "than his healthy line" if 'rushing_attempts' in stat_cut else
                   "a receiver listed Questionable on the final injury report who then played produced less than his "
                   "healthy line, stat by stat")
            parts.append(
                f"**Questionable tag**: in 2021-2025 {who}. The stat lines above already carry the cut "
                f"({cuts}) and the total is that line scored. This is not a chance of sitting out: he is still counted as "
                "playing. Only Out and Doubtful change availability.")
        elif questionable:
            parts.append(
                "**Questionable tag**: in 2021-2025 a receiver listed Questionable on the final injury report who then "
                "played scored about 17% below his projection (yards and touchdowns, not targets), where untagged "
                "receivers matched it. This is not a chance of sitting out: he is still counted as playing, and the "
                "stat lines above are his healthy lines. Only Out and Doubtful change availability.")
        if from_line:
            parts.append(
                "**Stat line scored** (since 2026-11-02): the point total is the displayed stat line scored, so points "
                "and stats agree. Before, a separate chain on the total (points line, season anchor, usage vs results) "
                "set it; held out it was no more accurate. QBs and TEs in weeks 1-2 still use the points line.")
        if luck:
            parts.append(
                "**Usage vs results**: a receiver whose results ran ahead of what his targets and touches were worth "
                "(nflverse's expected points) tends to give some of it back, and one that ran behind tends to rebound. "
                "In 2021-2025 the next week's miss moved about 0.18 points against each point of per-game difference for "
                "WRs and 0.16 for TEs. It applies to the point total only.")
        _what_these_mean(" ".join(parts))


def _render_vacancy_redistribution(detail):
    """How an OUT teammate's vacated volume is filled in - which player lost
    it and which active teammates absorbed how much of it. Added 2026-08-29
    per explicit request ("add a table that shows how the vacancy volume is
    filled in... so i understand how the volume is redistributed"). The
    per-recipient breakdown rides on each ledger row's `recipients` list -
    the RB allocator path always recorded it; `redistribute_v2_vacated_usage`
    (QB handoff, and WR/TE when the RB allocator is off) was extended to
    record it the same day. `detail['vacancy']` is already filtered to this
    player's team upstream.

    2026-08-30 per explicit request: an OUT player who vacated ~1 or fewer
    targets / carries per game (tightened from 1.5 / 3.0 on 2026-08-31)
    collapses to a one-line caption, and recipients below the trusted tier
    (PASS_CAPACITY_TRUSTED_TIER / _RB) are rolled into a single remainder line
    instead of cluttering the grid - the deep-roster fill-ins aren't getting
    a relevant look."""
    vacancy = detail.get('vacancy', [])
    if not vacancy:
        return
    this_player = str(detail.get('player', ''))
    # 2026-10-07 per explicit request ("all of this text is essentially useless the way it is presented"): the
    # section prints only what bears on THIS player's number. A teammate whose absence vacated nothing (a QB the
    # QB1 gate had already zeroed, "No projected, active role-compatible replacement") and one too small to move
    # anything (under ~1 target/carry) are dropped unless this player actually received some of it, in which case
    # they collapse into one line below the table instead of a full sentence each.
    shown, small_lines = [], []
    for entry in vacancy:
        summ = _summarize_vacancy_entry(entry, this_player)
        if summ['kind'] == 'skipped':
            continue
        if summ['kind'] == 'negligible':
            mine = next((r for r in (entry.get('recipients') or [])
                         if str(r.get('player', '')) == this_player and float(r.get('allocated', 0.0) or 0.0) > 0), None)
            if mine is not None:
                label = _VACANCY_VOLUME_LABELS.get(str(entry.get('volume', '')), 'volume').lower()
                small_lines.append(f"{entry.get('source_player') or 'a teammate'} ({float(entry.get('vacated', 0.0) or 0.0):.1f} "
                                   f"{label} vacated, {float(mine['allocated']):+.2f} to this player)")
            continue
        shown.append(summ)
    if not shown and not small_lines:
        return
    st.markdown("**How vacated volume is redistributed**")
    recipient_rows, minor_lines = [], []
    for summ in shown:
        st.caption(summ['caption'])
        recipient_rows.extend(summ['recipients'])
        if summ['minor']:
            minor_lines.append(summ['minor'])
    if small_lines:
        st.caption("Smaller absences that reached this player: " + "; ".join(small_lines) + ".")
    if recipient_rows:
        rec_df = pd.DataFrame(recipient_rows)
        style_grid = pd.DataFrame('', index=rec_df.index, columns=rec_df.columns)
        highlight = rec_df['Fills in for them'].astype(str).eq(this_player)
        style_grid.loc[highlight, :] = 'font-weight:bold; background-color:rgba(127,127,127,0.15);'
        st.dataframe(
            rec_df.style.apply(lambda _: style_grid, axis=None).format({'Volume added': '{:+.2f}'}),
            hide_index=True, width="stretch", height=df_auto_height(len(rec_df)))
        if highlight.any():
            st.caption("This player's row is highlighted.")
    for line in minor_lines:
        st.caption(line)


def _render_decomposition_audit_body(detail):
    """Everything about THIS player that isn't needed at a glance -
    role/depth-chart provenance, the RB allocator ledger, availability, and
    the injury/vacancy ledger. Lives in its own "Role, audit & data sources"
    tab (moved out of a same-page expander 2026-08-25) instead of being
    permanently on-page.

    TRIMMED 2026-08-24 per explicit request. This used to also carry a
    'Data confidence and cutoff safeguards' block that dumped ~12 fields on
    every single player, most of which were identical across the entire
    ~900-player pool (raw pipeline-mode tags, the full Ourlads/availability
    warning lists, QB1-selection state, role-segment counts) - real audit
    trail, but about the pipeline that built the whole board, not about
    whichever player happened to be open. That content now lives once, in
    _render_pipeline_diagnostics (the last tab of the "Live data pulls"
    expander). What's left
    here only ever prints when it has something to say about THIS player:
    zero-value branches (no role change detected, no alignment profile
    active, a routine exact-name depth-chart match, no real availability
    source) are skipped rather than printed as boilerplate "nothing to
    report" lines."""
    role = detail.get('role', {})

    def _present(key):
        value = role.get(key)
        return value is not None and pd.notna(value)

    # The shares as small meters out of 100% (2026-11-16 request); the two numbers on other scales stay as text.
    meters = [(label, float(role[key]), decimals) for label, key, decimals in (
        ('Expected snaps', 'expected_snap_share', 0), ('Role confidence', 'role_confidence', 0),
        ('Target share', 'target_share', 1), ('Carry share', 'carry_share', 1)) if _present(key)]
    # Role-change evidence is 0% for nearly every player (it only fires
    # when the allocator actually detected a change) - showing it only
    # when non-zero turns a near-universal "0%" line into a real signal.
    if _present('role_change_confidence') and float(role['role_change_confidence']) > 0:
        meters.append(('Role-change evidence', float(role['role_change_confidence'])))
    notes = [f"{label}: {float(role[key]):{fmt}}" for label, key, fmt in (
        ('Target-earner score', 'target_earner_score', '.2f'), ('ADOT', 'adot', '.1f')) if _present(key)]
    st.markdown("**Expected role**")
    if meters or notes:
        render_meter_row(meters, notes)
    else:
        st.caption("No time-valid role profile was available.")

    _render_role_confidence_table(role)

    if (detail.get('position') == 'QB' and role.get('qb_projected_starter')
            and (role.get('qb1_start_probability') or 1.0) < 0.999):
        st.info(f"Probable QB1: {role['qb1_start_probability']:.0%} chance he starts; projected at that share of a "
                "starter's workload. Select a QB1 on the Depth Charts tab to confirm.")
    elif detail.get('position') == 'QB' and role.get('qb_projected_starter'):
        st.success(f"Expected QB1: full workload from {role.get('starter_source', 'QB1 selection')}.")
    elif detail.get('position') == 'QB' and role.get('qb1_selection_required'):
        st.warning("QB1 selection required: this room receives no normal QB volume until one player is selected.")
        team = detail.get('team')
        if team:
            st.button(
                f"🏈 Select {team} QB1", key=f"wr_deepdive_nav_qb1_{team}",
                on_click=_switch_tab_from_fragment, args=(TAB_DEPTH_CHARTS,),
                kwargs={'dc_jump_to_team': team, 'dc_jump_to_year': detail.get('season_year')},
            )
    elif detail.get('position') == 'QB':
        st.caption("QB status: not the expected starter; projected QB volume is held at zero.")
    elif role.get('starter_source') and role.get('starter_source') != 'Not applicable':
        st.caption(f"Starter/workload source: {role['starter_source']}.")
    # The partial-game screen ("N interrupted games excluded from rate evidence") is not repeated here: each
    # excluded game already shows as "Excluded - <reason>" in the Included column of that stat's game log (Deep
    # dive), which says WHICH game and why, where a bare count could not.
    if role.get('returning_role_restored'):
        st.info(
            'Preseason role restoration: prior missed games were not treated as a reduced Week 1 workload; '
            f"the player's proven active-game role was used ({role.get('returning_role_reason', 'role recovery')})."
        )
    elif (role.get('preseason_role_source') not in (None, 'Not applicable')
          and not str(role.get('preseason_role_source')).lower().startswith('observed current-season')):
        # "observed current-season role" is every in-season player's source and says nothing; the line is only
        # worth printing when the role came from somewhere else (a depth chart, a prior season).
        st.caption(f"Role source: {role['preseason_role_source']}.")
    if role.get('ourlads_role_floor_applied'):
        label = role.get('ourlads_role_position_label') or detail.get('position')
        rank = role.get('ourlads_role_available_rank')
        floor = role.get('ourlads_role_floor')
        st.caption(
            f"Imported Ourlads evidence: available {label} depth rank "
            f"{int(rank) if rank is not None else '—'} supplied a conservative "
            f"{floor:.0%} role floor; it did not set full snaps or target share."
            if floor is not None else
            f"Imported Ourlads evidence: available {label} depth role was considered."
        )
    # A routine exact-name/high-confidence match is the expected case
    # for the vast majority of players and says nothing worth reading -
    # only surface this line when the match itself is uncertain.
    match_method = role.get('identity_match_method')
    match_confidence = role.get('identity_match_confidence')
    if match_method and not (match_method == 'exact name' and match_confidence == 'high'):
        source_name = role.get('ourlads_source_name') or detail['player']
        st.caption(
            f"Depth-chart identity: {source_name} → {detail['player']} "
            f"via {match_method} ({match_confidence or 'unrated'} confidence)."
        )
    if role.get('identity_match_warning'):
        st.warning(f"Depth-chart identity warning: {role['identity_match_warning']}")
    if role.get('ourlads_source_status_warning'):
        st.warning(
            f"Depth-chart status flag: {role['ourlads_source_status_warning']}. "
            "It is a chart-source warning only; current availability controls the projection."
        )
    # The alignment evidence note (which weeks of slot / non-slot data fed the profile) moved into the "What these
    # mean:" dropdown under the alignment table in the Overview tab, next to the numbers it describes.

    # Every share/volume column in the two RB allocation tables at three
    # decimals. style_plain_dataframe's auto-detection would give these one,
    # which is not enough resolution for an allocation share: a third back's
    # 0.112 target share and a fourth's 0.061 both collapse to "0.1", and the
    # whole point of the table is to show how the team's capacity split.
    _RB_ALLOCATION_DECIMALS = {
        'capacity': 3, 'allocated': 3, 'unallocated': 3, 'other_fraction': 3,
        'Expected Snap Share': 3, 'Preseason carry share': 3, 'Preseason target share': 3,
        'Projected carries': 3, 'Projected targets': 3,
    }

    if detail.get('position') == 'RB' and (
            role.get('rb_allocator_applied')
            or role.get('rb_allocation_eligibility_reason')
            or role.get('rb_allocation_source')):
        st.markdown("**Preseason RB allocation**")
        quiet_note("Core-RB snaps, carries, and targets are reconciled separately. "
            "The residual is an explicit other/unallocated bucket rather than a hidden role for every reserve.", "Notes")
        capacity = detail.get('rb_capacity_ledger', [])
        if capacity:
            capacity_frame = pd.DataFrame(capacity)
            display_columns = [
                column for column in ('resource', 'capacity', 'allocated', 'unallocated',
                                       'candidate_count', 'other_fraction', 'reason')
                if column in capacity_frame.columns
            ]
            st.dataframe(
                style_plain_dataframe(capacity_frame[display_columns],
                                      decimals_by_col=_RB_ALLOCATION_DECIMALS),
                hide_index=True, width="stretch")
        allocation = detail.get('rb_team_allocation', [])
        if allocation:
            with st.expander("Team RB allocation and projected opportunities"):
                st.dataframe(
                    style_plain_dataframe(pd.DataFrame(allocation),
                                          decimals_by_col=_RB_ALLOCATION_DECIMALS),
                    hide_index=True, width="stretch")
        source = role.get('rb_allocation_source') or 'not recorded'
        reason = role.get('rb_allocation_eligibility_reason') or 'not recorded'
        st.caption(f"Allocator eligibility: {reason}. Source: {source}.")
        if role.get('rb_established_incumbent_backstop'):
            st.info("Established-incumbent safety backstop kept this active same-team RB eligible despite a source-match issue.")
        segment_status = role.get('rb_role_segment_status')
        if segment_status and segment_status != 'no_clear_internal_gap':
            segment_bits = [f"status {segment_status}"]
            for label, key, fmt in (
                ('pre-gap snaps', 'rb_segment_pre_absence_snap_share', '.0%'),
                ('gap games', 'rb_segment_gap_games', '.0f'),
                ('return snaps', 'rb_segment_return_snap_share', '.0%'),
                ('incumbent credit', 'rb_interrupted_incumbent_credit', '.2f'),
                ('shared-healthy lead', 'rb_shared_healthy_lead_score', '+.2f'),
                ('replacement downweight', 'rb_replacement_only_downweight', '.2f'),
            ):
                value = role.get(key)
                if value is not None and pd.notna(value):
                    segment_bits.append(f"{label} {float(value):{fmt}}")
            st.caption("Role-segment evidence: " + " · ".join(segment_bits))

    if detail.get('position') == 'QB':
        qb_stats_detail = detail.get('stats', {})
        blend_source = next(
            (v for v in qb_stats_detail.values() if v.get('qb1_blend_applied')), None)
        if blend_source:
            st.markdown("**QB1 volume blend**")
            quiet_note("Passing/rushing attempts are rebuilt from team dropback capacity (raw team-game "
                "history) and this QB's own rush-share tendency, not carried forward as a flat "
                "per-game rate - a real rushing floor lowers projected passing volume even when the "
                "underlying per-game passing history is completely clean.", "Notes")
            capacity = blend_source.get('qb1_blend_team_dropback_capacity')
            personal_db = blend_source.get('qb1_blend_personal_dropbacks')
            personal_share = blend_source.get('qb1_blend_personal_rush_share')
            league_share = blend_source.get('qb1_blend_league_rush_share')
            evidence_w = blend_source.get('qb1_blend_evidence_weight')
            prior2_w = blend_source.get('qb1_blend_prior2_weight')
            prior2_db = blend_source.get('qb1_blend_personal_dropbacks_2024')
            blend_rows = []
            if capacity is not None:
                blend_rows.append({
                    'Input': 'Team dropback capacity', 'Value': f"{capacity:.1f}/game",
                    'Source': "raw team-game history (unfiltered - see this QB's own row for why)"})
            if personal_db is not None:
                blend_rows.append({
                    'Input': 'Personal dropback sample', 'Value': f"{personal_db:.0f}",
                    'Source': 'his own prior-season pass + rush attempts, eligible games only'})
            if personal_share is not None:
                blend_rows.append({
                    'Input': 'Personal rush share', 'Value': f"{personal_share:.0%}",
                    'Source': 'his own rush attempts ÷ his own dropbacks'})
            if league_share is not None:
                blend_rows.append({
                    'Input': 'League-average rush share', 'Value': f"{league_share:.0%}",
                    'Source': 'qualified QBs, same prior season'})
            if evidence_w is not None:
                blend_rows.append({
                    'Input': 'Self-weight', 'Value': f"{evidence_w:.0%}",
                    'Source': 'how much his OWN rush share (vs. league average) counts'})
            if prior2_w:
                blend_rows.append({
                    'Input': 'Two-years-back grounding', 'Value': f"{prior2_w:.0%}",
                    'Source': (f"weight toward his prior2 season ({prior2_db:.0f} dropbacks that year)"
                              if prior2_db else 'weight toward his prior2 season')
                    + ' - active because his prior-season sample is thin relative to a full season'})
            if blend_rows:
                st.dataframe(style_plain_dataframe(pd.DataFrame(blend_rows)), hide_index=True,
                             width="stretch", height=df_auto_height(len(blend_rows)))

    _render_availability_note(detail['availability'])
    _render_points_path(detail)
    _render_vacancy_redistribution(detail)

    _render_pass_capacity_room(detail)

    # Historical/backtest classification only matters in the deviant
    # case - a live/upcoming target is the default for every normal
    # session and doesn't need a line saying so on every player.
    contract = detail.get('data_contract', {})
    if contract.get('historical_target'):
        st.caption(
            "Target classified as historical/backtest; "
            f"latest observed week: {contract.get('latest_observed_week') or 'none'}."
        )


# Market prop-stat name -> a readable row label for the "Market lines" tab.
# Anything not listed falls back to a title-cased split, which is already
# fine for the fumble / field-goal buckets a skill player never carries.
_MARKET_STAT_LABEL = {
    'passing_yards': 'Passing yards', 'passing_tds': 'Passing TDs',
    'passing_interceptions': 'Interceptions', 'attempts': 'Pass attempts',
    'carries': 'Rush attempts', 'rushing_yards': 'Rushing yards',
    'rushing_tds': 'Rushing TDs', 'targets': 'Targets', 'receptions': 'Receptions',
    'receiving_yards': 'Receiving yards', 'receiving_tds': 'Receiving TDs',
}
# Row order for that tab: pass, then rush, then catch - the same volume-first
# sequence every other stat display in the app uses.
_MARKET_STAT_ORDER = [
    'attempts', 'passing_yards', 'passing_tds', 'passing_interceptions',
    'carries', 'rushing_yards', 'rushing_tds',
    'targets', 'receptions', 'receiving_yards', 'receiving_tds',
]


def _render_market_lines_tab(detail, market_detail):
    """Every live sportsbook/DFS line pulled for this player, ONE ROW PER
    STAT: each book's posted line and its published O/U odds together in
    that book's own column, then a final **De-vig** column with the
    reliability-weighted multi-book consensus of the vig-stripped fair
    values (real sportsbooks over the pick'em products) - the exact number
    behind the ranking table's 'Market Proj Pts' and the Overview tab's
    'Market avg'. Underdog's shaded lines and PrizePicks demon/goblin picks
    are excluded from scoring and omitted here.
    """
    if not market_detail:
        st.caption("No market lines matched this player (the board is only the current slate) - "
                   "pull them in **📡 Live data pulls → Market props**.")
        return

    book_lines = market_detail.get('book_lines')
    consensus = market_detail.get('consensus') or {}
    medians = market_detail.get('medians') or {}
    scoring_mode = market_detail.get('scoring_mode') or detail.get('scoring_mode') or 'Full PPR'

    summary_bits = []
    model_total = detail.get('raw_points')
    if model_total is not None and pd.notna(model_total):
        summary_bits.append(f"Model {float(model_total):.1f} pts")
    partial = market_detail.get('market_points_partial')
    if partial is not None and pd.notna(partial):
        summary_bits.append(f"Market, priced only {float(partial):.1f} pts")
    full = market_detail.get('market_points_full')
    if full is not None and pd.notna(full):
        summary_bits.append(f"Market, model-backfilled {float(full):.1f} pts")
    cov = market_detail.get('coverage')
    if cov is not None and pd.notna(cov):
        summary_bits.append(f"{float(cov) * 100:.0f}% of a typical week priced")
    if summary_bits:
        st.markdown("  ·  ".join(summary_bits))

    if book_lines is None or getattr(book_lines, 'empty', True):
        st.caption("A market total came through with no per-book lines - nothing to break down.")
        return

    bl = book_lines.copy()
    bl['book'] = bl['provider'].astype(str).str.split(' (', regex=False).str[0]
    for _c in ('line', 'over_payout', 'under_payout'):
        bl[_c] = pd.to_numeric(bl.get(_c), errors='coerce')

    def _dec_to_american(d):
        """Decimal odds -> a readable American string; None for a pick'em
        (no real price) or a bare payout multiplier of ~1.0."""
        if d is None or not np.isfinite(d) or d <= 1.01:
            return None
        return f"+{round((d - 1) * 100)}" if d >= 2.0 else f"−{round(100 / (d - 1))}"

    def _fmt_num(stat, v):
        if v is None or not np.isfinite(v):
            return '—'
        return f"{v:.0f}" if stat in ('passing_tds', 'rushing_tds', 'receiving_tds',
                                      'passing_interceptions') and abs(v - round(v)) < 1e-6 \
            else f"{v:.2f}"

    def _cell(stat, r):
        """One book's line and its O/U odds in a single cell -
        '81.5 (−108/−118)', or just '81.5' when the book posts no per-side
        price (PrizePicks; an even-both-ways Underdog line)."""
        ln = _fmt_num(stat, r['line'])
        o_am = _dec_to_american(r['over_payout'])
        u_am = _dec_to_american(r['under_payout'])
        return f"{ln} ({o_am}/{u_am})" if (o_am and u_am) else ln

    # Book columns, real sportsbooks first, limited to the books that
    # actually posted a line for this player.
    _BOOK_ORDER = ['DraftKings', 'Pinnacle', 'Underdog', 'PrizePicks']
    present = [b for b in _BOOK_ORDER if b in set(bl['book'])]
    present += [b for b in bl['book'].unique() if b not in present]

    ordered = [s for s in _MARKET_STAT_ORDER if s in set(bl['market'])]
    ordered += [s for s in bl['market'].unique() if s not in ordered]

    # ONE ROW PER STAT: each book's line+odds in its column, the vig-stripped
    # multi-book consensus mean in the final De-vig column.
    rows = []
    for stat in ordered:
        label = _MARKET_STAT_LABEL.get(stat, stat.replace('_', ' ').capitalize())
        sub = bl[bl['market'] == stat]
        row = {'Stat': label}
        for book in present:
            br = sub[sub['book'] == book]
            row[book] = _cell(stat, br.iloc[0]) if not br.empty else '—'
        avg = consensus.get(stat, np.nan)
        row['De-vig'] = _fmt_num(stat, float(avg)) if pd.notna(avg) else '—'
        median = medians.get(stat, np.nan)
        row['Model median'] = _fmt_num(stat, float(median)) if pd.notna(median) else '—'
        rows.append(row)

    tbl = pd.DataFrame(rows, columns=['Stat'] + present + ['De-vig', 'Model median'])
    st.dataframe(style_plain_dataframe(tbl), hide_index=True, width="stretch",
                 height=df_auto_height(len(tbl)),
                 column_config={'Model median': st.column_config.Column(
                     help="This model's median for the stat - the middle game, half of games above it - "
                          "the number a posted line is priced against. The average (the table's De-vig "
                          "compares with that) sits above it for a skewed stat.")})
    quiet_note(
        f"One row per stat, re-scored under {scoring_mode}. Each book cell is its posted **line**, then its "
        "**over/under odds** in parentheses (American; none shown = a pick'em with no per-side price). "
        "**De-vig** is the reliability-weighted multi-book consensus of the vig-stripped fair values - the figure "
        "behind **Market Proj Pts** and the Overview tab's **Market avg**. **Model median** is this model's own "
        "median for the stat. Underdog's shaded lines and PrizePicks demon/goblin picks are excluded.",
        "How to read this")


def _open_projection_dialog(detail, market_detail=None):
    """Open the backend-produced weekly projection decomposition: a header
    (identity, top-line points, matchup toughness) always on top, then three
    tabs - Overview (primary at-a-glance table + tabbed Deep Dive), Range of
    outcomes (bust/median/boom), and Role, audit & data sources - replacing
    what was previously one long scroll of every section stacked in a row
    (explicit request, 2026-08-25: same content, organized so a specific
    question - "what's my range of outcomes," "why this role" - is one click
    instead of a long scroll).

    st.dialog is ITSELF an implicit st.fragment (confirmed in Streamlit's
    own source, elements/dialog_decorator.py: "st.dialog inherits behavior
    from st.fragment... Streamlit only reruns the dialog function instead
    of the full script") - this whole dialog is therefore a fragment
    NESTED inside _render_board's own fragment, not just a plain function
    called from within it. That's why the cross-tab-jump drain below has
    to live HERE, at the top of _body, rather than at the top of
    _render_board where it was first tried (2026-09-15): a button clicked
    inside this dialog only reruns THIS fragment, never the outer one, so
    _render_board's own top never ran again to find the queued jump -
    confirmed live by a debug toast placed there that simply never fired a
    second time. See _switch_tab_from_fragment's own docstring for the
    full chain of what was tried before this.
    """
    if not detail:
        return

    def _body():
        pending_jump = st.session_state.pop(_PENDING_TAB_JUMP_KEY, None)
        if pending_jump:
            jump_tab_label, jump_context = pending_jump
            switch_tab(jump_tab_label, **jump_context)
            st.rerun()

        # A game's full box score, opened from a Score cell in the logs below, takes the dialog over until the
        # reader goes Back (Streamlit allows one dialog at a time). Nothing below runs while it is open, so the
        # breakdown is rendered exactly as before whenever it is not - see ui/box_view.py.
        box_view = active_box_view(box_owner_key(detail))
        if box_view:
            render_box_view(detail, box_view)
            return

        _render_decomposition_header(detail)

        # key= + on_change="rerun" (this app's pinned 1.59.1 already has
        # it - see app.py's own use of the same mechanism for the outer
        # tab bar) makes each tab's .open real instead of always None, so
        # only the tab actually being looked at computes - the KDE
        # distribution chart (matplotlib), the full audit tables, and the
        # News tab's live FantasyPros fetch used to run on EVERY dialog
        # interaction (any Deep Dive season radio, any OTHER tab click)
        # regardless of which one was visible, since a plain st.tabs()
        # sends every tab's content on every rerun (perf pass 2026-09-15 -
        # same fix app.py already applies to the outer tab bar, for the
        # same reason; see app.py's own comment on why).
        # Fixed key: this tab set never varies by player/position.
        tab_overview, tab_market, tab_outcomes, tab_audit, tab_news = st.tabs(
            ["Overview", "Market lines", "Range of outcomes",
             "Role, audit & data sources", "News"],
            key="wr_decomp_tabs", on_change="rerun")
        st.html(_DIALOG_SCROLL_KEEP_JS, unsafe_allow_javascript=True)

        if tab_overview.open:
            with tab_overview:
                _render_decomposition_primary_table(detail, market_detail)
                # For a TE the primary table's 'Defense multiplier' is the
                # man/zone (scheme) blend, so lead with that worked-calc table
                # and render the alignment table right after it as reference
                # only. For a WR (alignment scores, scheme does not) it stays
                # the single alignment table. _render_scheme_mix is a no-op for
                # anyone but a TE with scheme evidence.
                if detail.get('position') == 'TE':
                    _render_scheme_mix(detail)
                    _render_alignment_mix(detail, reference_only=True)
                else:
                    _render_alignment_mix(detail)

                stats = detail.get('stats', {})
                if stats:
                    st.markdown("**Deep dive**")
                    game_log_by_season = detail.get('game_log_by_season') or {}
                    defense_log_by_season = detail.get('defense_weekly_log_by_season') or {}
                    # Default to whichever season actually has games logged - the
                    # honest empty case is a cold-start CURRENT season, and
                    # there's no reason to land the user on a blank tab by
                    # default when last season's full log is one click away.
                    # Each stat tab owns its OWN season selector below (explicit
                    # request - a single shared control meant switching season
                    # on one stat silently moved every other stat's tab too), so
                    # this is only the shared starting point, not a value that
                    # controls every tab at once.
                    all_years = sorted(set(game_log_by_season) | set(defense_log_by_season), reverse=True)
                    default_year = next(
                        (yr for yr in all_years if game_log_by_season.get(yr)),
                        all_years[0] if all_years else detail.get('season_year'))
                    stat_keys = list(stats.keys())
                    # Keyed by position (not a fixed key): stat_keys itself
                    # is position-determined, and Streamlit falls back to
                    # the first tab on its own if a stored label doesn't
                    # match the current set - this just avoids that reset
                    # ever being visible when switching between two
                    # players at the same position.
                    deep_dive_tabs = st.tabs(
                        [s.replace('_', ' ').title() for s in stat_keys] + ['Context'],
                        key=f"wr_decomp_deep_dive_{detail.get('position')}", on_change="rerun")
                    for stat, tab in zip(stat_keys, deep_dive_tabs[:-1]):
                        if tab.open:
                            with tab:
                                _render_stat_deep_dive(
                                    detail, stat, game_log_by_season, defense_log_by_season, default_year)
                    if deep_dive_tabs[-1].open:
                        with deep_dive_tabs[-1]:
                            _render_context_deep_dive(detail)

        if tab_market.open:
            with tab_market:
                _render_market_lines_tab(detail, market_detail)

        if tab_outcomes.open:
            with tab_outcomes:
                distribution = detail.get('distribution')
                if distribution:
                    _render_distribution_chart(distribution, detail['position'])
                else:
                    st.caption(
                        "Range of outcomes: not available yet for this run — needs scripts/fit_weekly_"
                        "distribution.py's bands (see data/weekly_distribution.py)."
                    )

        if tab_audit.open:
            with tab_audit:
                _render_decomposition_audit_body(detail)

        if tab_news.open:
            with tab_news:
                _render_player_news(detail)

    dialog = st.dialog(f"Projection decomposition — {detail['player']}", width="large",
                       on_dismiss=_close_projection_dialog)(_body)
    dialog()


def _render_player_news(detail):
    """Last 6 FantasyPros news reports for this player, newest first, in one
    scrollable feed - explicit request 2026-08-27.

    AUTO-LOADS on first view of this tab (no button) and caches in
    st.session_state per player for the rest of the session - safe given
    this account's real 500 calls/day cap (confirmed by the user, see
    data.draft_sources' own module comment; FantasyPros' free tier is
    50/month and would NOT support this pattern, which is why every other
    live pull in this app stays button-gated). Revisiting the same player
    later in the same session costs nothing further; a fresh session re-pulls
    once per player actually opened, not the whole pool up front.
    """
    player_name = detail.get('player')
    if not player_name:
        return

    from data.draft_sources import load_player_id_map, get_fantasypros_api_key
    from data.fantasypros_availability import fetch_fantasypros_player_news, resolve_fantasypros_player_id

    api_key, _key_source = get_fantasypros_api_key()
    if not api_key:
        st.caption("No FantasyPros API key set (add one in the Draft HQ tab) - player news needs it.")
        return

    id_map, id_map_err = load_player_id_map()
    fpid = resolve_fantasypros_player_id(player_name, id_map)
    if fpid is None:
        st.caption(
            f"No FantasyPros player ID match for {player_name}"
            + (f" ({id_map_err})" if id_map_err else " (crosswalk has no matching name)")
            + " - can't fetch news for this player."
        )
        return

    cache_key = f'_fp_news_{fpid}'
    if cache_key not in st.session_state:
        with st.spinner("Loading FantasyPros news…"):
            news, error = fetch_fantasypros_player_news(api_key, fpid)
        st.session_state[cache_key] = {'news': news, 'error': error}
    cached = st.session_state[cache_key]

    if cached.get('error'):
        st.error(f"Couldn't fetch news: {cached['error']}")
        if st.button("Retry", key=f'retry_news_{fpid}'):
            del st.session_state[cache_key]
            st.rerun()
        return

    news = cached.get('news') or []
    if not news:
        st.caption("No recent FantasyPros news found for this player.")
        return

    st.caption(f"Last {len(news)} FantasyPros report(s), newest first.")
    with st.container(height=520, border=True):
        for i, item in enumerate(news):
            when = item.get('created_formatted') or item.get('created') or ''
            author = item.get('author')
            st.markdown(f"**{item.get('title') or '(untitled)'}**")
            st.caption(when + (f" — {author}" if author else ''))
            if item.get('desc'):
                st.write(item['desc'])
            if item.get('impact'):
                st.markdown(f"*Fantasy impact:* {item['impact']}")
            link = item.get('link')
            if link:
                st.markdown(f"[Full story]({link})")
            if i < len(news) - 1:
                st.divider()


def _limit_rows(df, key):
    choice = st.selectbox("Show", _SHOW_N_OPTIONS, index=1, key=key)
    return df if choice == "All" or len(df) <= choice else df.head(choice)


def _week_matchups(df, season, week, team_col='Team', opponent_col='Opponent'):
    """This week's real games as [(label, {team_a, team_b}), ...], sorted
    chronologically by actual kickoff - explicit request, so the filter
    reads top-to-bottom as the slate actually plays out (Thursday first,
    early Sunday, late Sunday, Sunday night, Monday) rather than
    alphabetically by team name.

    The unordered team pair still comes off the board's OWN Team/Opponent
    columns rather than a second schedule source - so a label's teams are
    guaranteed to match what's actually on the board, with no cross-source
    team-abbreviation mismatch possible; only the pair is trustworthy this
    way (a row's own Team/Opponent doesn't say which side is home), so the
    label is deliberately "A vs B", not "A @ B". The kickoff TIME and an
    explicit TNF/SNF/MNF/SAT tag for a non-standard-window game (also
    explicit request, Central time) come from data.game_slate.week_kickoffs,
    which IS keyed off the real schedule - that mismatch risk doesn't apply
    to a kickoff time the way it would to which teams are playing.
    """
    if df.empty or team_col not in df.columns or opponent_col not in df.columns:
        return []
    pairs = df[[team_col, opponent_col]].dropna()
    try:
        from data.game_slate import week_kickoffs
        kickoffs = week_kickoffs(season, week)
    except Exception:
        kickoffs = {}
    seen = set()
    matchups = []
    for team, opp in zip(pairs[team_col].astype(str), pairs[opponent_col].astype(str)):
        game = tuple(sorted((team, opp)))
        if game in seen:
            continue
        seen.add(game)
        info = kickoffs.get(game)
        if info:
            sort_key, time_label, day_type = info
            suffix = f" — {time_label}" + (f" ({day_type})" if day_type else "")
        else:
            sort_key, suffix = None, ""
        matchups.append((f"{game[0]} vs {game[1]}{suffix}", {game[0], game[1]}, sort_key))
    # Chronological first; a game the schedule feed has no kickoff for
    # (sort_key None - feed unreachable, or a team code that didn't match)
    # sorts after every real kickoff, then alphabetically among itself,
    # rather than landing wherever the board's own row order happened to
    # put it.
    matchups.sort(key=lambda m: (m[2] is None, m[2] or datetime.datetime.min, m[0]))
    return [(label, teams) for label, teams, _ in matchups]


def _apply_matchup_filter(df, selected_labels, matchups, team_col='Team'):
    """Keep only rows whose team is part of a selected game - empty
    selection means no filtering, same convention as apply_position_group."""
    if not selected_labels or df.empty or team_col not in df.columns:
        return df
    teams = set()
    for label, teams_in_game in matchups:
        if label in selected_labels:
            teams |= teams_in_game
    if not teams:
        return df
    return df[df[team_col].astype(str).isin(teams)]


def _week_options(year):
    """
    [(week, label, is_next_incomplete)], from the real schedule
    (data.game_slate, already built for the Game Slate tab) - reused rather
    than a second week-numbering scheme. Falls back to a bare 1-18 range if
    the schedule feed is unreachable, so the tab still works offline.
    """
    try:
        from data.game_slate import slate_weeks
        weeks, _err = slate_weeks(year)
        reg = [w for w in weeks if w['season_type'] == 'REG']
        if reg:
            return reg
    except Exception:
        pass
    return [{'week': w, 'label': f'Week {w}', 'completed': False} for w in range(1, 19)]


def _default_week_index(weeks):
    """The next UNPLAYED week - a projection tool wants the upcoming week,
    the opposite default from Game Slate's own "last completed" one."""
    for i, w in enumerate(weeks):
        if not w['completed']:
            return i
    return max(len(weeks) - 1, 0)


def _render_fantasypros_weekly_pull(wk_year, wk_week, wk_scoring):
    """
    Button-triggered pull of FantasyPros' own weekly stat-line projection
    for the selected week, straight from their API - same secrets-aware key
    resolution and budget bookkeeping as Draft HQ's ECR/ADP pull
    (data.draft_sources.fetch_fantasypros_weekly_projections costs one call
    PER POSITION requested, see that function's own docstring for why).

    Always rendered, independent of whether this app's own model produced
    anything for the selected week - week 1 is exactly the case where the
    model CAN'T project (see build_weekly_projections' docstring) and
    FantasyPros' own number is the one worth having.

    Stamps a fetch time alongside the pull (`wr_fp_weekly_fetched_at`) so
    the table below can show a real "current to Week N, pulled at TIME"
    indicator instead of leaving whether the FantasyPros numbers are fresh
    or a stale holdover from an earlier week/scoring choice unstated.
    """
    import datetime
    from data.draft_sources import (
        get_fantasypros_api_key, save_fantasypros_api_key,
        fantasypros_api_calls_today, FANTASYPROS_API_DAILY_LIMIT,
        fetch_fantasypros_weekly_projections,
    )
    quiet_note("Pulls FantasyPros' own projected stat line for QB/RB/WR/TE for the selected week - "
        "4 calls (one per position; the endpoint requires a position per request). Shown "
        "alongside this app's model below, never blended into it.", "Details")
    secret_key, key_source = get_fantasypros_api_key()
    if key_source == 'secrets':
        st.caption("🔑 Using the key from `.streamlit/secrets.toml`.")
        api_key = secret_key
    else:
        api_key = st.text_input("FantasyPros API key", type="password",
                                key="wr_fp_api_key", value=secret_key)
        if api_key and api_key != secret_key:
            save_fantasypros_api_key(api_key)

    used_today = fantasypros_api_calls_today()
    fetch = st.button("Fetch weekly projections", key="wr_fp_fetch", disabled=not api_key)
    st.caption(f"{used_today} call{'s' if used_today != 1 else ''} made today "
              f"(cap is {FANTASYPROS_API_DAILY_LIMIT}/day) - this pull costs 4.")
    if fetch:
        with st.spinner("Calling the FantasyPros API…"):
            df, meta = fetch_fantasypros_weekly_projections(api_key, wk_year, wk_week)
        if meta.get('error') and df.empty:
            st.error(f"FantasyPros API: {meta['error']}")
        else:
            st.session_state['wr_fp_weekly_df'] = df
            st.session_state['wr_fp_weekly_meta'] = (wk_year, wk_week, wk_scoring)
            st.session_state['wr_fp_weekly_fetched_at'] = datetime.datetime.now()
            if meta.get('errors'):
                st.warning(f"Some positions failed: {meta['errors']}")
            st.success(f"Pulled {len(df):,} FantasyPros weekly projections for week {wk_week}.")
            st.rerun()

    held = st.session_state.get('wr_fp_weekly_df')
    held_meta = st.session_state.get('wr_fp_weekly_meta')
    if held is not None and not held.empty and held_meta == (wk_year, wk_week, wk_scoring):
        return held
    return None


def _render_manual_availability_override(wk_year, wk_week, roster_df):
    """Let the user directly say 'this player is out' for one target week.

    Distinct from the FantasyPros pull next to it: that's an external feed
    that can lag real news (see the 2026-08-24 James Conner case - a real,
    still-unresolved 2025 season-ending foot injury that no live feed had
    flagged for Week 1 yet). This writes straight to data.availability_
    overrides' own reviewable CSV, which the model already reads FIRST -
    resolve_target_week_availability documents manual overrides winning over
    the injury report on the same player - this UI was the only missing
    piece, not new model logic.
    """
    from data.availability_overrides import (
        load_availability_overrides, save_availability_override, remove_availability_override,
    )
    quiet_note("Your own call for this exact week - wins over the FantasyPros feed for the same player. "
        "Use this when you know something the feed hasn't caught up to yet.", "Details")
    roster = roster_df if isinstance(roster_df, pd.DataFrame) else pd.DataFrame()
    players = roster['Player'].dropna().astype(str).sort_values().tolist() if 'Player' in roster.columns else []
    team_by_player = (dict(zip(roster['Player'], roster['Team']))
                      if {'Player', 'Team'}.issubset(roster.columns) else {})
    with st.form(key=f"wr_manual_availability_form_{wk_year}_{wk_week}", clear_on_submit=True):
        c1, c2 = st.columns(2)
        with c1:
            player = st.selectbox("Player", players, index=None, placeholder="Search this week's board…",
                                  key=f"wr_manual_avail_player_{wk_year}_{wk_week}")
        with c2:
            status = st.selectbox(
                "Status", ["Out", "Doubtful", "Questionable", "Healthy (clear any override)"],
                key=f"wr_manual_avail_status_{wk_year}_{wk_week}")
        note = st.text_input("Note (optional)", key=f"wr_manual_avail_note_{wk_year}_{wk_week}",
                             placeholder="e.g. still recovering from 2025 foot surgery, no return timetable")
        submitted = st.form_submit_button("Save override")
        if submitted:
            if not player:
                st.error("Pick a player first.")
            else:
                team = team_by_player.get(player, "")
                error = save_availability_override(
                    wk_year, wk_week, team, player, status.split(" ")[0], note=note)
                if error:
                    st.error(error)
                else:
                    st.success(f"{player} ({team}) set to {status.split(' ')[0]} for Week {wk_week}.")
                    # The next render() computes a fresh availability_fingerprint
                    # from this same CSV and passes it into
                    # build_weekly_projections, so the rerun below lands on a
                    # new cache key for THIS week automatically - no .clear()
                    # needed (that used to wipe every cached week, not just
                    # this one - see availability_fingerprint's docstring).
                    # Confirmed live 2026-08-24: a Zach Charbonnet 'Out'
                    # override saved here did not move his projection until
                    # the cache was invalidated for it.
                    st.rerun()

    current, _err = load_availability_overrides(wk_year, wk_week)
    if current.empty:
        st.caption(f"No manual overrides set for Week {wk_week}.")
        return
    st.caption(f"Manual overrides for Week {wk_week}:")
    for _, row in current.iterrows():
        row_c1, row_c2 = st.columns([5, 1])
        with row_c1:
            note_suffix = f" — {row['note']}" if str(row.get('note', '')).strip() else ""
            st.markdown(f"**{row['player']}** ({row['team']}) — {str(row['status']).title()}{note_suffix}")
        with row_c2:
            if st.button("Clear", key=f"wr_manual_avail_clear_{wk_year}_{wk_week}_{row['player']}_{row['team']}"):
                remove_availability_override(wk_year, wk_week, row['team'], row['player'])
                st.rerun()


def _render_fantasypros_injury_pull(wk_year, wk_week, roster_df=None):
    """
    FantasyPros-sourced injury/availability for this app's weekly model
    (v2_fantasypros_availability - see data.fantasypros_availability's own
    module docstring for why this replaced the nflverse last-designation
    feed). Two sources write the SAME file/schema, so either one - or both,
    week to week, as the user's access changes - just works with no further
    change here or in the model: an uploaded weekly export (works today) and
    a live API pull (data.fantasypros_availability.fetch_fantasypros_injury_
    report - the field name it looks for on the /nfl/players response is a
    best-effort guess, unverified against a real response; a failed fetch
    says exactly what the response DID carry so the real field name can be
    added from evidence). Absence of either for this week still means
    healthy, by design - this expander is purely optional.
    """
    from data.draft_sources import get_fantasypros_api_key, save_fantasypros_api_key
    from data.fantasypros_availability import (
        save_fantasypros_injury_upload, save_fantasypros_injury_api_pull, load_fantasypros_availability,
    )
    quiet_note("Feeds this app's availability discount. No report for a player this week means "
        "healthy - never a stale carry-over from a prior week.", "Details")
    tab_api, tab_upload, tab_manual = st.tabs(["Live API pull", "Upload export", "Manual override"])
    with tab_api:
        secret_key, key_source = get_fantasypros_api_key()
        if key_source == 'secrets':
            st.caption("🔑 Using the key from `.streamlit/secrets.toml`.")
            api_key = secret_key
        else:
            api_key = st.text_input("FantasyPros API key", type="password",
                                    key="wr_fp_injury_api_key", value=secret_key)
            if api_key and api_key != secret_key:
                save_fantasypros_api_key(api_key)
        fetch = st.button("Fetch injury status", key="wr_fp_injury_fetch", disabled=not api_key)
        if fetch:
            with st.spinner("Calling the FantasyPros API…"):
                n, error = save_fantasypros_injury_api_pull(api_key, wk_year, wk_week)
            if error:
                st.error(f"FantasyPros API: {error}")
            else:
                st.success(f"Loaded {n} flagged player{'s' if n != 1 else ''} for week {wk_week}.")
                # See availability_fingerprint's docstring - this CSV feeds
                # build_weekly_projections, and the fingerprint computed on
                # the next render() picks up this change on its own.
                st.rerun()
    with tab_upload:
        up = st.file_uploader("FantasyPros injury export (CSV)", type=["csv"], key="wr_fp_injury_upload")
        if up is not None:
            n, error = save_fantasypros_injury_upload(up, wk_year, wk_week)
            if error:
                st.error(error)
            else:
                st.success(f"Loaded {n} flagged player{'s' if n != 1 else ''} for week {wk_week}.")
                st.rerun()
    with tab_manual:
        _render_manual_availability_override(wk_year, wk_week, roster_df)

    profiles, _err = load_fantasypros_availability(wk_year, wk_week)
    if profiles:
        st.caption(f"Currently loaded for Week {wk_week}: {len(profiles)} player(s) not listed healthy.")
    else:
        st.caption(f"Nothing loaded for Week {wk_week} yet — every player defaults to healthy.")


def _pff_export_week_ok(summary_up, upload_week, stats_df, name_col):
    """False when the uploaded receiving_summary's yards match a different week's box scores (audit D4) and the user has
    not ticked the override; True otherwise, including when the check cannot run (no stats, unreadable file)."""
    if summary_up is None or stats_df is None or not name_col:
        return True
    from data.pff_alignment import detect_export_week
    try:
        summary_up.seek(0)
        summary = pd.read_csv(summary_up, low_memory=False)
        summary_up.seek(0)
        found, share, _n = detect_export_week(summary, stats_df, name_col)
    except Exception:
        return True
    if found is None or share < 0.8 or found == upload_week:
        return True
    st.warning(f"This receiving_summary matches week {found}'s box scores, not week {upload_week}.")
    return st.checkbox(f"Save it as week {upload_week} anyway", key="wr_pff_align_week_override")


def _render_pff_weekly_alignment_upload(wk_year, wk_week, stats_df=None, name_col=None):
    """
    Upload widget for the weekly PFF slot/wide/inline alignment archive AND
    its man/zone receiving-scheme companion (data.pff_alignment - see
    docs/pff_weekly_alignment_archive.md for both exports). Purely additive
    to a season's archive: each upload here is one more week alongside
    whatever weeks are already saved, and the model only ever reads weeks
    strictly before the one being projected (the same as-of guard every
    other current-season input in this app goes through).

    Both are LIVE scoring inputs, not audit-only - v2_pff_alignment_matchup
    (slot/wide/inline) and v2_scheme_matchup (man/zone, TE only - see
    SCHEME_MATCHUP_SCORING_POSITIONS in data/weekly_projections.py) are both
    in DEFAULT_FEATURES. Without an upload here for a given week, both
    fall back to a neutral (1.0x) matchup residual for that week - this
    widget is the only supported way real weekly evidence reaches either
    one; nothing else in the app pulls or scrapes it automatically.

    receiving_scheme.csv is genuinely independent of the receiving_summary/
    receiving_concept pair on disk (its own file, its own schema, no
    manifest row of its own) - but NOT independently useful:
    load_weekly_scheme_profiles only reads a week's scheme export once that
    same week's pair is also complete (see that function's own docstring).
    The uploader below still accepts scheme alone so it can be dropped in
    ahead of the pair (PFF doesn't always publish every report at once),
    but save_weekly_alignment_export flags when that leaves it inert for
    now rather than claiming a plain, unqualified success.
    """
    from data.pff_alignment import save_weekly_alignment_export, discover_weekly_alignment_exports
    quiet_note("One league-wide receiving_summary.csv + receiving_concept.csv pair per played week "
        "builds the slot/wide/inline alignment matchup (WR/TE targets, receptions, yards). "
        "The optional receiving_scheme.csv alongside it builds the man/zone scheme matchup - "
        "TE's own 'Defense multiplier' uses this instead of alignment wherever it's available.", "Details")
    # 2026-11-11 (audit D4): the default is the last week PLAYED. It was the board's (upcoming) week, so every default
    # upload landed one folder too high and the next board never saw it (2026 week 9 sat in folder 10).
    upload_week = st.number_input("Week this export covers", min_value=1, max_value=22,
                                  value=max(1, int(wk_week) - 1) if wk_week else 1, step=1, key="wr_pff_align_week")
    c1, c2 = st.columns(2)
    with c1:
        summary_up = st.file_uploader("receiving_summary.csv", type=["csv"], key="wr_pff_align_summary")
    with c2:
        concept_up = st.file_uploader("receiving_concept.csv", type=["csv"], key="wr_pff_align_concept")
    scheme_up = st.file_uploader(
        "receiving_scheme.csv (optional - man/zone route/target/reception/yard split)",
        type=["csv"], key="wr_pff_align_scheme")
    week_ok = _pff_export_week_ok(summary_up, int(upload_week), stats_df, name_col)
    if st.button("Save this week's archive", key="wr_pff_align_save",
                 disabled=not week_ok or not ((summary_up and concept_up) or scheme_up)):
        ok, issues = save_weekly_alignment_export(
            summary_up, concept_up, wk_year, int(upload_week), scheme_file=scheme_up)
        if ok:
            st.success(f"Saved Week {int(upload_week)}, {wk_year} to the alignment archive.")
            for issue in issues:
                st.warning(issue)
            st.rerun()
        else:
            st.error(" ".join(issues) or "Could not save that export.")

    discovered = discover_weekly_alignment_exports(wk_year)
    archives = discovered.archives
    if archives is not None and not archives.empty and 'week' in archives.columns:
        weeks_present = sorted(int(w) for w in archives['week'].dropna().unique())
        st.caption(f"Weeks archived for {wk_year}: {weeks_present}.")
        if 'scheme_present' in archives.columns:
            scheme_weeks = sorted(int(w) for w in archives.loc[archives['scheme_present'].astype(bool), 'week'].dropna().unique())
            quiet_note(f"Of those, weeks with a receiving_scheme.csv too: {scheme_weeks}."
                if scheme_weeks else
                "None of those weeks has a receiving_scheme.csv yet - the man/zone scheme "
                "matchup is neutral (1.0x) for every week until one is uploaded.", "Details")
    else:
        st.caption(f"No weekly archive saved for {wk_year} yet.")


def _injury_freshness(wk_year, wk_week):
    """(short text for the live-data label, the full warning or None): how old the saved injury report is against the
    next kickoff (backlog D2). Inactives post about 90 minutes before each game, and a board built before them keeps
    listing a late-activated player as Out, so that case is still a warning of its own."""
    try:
        now = datetime.datetime.now(freshness.EASTERN)
        path = FANTASYPROS_INJURY_PATH
        saved_at = (datetime.datetime.fromtimestamp(os.path.getmtime(path), freshness.EASTERN)
                    if os.path.exists(path) else None)
        kickoff = freshness.next_kickoff(load_schedule(wk_year), int(wk_week), now)
        text, level = freshness.injury_report_note(saved_at, kickoff, now)
    except Exception:
        return "", None
    short = ("injury report not saved" if saved_at is None
             else f"injury report saved {freshness.span_text(now - saved_at)} ago")
    return short, (text if level == "warn" else None)


def _fantasypros_freshness_text(wk_year, wk_week, wk_scoring):
    """Whether FantasyPros has been pulled for exactly this year/week/scoring, and when, in a few words for the live-data
    label (explicit request: a held-over pull for another selection must not read as current)."""
    held_meta = st.session_state.get('wr_fp_weekly_meta')
    fetched_at = st.session_state.get('wr_fp_weekly_fetched_at')
    if held_meta is None or fetched_at is None:
        return "FantasyPros not pulled"
    if held_meta == (wk_year, wk_week, wk_scoring):
        return f"FantasyPros pulled {fetched_at:%I:%M %p}".replace(" 0", " ")
    return "FantasyPros pulled for another week"


@st.cache_data(show_spinner=False, ttl=3600)
def _prop_history_cached(wk_year, wk_week, wk_scoring):
    """data.prop_probability.player_history for the week (the P(over) engine's history inputs), cached so the games view's
    prop tiers do not recompute it on every rerun. None on any failure."""
    try:
        from data.prop_probability import player_history
        stats, _t, name_col, _ = load_and_merge_data(wk_year, wk_scoring)
        try:
            prior, _pt, prior_name_col, _ = load_and_merge_data(wk_year - 1, wk_scoring)
        except Exception:
            prior, prior_name_col = None, None
        return player_history(stats, name_col, int(wk_week), prior, prior_name_col)
    except Exception:
        return None


@st.cache_data(show_spinner=False, ttl=3600)
def _props_context(wk_year, wk_week, ledger_sig, archive_sig):
    """(shrinks, forward tier record, {(_key, stat, book): the book's first line of the week}) for the PROPS view, from the prop
    record the Track Record page builds (cached on the same ledger and archive signatures). Empty pieces on any failure."""
    try:
        from data import prop_tiers as ptiers
        from data.prop_record import load_archive
        from ui.tabs.track_record import _prop_rows
        rows = _prop_rows(wk_year, ledger_sig, archive_sig)
        fwd = ptiers.forward_rows(rows)
        shrinks = ptiers.shrinks_before(rows, int(wk_week)) if len(rows) else {}
        rec = ptiers.tier_record(fwd, wk_year, forward_only=True) if len(fwd) else None
        arc = load_archive(wk_year)
        arc = arc[arc['week'] == int(wk_week)].sort_values(['fetched_at', '_rank'])
        from data.prop_probability import PROP_MARKETS
        stat_of = {m: s for s, m in PROP_MARKETS.items()}
        first = arc.drop_duplicates(['_key', 'market', 'book'])
        return shrinks, rec, {(k, stat_of.get(m), bk): float(li)
                              for k, m, bk, li in zip(first['_key'], first['market'], first['book'], first['line'])}
    except Exception:
        return {}, None, {}


def _render_props_view(model_df, market_df, wk_year, wk_week, wk_scoring):
    """C1: the PROPS view (ui/props_view.py) for the built board and the staged market pull."""
    from ui import props_view
    from ui.tabs.track_record import _archive_signature, _ledger_signature
    book_lines = market_df.attrs.get('book_lines') if market_df is not None else None
    if book_lines is None or getattr(book_lines, 'empty', True):
        st.caption('No priced props yet: pull Market props above, then build.')
        return
    with st.spinner('Reading the prop record...'):
        shrinks, rec, first = _props_context(wk_year, wk_week, _ledger_signature(wk_year), _archive_signature(wk_year))
    rows = props_view.props_rows(model_df, book_lines, _games_prop_history(wk_year, wk_week, wk_scoring, market_df),
                                 shrinks=shrinks, tier_rec=rec, first_lines=first)
    games = {}
    if {'Team', 'Opponent'} <= set(model_df.columns):
        for t, o in zip(model_df['Team'], model_df['Opponent']):
            if isinstance(t, str) and isinstance(o, str) and o:
                pair = tuple(sorted((t, o.lstrip('@').strip())))
                games[f'{pair[0]} vs {pair[1]}'] = set(pair)
    props_view.render(rows, sorted(games.items()))


def _games_prop_history(wk_year, wk_week, wk_scoring, market_df):
    """The cached history for the games view's prop tiers, only when the staged pull carries book lines."""
    book_lines = market_df.attrs.get('book_lines') if market_df is not None else None
    if book_lines is None or getattr(book_lines, 'empty', True):
        return None
    return _prop_history_cached(wk_year, wk_week, wk_scoring)


def _ledger_prop_history(wk_year, wk_week, wk_scoring, df_stats, n_col, market_df):
    """The P(over) engine's history inputs for the ledger (data.prop_probability.player_history: season to date, last 3,
    last season), only when the staged market pull carries book lines. None on any failure: the ledger then prices
    without them."""
    book_lines = market_df.attrs.get('book_lines') if market_df is not None else None
    if book_lines is None or getattr(book_lines, 'empty', True):
        return None
    try:
        from data.prop_probability import player_history
        try:
            prior, _pt, prior_name_col, _ = load_and_merge_data(wk_year - 1, wk_scoring)
        except Exception:
            prior, prior_name_col = None, None
        return player_history(df_stats, n_col, int(wk_week), prior, prior_name_col)
    except Exception:
        return None


def _scoring_dict(scoring_mode):
    """This tab's simple 'Full PPR'/'Half-PPR'/'Standard' picker, expanded
    into the full per-stat scoring dict data.draft_board.score_stats (and
    therefore the market-projection path) needs. Every non-reception weight
    here already matches what data.transforms.score_projected_stats hardcodes
    for the model's own points, so this doesn't introduce a second scoring
    opinion - it's the same rules in the dict shape the market side reads."""
    rec = 1.0 if 'Full' in scoring_mode else (0.5 if 'Half' in scoring_mode else 0.0)
    return {**DEFAULT_SCORING, 'rec': rec}


def _render_weekly_market_pull(wk_scoring, name_pool, wk_year=None, wk_week=None):
    """
    Live player-prop lines -> a market-implied projected-points column,
    from the SAME free weekly board (PrizePicks/Underdog/DraftKings - no
    key, no quota) the Live Odds tab already pulls
    (data.odds_weekly.weekly_props), scored the way Draft HQ scores a
    season-long book line (data.odds_weekly.weekly_market_projection).

    This is the live CURRENT slate - books post the coming weekend's board
    Tuesday/Wednesday and there is no way to ask them for a past week's
    lines, so unlike the model and the FantasyPros pull this can't be
    retargeted at an arbitrary year/week from the selectors above. A
    caption says so plainly rather than silently mismatching.
    """
    quiet_note("PrizePicks, Underdog, DraftKings and Pinnacle — no key, no quota. The same live weekly "
        "board the Live Odds tab pulls, scored under the scoring mode selected above into a "
        "projected-points column here instead of a raw line list. This is always the CURRENT "
        "posted slate, not necessarily the season/week picked above.", "Details")
    # PrizePicks refuses this app (Cloudflare, scripts and browsers alike), so
    # its weekly board only ever arrives as a hand-saved file. Same panel the
    # Live Odds tab carries - offered here too so it can be staged BEFORE the
    # board build, alongside the FantasyPros / injury / PFF uploads.
    uploaded = render_weekly_board_uploads(key_prefix='wr', wrap_in_expander=False)
    force = st.button("🔄 Refresh player props", key="wr_market_refresh") or uploaded
    with skeleton_loader("table", n_rows=5, n_cols=4):
        props, meta = weekly_props(force=force)
    stamp = meta.get('fetched_at')
    if stamp:
        age_bits = [f"Pulled {stamp:%b %d, %Y at %I:%M %p}",
                    "fresh from the books" if meta.get('from_network') else "from the saved snapshot"]
        if meta.get('stale'):
            age_bits.append("stale — a fresh pull didn't return anything")
        st.caption(" · ".join(age_bits))
        if wk_year is not None and wk_week is not None and not snapshot_is_for_week(stamp, wk_year, wk_week):
            # The saved pull is last week's slate (the books post the next one Tuesday/Wednesday). Showing it as
            # this week's market would put the wrong numbers on the board AND into the permanent ledger.
            st.caption(
                f"⚠️ These lines were pulled before Week {wk_week}'s slate was posted (books post Tue/Wed), so they "
                "belong to an earlier week. Market Proj Pts is left blank until a fresh pull — hit 🔄 Refresh player props."
            )
            return pd.DataFrame()

    # PER-BOOK STATUS, before the board is built. This tab runs weekly_props()
    # on open, so what shows here is exactly what a "Build board" will use.
    # "live" = the app fetched it itself (no key, no quota); "your file" = a
    # saved upload above; an error = it isn't in this build, do something.
    _status = meta.get('status') or {}
    if not props.empty:
        _g = (props.assign(_b=props['provider'].astype(str).str.split(' (', regex=False).str[0],
                           _sc=props['scorable'].fillna(False).astype(bool))
              .groupby('_b').agg(lines=('player', 'size'), players=('player', 'nunique'),
                                 scored=('_sc', 'sum')))
    else:
        _g = pd.DataFrame()
    _idx = list(_g.index)
    _rows = []
    for _bk in ('DraftKings', 'Pinnacle', 'Underdog', 'PrizePicks'):
        _s = _status.get(_bk, {})
        _src = _s.get('source') or ''
        if _bk in _idx:
            _n, _p, _sc = (int(_g.loc[_bk, 'lines']), int(_g.loc[_bk, 'players']),
                           int(_g.loc[_bk, 'scored']))
            _tag = {'live': 'live — the app pulled it', 'your saved payload': 'your uploaded file'}.get(
                _src, _src or 'loaded')
            _extra = f" ({_sc} scored)" if _sc != _n else ""
            _rows.append(f"✅ **{_bk}** — {_n} lines{_extra} · {_p} players · {_tag}")
        elif _s.get('error'):
            _rows.append(f"⚠️ **{_bk}** — not in this build. {str(_s['error'])[:150]}")
        else:
            _rows.append(f"⚪ **{_bk}** — no lines yet (board usually posts Tue/Wed)")
    st.markdown("\n\n".join(_rows))

    if props.empty:
        st.caption("No live player props available right now.")
        return pd.DataFrame()
    scored, mmeta = weekly_market_projection(props, _scoring_dict(wk_scoring), board=name_pool)
    if scored.empty:
        st.caption("Lines came back but none mapped to a stat this app scores.")
        return pd.DataFrame()
    st.success(f"{mmeta['players']} players priced from the live board (consensus across the books above).")
    out = scored.rename(columns={'player': 'Player'})
    # Two companion frames the projection decomposition dialog needs, carried
    # on .attrs rather than by widening this hub's return signature: the
    # per-(player, stat, book) raw lines for the "Market lines" tab, and the
    # list of consensus stat columns present on `scored` for the primary
    # table's side-by-side "Market avg" column. Safe here because this frame
    # is only ever a merge SOURCE downstream (_attach_by_name's right side),
    # never re-concatenated - the operations that would drop .attrs.
    out.attrs['book_lines'] = weekly_market_book_lines(props, board=name_pool)
    out.attrs['consensus_stats'] = [c for c in _MARKET_PROJECTED_STATS if c in scored.columns]
    # the phone export's cover (when each book's lines were pulled): one pull fetches every book
    out.attrs['lines_by_book'] = {_bk: int(_g.loc[_bk, 'lines']) for _bk in ('DraftKings', 'Pinnacle', 'Underdog', 'PrizePicks')
                                  if _bk in _idx}
    out.attrs['fetched_at'] = stamp
    return out


def _attach_by_name(base_df, other_df, value_cols, prefix):
    """
    Merge `other_df`'s columns onto `base_df` by player name, two-tier
    (exact, then suffix-stripped fallback) - same matcher every cross-source
    join in this app uses, since no two sources spell every name identically.
    """
    if other_df is None or other_df.empty or 'Player' not in other_df.columns:
        return base_df
    # Whole-column key cleaning (2026-10-21, app speed): this used to clean one name at a time through the Series
    # cleaners, ~3,500 calls and about 3 s of every full Weekly Rankings rerun. Same matching: the exact key first, the
    # suffix-stripped key as the fallback, the last source row winning a duplicate key.
    source_names = other_df['Player']
    exact_map = dict(zip(clean_name_exact(source_names), source_names))
    loose_map = dict(zip(clean_name_for_merge(source_names), source_names))
    lookup = other_df.set_index('Player')
    exact_keys = clean_name_exact(base_df['Player'])
    loose_keys = clean_name_for_merge(base_df['Player'])
    matched = pd.Series(
        [exact_map[e] if e in exact_map else loose_map.get(k) for e, k in zip(exact_keys, loose_keys)],
        index=base_df.index, dtype=object)
    out = base_df.copy()
    for col in value_cols:
        if col in lookup.columns:
            out[f'{prefix}{col}'] = matched.map(lookup[col])
    return out


def _fantasypros_points_column(scoring_mode):
    return {'Full PPR': 'FP Proj Pts PPR', 'Half-PPR': 'FP Proj Pts Half',
           'Standard': 'FP Proj Pts'}[scoring_mode]


def _form_entry(form_series, name):
    """(values, season average) for one player's sparkline, or ([], None)
    when this season has nothing for him - a rookie, or anyone who hasn't
    played yet. Split out so the list comprehension that builds the column
    stays readable."""
    entry = form_series.get(name)
    if not entry:
        return [], None
    values, season_avg, _weeks = entry
    return values, season_avg


# Position slot order inside one woven rank value (see _woven_rank below).
# Any position not listed shares the last slot - the model only ever emits
# QB/RB/WR/TE, the rest are here so the encoding survives a future caller.
_RANK_POSITION_ORDER = ['QB', 'RB', 'WR', 'TE', 'K', 'DST']
_RANK_SLOTS = 10


# The stats the scoring settings give points to - the ones a defense can move a player's total through.
_ROLE_MATCHUP_STATS = ('passing_yards', 'passing_tds', 'passing_interceptions', 'rushing_yards', 'rushing_tds',
                       'receptions', 'receiving_yards', 'receiving_tds')
_ROLE_MATCHUP_POOL_MIN_POINTS = 3.0


def _role_matchup_by_player(model_meta, model_df, scoring_mode):
    """{(player, position, team): (multiplier, percentile)} - how much this week's opponent moves THIS player's points,
    for the board's 'Def Mult' column and the games view's matchup tone (2026-11-02 request: "the multiplier for each
    player ... should be unique to their specific role").

    The multiplier is the points-weighted blend of the defense multipliers the model already applies to each of his
    stats: his projected points over the points the same stat line would score against a neutral defense, i.e.
    sum(points_s) / sum(points_s / multiplier_s). A QB who runs weighs the defense's rushing multiplier (a QB-run-soft
    defense helps him more); a slot WR / TE weighs his alignment- and scheme-specific allowed multiplier (it is the one the
    model used); a back who catches passes weighs the receiving multiplier for backs. Interceptions carry negative points,
    so a defense that forces more of them lowers a QB's number.

    The percentile (0-100, 100 = the softest) ranks the multiplier among the position's players who project for
    ``_ROLE_MATCHUP_POOL_MIN_POINTS`` or more, so the colour reads against the players he is actually compared with."""
    weights = {s: score_projected_stats({s: 100.0}, scoring_mode) / 100.0 for s in _ROLE_MATCHUP_STATS}
    multipliers = {}
    for key, detail in (model_meta.get('explanations') or {}).items():
        stats = detail.get('stats') or {}
        scored = neutral = 0.0
        for stat, weight in weights.items():
            values = stats.get(stat)
            if not values or not weight:
                continue
            projection, multiplier = values.get('projection'), values.get('matchup_multiplier')
            if projection is None or not np.isfinite(projection) or projection <= 0:
                continue
            multiplier = 1.0 if multiplier is None or not np.isfinite(multiplier) or multiplier <= 0 else float(multiplier)
            scored += weight * float(projection)
            neutral += weight * float(projection) / multiplier
        if scored > 0 and neutral > 0:
            multipliers[key] = scored / neutral
    if not multipliers:
        return {}
    points = {}
    if model_df is not None and not model_df.empty and 'Model Proj Pts' in model_df.columns:
        points = {(p, s, t): v for p, s, t, v in zip(model_df['Player'], model_df['Pos'], model_df['Team'],
                                                      pd.to_numeric(model_df['Model Proj Pts'], errors='coerce'))}
    pools = {}
    for key, value in multipliers.items():
        if points.get(key, 0.0) >= _ROLE_MATCHUP_POOL_MIN_POINTS:
            pools.setdefault(key[1], []).append(value)
    everyone = {}
    for key, value in multipliers.items():
        everyone.setdefault(key[1], []).append(value)
    out = {}
    for key, value in multipliers.items():
        pool = np.sort(np.asarray(pools.get(key[1]) or everyone[key[1]], dtype=float))
        below, through = np.searchsorted(pool, value, 'left'), np.searchsorted(pool, value, 'right')
        out[key] = (float(value), float(100.0 * (below + through) / 2.0 / len(pool)))
    return out





def _positional_ordinal(df, points_col, pos_col='Pos'):
    """Real, NaN-preserving per-position rank (1 = best) off a points
    column - the plain ranking half of _woven_rank without its slot-
    encoding/sentinel machinery, meant for blending two sources' rankings
    together BEFORE the final woven encode (see the blended 'Rank' column
    below) rather than for display on its own."""
    if points_col not in df.columns or df.empty:
        return pd.Series(np.nan, index=df.index)
    values = pd.to_numeric(df[points_col], errors='coerce')
    positions = df[pos_col].astype(str).str.upper()
    return pd.DataFrame({'_v': values, '_p': positions}, index=df.index).groupby('_p')['_v'].rank(
        ascending=False, method='first')


def _blended_woven_rank(df, points_cols, pos_col='Pos'):
    """Blend several projection sources into ONE woven rank column, per-
    position ORDINAL first (each source's own 1st/2nd/3rd/...), not the raw
    points - a 0.1-point gap and a 10-point gap both just mean "one spot
    apart" here, which is the point of ranking in the first place rather
    than re-litigating the score gap a second time. A player only some of
    the sources carry (the common case when FantasyPros hasn't been pulled
    this session) averages over whichever ordinals ARE real rather than
    penalizing him for a source that simply doesn't rank him. The averaged
    ordinal is then re-ranked per position (via _woven_rank, on a negated
    pseudo-points column so its own "higher = better" ranking produces the
    right order) to land back on a clean 1st/2nd/3rd/... ordering - the
    average itself (e.g. 3.5) is never returned or shown, only the rank it
    produces. Returns (values, labels) exactly like _woven_rank; (None, {})
    if none of points_cols exist.
    """
    real_cols = [c for c in points_cols if c in df.columns]
    if not real_cols or df.empty:
        return None, {}
    ordinals = [_positional_ordinal(df, c, pos_col) for c in real_cols]
    stacked = pd.concat(ordinals, axis=1)
    blended = stacked.mean(axis=1, skipna=True)
    pseudo_points = -blended
    return _woven_rank(pd.DataFrame({pos_col: df[pos_col].values, '_pseudo': pseudo_points.values},
                                    index=df.index), '_pseudo', pos_col)


def _woven_rank(df, value_col, pos_col='Pos'):
    """
    A positional rank column ('RB4' style, matching the app's existing
    convention) from any points column - one per projection SOURCE (model,
    market, FantasyPros), so the three can be read and compared side by side
    rather than only this app's own model carrying a rank at all.

    Returns (int64 Series, {value: display label}). The column that goes
    into the grid is a NUMBER; the label is applied by
    ui.styling.style_plain_dataframe's `label_cols` at render time. That
    split is the whole point of this function, and it fixes three separate
    real complaints about the old string-valued version at once:

      1. A string rank column sorts with localeCompare in the grid, so
         "QB10" lands between "QB1" and "QB2" - a rank column that doesn't
         sort in rank order.
      2. A string rank column also sorts every QB above every RB above every
         WR (alphabetical on the position prefix), so "sort by rank" buried
         every other position under the quarterbacks instead of showing the
         positions WOVEN together.
      3. A missing rank (a source that doesn't carry this player) sorted to
         the TOP of an ascending sort, not the bottom - the grid reads a
         null cell as an empty string and an empty string compares below
         every number (HANDOFF.md gotcha #5, confirmed here by reading the
         frontend's own comparator).

    The encoding is `rank * _RANK_SLOTS + position_slot`, so ascending order
    is QB1, RB1, WR1, TE1, QB2, RB2, ... - every position's Nth-best player
    sitting together, which is what "ranked together" means for a start/sit
    table. Unranked players get `(worst_rank + 1) * _RANK_SLOTS + slot`, a
    real number worse than every real rank (so it sorts last, in either
    direction, deterministically) that labels as an em dash rather than
    pretending to be a rank.
    """
    empty = (None, {})
    if value_col not in df.columns or pos_col not in df.columns or df.empty:
        return empty
    values = pd.to_numeric(df[value_col], errors='coerce')
    if not values.notna().any():
        return empty

    positions = df[pos_col].astype(str).str.upper()
    ranks = pd.DataFrame({'_v': values, '_p': positions}).groupby('_p')['_v'].rank(
        ascending=False, method='first')
    slots = positions.map(
        lambda p: _RANK_POSITION_ORDER.index(p) if p in _RANK_POSITION_ORDER else len(_RANK_POSITION_ORDER))
    sentinel_rank = int(ranks.max()) + 1
    filled = ranks.fillna(sentinel_rank).astype(int)
    encoded = (filled * _RANK_SLOTS + slots).astype('int64')

    labels = {}
    for enc, pos, rank, is_real in zip(encoded, positions, filled, ranks.notna()):
        labels[int(enc)] = f'{pos}{int(rank)}' if is_real else '—'
    return encoded, labels


def _render_qb1_overrides_hub(wk_year, current_stats, team_col, name_col):
    """All 32 teams' QB1 overrides in one place - explicit request, "similar
    to the manual injury entry," so a late-breaking starter change doesn't
    require opening Depth Charts and picking through teams one at a time.

    Reuses ui.tabs.depth_charts._render_projection_qb1_control UNCHANGED per
    team - same storage/resolvers Depth Charts' own per-team control already
    uses (data.weekly_projections.load_qb1_overrides/save_qb1_override/
    resolve_preseason_qb1s/resolve_inseason_qb1s) - rather than a second,
    parallel implementation of the same feature. Its own expander only
    auto-opens for a team with no unambiguous starter (status ==
    'selection_required'), so scanning 32 of these means seeing just the
    ones that actually need a call, not every team's box open at once.
    """
    from ui.tabs.depth_charts import _render_projection_qb1_control, projection_qb1_resolution
    quiet_note("Your call on who starts under center overrides this app's own incumbent/depth-chart guess "
        "for that team's projection. Every team is listed here so a late-breaking change doesn't "
        "require opening Depth Charts team by team - a box only opens by default when there's no "
        "unambiguous starter to call.", "Details")
    if current_stats.empty or team_col not in current_stats.columns:
        st.caption("No stats loaded yet for this season.")
        return
    # One league-wide resolution shared by all 32 controls (it used to run once per team on every full page rerun).
    _resolved = projection_qb1_resolution(wk_year, current_stats, team_col, name_col)
    for _team in MASTER_TEAMS_LIST:
        _render_projection_qb1_control(wk_year, _team, current_stats, team_col, name_col, resolved=_resolved)


def _render_live_data_hub(wk_year, wk_week, wk_scoring, wk_week_completed, name_pool,
                          roster_df=None, model_meta=None, stats_df=None, team_col=None, name_col=None,
                          label="📡 Live data pulls", form_df=None):
    """
    One expander, six tabs - consolidates what used to be four separate
    stacked accordions (FantasyPros weekly projection, FantasyPros injury/
    availability, PFF weekly alignment archive, market player-prop
    projection) plus the standalone "Data pipeline notes" expander that used
    to sit right below this one, so a page visit isn't multiple collapsed
    boxes deep before any model output appears. QB1 overrides (2026-09-23)
    joined the same hub for the same reason - one place for "manual calls
    that override this week's model input," rather than injury living here
    and QB1 living only in Depth Charts.

    Streamlit tabs can't be conditionally hidden once declared, so the gate
    that used to hide a whole expander (upcoming-week-only for market props)
    shows as an explanatory caption INSIDE that tab instead - the tab is
    always there, its content just says why there's nothing to do yet.

    Returns (fp_weekly_df, market_df), the two values render() still needs
    downstream; the injury, QB1, and PFF tabs read/write straight to disk
    and session state and have no return-value contract of their own.

    `label` carries the FantasyPros and injury-report freshness (2026-10-23:
    they were two caption lines under the expander). The weekly rankings
    upload that sat below the board is the "Rankings upload" tab here, since
    it is an input too - and here, above the board, its ECR columns show on
    the same run instead of the next one.
    """
    with st.expander(label, expanded=False):
        tab_fp, tab_injury, tab_qb1, tab_pff, tab_market, tab_upload, tab_pipeline = st.tabs(
            ["FantasyPros projections", "Injury/availability", "QB1 overrides", "PFF alignment",
             "Market props", "Rankings upload", "Data pipeline notes"])
        with tab_fp:
            fp_weekly = _render_fantasypros_weekly_pull(wk_year, wk_week, wk_scoring)
        with tab_injury:
            _render_fantasypros_injury_pull(wk_year, wk_week, roster_df)
        with tab_qb1:
            _render_qb1_overrides_hub(
                wk_year, stats_df if stats_df is not None else pd.DataFrame(), team_col, name_col)
        with tab_pff:
            _render_pff_weekly_alignment_upload(wk_year, wk_week, stats_df, name_col)
        with tab_market:
            # See the (former) standalone function's docstring: sportsbooks
            # only ever post the CURRENT live slate, so this can't be
            # retargeted at an already-played week.
            if wk_week_completed:
                st.caption(
                    f"📈 Market Proj Pts isn't shown for {wk_year} Week {wk_week} — that week is "
                    "already played, and sportsbooks only post the current live slate. Pick the "
                    "upcoming week to see it."
                )
                market_df = None
            else:
                market_df = _render_weekly_market_pull(wk_scoring, name_pool, wk_year, wk_week)
        with tab_upload:
            _render_rankings_upload(wk_year, form_df)
        with tab_pipeline:
            _render_pipeline_diagnostics(model_meta)
    return fp_weekly, market_df


def _render_rankings_upload(wk_year, form_df):
    """A weekly rankings export (FantasyPros' weekly export, or any CSV with a player-name column), compared against recent
    form; a real FantasyPros export also feeds the board's FantasyPros ECR / Model vs FantasyPros ECR columns (their
    actual published rank, not one derived from a points projection)."""
    st.caption("A FantasyPros weekly export also fills the board's **FantasyPros ECR** columns.")
    import_hint('fantasypros_weekly')
    weekly_upload = st.file_uploader("Weekly rankings CSV", type=["csv"], key="weekly_rank_upload")
    weekly_df = None
    if weekly_upload is not None:
        weekly_df = parse_fantasypros_upload(weekly_upload)
        # Only a REAL FantasyPros-shaped export counts as "ECR" for the top
        # table's comparison - a generic custom upload (parsed below as a
        # fallback) could be anyone's ranking, and labelling that "FantasyPros
        # ECR" would just be wrong.
        st.session_state['_weekly_rank_ecr_df'] = weekly_df if not weekly_df.empty else None
        if weekly_df.empty:
            weekly_df = parse_custom_rankings(weekly_upload)
        if weekly_df is None or weekly_df.empty:
            st.warning("Couldn't find a player-name column in that upload — expected a header like 'Player', 'Player Name', or 'Name'.")

    if weekly_df is None or weekly_df.empty:
        return
    if form_df is None or form_df.empty:
        st.info(f"Not enough {wk_year} weekly data yet to build a recent-form baseline to compare it with.")
        return

    comparison = build_rankings_comparison(form_df, value_col='Recent Avg FPTS', rank_label='Form', fp_df=weekly_df)
    extra_cols = [c for c in comparison.columns if c not in ('Player', 'Pos', 'Team')]
    merged = form_df.merge(comparison[['Player'] + extra_cols], on='Player', how='left')
    merged = merged.rename(columns={'Recent Avg FPTS': 'L5 Avg FPTS'})

    upload_positions, _upload_group = position_group_buttons('wrup', default='SUPERFLEX')
    display_df = apply_position_group(merged, upload_positions, pos_col='Pos')
    display_df = _limit_rows(display_df, key="weekly_rank_upload_show_n")

    diverging_cols = {}
    delta_col = 'Form vs FantasyPros'
    if delta_col in display_df.columns and display_df[delta_col].notna().any():
        max_abs = display_df[delta_col].abs().max()
        if max_abs and max_abs > 0:
            diverging_cols[delta_col] = max_abs

    indexed = display_df.set_index('Player')
    st.dataframe(
        style_plain_dataframe(indexed, diverging_cols=diverging_cols),
        width="stretch", height=df_auto_height(min(len(display_df), 40)),
        column_config=build_column_help_config(indexed, pinned_cols=['Team', 'Pos']),
    )


def render():
    st.markdown("<div class='custom-section-header'>WEEKLY RANKINGS</div>", unsafe_allow_html=True)

    # ONE ROW, left-anchored, Build board in it (2026-10-23, user: less text, CFB's layout): the trailing column is dead
    # space on purpose so the four real controls don't stretch to fill the page.
    c1, c2, c3, c4, _spacer = st.columns([1, 1, 1, 1, 2], vertical_alignment="bottom")
    with c1:
        # WITH_UPCOMING (not AVAILABLE_SEASONS) so the season about to start
        # is selectable and defaults FIRST (index=0) - unlike the tabs that
        # default to index=1 to skip a season with no weekly stats yet
        # (Player Search, Depth Charts, ...), this tab's whole job is "what
        # should I do this week", so once the new season's schedule is live
        # the always-useful default is the CURRENT/upcoming week, not a
        # stale prior season's final week (see _default_week_index below -
        # a season with no games played yet opens on its Week 1).
        wk_year = st.selectbox("Season", AVAILABLE_SEASONS_WITH_UPCOMING, index=0, key="weekly_rank_year")
    weeks = _week_options(wk_year)
    week_labels = [w['label'] for w in weeks]
    with c2:
        wk_week_idx = st.selectbox("Week", range(len(weeks)), index=_default_week_index(weeks),
                                   format_func=lambda i: week_labels[i], key="weekly_rank_week")
    wk_week = weeks[wk_week_idx]['week']
    wk_week_completed = bool(weeks[wk_week_idx].get('completed')) if weeks else False
    with c3:
        wk_scoring = st.selectbox("Scoring", ["Full PPR", "Half-PPR", "Standard"], key="weekly_rank_scoring")
    with c4:
        build_clicked = st.button("🧮 Build board", key="weekly_rank_build", type="primary", width="stretch")

    df_stats, t_col, n_col, _ = load_and_merge_data(wk_year, wk_scoring)
    form_df = build_recent_form_rank(df_stats, n_col, t_col, n_weeks=RECENT_FORM_GAMES)

    # A lightweight name/team/pos roster from the stats frame, so the Live
    # data pulls below can match FantasyPros / injury uploads BEFORE the board
    # is built.
    _roster_src = [c for c in (n_col, t_col, 'position') if c in df_stats.columns]
    hub_roster = None
    if _roster_src:
        hub_roster = (df_stats[_roster_src].dropna(subset=[n_col]).drop_duplicates()
                      .rename(columns={n_col: 'Player', t_col: 'Team', 'position': 'Pos'}))

    # Data pulls FIRST, then an explicit build - the board no longer builds on
    # tab open (explicit request 2026-08-29): a user can stage FantasyPros
    # rankings / injury reports / PFF alignment and only then spend the model
    # build, instead of building, uploading, and rebuilding.
    # Carries 'Pos' alongside 'Player' (when the stats frame had one) so the
    # market pull can backfill position for a book row that didn't publish
    # one - see weekly_market_projection's docstring for the Josh Allen case
    # that caught this missing before 2026-09-22 (Coverage silently blank
    # despite a fully-priced line).
    _name_pool_cols = [c for c in ('Player', 'Pos') if hub_roster is not None and c in hub_roster.columns]
    # How fresh the FantasyPros pull and the injury report are rides in the hub's own label (it used to be two caption
    # lines under it); a stale injury report right before kickoff still gets its own warning.
    injury_text, injury_warning = _injury_freshness(wk_year, wk_week)
    hub_label = " · ".join(t for t in ("📡 Live data pulls", _fantasypros_freshness_text(wk_year, wk_week, wk_scoring),
                                        injury_text) if t)
    fp_weekly, market_df = _render_live_data_hub(
        wk_year, wk_week, wk_scoring, wk_week_completed,
        hub_roster[_name_pool_cols] if hub_roster is not None else None,
        roster_df=hub_roster,
        model_meta=st.session_state.get('weekly_rank_last_model_meta'),
        stats_df=df_stats, team_col=t_col, name_col=n_col, label=hub_label, form_df=form_df)
    if injury_warning:
        st.warning(injury_warning)

    build_key = (wk_year, wk_week, wk_scoring)
    if build_clicked:
        st.session_state['weekly_rank_built_for'] = build_key
    # A board already built this session for these selectors shows again without a click (switching week or scoring
    # back and forth no longer needs a rebuild); a new selection still waits for Build board.
    board_ready = (st.session_state.get('weekly_rank_built_for') == build_key
                   or board_session.has_board(wk_year, wk_week, wk_scoring))

    model_df, model_meta = pd.DataFrame(), {}
    avail_fp = None
    if board_ready:
        # The board stays as built until Build board is clicked or an input it depends on changes - an injury/availability
        # override or FantasyPros pull for this week, or a QB1 choice (ui/board_session.py; 2026-10-21, user: "this isn't
        # necessary if i built the board within an hour or two before"). The build cache expires after an hour, and every
        # full page rerun after that used to rebuild the whole league silently.
        # Since 2026-10-23 the kept board survives an app restart (saved to disk) and a changed ruling re-projects only
        # the teams it touches (ui/board_pin.py); that updated board is recorded like a rebuild was.
        entry = None if build_clicked else board_session.kept_board(wk_year, wk_week, wk_scoring)
        if entry is not None and entry.get('just_reprojected'):
            record_board(wk_year, wk_week, entry['df'], market_df=market_df,
                         fp_weekly=fp_weekly, feats=DEFAULT_FEATURES, scoring=wk_scoring,
                         history=_ledger_prop_history(wk_year, wk_week, wk_scoring, df_stats, n_col, market_df))
        if entry is None:
            with skeleton_loader("table", n_rows=10, n_cols=7):
                entry = board_session.build_board(wk_year, wk_week, wk_scoring)
            st.session_state['weekly_rank_built_for'] = build_key
            # A permanent record of this real board build (data.prediction_ledger)
            # - once per build, not per page rerun or fragment rerun (a
            # position/matchup click inside the board). market_df/fp_weekly are
            # whatever was staged in the Live data pulls hub above, live at click
            # time; the ledger's own throttle (one file per (year, week, feature
            # set) per hour) makes re-clicking Build board harmless. Never raises -
            # see record_board's own docstring.
            record_board(wk_year, wk_week, entry['df'], market_df=market_df,
                         fp_weekly=fp_weekly, feats=DEFAULT_FEATURES, scoring=wk_scoring,
                         history=_ledger_prop_history(wk_year, wk_week, wk_scoring, df_stats, n_col, market_df))
        model_df, model_meta = entry['df'], entry['meta']
        # (availability fingerprint, QB1 signature): what the open player breakdown below checks to re-resolve after a
        # rebuild
        avail_fp = entry['inputs']
        st.session_state['weekly_rank_last_model_meta'] = model_meta
        _board_age_caption(entry['built_at'], reprojected=entry.get('reprojected'),
                           reprojected_at=entry.get('reprojected_at'))

    # Computed once per real board build (not per fragment-internal rerun -
    # see _render_board's own closure over this below) since it only
    # depends on model_meta, which doesn't change until the next "Build
    # board" click.
    role_matchup = _role_matchup_by_player(model_meta, model_df, wk_scoring) if model_meta else {}

    # Season Snap % and Wind/Temp/Precip - also computed once per real board
    # build, same reasoning as matchup_difficulty above (df_stats/wk_year/
    # wk_week don't change on a fragment-internal rerun either). Weather is a
    # live call (data.weather.resolve_game_weather/resolve_game_precip,
    # Open-Meteo, keyless) that's already disk-cached for 6h per
    # data.weather's own TTL, so repeated board views inside that window
    # don't re-hit the network.
    season_snap_df = pd.DataFrame()
    weather_by_team, precip_by_team = {}, {}
    if board_ready:
        season_snap_series = season_snap_share(df_stats, n_col, team_col=None) * 100.0
        if not season_snap_series.empty:
            season_snap_df = pd.DataFrame({
                'Player': season_snap_series.index.astype(str),
                'Season Snap %': season_snap_series.to_numpy(),
            })
        try:
            _schedule_df = load_schedule(wk_year)
            if not _schedule_df.empty:
                weather_by_team = resolve_game_weather(_schedule_df, wk_week)
                precip_by_team = resolve_game_precip(_schedule_df, wk_week)
        except Exception:
            weather_by_team, precip_by_team = {}, {}

    if not board_ready:
        st.info("Set the season, week and scoring, stage any pulls in **📡 Live data pulls**, then click "
                "**🧮 Build board**.")
    elif model_df.empty:
        st.info(f"This app's model has no projection for {wk_year} week {wk_week}: "
               f"{model_meta.get('reason', 'not enough data yet')}")
        if fp_weekly is not None:
            st.caption("Showing FantasyPros' live weekly projection instead:")
            fp_pts_col = _fantasypros_points_column(wk_scoring)
            cols = ['Player', 'Pos', 'Team'] + ([fp_pts_col] if fp_pts_col in fp_weekly.columns else [])
            fp_only = fp_weekly[cols].rename(columns={fp_pts_col: 'FantasyPros Proj Pts'})
            fp_positions, _fp_group = position_group_buttons('wrfp', default='SUPERFLEX')
            display_df = apply_position_group(fp_only, fp_positions, pos_col='Pos')
            display_df = _limit_rows(display_df, key="weekly_rank_show_n")
            indexed = display_df.set_index('Player')
            st.dataframe(style_plain_dataframe(indexed), width="stretch",
                        height=df_auto_height(min(len(display_df), 40)))
    else:
        # No key= here - this app's pinned Streamlit (1.59.1; the .venv's
        # 1.63.0 is a newer, unused copy discovered mid-perf-pass) predates
        # st.fragment's key parameter, so identity is positional (this
        # function is only ever defined/called from this one call site,
        # once per full run - the same guarantee a keyed fragment would add
        # is already true here without one).
        @st.fragment
        def _render_board():
            """
            The whole board - merges, position/matchup filters, the model
            table and the projection-decomposition dialog - as one
            fragment, so a position click, a matchup pick, a "Show" change,
            a row select, or anything clicked inside an open decomposition
            (a Deep Dive stat tab, a season radio, Market lines vs.
            Overview) only reruns THIS, not the whole Weekly Rankings tab.

            Before this (2026-09-15 perf pass), every one of those was a
            full-script rerun: reload/remerge the board, regenerate a
            sparkline SVG per displayed row, rebuild the percentile-
            heatmap Styler, AND re-run '_render_live_data_hub' above (the
            live FantasyPros/market-prop pull, itself uncached - see
            docs/weekly_projections_methodology.md) - on every single
            click anywhere in the tab, dialog included. Real reported
            cost: "tabbing between positions" and "clicking into player
            decompositions" both paid for the other one's work too.

            Only the position-group buttons need to say so explicitly
            (rerun_scope='fragment' below) - every other widget here
            (multiselect, selectbox, the dataframe's on_select) is
            fragment-scoped automatically the moment it's created inside
            this function.

            The decomposition dialog's cross-tab jump buttons ("Player
            Search" / "defense breakdown" / QB1-override) deliberately
            escape BOTH this fragment AND the dialog's own inner one -
            see _open_projection_dialog's docstring for why that drain has
            to live there, not here, and _switch_tab_from_fragment's for
            the two ways of doing this that looked right and were not.
            """
            # AVERAGE / MEDIAN (2026-10-23, user: CFB's toggle - the average for fantasy, the median as a floor reference
            # and for over/unders): the median view swaps the model's points and stat line for their medians
            # (data/weekly_median.py) before anything is ranked or coloured (the swap sits below, after Market Proj Pts),
            # so the whole table reads in the chosen view.
            # The ledger, the projection dialog and every other tab keep the means.
            rankings_games.keep_widget_state()
            view_col, _view_spare, export_col = st.columns([2, 3.5, 1.5], vertical_alignment="center")
            with view_col:
                projection_view = st.segmented_control(
                    "Projection", ["Average", "Median"], key="weekly_rank_projection_view",
                    help="Average: the expected points and stats (what adds up over a season - use it for fantasy). Median: "
                         "the middle game, half of games above it - a floor reference, and the number an over/under line is "
                         "priced against.") or "Average"
            with export_col:
                # EXPORT FOR PHONE (2026-10-25, user: "model after the cfb version entirely"): CFB's games report and board
                # (ui/export_view.py), in the chosen view
                rankings_games.render_export(
                    model_df, lambda: rankings_games.games_board(model_df, market_df, role_matchup, _attach_by_name),
                    model_meta, wk_year, wk_week, wk_scoring, projection_view, weather_by_team, precip_by_team,
                    freshness=rankings_games.market_freshness(market_df))
            merged_model = model_df.copy()
            # 'Def Mult' - directly right of Opponent: how much this week's opponent moves THIS player's points, given the
            # stats his role produces (_role_matchup_by_player: the points-weighted blend of the model's own per-stat
            # defense multipliers - a QB who runs, a slot WR, a back who catches passes each read their own). It was
            # the position-wide "rank/32" before 2026-11-02, the same cell for every player at the position facing a
            # defense (that rank is still in the decomposition header). Named for what the cell shows, not "Matchup" -
            # this tab already has a "Matchup" multiselect (the game-slate filter) right above the table. Built here
            # off role_matchup, computed once per real board build above. '_matchup_pct' is a hidden column that
            # drives the colour only (its percentile among the position's players), same pattern as '_tier' below -
            # dropped before the frame is displayed.
            _role_lookups = [role_matchup.get((p, s, t))
                             for p, s, t in zip(merged_model['Player'], merged_model['Pos'], merged_model['Team'])]
            # Encoded like _woven_rank below (a real, sortable number per row + a separate {value: label} dict for
            # display) so the column's own header-click sort is numeric: the multiplier x 1000, rounded. Missing (no
            # projection to read it from) gets a sentinel worse than every real value, the "sorts last either
            # direction" convention _woven_rank uses for an unranked player.
            _DEF_MULT_MISSING = 999999
            def_mult_labels = {_DEF_MULT_MISSING: '—'}
            def_mult_values = []
            for m in _role_lookups:
                if m:
                    encoded = int(round(m[0] * 1000))
                    def_mult_labels[encoded] = f"{m[0]:.2f}×"
                else:
                    encoded = _DEF_MULT_MISSING
                def_mult_values.append(encoded)
            merged_model['Def Mult'] = def_mult_values
            merged_model['_matchup_pct'] = [m[1] if m else None for m in _role_lookups]

            # Wind/Temp/Precip - grouped with Def Mult as pre-game context,
            # right after Opponent, rather than off at the end of the table.
            # Keyed by the player's own Team; resolve_game_weather already
            # keys by EITHER side of a game (see its own docstring), so both
            # teams in a matchup read the same value, as they should - it's
            # one shared game environment, not a per-team stat.
            _wind_cells, _temp_cells, _precip_cells = [], [], []
            for _team in merged_model['Team']:
                _gw = weather_by_team.get(str(_team))
                if _gw is None:
                    _wind_cells.append('—')
                    _temp_cells.append('—')
                    _precip_cells.append('—')
                else:
                    _w, _t, _p = _weather_cells(
                        _gw.is_outdoor, _gw.wind_mph, _gw.temp_f, precip_by_team.get(str(_team)))
                    _wind_cells.append(_w)
                    _temp_cells.append(_t)
                    _precip_cells.append(_p)
            merged_model['Wind'] = _wind_cells
            merged_model['Temp'] = _temp_cells
            merged_model['Precip'] = _precip_cells

            # Season Snap % - role/opportunity at a glance, placed to the
            # right of Injury Status in display_cols below (with its own
            # Last 5 Snaps trend built right after it, next to Last 5
            # Weeks). team_col=None reading (see season_snap_share's own
            # docstring) - "how big was his role when he played", not
            # diluted by games he didn't suit up for at all (Injury Status's
            # job, not this column's).
            if not season_snap_df.empty:
                merged_model = _attach_by_name(merged_model, season_snap_df, ['Season Snap %'], '')

            if fp_weekly is not None:
                merged_model = _attach_by_name(
                    merged_model, fp_weekly,
                    ['FP Proj Pts', 'FP Proj Pts PPR', 'FP Proj Pts Half'] + _MODEL_STAT_COLS, 'FP ')
                src_col = 'FP ' + _fantasypros_points_column(wk_scoring)
                if src_col in merged_model.columns:
                    merged_model = merged_model.rename(columns={src_col: 'FantasyPros Proj Pts'})
            # Per-player market detail for the projection decomposition dialog,
            # keyed the way the row-select handler keys a row: (Player, Pos,
            # Team). Resolved ON DEMAND (_market_detail_for_key below) for
            # whichever single player is actually opened, rather than eagerly
            # built for the whole board on every rerun - this used to be a
            # Python-level .iterrows() loop over ~500-900 rows regardless of
            # whether anyone ever opens a decomposition (perf report
            # 2026-09-14; same "resolve only the one row clicked" discipline
            # row_keys/_selected_player_detail below already apply to
            # model_meta['explanations']). market_detail_snapshot is captured
            # HERE, before Market Coverage is reformatted into a display
            # string a few lines down - the lookup needs the raw numeric value.
            consensus_stats = (market_df.attrs.get('consensus_stats', [])
                               if market_df is not None else [])
            market_detail_snapshot = None
            if market_df is not None and not market_df.empty:
                merged_model = _attach_by_name(
                    merged_model, market_df,
                    ['Market Pts', 'Coverage', 'player_key'] + consensus_stats, 'Mkt ')
                merged_model = merged_model.rename(columns={'Mkt Coverage': 'Market Coverage'})

                merged_model['Market Proj Pts'] = _market_proj_pts_with_backfill(
                    merged_model, consensus_stats, wk_scoring)

                # + the model's own stat line (and the recal markers the median curves key on) for the Market lines
                # tab's "Model median" column
                _snapshot_cols = (['Player', 'Pos', 'Team'] + [f'Mkt {s}' for s in consensus_stats]
                                 + ['Mkt Market Pts', 'Market Proj Pts', 'Market Coverage', 'Mkt player_key', 'Availability']
                                 + [s for s in MEDIAN_STATS]
                                 + [c for c in merged_model.columns if str(c).startswith('_pre_recal_')])
                market_detail_snapshot = merged_model[
                    [c for c in _snapshot_cols if c in merged_model.columns]].copy()

            def _market_detail_for_key(key):
                if market_detail_snapshot is None:
                    return None
                player, pos, team = key
                match = market_detail_snapshot[
                    market_detail_snapshot['Player'].eq(player) & market_detail_snapshot['Pos'].eq(pos)
                    & market_detail_snapshot['Team'].eq(team)]
                if match.empty:
                    return None
                r = match.iloc[0]
                cons = {st_: float(r[f'Mkt {st_}']) for st_ in consensus_stats
                        if f'Mkt {st_}' in match.columns and pd.notna(r.get(f'Mkt {st_}'))}
                partial_v = float(r['Mkt Market Pts']) if pd.notna(r.get('Mkt Market Pts')) else None
                if not cons and partial_v is None:
                    return None
                full_v = float(r['Market Proj Pts']) if pd.notna(r.get('Market Proj Pts')) else None
                cov_raw = r.get('Market Coverage')
                cov = float(cov_raw) if cov_raw is not None and pd.notna(cov_raw) else None
                pk = r.get('Mkt player_key')
                bl = None
                _bl_all = market_df.attrs.get('book_lines') if market_df is not None else None
                if _bl_all is not None and not _bl_all.empty and pd.notna(pk):
                    sub = _bl_all[_bl_all['player_key'] == pk]
                    if not sub.empty:
                        # Keep the per-side prices and the devig - the Market
                        # lines tab shows each book's O/U odds and the
                        # consensus fair value, not just the bare number.
                        _keep = [c for c in ('market', 'provider', 'line', 'over_payout',
                                             'under_payout', 'p_over', 'implied_mean')
                                 if c in sub.columns]
                        bl = sub[_keep].copy()
                medians = {}
                try:
                    med_row = attach_medians(match.iloc[[0]]).iloc[0]
                    for decomp_stat, market_stat in _DECOMP_TO_MARKET_STAT.items():
                        v = med_row.get(f'Median {decomp_stat}')
                        if v is not None and pd.notna(v):
                            medians[market_stat] = float(v)
                except Exception:       # the median column is a courtesy: the lines table stands without it
                    medians = {}
                return {
                    'consensus': cons, 'book_lines': bl, 'medians': medians,
                    'market_points_partial': partial_v, 'market_points_full': full_v,
                    'coverage': cov, 'scoring_mode': wk_scoring,
                }

            # Was stranded as dead code after the return above (found
            # 2026-09-22) - never ran, so the main table showed the raw 0-1
            # fraction instead of a percentage. market_detail_snapshot above
            # already copied the raw numeric column for _market_detail_for_key,
            # so reformatting merged_model's copy here is safe.
            if 'Market Coverage' in merged_model.columns:
                # A book that posted only a receptions prop shows a real but
                # PARTIAL coverage number next to the (now backfilled) total,
                # so a thin line still reads as thin rather than as a broken
                # projection.
                merged_model['Market Coverage'] = merged_model['Market Coverage'].map(
                    lambda v: f"{v * 100:.0f}%" if pd.notna(v) else '—')
            # Ranking column, directly after Opponent, colored by TIER rather
            # than a continuous scale - explicit request. Tiers are clustered
            # per position on Model Proj Pts wherever a significant cutoff
            # actually falls (data.draft_board.tier_by_position, the same
            # k-means-on-points technique Draft HQ's board tiers with), not a
            # fixed players-per-tier bucket.
            # Tier shading for the model's own rank column - explicit request.
            # Tiers are clustered per position on Model Proj Pts wherever a
            # significant cutoff actually falls (data.draft_board.tier_by_position,
            # the same k-means-on-points technique Draft HQ's board tiers with),
            # not a fixed players-per-tier bucket.
            # The median view swaps in here: after Market Proj Pts, which fills a stat no book posted from the model's
            # stat line and must stay the market's number in either view; before tiers and ranks, which follow the view.
            if projection_view == "Median":
                merged_model = _median_view(merged_model)
            merged_model['_tier'] = tier_by_position(merged_model, 'Model Proj Pts', pos_col='Pos')

            # One rank column per projection SOURCE, not just this app's own
            # model - explicit request. Each is a sortable NUMBER carrying a
            # "RB4" label (see _woven_rank for why that split exists and which
            # three sorting bugs it fixes); only built when that source actually
            # produced a points column to rank. Computed on the FULL pool, before
            # the position filter and row limit below, so "RB4" always means
            # fourth among every RB rather than fourth among what's on screen.
            rank_labels = {'Def Mult': def_mult_labels}
            for rank_col, points_col in (('Model Rank', 'Model Proj Pts'),
                                         ('Market Rank', 'Market Proj Pts'),
                                         ('FantasyPros Rank', 'FantasyPros Proj Pts')):
                if points_col not in merged_model.columns:
                    continue
                values, labels = _woven_rank(merged_model, points_col)
                if values is None:
                    continue
                merged_model[rank_col] = values
                rank_labels[rank_col] = labels

            # The leading "Rank" column is the table's scan anchor and its
            # default sort - explicit request (2026-09-29) to make it a BLEND
            # of FantasyPros' and this app's own rank rather than picking one
            # source outright (see _blended_woven_rank's own docstring for
            # the averaging rule). It deliberately repeats a combination of
            # the source ranks at the far right rather than being a totally
            # separate opinion: the requested layout puts a rank first (what
            # am I looking at) and the full three-source comparison last
            # (who disagrees with whom).
            blend_values, blend_labels = _blended_woven_rank(
                merged_model, ('FantasyPros Proj Pts', 'Model Proj Pts'))
            if blend_values is not None:
                merged_model['Rank'] = blend_values
                rank_labels['Rank'] = blend_labels
            else:
                # Neither source produced a points column at all (shouldn't
                # happen - Model Proj Pts always exists on a non-empty board -
                # but degrade to whichever real source rank exists rather
                # than crash if it ever does).
                primary_rank = next((c for c in ('FantasyPros Rank', 'Model Rank') if c in rank_labels), None)
                if primary_rank:
                    merged_model['Rank'] = merged_model[primary_rank]
                    rank_labels['Rank'] = rank_labels[primary_rank]
            if 'Rank' in merged_model.columns:
                # Woven order by construction (QB1, RB1, WR1, TE1, QB2, ...), the
                # ordering the whole encoding exists to produce - so the table
                # OPENS in it instead of only reaching it after a header click.
                merged_model = merged_model.sort_values('Rank', kind='mergesort').reset_index(drop=True)

            # Does our model's rank actually MATCH FantasyPros' own published
            # consensus rank (their real ECR, not the positional rank derived
            # above from their points projection - the two aren't guaranteed to
            # agree, since a projection reflects only the stat line while a
            # published ECR also folds in analyst judgment calls a raw point
            # total won't capture) - explicit request. Reads whatever weekly
            # FantasyPros export is already sitting in this session's uploader
            # (below) without requiring it to be re-uploaded once it's there;
            # see that uploader's own docstring for why a live per-week ECR
            # pull isn't wired in here (that endpoint exists on FantasyPros'
            # API - see draft_sources.py's "/rankings or /consensus-rankings"
            # note - but is unverified against a real response in this app and
            # a wrong guess would silently spend the call budget on garbage;
            # the CSV export is the same real ECR with zero guessing involved).
            _weekly_ecr_df = st.session_state.get('_weekly_rank_ecr_df')
            if _weekly_ecr_df is not None and not _weekly_ecr_df.empty:
                ecr_comparison = build_rankings_comparison(
                    merged_model, value_col='Model Proj Pts', rank_label='Model Overall',
                    fp_df=_weekly_ecr_df)
                if not ecr_comparison.empty and 'FantasyPros Rank' in ecr_comparison.columns:
                    ecr_comparison = ecr_comparison.rename(columns={
                        'FantasyPros Rank': 'FantasyPros ECR',
                        'Model Overall vs FantasyPros': 'Model vs FantasyPros ECR',
                    })
                    keep = [c for c in ('Player', 'FantasyPros ECR', 'Model vs FantasyPros ECR')
                           if c in ecr_comparison.columns]
                    merged_model = merged_model.merge(ecr_comparison[keep], on='Player', how='left')

            merged_model = merged_model.rename(columns={'Pos': 'Position'})
            merged_model = merged_model.rename(columns=dict(_STAT_DISPLAY_COLS))
            # Pre-formatted to a display string (1 decimal, em-dash for a
            # position that doesn't carry this stat) rather than left as a
            # raw float for the Styler to format. Found 2026-09-22: this
            # table's interactive grid does not reliably honor
            # style_plain_dataframe's Styler.format(na_rep=...) for a plain
            # numeric column the way the decomposition dialog's own
            # (non-interactive) Styler does - a WR's blank passing_yards
            # rendered as the literal word "None" instead of the intended
            # blank/dash. Formatting here, the same convention _fmt_stat
            # already uses one dialog over, sidesteps that gap entirely.
            for _col, _label in _STAT_DISPLAY_COLS:
                if _label in merged_model.columns:
                    merged_model[_label] = merged_model[_label].map(
                        lambda v: f"{v:.1f}" if pd.notna(v) else '—')

            # BOARD / GAMES (2026-10-23, user: "replicate this very closely" - CFB Scholar's game view): only the open
            # view is drawn. GAMES reads the same built board (ui/tabs/rankings_games.py).
            # PROPS (2026-11-11, audit C1): the priced props as a betting list, opened from its tab (BOARD stays the default)
            views = st.tabs(['BOARD', 'GAMES', 'PROPS'], key='weekly_rank_view', on_change='rerun')
            if views[0].open:
                with views[0]:
                    # Explicit column order, per request: identity first, then the three
                    # projections side by side, then the stat line behind this app's own
                    # number, then the context columns, then the three source ranks
                    # together as a comparison block at the end.
                    #
                    # No standalone Position column - dropped to save table width, per
                    # explicit request. Its info isn't lost: every rank column already
                    # carries it in the "RB4"-style label (_woven_rank), and the rank
                    # columns are now colored by position too (position_values/
                    # position_cols below) so the same at-a-glance signal the Position
                    # column gave survives without spending a column on it.
                    display_cols = ['Rank', 'Player', 'Team', 'Opponent', 'Def Mult', 'Wind', 'Temp', 'Precip',
                                    'FantasyPros Proj Pts', 'Market Proj Pts', 'Model Proj Pts', 'Last 5 Weeks']
                    display_cols += [label for _col, label in _STAT_DISPLAY_COLS]
                    display_cols += ['Injury Status', 'Season Snap %', 'Last 5 Snaps',
                                    'FantasyPros Rank', 'Model Rank', 'Market Rank', 'Market Coverage',
                                    'FantasyPros ECR', 'Model vs FantasyPros ECR']

                    # 'Last 5 Weeks'/'Last 5 Snaps' are built per-displayed-row further
                    # down, so neither is a real column yet at slicing time. 'Position' is kept even though
                    # it's no longer in display_cols (see the comment above) - the
                    # position-group filter just below and the rank-column position
                    # coloring further down both still need the raw values; it's
                    # dropped from the actually-rendered frame later, at the
                    # display_cols re-select (indexed = indexed[[...]]).
                    positions, group_label = position_group_buttons(
                        'wr', default='SUPERFLEX', rerun_scope='fragment')
                    # Hide the stat columns none of the selected positions project
                    # (no receiving for QB, no passing for RB/WR/TE, no rushing for
                    # WR/TE) - display_cols is re-applied to the frame further down,
                    # so this one filter covers both slices.
                    _unused_stats = _unused_stat_labels(positions)
                    display_cols = [c for c in display_cols if c not in _unused_stats]
                    keep_cols = [c for c in display_cols if c in merged_model.columns] + ['_tier', 'Position', '_matchup_pct']
                    # Matchup filter (explicit request, prop-betting workflow): isolate
                    # one game's slate instead of scanning the whole week. Keyed by the
                    # board's own (year, week, scoring) so switching weeks always starts
                    # from "all games" rather than carrying over a selection whose teams
                    # may not even play this week (a stale value Streamlit would refuse
                    # to render against a changed options list).
                    week_matchups = _week_matchups(merged_model[keep_cols], wk_year, wk_week)
                    selected_matchups = st.multiselect(
                        "Matchup", [label for label, _teams in week_matchups],
                        key=f"weekly_rank_matchup_filter_{wk_year}_{wk_week}_{wk_scoring}",
                        placeholder="All games — pick one or more to isolate a slate for props",
                    )
                    filtered_df = apply_position_group(merged_model[keep_cols], positions, pos_col='Position')
                    filtered_df = _apply_matchup_filter(filtered_df, selected_matchups, week_matchups)
                    total_filtered = len(filtered_df)
                    display_df = _limit_rows(filtered_df, key="weekly_rank_show_n")
                    tier_values = display_df['_tier'].tolist()
                    position_values = display_df['Position'].tolist()
                    matchup_pct_values = display_df['_matchup_pct'].tolist()
                    display_df = display_df.drop(columns=['_tier', '_matchup_pct'])
                    indexed = display_df.set_index('Player')

                    # Recent-form sparklines: the last five games' fantasy points (teal)
                    # and, right next to Season Snap %, the same five games' snap share
                    # (secondary color, so the two read as related but distinct at a
                    # glance) - both as a line with the player's SEASON average as a
                    # dotted reference line under it, explicit request, and the reason
                    # these are inline SVGs in an ImageColumn rather than the
                    # st.column_config.LineChartColumn Rookie Watch/Risers use (that
                    # column can draw the line and nothing else - see
                    # ui.charts.sparkline_data_uri).
                    #
                    # Gated to games BEFORE the selected week, which is also the fix for
                    # "Last 5 Weeks doesn't currently show anything": this tab opens on
                    # the UPCOMING season/week, and an upcoming season has no weekly stat
                    # rows at all, so every cell was correctly-but-uselessly empty. When
                    # that happens the series falls back to the prior season, captioned,
                    # the same "based on last season" fallback the model itself already
                    # makes for a cold-start week (see build_weekly_projections). Snap
                    # share reuses whichever source (this season or the prior-season
                    # fallback) the points series landed on, so both sparklines on one
                    # row always describe the SAME games rather than one reading
                    # current-season and the other prior.
                    _form_src_df, _form_src_name_col, form_source_year = df_stats, n_col, wk_year
                    form_series = build_form_series(_form_src_df, _form_src_name_col, metric='fantasy_points',
                                                    n_weeks=RECENT_FORM_GAMES, before_week=wk_week)
                    if not form_series:
                        try:
                            prior_stats, _pt, _pn, _ = load_and_merge_data(wk_year - 1, wk_scoring)
                            _form_src_df, _form_src_name_col, form_source_year = prior_stats, _pn, wk_year - 1
                            form_series = build_form_series(_form_src_df, _form_src_name_col, metric='fantasy_points',
                                                            n_weeks=RECENT_FORM_GAMES)
                        except Exception:
                            _form_src_df, _form_src_name_col = pd.DataFrame(), n_col
                            form_series = {}
                    snap_form_series = build_form_series(
                        _form_src_df, _form_src_name_col, metric='weekly_snap_pct', n_weeks=RECENT_FORM_GAMES,
                        before_week=(wk_week if form_source_year == wk_year else None))
                    indexed['Last 5 Weeks'] = [
                        sparkline_data_uri(*_form_entry(form_series, name)) for name in indexed.index
                    ]
                    indexed['Last 5 Snaps'] = [
                        sparkline_data_uri(*_form_entry(snap_form_series, name), line_color=_CHART_COLORS['secondary'])
                        for name in indexed.index
                    ]
                    # Re-apply the requested order now that both sparklines exist - each
                    # has to be built per DISPLAYED row (one SVG each), which is after
                    # the slice above, so they land at the end of the frame rather than
                    # in their requested slots without this re-apply.
                    indexed = indexed[[c for c in display_cols if c in indexed.columns]]

                    pct_cols = {}
                    for c in ('Model Proj Pts', 'Market Proj Pts', 'FantasyPros Proj Pts'):
                        if c in indexed.columns and indexed[c].notna().any():
                            pct_cols[c] = calculate_percentile(indexed.reset_index(), c)
                    # 'Def Mult' colors off the percentile ALREADY computed for it
                    # (matchup_pct_values, from model_meta - see
                    # _role_matchup_by_player), not a fresh percentile of
                    # the displayed rows the way pct_cols above is - a percentile
                    # recomputed from only the ~50 rows on screen would shift every
                    # time "Show" or a position filter changes, which is exactly
                    # backwards for a number meant to describe THIS MATCHUP, not
                    # this table's current slice. centered_pct_cols (not
                    # matchup_pct_cols) per explicit request: bright at the extremes,
                    # fading to a muted neutral at a genuinely average (50th
                    # percentile) matchup, rather than matchup_pct_cols' fixed-alpha
                    # ramp through every color at the same intensity.
                    centered_pct_cols = ({'Def Mult': matchup_pct_values} if 'Def Mult' in indexed.columns else {})
                    # Pre-formatted AFTER percentile calc (which needs the real
                    # numeric NaN) for the same reason _STAT_DISPLAY_COLS are -
                    # a player with zero market coverage (no book posted anything)
                    # leaves 'Market Proj Pts' NaN, and the interactive grid prints
                    # that as the literal word "None" rather than style_plain_
                    # dataframe's intended blank/dash. pct_cols above still colors
                    # correctly since it's matched by row position, not this
                    # column's own (now string) dtype.
                    for c in ('Model Proj Pts', 'Market Proj Pts', 'FantasyPros Proj Pts'):
                        if c in indexed.columns:
                            indexed[c] = indexed[c].map(lambda v: f"{v:.1f}" if pd.notna(v) else '—')
                    column_config = build_column_help_config(
                        indexed, pinned_cols=['Rank', 'Team', 'Opponent'],
                        short_labels=(dict(_RANK_PROJ_SHORT_LABELS, **{'Model Proj Pts': 'Model Median'})
                                      if projection_view == "Median" else _RANK_PROJ_SHORT_LABELS),
                        narrow_cols=_NARROW_COLS)
                    # Season Snap % in the game log's bar style (2026-11-16 request): a bar out of 100 with "98.4%"
                    # beside it, where the native meter printed a bare "98.4". sortable keeps header-click sorting.
                    if 'Season Snap %' in indexed.columns:
                        # 120x34: drawn at the board's 42px rows without scaling, so the "98.4%" is not cut off.
                        indexed['Season Snap %'] = [snap_bar_data_uri(v, width=120, height=34, sortable=True)
                                                    for v in indexed['Season Snap %']]
                        column_config['Season Snap %'] = st.column_config.ImageColumn(
                            _RANK_PROJ_SHORT_LABELS['Season Snap %'], width=130,
                            help=COLUMN_HELP.get('Season Snap %'))
                    column_config['Last 5 Weeks'] = st.column_config.ImageColumn(
                        help=(f"Fantasy points over the last {RECENT_FORM_GAMES} games played "
                              f"({form_source_year}), with the dotted line at that season's average"),
                        width="small",
                    )
                    if 'Last 5 Snaps' in indexed.columns:
                        column_config['Last 5 Snaps'] = st.column_config.ImageColumn(
                            help=(f"Snap share over the last {RECENT_FORM_GAMES} games played "
                                  f"({form_source_year}), with the dotted line at that season's average"),
                            width="small",
                        )
                    # The availability fingerprint is part of the key so a manual injury
                    # override / FantasyPros pull for this week (which rebuilds the board
                    # and can move the injured player plus every vacancy recipient) forces
                    # the open decomposition and the per-player detail cache to re-resolve
                    # from the rebuild instead of showing the pre-injury breakdown.
                    detail_config = (wk_year, wk_week, wk_scoring, avail_fp)
                    selected_state = st.session_state.get(_PROJECTION_DETAIL_KEY)
                    if selected_state and selected_state.get('config') != detail_config:
                        prev_config = selected_state.get('config')
                        prev_key = selected_state.get('key')
                        same_board = (isinstance(prev_config, tuple) and len(prev_config) == len(detail_config)
                                      and prev_config[:-1] == detail_config[:-1])
                        fresh = (_selected_player_detail(model_meta, detail_config, prev_key)
                                 if same_board and prev_key is not None else None)
                        if fresh is not None:
                            # Same week/scoring, only the availability fingerprint moved -
                            # an injury override / feed pull rebuilt this board. Keep the
                            # decomposition open but re-resolve it against the rebuild so
                            # the injured player and every vacancy recipient show fresh
                            # numbers instead of the pre-injury breakdown.
                            st.session_state[_PROJECTION_DETAIL_KEY] = {
                                'config': detail_config, 'detail': fresh, 'key': prev_key,
                                'market_detail': _market_detail_for_key(prev_key),
                            }
                        else:
                            # A real board switch (week / scoring), or nothing to
                            # re-resolve: a Week 3 explanation is not meaningful over a
                            # Week 4 table.
                            st.session_state.pop(_PROJECTION_DETAIL_KEY, None)
                    # Row KEYS only here, not a model_meta['explanations'] lookup per
                    # row - that dict lookup is cheap today, but every displayed row
                    # (up to 40) was being looked up on EVERY rerun regardless of
                    # whether anyone selects a row. Deferred into
                    # _selected_player_detail below so only the one row actually
                    # clicked ever gets resolved.
                    row_keys = [(row['Player'], row['Position'], row['Team']) for _, row in display_df.iterrows()]
                    model_table_key = f"weekly_rank_model_table_{wk_year}_{wk_week}_{wk_scoring}"

                    def _on_model_row_select():
                        rows = st.session_state.get(model_table_key, {}).get('selection', {}).get('rows', [])
                        if rows and rows[0] < len(row_keys):
                            row_key = row_keys[rows[0]]
                            detail = _selected_player_detail(model_meta, detail_config, row_key)
                            if detail:
                                st.session_state[_PROJECTION_DETAIL_KEY] = {
                                    'config': detail_config, 'detail': detail, 'key': row_key,
                                    'market_detail': _market_detail_for_key(row_key),
                                }

                    st.dataframe(
                        style_plain_dataframe(indexed, numeric_pct_cols=pct_cols, centered_pct_cols=centered_pct_cols,
                                              tier_cols={'Model Rank': tier_values} if 'Model Rank' in indexed.columns else None,
                                              # Model Rank keeps its existing tier shading
                                              # (a separate explicit request - performance
                                              # cliffs, not position) rather than also
                                              # getting position colors here; the other
                                              # three rank columns had no coloring at all
                                              # before, so this is a clean addition there.
                                              position_cols={c: position_values for c in
                                                             ('Rank', 'FantasyPros Rank', 'Market Rank')
                                                             if c in indexed.columns},
                                              label_cols={c: labels for c, labels in rank_labels.items()
                                                          if c in indexed.columns}),
                        width="stretch", height=df_auto_height(min(len(display_df), 40), row_px=42),
                        row_height=42, column_config=column_config,
                        on_select=_on_model_row_select, selection_mode="single-row", key=model_table_key,
                    )
                    selected_state = st.session_state.get(_PROJECTION_DETAIL_KEY)
                    if selected_state and selected_state.get('config') == detail_config:
                        _open_projection_dialog(selected_state.get('detail'), selected_state.get('market_detail'))
                    # ONE SUMMARY LINE (2026-10-23, user: less text): what every column means is its header's hover help now
                    # (ui.styling.COLUMN_HELP), not a paragraph under the table.
                    _mkt_cols = [f'Mkt {s}' for s in consensus_stats if f'Mkt {s}' in merged_model.columns]
                    priced = int(merged_model[_mkt_cols].notna().any(axis=1).sum()) if _mkt_cols else 0
                    summary = [f"Showing {len(display_df)} of {total_filtered} {group_label} players",
                               f"{merged_model['Team'].nunique()} teams",
                               f"weeks before {model_meta.get('as_of_week', wk_week)}",
                               f"{priced} priced by the market"]
                    if projection_view == "Median":
                        summary.insert(1, "medians: half of games land above each number")
                    if form_source_year != wk_year:
                        summary.append(f"Last 5 Weeks from {form_source_year} ({wk_year} has no games before this week yet)")
                    st.caption(" · ".join(summary))
            if views[1].open:
                with views[1]:
                    detail_config = (wk_year, wk_week, wk_scoring, avail_fp)

                    def _select_from_games(row_key):
                        detail = _selected_player_detail(model_meta, detail_config, row_key)
                        if detail:
                            st.session_state[_PROJECTION_DETAIL_KEY] = {
                                'config': detail_config, 'detail': detail, 'key': row_key,
                                'market_detail': _market_detail_for_key(row_key),
                            }

                    rankings_games.render(
                        rankings_games.games_board(model_df, market_df, role_matchup, _attach_by_name,
                                                   prop_history=_games_prop_history(wk_year, wk_week, wk_scoring, market_df)),
                        model_meta, wk_year, wk_week, weather_by_team, precip_by_team, _select_from_games,
                        view=projection_view)
                    selected_state = st.session_state.get(_PROJECTION_DETAIL_KEY)
                    if selected_state and selected_state.get('config') == detail_config:
                        _open_projection_dialog(selected_state.get('detail'), selected_state.get('market_detail'))
            if views[2].open:
                with views[2]:
                    _render_props_view(model_df, market_df, wk_year, wk_week, wk_scoring)
        _render_board()

