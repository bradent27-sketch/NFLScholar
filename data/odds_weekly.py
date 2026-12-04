"""
Weekly player props: when to pull them, and how to keep them.

WHY THIS IS A SEPARATE MODULE FROM odds_sources. That one knows how to talk
to each book. This one knows the only two things that make a weekly board
different from a season board:

  1. A weekly line has a shelf life. Books post the coming weekend's numbers
     on Tuesday or Wednesday and move them all week on news. A season line
     posted in June is still roughly the June line in August; a Thursday
     number is not the Tuesday number.

  2. So a weekly pull needs a NOTION OF WHEN IT WENT STALE, and that notion
     is a day of the week rather than a duration. A snapshot taken last
     Thursday is stale on Wednesday not because it is six days old but
     because a new slate has been posted since.

WHAT "AUTOMATIC WEEKLY LOAD" MEANS HERE. Streamlit has no scheduler - there
is no process running on Tuesday morning to go and fetch. What there is
instead is a snapshot on disk with the time it was taken, and a rule: if the
snapshot predates the most recent posting anchor, the next time the app is
opened it refetches on its own. Open the app any time after Tuesday morning
and the lines are current without having asked. That is the same observable
behaviour as a scheduled job for a tool that is only ever used while someone
is looking at it, and it cannot silently stop running.

Manual refresh sits on top and always wins, because "I am starting a real
session of analysis and I want the current numbers" is a judgement no
staleness rule should be allowed to overrule.
"""
import datetime
import functools
import hashlib
import json
import os

import pandas as pd

from data.odds_sources import (
    _empty_props, combine_props, fetch_prizepicks_lines, fetch_underdog_lines,
    fetch_draftkings_weekly_lines, fetch_fanduel_weekly_lines, fetch_pinnacle_lines, load_saved_book_payload,
    parse_prizepicks_payload, parse_underdog_payload, parse_draftkings_payloads,
)

# Where a saved payload for each weekly book comes from, when there is one.
# A saved file from this slate (fetch_weekly_props / slate_start; an older one
# is skipped) WINS over the live fetch, for the same reason it does on the
# season side: it is a deliberate act by someone who has just looked at that
# board, and it is the path that keeps working when a book refuses us.
#
# PrizePicks is the one that needs this most. Cloudflare refuses this app
# whether it asks as a script or through a browser, so their weekly board is
# only ever going to arrive as a file - and it has to be a DIFFERENT file
# from the season one, because their weekly product is a separate league and
# saving one over the other would swap season totals for single-game props.
#
# Underdog has no separate entry: one endpoint returns its game and season
# lines together, so the season file already carries the weekly board and a
# second copy would only be a second thing to keep current.
WEEKLY_SAVED_SOURCES = {
    'PrizePicks': ('PrizePicks Weekly', parse_prizepicks_payload),
    'Underdog': ('Underdog', parse_underdog_payload),
    'DraftKings': ('DraftKings Weekly', parse_draftkings_payloads),
}

# The books that need no key and no quota. All four are pulled together on a
# weekly load; The Odds API is deliberately NOT in this list - it costs
# credits and is only ever spent on an explicit request. Pinnacle joined
# 2026-09-06: its guest /matchups + /markets/straight feeds carry per-game
# player props with prices (BOOK_WEIGHTS puts it highest - the sharpest lean
# on the board), and neither feed is blocked to a plain request.
# FanDuel joined 2026-11-11 (audit B4, line shopping): its event pages carry the weekly props with prices, no key needed.
WEEKLY_BOOKS = ('PrizePicks', 'Underdog', 'DraftKings', 'Pinnacle', 'FanDuel')

WEEKLY_SNAPSHOT_PATH = os.path.join('external_data', 'weekly_props_snapshot.json')

# WEEKLY_SNAPSHOT_PATH is a CACHE - one file, overwritten every week. That's
# fine for "what should I do this week" but it means last week's lines are
# gone for good the moment this week's post - so the market side of a
# prediction ledger (data.prediction_ledger) had no history to score against
# for a board built more than a week ago. This is a permanent, append-only
# copy of every snapshot ever saved; see _archive_snapshot below.
PROPS_ARCHIVE_DIR = os.path.join('external_data', 'props_archive')

# Tuesday, 10:00 America/New_York. Books put the coming weekend up on Tuesday
# or Wednesday; anchoring on the earlier of the two means the first Wednesday
# open is already current rather than a day behind. Stored as a UTC hour to
# avoid a timezone dependency - 10:00 ET is 14:00 UTC in summer and 15:00 in
# winter, and 15:00 is used because being an hour late in July is harmless
# while being an hour early in December would anchor to a slate that is not
# posted yet.
POST_WEEKDAY = 1        # Monday is 0
POST_HOUR_UTC = 15


def posting_anchor(now=None):
    """The most recent moment a new weekly slate is expected to be up."""
    now = now or datetime.datetime.now(datetime.timezone.utc)
    anchor = now.replace(hour=POST_HOUR_UTC, minute=0, second=0, microsecond=0)
    # Walk back to the most recent posting weekday at or before `now`.
    days_since = (now.weekday() - POST_WEEKDAY) % 7
    anchor -= datetime.timedelta(days=days_since)
    if anchor > now:
        anchor -= datetime.timedelta(days=7)
    return anchor


def is_stale(fetched_at, now=None):
    """Has a new slate been posted since this snapshot was taken?"""
    if fetched_at is None:
        return True
    return fetched_at < posting_anchor(now)


def snapshot_is_for_week(fetched_at, year, week):
    """Was this weekly snapshot pulled for ``week``'s slate, or for an earlier one?

    ``is_stale`` only asks whether a NEW slate has gone up since the pull, measured against today. A board built
    for the NEXT week before that slate posts has a different question: the snapshot is the right one only if it
    was taken after the Tuesday posting anchor that precedes this week's FIRST game. Found 2026-10-06: the week-5
    board built Monday evening carried the week-4 lines (pulled Saturday), identical for 342 of 342 players, into
    the permanent ledger as that week's market benchmark. Returns True when the schedule cannot answer (never
    blocks a board on a missing schedule) and False for a missing timestamp."""
    if fetched_at is None:
        return False
    try:
        from data.loaders import load_schedule
        sched = load_schedule(year)
        weeks = pd.to_numeric(sched['week'], errors='coerce')
        days = pd.to_datetime(sched.loc[weeks == int(week), 'gameday'], errors='coerce').dropna()
        if days.empty:
            return True
        first_game = days.min().to_pydatetime().replace(
            hour=23, minute=59, tzinfo=datetime.timezone.utc)
    except Exception:
        return True
    return fetched_at >= posting_anchor(first_game)


def slate_start(now=None):
    """When the slate on the books at ``now`` began: the kickoff of the last game of the latest regular-season week whose
    games have all kicked off by ``now`` (usually that week's Monday night game). A saved book file written before it
    holds a week that is over. None when no schedule answers.

    Not posting_anchor (Tuesday 15:00 UTC): that is when to refetch, and a pick'em board saved Tuesday morning after
    Monday night already holds the new slate (2026-11-10 14:20 UTC)."""
    from data.ledger_scorecard import kickoffs_utc
    from data.loaders import load_schedule
    now = pd.Timestamp(now or datetime.datetime.now(datetime.timezone.utc))
    latest = None
    for season in (now.year, now.year - 1):
        sched = load_schedule(season)
        if sched is None or not {'week', 'gameday', 'gametime', 'home_team', 'away_team'}.issubset(sched.columns):
            continue
        kickoffs = pd.Series(kickoffs_utc(sched))
        if kickoffs.empty:
            continue
        week_last = kickoffs.groupby(level=0).max()     # keys are (week, team): each week's final kickoff
        done = week_last[week_last <= now]
        if len(done) and (latest is None or done.max() > latest):
            latest = done.max()
    return latest


def _parse_time(value):
    try:
        stamp = datetime.datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None
    return stamp if stamp.tzinfo else stamp.replace(tzinfo=datetime.timezone.utc)


def load_snapshot(path=WEEKLY_SNAPSHOT_PATH):
    """
    The last weekly pull, as (props, fetched_at, status). Never raises.

    A corrupt or half-written file reads as "no snapshot", which makes the
    next call refetch - the correct behaviour, and better than an exception
    on a tab that is trying to show odds.
    """
    try:
        with open(path, encoding='utf-8') as handle:
            blob = json.load(handle)
        props = pd.DataFrame(blob.get('rows') or [])
        if not props.empty:
            props['line'] = pd.to_numeric(props['line'], errors='coerce')
        return props, _parse_time(blob.get('fetched_at')), blob.get('status') or {}
    except Exception:
        return _empty_props(), None, {}


def _season_week_for_props(fetched_at):
    """Best-effort (season, week) the board being saved right now is for -
    the coming weekend's slate as of ``fetched_at``, read off the real
    schedule. Only used to NAME an archive file (see _archive_snapshot); a
    wrong guess costs a mislabeled filename, never the lines themselves, so
    this deliberately doesn't share machinery with anything that scores off
    it. Returns (None, None) if no schedule can be resolved."""
    from data.loaders import load_schedule
    date = fetched_at.date() if hasattr(fetched_at, 'date') else fetched_at
    for season in (date.year, date.year - 1):
        try:
            sched = load_schedule(season)
        except Exception:
            continue
        if sched is None or sched.empty or 'gameday' not in sched.columns:
            continue
        gamedays = pd.to_datetime(sched['gameday'], errors='coerce').dt.date
        upcoming = sched[gamedays >= date]
        if upcoming.empty:
            continue
        week = pd.to_numeric(upcoming['week'], errors='coerce').min()
        if pd.notna(week):
            return season, int(week)
    return None, None


def _archive_snapshot(props, status, fetched_at):
    """Permanent copy of a weekly pull, alongside the overwritten cache file
    - see PROPS_ARCHIVE_DIR's own comment. Never raises: a failed archive
    write must not break a live props pull, which is the thing anyone is
    actually looking at when this runs."""
    try:
        season, week = _season_week_for_props(fetched_at)
        if season is None:
            return
        os.makedirs(PROPS_ARCHIVE_DIR, exist_ok=True)
        stamp = fetched_at.strftime('%Y%m%dT%H%M%SZ')
        fname = f'{season}_wk{week:02d}_{stamp}.json'
        path = os.path.join(PROPS_ARCHIVE_DIR, fname)
        # Written whole to a temp file in the same folder, then moved into place, so an interrupted write leaves no
        # half-written snapshot behind (2026-11-03 left one: 2026_wk09_20261103T001625Z.json; audit D2).
        tmp = path + '.tmp'
        try:
            with open(tmp, 'w', encoding='utf-8') as handle:
                json.dump({'fetched_at': fetched_at.isoformat(), 'season': season, 'week': week,
                           'status': status, 'rows': props.to_dict('records')}, handle)
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
    except Exception:
        pass


def players_with_lines(year, week, archive_dir=PROPS_ARCHIVE_DIR):
    """The players (clean_name_exact keys) with at least one scorable game line in any pull archived for ``year`` week
    ``week`` - v2_ps_line_routing reads it to see which practice-squad back the books expect to play. A union over the
    week's pulls, not the latest: a partial pull (one book up) must not erase a line the full pulls carried. Only that a
    line exists is read, never its number. Empty when nothing is archived (every week before 2026 week 3)."""
    files = _week_archive_files(year, week, archive_dir)
    return _players_with_lines(archive_dir, files) if files else frozenset()


def _week_archive_files(year, week, archive_dir):
    prefix = f'{int(year)}_wk{int(week):02d}_'
    try:
        return tuple(sorted(f for f in os.listdir(archive_dir) if f.startswith(prefix) and f.endswith('.json')))
    except OSError:
        return ()


def rb_lines_by_team(year, week, archive_dir=PROPS_ARCHIVE_DIR):
    """{team: frozenset of RB names} with a posted game line in any pull archived for ``year`` week ``week``; rows with
    no team or no RB position are skipped. The app's kept board re-projects a team when its set changes
    (ui/board_pin.ruling_snapshot) - v2_ps_line_routing reads these lines."""
    return _rb_lines_by_team(archive_dir, _week_archive_files(year, week, archive_dir))


def rb_lines_fingerprint(year, week, archive_dir=PROPS_ARCHIVE_DIR):
    """A short hash of rb_lines_by_team: part of the build cache key (ui/board_session.board_inputs), so a line posted
    after a build reaches the next one."""
    lines = rb_lines_by_team(year, week, archive_dir)
    text = repr(sorted((team, sorted(names)) for team, names in lines.items()))
    return hashlib.md5(text.encode('utf-8')).hexdigest()[:12]


@functools.lru_cache(maxsize=8)
def _rb_lines_by_team(archive_dir, files):
    out = {}
    for fname in files:
        try:
            with open(os.path.join(archive_dir, fname), encoding='utf-8') as handle:
                rows = json.load(handle).get('rows') or []
        except (OSError, ValueError):
            continue
        for r in rows:
            team = str(r.get('team') or '').strip().upper()
            if (r.get('player') and team and team != 'NAN' and str(r.get('position') or '').upper() == 'RB'
                    and r.get('scorable', True) and str(r.get('period', 'game')) == 'game'):
                out.setdefault(team, set()).add(str(r['player']))
    return {team: frozenset(names) for team, names in out.items()}


@functools.lru_cache(maxsize=8)
def _players_with_lines(archive_dir, files):
    from data.utils import clean_name_exact
    names = set()
    for fname in files:
        try:
            with open(os.path.join(archive_dir, fname), encoding='utf-8') as handle:
                rows = json.load(handle).get('rows') or []
        except (OSError, ValueError):
            continue
        names.update(str(r.get('player')) for r in rows if r.get('player') and r.get('scorable', True)
                     and str(r.get('period', 'game')) == 'game')
    if not names:
        return frozenset()
    return frozenset(clean_name_exact(pd.Series(sorted(names))))


def save_snapshot(props, status, fetched_at=None, path=WEEKLY_SNAPSHOT_PATH):
    """Persist a weekly pull. Returns an error string, or None."""
    fetched_at = fetched_at or datetime.datetime.now(datetime.timezone.utc)
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w', encoding='utf-8') as handle:
            json.dump({'fetched_at': fetched_at.isoformat(),
                       'status': status,
                       'rows': props.to_dict('records')}, handle)
    except Exception as exc:
        return f"Pulled the lines but couldn't save them: {exc}"
    _archive_snapshot(props, status, fetched_at)
    return None


def saved_payload_time(saved_key):
    """ISO UTC time the saved payload file for `saved_key` (data.odds_sources.SAVED_PAYLOADS) was last written, or None."""
    from data.odds_sources import SAVED_PAYLOADS
    try:
        path = SAVED_PAYLOADS[saved_key][0]
        return datetime.datetime.fromtimestamp(os.path.getmtime(path), datetime.timezone.utc).isoformat()
    except (KeyError, OSError, TypeError):
        return None


def fetch_weekly_props(books=WEEKLY_BOOKS, now=None):
    """
    One pull of every free book's weekly board. Returns (props, status).

    A book that fails is reported and skipped rather than failing the pull.
    They are independent sources and two of three is a working slate.

    A saved file written before this slate began (slate_start) is not read: it holds a week that is over. Until
    2026-12-04 it always won, and the 11-13 PrizePicks/Underdog files (week 10) fed the week-11 and week-12 market
    numbers (whole-model audit finding 3). The book then goes live like a book with no file; its status says why
    (``stale_saved_at``, and in ``error`` when live has nothing either).
    """
    status, frames = {}, []
    boundary, boundary_read = None, False
    for name in books:
        props, err, source = _empty_props(), None, ''

        saved_key, parser = WEEKLY_SAVED_SOURCES.get(name, (None, None))
        payload = load_saved_book_payload(saved_key) if saved_key else None
        saved_at, stale_note, stale_saved_at = None, None, None
        if payload is not None:
            saved_at = saved_payload_time(saved_key)
            if not boundary_read:
                boundary, boundary_read = slate_start(now), True
            written = _parse_time(saved_at)
            if boundary is None or written is None:
                stale_note = ("can't tell whether your saved file is from this slate (no schedule or no file date), "
                              "so it was not used")
            elif written < boundary:
                stale_note = (f"your saved file ({written:%b %d}) is from an earlier slate (last week's final game kicked "
                              f"off {boundary:%b %d}); save this week's board")
            if stale_note:
                payload, stale_saved_at, saved_at = None, saved_at, None
        if payload is not None:
            props, err = parser(payload)
            source = 'your saved payload'

        # Only go to the network when there is no file to read. A saved
        # payload is there precisely because the live path did not work.
        if props.empty and not source:
            if name == 'PrizePicks':
                # season_first=False is the whole difference: their weekly
                # board is league 9 and the season board is a different
                # league, so asking for season first returns the wrong
                # product entirely.
                props, err = fetch_prizepicks_lines(season_first=False)
            elif name == 'Underdog':
                props, err = fetch_underdog_lines()
            elif name == 'DraftKings':
                props, err = fetch_draftkings_weekly_lines()
            elif name == 'Pinnacle':
                # fetch_pinnacle_lines returns season + per-game rows; the
                # period == 'game' filter just below keeps only the weekly ones.
                props, err = fetch_pinnacle_lines()
            elif name == 'FanDuel':
                props, err = fetch_fanduel_weekly_lines()
            else:
                continue
            source = 'live'

        if not props.empty:
            props = props[props['period'] == 'game']
        if stale_note and props.empty:
            err = stale_note + (f'. Live: {err}' if err else '')
        status[name] = {'rows': int(len(props)), 'error': err, 'source': source,
                        'players': int(props['player'].nunique()) if not props.empty else 0}
        if stale_saved_at is not None:
            status[name]['stale_saved_at'] = stale_saved_at
        if saved_at is not None:
            # 2026-11-11 (audit B6): when the saved payload was written. A scheduled pull re-reads the same file until a new one
            # is saved, so its lines are as old as the file, not the pull; data.prop_record dates them by this.
            status[name]['saved_at'] = saved_at
        if not props.empty:
            frames.append(props)

    return combine_props(*frames), status


def weekly_props(force=False, books=WEEKLY_BOOKS, path=WEEKLY_SNAPSHOT_PATH, now=None):
    """
    The current weekly board, refetching only when it needs to.

    Returns (props, meta) where meta carries fetched_at, whether this call
    went to the network, and the per-book status. Refetches when forced, when
    there is no snapshot, or when a new slate has been posted since the last
    one - and otherwise serves the file, which is what keeps opening the tab
    from costing three requests every time.
    """
    saved, fetched_at, status = load_snapshot(path)
    if not force and not saved.empty and not is_stale(fetched_at, now):
        return saved, {'fetched_at': fetched_at, 'from_network': False,
                       'status': status, 'stale': False}

    if force:
        # A forced pull must actually re-run each book's adapter - the
        # per-book fetchers are @st.cache_data (30-min TTL), so without this
        # "🔄 Refresh" / a fresh upload would silently reparse nothing and a
        # parser fix (or a just-saved PrizePicks file that replaces a live
        # book) would not show until the TTL lapsed.
        for _fetcher in (fetch_prizepicks_lines, fetch_underdog_lines,
                         fetch_draftkings_weekly_lines, fetch_pinnacle_lines, fetch_fanduel_weekly_lines):
            if hasattr(_fetcher, 'clear'):
                _fetcher.clear()

    props, status = fetch_weekly_props(books, now)
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    if props.empty:
        # Nothing came back. A stale snapshot beats a blank tab, as long as
        # it is labelled stale rather than passed off as current.
        if not saved.empty:
            return saved, {'fetched_at': fetched_at, 'from_network': True,
                           'status': status, 'stale': True}
        return props, {'fetched_at': None, 'from_network': True,
                       'status': status, 'stale': True}

    save_error = save_snapshot(props, status, now_utc, path)
    return props, {'fetched_at': now_utc, 'from_network': True, 'status': status,
                   'stale': False, 'save_error': save_error}


def weekly_summary(props):
    """One row per book: how many lines, players and distinct markets."""
    cols = ['Book', 'Lines', 'Players', 'Markets']
    if props is None or props.empty:
        return pd.DataFrame(columns=cols)
    scorable = props[props['scorable'].astype(bool)] if 'scorable' in props else props
    rows = []
    for book, chunk in scorable.groupby('provider'):
        rows.append({'Book': book, 'Lines': len(chunk),
                     'Players': chunk['player'].nunique(),
                     'Markets': chunk['market'].nunique()})
    if not rows:  # every line was a shaded / partial-game row - nothing scored
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(rows).sort_values('Lines', ascending=False).reset_index(drop=True)


def weekly_consensus(props):
    """
    One row per player and stat, with every book's line side by side.

    This is the shape a person actually reads: "what does each book think
    Mahomes throws for", not a thousand rows of provider/market/line. The
    median across books is the consensus, and the spread is the disagreement
    - which is the interesting column, because a stat every book agrees on
    is settled and one they don't is where an edge would live.
    """
    if props is None or props.empty:
        return pd.DataFrame()
    scorable = props[props['scorable'].astype(bool)].copy()
    if scorable.empty:
        return pd.DataFrame()
    # Backfill a blank team from another book's row for the same player -
    # Pinnacle's per-game props name no team, and an empty string would split
    # a player into two pivot rows (one per team value) instead of stacking
    # his books side by side.
    scorable['team'] = scorable['team'].fillna('').astype(str)
    _known = (scorable[scorable['team'].str.strip() != '']
              .drop_duplicates('player').set_index('player')['team'])
    _blank = scorable['team'].str.strip() == ''
    scorable.loc[_blank, 'team'] = scorable.loc[_blank, 'player'].map(_known).fillna('')
    # De-vigged mean per row: where a book published over/under prices (its
    # p_over), the posted line is not the market's mean - a leaned line
    # implies a number off to one side. implied_mean_from_line carries that;
    # with no p_over it returns the line unchanged, so 'Market proj' equals
    # 'Consensus' for a board of pure pick'em (PrizePicks / bare Underdog).
    from data.market_devig import implied_mean_from_line
    _line = pd.to_numeric(scorable['line'], errors='coerce')
    _p_over = (pd.to_numeric(scorable['p_over'], errors='coerce')
               if 'p_over' in scorable.columns else pd.Series(float('nan'), index=scorable.index))
    _period = scorable['period'] if 'period' in scorable.columns else pd.Series('game', index=scorable.index)
    _position = scorable['position'] if 'position' in scorable.columns else pd.Series('', index=scorable.index)
    scorable['_implied_mean'] = [
        implied_mean_from_line(ln, (po if pd.notna(po) else None), mk, ps or None, pe)
        for ln, po, mk, ps, pe in zip(_line, _p_over, scorable['market'], _position, _period)
    ]
    scorable['_implied_mean'] = pd.to_numeric(scorable['_implied_mean'], errors='coerce').fillna(_line)

    wide = scorable.pivot_table(index=['player', 'team', 'market'],
                                columns='provider', values='line', aggfunc='median')
    imp = scorable.pivot_table(index=['player', 'team', 'market'],
                               columns='provider', values='_implied_mean', aggfunc='median')
    books = list(wide.columns)
    imp = imp.reindex(index=wide.index, columns=books)
    wide['Consensus'] = wide[books].median(axis=1)
    wide['Market proj'] = imp[books].median(axis=1).round(2)
    wide['Books'] = wide[books].notna().sum(axis=1)
    wide['Spread'] = (wide[books].max(axis=1) - wide[books].min(axis=1)).round(2)
    out = wide.reset_index().rename(columns={'player': 'Player', 'team': 'Team',
                                             'market': 'Market'})
    ordered = ['Player', 'Team', 'Market', 'Consensus', 'Market proj', 'Books', 'Spread'] + books
    return out[ordered].sort_values(['Player', 'Market']).reset_index(drop=True)


def weekly_market_projection(props, scoring, board=None):
    """
    This week's player-prop lines -> a projected fantasy-points column, the
    same arithmetic data.odds_projections already uses to turn a SEASON-long
    market line into a projection, applied instead to one week's lines.

    No season-to-per-game division is needed here the way a season line
    needs one: a book's line for a stat THIS WEEK already is a single-game
    projection of that stat, so data.odds_projections.market_stat_lines can
    read it straight through with `season_only=False` - safe because
    `props` coming from weekly_props()/fetch_weekly_props() is already
    filtered to `period == 'game'` rows only, never a mix of game and
    season lines.

    `board` is passed through to market_stat_lines' name-canonicalization
    step (any DataFrame with a 'Player' column - this app's Weekly Rankings
    pool works fine, it doesn't have to be a draft board) so two books
    spelling one player differently collapse into a single row instead of
    two partial ones.

    Returns (scored, meta) - scored carries one row per player with
    'Market Pts' (this week's market-implied fantasy points) and
    'Coverage' (how much of a typical week's points that covers); meta
    just carries a player count for a caption. Never raises - an empty or
    unusable props table returns an empty frame, same degrade-gracefully
    convention as everything else that reads a live odds source.

    ``board``, when it carries a ``Pos`` column, also backfills position for
    a row whose book didn't publish one - same fallback
    ui/tabs/draft_hq.py's season-long pull already applies via
    ``score_market_lines``'s own ``positions`` param. Found 2026-09-22: the
    weekly path never wired this up, so a player whose first-sorted
    provider row happened to omit ``position`` fell outside
    ``_points_weighted_coverage``'s ``KEY_STATS`` lookup and showed a blank
    Coverage in the Weekly Rankings table despite being fully priced -
    Josh Allen was the case that caught it, on a slate where DraftKings'
    row for him carried no position tag.
    """
    from data.odds_projections import market_stat_lines, score_market_lines
    if props is None or props.empty:
        return pd.DataFrame(), {'players': 0}
    rows = market_stat_lines(props, season_only=False, board=board)
    if rows.empty:
        return pd.DataFrame(), {'players': 0}
    positions = {}
    if board is not None and not board.empty and 'Pos' in board.columns:
        from data.utils import clean_name_exact
        positions = dict(zip(clean_name_exact(board['Player']), board['Pos'].astype(str)))
    scored = score_market_lines(rows, scoring, positions=positions)
    return scored, {'players': int(len(scored))}


def weekly_market_book_lines(props, board=None):
    """This week's player-prop lines as one row per (player, stat, book) -
    the un-blended companion to ``weekly_market_projection`` for a UI that
    wants to show which book posted what alongside the consensus.

    ``season_only=False`` for the same reason ``weekly_market_projection``
    sets it: a ``weekly_props()`` frame is already ``period == 'game'`` only.
    Empty frame on empty/unusable input.
    """
    from data.odds_projections import market_book_stat_lines
    if props is None or props.empty:
        return pd.DataFrame()
    return market_book_stat_lines(props, season_only=False, board=board)


def weekly_market_frame(props, scoring, name_pool=None, fetched_at=None):
    """The staged market frame the board, the ledger and the games view read (2026-11-11, moved out of the Rankings tab so a
    headless refresh builds the same one, audit B10): the market projection per player ('Player'), with attrs 'book_lines'
    (per player, stat and book), 'consensus_stats' and 'fetched_at'. Empty frame when nothing maps to a scored stat."""
    from data.draft_projections import PROJECTED_STATS
    if props is None or props.empty:
        return pd.DataFrame()
    scored, _meta = weekly_market_projection(props, scoring, board=name_pool)
    if scored.empty:
        return pd.DataFrame()
    out = scored.rename(columns={'player': 'Player'})
    out.attrs['book_lines'] = weekly_market_book_lines(props, board=name_pool)
    out.attrs['consensus_stats'] = [c for c in PROJECTED_STATS if c in scored.columns]
    out.attrs['fetched_at'] = fetched_at
    return out

