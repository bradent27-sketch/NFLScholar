"""Does rain move NFL passing beyond what the model already reads (the betting total and the wind)? Read-only study,
2026-12-05 (user: the WAS@TEN heavy-rain forecast barely moved the projections).

Per outdoor regular-season team-game 2020-2025 (cached nflverse play-by-play): the recorded weather text flags rain or
snow. Each team-game's passing (attempts, yards) and rushing attempts are divided by that team's own mean over its other
games that season. Then:
  1. points vs the closing total, rain vs dry (does the market already price rain?);
  2. a regression of log(own-mean ratio) on implied team total (centred), wind above 5 mph, rain, snow - so the rain
     coefficient is what rain does AFTER the total and the wind the model already uses.
Recorded weather is what happened, not a forecast: live, a rain forecast is less certain than this.
Run from the repo root."""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
COLS = ['game_id', 'season', 'season_type', 'week', 'posteam', 'home_team', 'away_team', 'pass_attempt', 'sack',
        'rush_attempt', 'passing_yards', 'weather', 'roof', 'wind', 'total_line', 'spread_line', 'home_score',
        'away_score']
RAIN = re.compile(r'\b(rain|showers?|drizzle|thunderstorms?|storms?)\b', re.I)
NOT_RAIN = re.compile(r'(chance of (rain|showers?)|no rain|rain (ending|ended)|\d+% chance)', re.I)
SNOW = re.compile(r'\b(snow|flurries|sleet)\b', re.I)

frames = []
for season in range(2020, 2026):
    pbp = pd.read_parquet(ROOT / 'data' / 'cache' / f'pbp_{season}.parquet', columns=COLS)
    frames.append(pbp[pbp['season_type'] == 'REG'])
pbp = pd.concat(frames, ignore_index=True)
pbp = pbp[pbp['roof'].isin(['outdoors', 'open']) & pbp['posteam'].notna()]

game = pbp.groupby('game_id').agg(season=('season', 'first'), week=('week', 'first'), home=('home_team', 'first'),
                                  weather=('weather', 'first'), wind=('wind', 'first'), total_line=('total_line', 'first'),
                                  spread=('spread_line', 'first'), hs=('home_score', 'first'), as_=('away_score', 'first'))
text = game['weather'].fillna('')
game['rain'] = text.str.contains(RAIN) & ~text.str.contains(NOT_RAIN)
game['snow'] = text.str.contains(SNOW) & ~text.str.contains(r'chance of snow', case=False)
game['wet'] = np.where(game['snow'], 'snow', np.where(game['rain'], 'rain', 'dry'))
game['pts_vs_total'] = game['hs'] + game['as_'] - game['total_line']

tg = pbp.groupby(['game_id', 'posteam']).agg(att=('pass_attempt', 'sum'), sacks=('sack', 'sum'),
                                             pyds=('passing_yards', 'sum'), rush=('rush_attempt', 'sum')).reset_index()
tg['att'] = tg['att'] - tg['sacks']
tg = tg.merge(game, left_on='game_id', right_index=True)
home = tg['posteam'] == tg['home']
tg['implied'] = tg['total_line'] / 2 + np.where(home, 1, -1) * tg['spread'] / 2
for col in ('att', 'pyds', 'rush'):
    grp = tg.groupby(['season', 'posteam'])[col]
    tg[f'{col}_own'] = (grp.transform('sum') - tg[col]) / (grp.transform('count') - 1)
    tg[f'{col}_ratio'] = tg[col] / tg[f'{col}_own']

print(f"{len(game)} outdoor regular-season games 2020-2025: "
      f"{int(game['rain'].sum() - (game['rain'] & game['snow']).sum())} rain, {int(game['snow'].sum())} snow")
print('\n== 1. points vs the closing total (does the market price it?)')
print(game.groupby('wet')['pts_vs_total'].agg(['count', 'mean', 'std']).round(2).to_string())
print('closing total by weather:', game.groupby('wet')['total_line'].mean().round(1).to_dict())

print('\n== 2. team-game vs its own season mean (ratio), by weather')
print(tg.groupby('wet')[['att_ratio', 'pyds_ratio', 'rush_ratio', 'wind']].mean().round(3).to_string())

rng = np.random.default_rng(0)
ok = tg.dropna(subset=['implied', 'wind', 'att_ratio', 'pyds_ratio', 'rush_ratio'])
ok = ok[(ok[['att_ratio', 'pyds_ratio', 'rush_ratio']] > 0).all(axis=1)]
X = np.column_stack([np.ones(len(ok)), ok['implied'] - ok['implied'].mean(), np.clip(ok['wind'] - 5, 0, None),
                     ok['rain'] & ~ok['snow'], ok['snow']]).astype(float)
games = ok['game_id'].to_numpy()
uniq = np.unique(games)
print(f'\n== 3. log ratio ~ implied total + wind over 5 mph + rain + snow ({len(ok)} team-games); '
      'rain/snow shown as % change, 95% CI from a game bootstrap')
for col in ('att_ratio', 'pyds_ratio', 'rush_ratio'):
    y = np.log(ok[col].to_numpy())
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    boots = []
    idx_by_game = pd.Series(np.arange(len(ok))).groupby(games).apply(np.array)
    for _ in range(300):
        pick = np.concatenate(idx_by_game.loc[rng.choice(uniq, len(uniq))].to_list())
        boots.append(np.linalg.lstsq(X[pick], y[pick], rcond=None)[0])
    lo, hi = np.percentile(np.array(boots), [2.5, 97.5], axis=0)
    pct = lambda b: f'{(np.exp(b) - 1) * 100:+.1f}%'  # noqa: E731
    print(f"  {col:11s} rain {pct(beta[3])} [{pct(lo[3])}, {pct(hi[3])}]   snow {pct(beta[4])} "
          f"[{pct(lo[4])}, {pct(hi[4])}]   wind/mph {pct(beta[2])}   implied/pt {pct(beta[1])}")
sys.exit(0)
