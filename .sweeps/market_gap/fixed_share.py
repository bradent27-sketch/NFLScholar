"""Idea 10: the market-edge share of the zeroed QB starts v2_qb1_override_yields_to_newer_start fixes on the live rebuild."""
D = r'E:\NFLScholar\.sweeps\market_gap'
exec(open(fr'{D}\analyze.py', encoding='utf-8').read().split('def confirmed')[0])
s = f[f['start']]
fixed = {(11, 'BAL'), (12, 'BAL'), (11, 'LV'), (12, 'LV'), (12, 'CLE')}
m = s['zeroed'] & s['Pos'].eq('QB') & np.array([(w, t) in fixed for w, t in zip(s['week'], s['Team'].astype(str))])
print(s.loc[m, ['week', 'Player', 'Team', 'market_pts', 'actual_pts']].to_string(index=False))
print(f"{int(m.sum())} rows, {s.loc[m, 'dmse'].sum() / s['dmse'].sum():.1%} of the START market edge")
