"""Idea 10: the zeroed START rows' share of the market's squared-error edge, QB starts vs Out tags."""
D = r'E:\NFLScholar\.sweeps\market_gap'
exec(open(fr'{D}\analyze.py', encoding='utf-8').read().split('def confirmed')[0])
s = f[f['start']]
total = s['dmse'].sum()
z = s[s['zeroed']]
for name, x in (('QB starts', z[z['Pos'].eq('QB')]), ('skill players', z[~z['Pos'].eq('QB')])):
    print(f"{name}: {len(x)} rows, {x['dmse'].sum() / total:.1%} of the START market edge")
print(f"START rows {len(s):,}; zeroed {len(z)} ({len(z) / len(s):.1%} of rows)")
