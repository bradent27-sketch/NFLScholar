# Count-line shape (market_devig Poisson inversion) - bar set 2026-11-01, before any run

Question: does a negative binomial (var = mu + mu^2 / r) fit results around the MARKET's line better than the Poisson
that data/market_devig.py inverts, for attempts, completions, carries, targets and receptions?

Data: 2026 weeks 3-7, last priced line before the player's team kicked off (Pinnacle, then DraftKings; de-vigged
p_over), joined to the result (deep-audit panel, played rows).

Method: per market, mu(line, p_over, r) solves P(NB(mu, r) >= ceil(line)) = p_over; r is fit by maximum likelihood of
the results, leave-one-week-out (fit on the other weeks, score the held-out week). Poisson = r -> infinity.

Switch a market to NB only if, held out by week:
  1. log-likelihood per line better than Poisson pooled AND in >= 4 of 5 weeks;
  2. implied-mean MSE against the result not worse pooled (the mean is what feeds 'Mkt <stat>' and Market Proj Pts).
Also reported: the share of results inside the central 50% interval (Poisson vs NB), implied-mean bias, and whether r
differs by position (per-position r only if it beats one r per market on criterion 1).

Any switch changes the market benchmark going forward only (the ledger stores the implied means it saw), so it is
proposed to the user, not shipped silently.
