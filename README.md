# Football Predictor

Daily home/draw/away predictions for the Premier League, La Liga, Bundesliga, Serie A, Ligue 1 and the UEFA Champions League.

**Model:** Elo ratings + last-5-match form (goals, shots, shots on target, rest days) + bookmaker odds,
logistic regression trained on every match since 2016-17.

**Tested on 3,483 unseen matches (2024-25, 2025-26):**

| Confidence | Correct | Share of games |
|---|---|---|
| 80%+ | 90% | 3% |
| 70%+ | 77% | 15% |
| All | 54% | 100% |

## How it runs

GitHub Actions (`.github/workflows/daily.yml`) runs every 3 hours:
`fetch_data.py` → `predict.py` → `ucl.py` → `build_page.py` → GitHub Pages. Prediction files are committed
to `predictions/` so the page can show a track record.

Run it manually from the **Actions** tab → *Daily predictions* → *Run workflow*.

Data: [football-data.co.uk](https://www.football-data.co.uk) (leagues + odds), [fixturedownload.com](https://fixturedownload.com) (Champions League).

**Champions League:** one Elo rating across Europe (league + UCL results), no odds. 60% correct on 279 unseen UCL matches; 75% on picks with 70%+ confidence. Statistical predictions, not betting advice.
