"""Champions League predictions.

Data: fixturedownload.com (UCL schedule + results since 2017-18) and the top-5 league
results from football-data.co.uk.

Model: one "Euro Elo" over a merged stream of domestic matches (top 5 leagues) and UCL
matches. Domestic games are zero-sum inside a league, so whatever a league's clubs win or
lose in Europe spreads through that league over time: league strength appears on its own.
Clubs outside the top 5 only play in the UCL stream. A logistic regression on the Elo gap
turns ratings into home / draw / away probabilities. No bookmaker odds (not available for
UCL in our sources), so these picks are less sharp than the league ones.
"""
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "predictions"
MYT = ZoneInfo("Asia/Kuala_Lumpur")
DAYS_AHEAD = 3

K_DOM, HFA_DOM = 15, 60
K_UCL, HFA_UCL = 15, 100    # tuned on 2023-24 (see tune()); ~100 is also the usual UCL home edge
REGRESS = 0.20
START_OTHER = 1450          # first rating for a club outside the top 5

# fixturedownload uses several spellings over the years -> one name.
# Top-5 clubs map to the football-data.co.uk name so they share their domestic rating.
ALIAS = {
    "AEK": "AEK Athens", "Athletic Club": "Ath Bilbao", "Atleti": "Ath Madrid", "Atlético": "Ath Madrid",
    "Atlético Madrid": "Ath Madrid", "Atlético de Madrid": "Ath Madrid", "B. Dortmund": "Dortmund",
    "Borussia Dortmund": "Dortmund", "Bayern": "Bayern Munich", "Bayern München": "Bayern Munich",
    "CSKA Moskva": "CSKA Moscow", "Crvena zvezda": "Crvena Zvezda", "FC Porto": "Porto",
    "Frankfurt": "Ein Frankfurt", "GNK Dinamo": "Dinamo Zagreb", "Internazionale": "Inter",
    "LOSC": "Lille", "Leipzig": "RB Leipzig", "Man Utd": "Man United", "Man. City": "Man City",
    "Man. United": "Man United", "Manchester City": "Man City", "Manchester United": "Man United",
    "Mönchengladbach": "M'gladbach", "Paris": "Paris SG", "Paris Saint-Germain": "Paris SG",
    "Real Betis": "Betis", "Real Sociedad": "Sociedad", "Schalke": "Schalke 04",
    "Shakhtar Donetsk": "Shakhtar", "Tottenham Hotspur": "Tottenham",
}
NAME = lambda n: ALIAS.get(n, n)  # noqa: E731


def season_of(ts):
    return ts.year - (ts.month < 7)


def load_ucl():
    rows = []
    for f in sorted(RAW.glob("ucl_*.json")):
        season = int(f.stem.split("_")[1])
        games = json.loads(f.read_text())
        last = max(g["DateUtc"] for g in games)
        for g in games:
            rows.append({"Date": pd.Timestamp(g["DateUtc"].replace("Z", "")).tz_localize("UTC"),
                         "home": NAME(g["HomeTeam"]), "away": NAME(g["AwayTeam"]),
                         "hg": g["HomeTeamScore"], "ag": g["AwayTeamScore"], "season": season,
                         "round": g.get("RoundNumber"), "neutral": g["DateUtc"] == last})
    df = pd.DataFrame(rows)
    df["kind"] = "ucl"
    return df


def load_domestic():
    d = pd.read_csv(RAW / "odds_top5.csv", low_memory=False).dropna(subset=["FTHG", "FTAG"])
    d["Date"] = pd.to_datetime(d["Date"], dayfirst=True, format="mixed").dt.tz_localize("UTC") + pd.Timedelta(hours=15)
    d["season"] = 2000 + d["season"].astype(int) // 100
    return pd.DataFrame({"Date": d.Date, "home": d.HomeTeam, "away": d.AwayTeam, "hg": d.FTHG, "ag": d.FTAG,
                         "season": d.season, "league": d.league, "kind": "dom", "neutral": False})


def gmult(gd):
    gd = abs(gd)
    return 1 if gd <= 1 else (1.5 if gd == 2 else (11 + gd) / 8)


def run(stream, k_ucl=K_UCL, hfa_ucl=HFA_UCL):
    """Walk all matches in date order. Returns pre-match Elo gap for every UCL row."""
    r, league_of = {}, {}
    gaps, cur_season = {}, None
    for row in stream.itertuples():
        if row.season != cur_season and row.kind == "dom":
            cur_season = row.season
            # pull each club toward its own league's mean (keeps league strength)
            groups = {}
            for t, lg in league_of.items():
                groups.setdefault(lg, []).append(t)
            for lg, ts in groups.items():
                m = np.mean([r[t] for t in ts])
                for t in ts:
                    r[t] += REGRESS * (m - r[t])
        if row.kind == "dom":
            for t in (row.home, row.away):
                if t not in r:  # promoted / first seen: start at the bottom of that league
                    mates = [r[x] for x, lg in league_of.items() if lg == row.league]
                    r[t] = np.mean(sorted(mates)[:3]) if len(mates) >= 3 else 1500
                league_of[t] = row.league
            k, hfa = K_DOM, HFA_DOM
        else:
            for t in (row.home, row.away):
                if t not in r:
                    others = [r[x] for x in r if x not in league_of]
                    r[t] = np.mean(others) if others else START_OTHER
            k, hfa = k_ucl, (0 if row.neutral else hfa_ucl)
            gaps[row.Index] = (r[row.home] + hfa - r[row.away], r[row.home], r[row.away])
        if pd.isna(row.hg):
            continue
        res = 1.0 if row.hg > row.ag else (0.5 if row.hg == row.ag else 0.0)
        exp = 1 / (1 + 10 ** ((r[row.away] - r[row.home] - hfa) / 400))
        ch = k * gmult(row.hg - row.ag) * (res - exp)
        r[row.home] += ch
        r[row.away] -= ch
    return gaps


def build(k_ucl=K_UCL, hfa_ucl=HFA_UCL):
    ucl, dom = load_ucl(), load_domestic()
    stream = pd.concat([dom, ucl], ignore_index=True).sort_values(["Date", "kind"], kind="stable")
    gaps = run(stream, k_ucl, hfa_ucl)
    u = stream[stream.kind == "ucl"].copy()
    u["gap"] = [gaps[i][0] for i in u.index]
    u["home_elo"] = [gaps[i][1] for i in u.index]
    u["away_elo"] = [gaps[i][2] for i in u.index]
    u["FTR"] = np.where(u.hg.isna(), None, np.where(u.hg > u.ag, "H", np.where(u.hg == u.ag, "D", "A")))
    return u


def fit(train):
    return LogisticRegression().fit(train[["gap"]] / 100, train.FTR)


def tune():
    from sklearn.metrics import log_loss
    best = None
    for k in [10, 15, 20, 30]:
        for h in [50, 70, 90, 110]:
            u = build(k, h)
            tr, va = u[(u.season.between(2018, 2022)) & u.FTR.notna()], u[(u.season == 2023) & u.FTR.notna()]
            ll = log_loss(va.FTR, fit(tr).predict_proba(va[["gap"]] / 100), labels=["A", "D", "H"])
            best = min(best or (9, 0, 0), (ll, k, h))
    print("best K_UCL=%d HFA_UCL=%d (val log loss %.4f)" % (best[1], best[2], best[0]))


def evaluate():
    u = build()
    played = u[u.FTR.notna()]
    tr, te = played[played.season.between(2018, 2024)], played[played.season >= 2025]
    m = fit(tr)
    p = m.predict_proba(te[["gap"]] / 100)
    pred = np.array(m.classes_)[p.argmax(1)]
    ok = pred == te.FTR.values
    print(f"UCL test ({len(te)} matches, 2025-26 + 2026-27 so far): accuracy {ok.mean():.1%}, "
          f"home-team baseline {(te.FTR == 'H').mean():.1%}")
    for t in [0.6, 0.7, 0.8]:
        s = p.max(1) >= t
        if s.sum():
            print(f"  top pick >= {t:.0%}: {ok[s].mean():.1%} on {s.sum()} matches ({s.mean():.0%} of games)")


def predict(now=None):
    now = now or datetime.now(MYT)
    u = build()
    played = u[u.FTR.notna() & (u.season >= 2018)]
    m = fit(played)
    up = u[u.FTR.isna()].copy()
    up["ko"] = up.Date.dt.tz_convert(MYT)
    up = up[(up.ko > now) & (up.ko < now + timedelta(days=DAYS_AHEAD))]

    # results file for the track record on the page
    res = u[u.FTR.notna()][["home", "away", "hg", "ag", "FTR", "season"]]
    (ROOT / "data" / "processed").mkdir(parents=True, exist_ok=True)
    res.rename(columns={"home": "HomeTeam", "away": "AwayTeam", "hg": "FTHG", "ag": "FTAG"}).to_csv(
        ROOT / "data" / "processed" / "ucl_results.csv", index=False)

    latest_p = OUT / "latest.json"
    latest = json.loads(latest_p.read_text())
    latest["matches"] = [x for x in latest["matches"] if x.get("league") != "champions-league"]
    if up.empty:
        latest_p.write_text(json.dumps(latest, indent=1))
        print("UCL: no matches in the next", DAYS_AHEAD, "days")
        return
    p = m.predict_proba(up[["gap"]] / 100)
    cls = list(m.classes_)
    up["p_home"], up["p_draw"], up["p_away"] = p[:, cls.index("H")], p[:, cls.index("D")], p[:, cls.index("A")]
    up["pick"] = np.array(["A", "D", "H"])[up[["p_away", "p_draw", "p_home"]].values.argmax(1)]
    up["confidence"] = up[["p_home", "p_draw", "p_away"]].max(axis=1)
    up["kickoff_myt"] = up.ko.dt.strftime("%a %d %b %H:%M")
    up = up.sort_values("ko")
    out = pd.DataFrame({"kickoff_myt": up.kickoff_myt, "league": "champions-league", "HomeTeam": up.home,
                        "AwayTeam": up.away, "p_home": up.p_home, "p_draw": up.p_draw, "p_away": up.p_away,
                        "pick": up.pick, "confidence": up.confidence, "home_elo": up.home_elo,
                        "away_elo": up.away_elo}).round(3)
    OUT.mkdir(exist_ok=True)
    out.to_csv(OUT / f"ucl-{now:%Y-%m-%d}.csv", index=False)
    for r in out.itertuples():
        latest["matches"].append({"kickoff": r.kickoff_myt, "date": "", "league": "champions-league",
                                  "home": r.HomeTeam, "away": r.AwayTeam, "p_home": r.p_home,
                                  "p_draw": r.p_draw, "p_away": r.p_away, "pick": r.pick,
                                  "confidence": r.confidence})
    latest_p.write_text(json.dumps(latest, indent=1))
    print(out.to_string(index=False))


if __name__ == "__main__":
    {"tune": tune, "eval": evaluate}.get(sys.argv[1] if len(sys.argv) > 1 else "", predict)()
