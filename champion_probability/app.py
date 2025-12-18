from flask import Flask, jsonify, send_from_directory
from datetime import datetime
import time
import random
import requests
import pandas as pd

import config

app = Flask(__name__, static_folder="static")


# -------------------------
# mini cache (zodat je niet elke refresh de site hammered)
# -------------------------
_cache = {"ts": 0, "data": None}

def fetch_tables(url: str):
    html = requests.get(url, timeout=20).text
    return pd.read_html(html)

def load_stand():
    # Stand zit in een tabel op de competitiepagina
    tables = fetch_tables(config.STAND_URL)
    # Meestal is de eerste/een van de eerste tabellen de stand
    # We zoeken de tabel waar kolom "Team" in zit.
    for t in tables:
        cols = [str(c).strip().lower() for c in t.columns]
        if "team" in cols:
            df = t.copy()
            df.columns = [str(c).strip() for c in df.columns]
            return df
    raise RuntimeError("Kon stand tabel niet vinden op STAND_URL")

def load_matches():
    # Uitslagen & programma tabel bevat zowel gespeeld als gepland
    tables = fetch_tables(config.MATCHES_URL)
    for t in tables:
        cols = [str(c).strip().lower() for c in t.columns]
        if "datum" in cols and "thuis" in cols and "uit" in cols and "uitslag" in cols:
            df = t.copy()
            df.columns = [str(c).strip() for c in df.columns]
            return df
    raise RuntimeError("Kon matches tabel niet vinden op MATCHES_URL")


def normalize_team(s: str) -> str:
    return str(s).strip()

def compute_strengths(stand_df: pd.DataFrame):
    # Verwacht kolommen: Team, G, W, GL, V, P (zoals op de site)
    # We maken een simpele strength = punten per wedstrijd
    df = stand_df.copy()
    df["Team"] = df["Team"].apply(normalize_team)
    df["G"] = pd.to_numeric(df["G"], errors="coerce")
    df["P"] = pd.to_numeric(df["P"], errors="coerce")
    df = df.dropna(subset=["Team", "G", "P"])
    df["ppg"] = df["P"] / df["G"].replace(0, 1)

    strengths = {row["Team"]: float(row["ppg"]) for _, row in df.iterrows()}
    return strengths

def parse_played_and_remaining(matches_df: pd.DataFrame):
    df = matches_df.copy()
    df["Thuis"] = df["Thuis"].apply(normalize_team)
    df["Uit"] = df["Uit"].apply(normalize_team)
    df["Uitslag"] = df["Uitslag"].astype(str).str.strip()

    # geplande wedstrijden hebben vaak "-" als uitslag op de site :contentReference[oaicite:2]{index=2}
    remaining = df[df["Uitslag"].isin(["-", "–", "nan", "None"])].copy()
    played = df[~df.index.isin(remaining.index)].copy()

    return played, remaining

def simulate_champion_probability(stand_df: pd.DataFrame, remaining_df: pd.DataFrame, team_name: str, sims: int):
    # Huidige punten uit stand
    st = stand_df.copy()
    st["Team"] = st["Team"].apply(normalize_team)
    st["P"] = pd.to_numeric(st["P"], errors="coerce").fillna(0).astype(int)

    teams = st["Team"].tolist()
    points0 = {t: int(p) for t, p in zip(st["Team"], st["P"])}

    strengths = compute_strengths(stand_df)

    def match_probs(home, away):
        # simpele kansmodel op basis van strength (ppg)
        sh = strengths.get(home, 1.0)
        sa = strengths.get(away, 1.0)

        # home advantage klein
        sh *= 1.05

        # verschil omzetten naar win/draw/loss
        d = sh - sa
        # clamp
        d = max(-1.0, min(1.0, d))
        p_home_win = 0.40 + 0.20 * d
        p_draw = 0.25
        p_away_win = 1.0 - p_home_win - p_draw

        # veiligheidsclamp
        p_home_win = max(0.05, min(0.85, p_home_win))
        p_away_win = max(0.05, min(0.85, p_away_win))
        p_draw = max(0.05, 1.0 - p_home_win - p_away_win)

        # renormalize
        s = p_home_win + p_draw + p_away_win
        return p_home_win / s, p_draw / s, p_away_win / s

    champs = 0
    for _ in range(sims):
        pts = points0.copy()

        for _, r in remaining_df.iterrows():
            home = r["Thuis"]
            away = r["Uit"]
            if home not in pts or away not in pts:
                # onbekend team → skip
                continue

            pw, pdw, pl = match_probs(home, away)
            x = random.random()
            if x < pw:
                pts[home] += 3
            elif x < pw + pdw:
                pts[home] += 1
                pts[away] += 1
            else:
                pts[away] += 3

        # kampioen = hoogste punten (bij gelijke stand: gedeeld “1/n” kans)
        maxp = max(pts.values())
        leaders = [t for t, p in pts.items() if p == maxp]
        if team_name in leaders:
            champs += 1 / len(leaders)

    return champs / sims


def get_live_probability():
    now = time.time()
    if _cache["data"] is not None and (now - _cache["ts"]) < config.CACHE_SECONDS:
        return _cache["data"]

    stand_df = load_stand()
    matches_df = load_matches()
    _, remaining = parse_played_and_remaining(matches_df)

    p = simulate_champion_probability(
        stand_df=stand_df,
        remaining_df=remaining,
        team_name=config.TEAM_NAME,
        sims=config.SIMS
    )

    data = {
        "team": config.TEAM_NAME,
        "champion_probability": round(float(p), 4),
        "last_updated": datetime.now().isoformat(timespec="seconds"),
        "source": "vvschoonhoven.nl (stand + uitslagen/programma)",
        "stand_url": config.STAND_URL,
        "matches_url": config.MATCHES_URL,
        "remaining_matches": int(len(remaining)),
    }

    _cache["ts"] = now
    _cache["data"] = data
    return data


# -------------------------
# routes
# -------------------------
@app.get("/")
def home():
    return send_from_directory("static", "index.html")


@app.get("/api/prob")
def prob():
    try:
        return jsonify(get_live_probability())
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000, debug=True)
