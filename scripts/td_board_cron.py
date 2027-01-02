"""
NFL Anytime-TD board -- cloud cron (GitHub Actions, inside the Ozzie repo). Self-contained: no
dependency on the standalone nfl_td project. Pulls nflverse (nflreadpy) + live anytime-TD odds
(The Odds API), builds the calibrated role-based board the app reads, and runs the 2026-H1
forward-tracker for the two research watchlist leans. Writes to repo root:
  td_board_latest.json         (the app's /api/td_board reads this)
  nfl_watchlist_log.csv        (forward-test log: ATD longshots + receptions high-line unders)

Research basis (see nfl_td/GAMEPLAN.md): market is efficient -> this is a decision/shopping aid,
not an edge finder. model_p is Platt-calibrated on 2024+2025 (A,B below). Best price = shop DK+FD.
The two logged leans replicated across 2024+2025 but are THIN/H1-only -> forward-track, don't size.
"""
import os, sys, json, math, time, unicodedata, datetime as dt
import requests, polars as pl, nflreadpy as nfl
from scipy.stats import poisson
import numpy as np

REPO   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BOARD  = os.path.join(REPO, "td_board_latest.json")
LOG    = os.path.join(REPO, "nfl_watchlist_log.csv")
PERF   = os.path.join(REPO, "td_watchlist_perf.json")   # graded record incl. the validated focus slice
QUOTES = os.path.join(REPO, "nfl_recv_quotes.csv")      # raw per-book receptions quotes (see log_recv_quotes)
# The validated slice = established-role WR/TE anytime-TD longshots priced <= ~7% implied (~+1400),
# H1-only, forward-track. focus_slice(row) tags exactly that so it can be graded on its own instead
# of pooled with RB/QB longshots and +40000 deep-tail noise (which swamps the ROI either way).
FOCUS_MAX_IMPLIED = 0.07
def is_focus(mkt, pos, thin, mkt_p):
    return bool(mkt=="ATD_longshot" and pos=="WR/TE" and thin is False
                and mkt_p is not None and mkt_p <= FOCUS_MAX_IMPLIED)
def _nfl_season_today():
    # The NFL season LABEL rolls over in SEPTEMBER: January/February games belong to the previous
    # year's season (Jan 2027 = the 2026 playoffs). This was dt.date.today().year, so from
    # 2027-01-01 every run asked nflreadpy for season 2027 and it refused outright
    # ("Season must be between 2006 and 2026") -- the board was down all day 2027-01-02.
    # current_week() did NOT raise on the bad season, it just got an empty schedule and returned
    # week 1, so the wrong-season bug would have mislabelled the tracker even without the crash.
    t = dt.date.today()
    return t.year if t.month >= 9 else t.year - 1
SEASON = int(os.environ.get("NFL_SEASON", _nfl_season_today()))
KEY    = os.environ.get("ODDS_API_KEY", "")
B, S   = "https://api.the-odds-api.com/v4", "americanfootball_nfl"
MA_BOOKS = "draftkings,fanduel,betmgm,williamhill_us,fanatics,espnbet,ballybet"
# The 7 MA-legal books. NOTE: key 'espnbet' now returns the title 'theScore Bet' (the ESPN BET
# deal ended and the product reverted), so the key -- not the title -- is the stable identity.
BETTABLE_BOOKS = {"draftkings","fanduel","betmgm","williamhill_us","fanatics","espnbet","ballybet"}
TD_PER_POINT = 0.108
CAL_A, CAL_B = -0.421, 0.551          # Platt calibration fit on 2024+2025 (calibrate_model.py)

# ── helpers ─────────────────────────────────────────────────────────────────
def norm(s):
    if s is None: return ""
    s = unicodedata.normalize("NFKD", s).encode("ascii","ignore").decode().lower().replace(".","").replace("'","").replace("-"," ")
    return " ".join(p for p in s.split() if p not in ("jr","sr","ii","iii","iv","v"))
def a2p(a): return None if a is None else ((-a)/(-a+100) if a<0 else 100/(a+100))
def win_prof(a): return a/100 if a>0 else 100/(-a)
def bucket(pos): return "QB" if pos=="QB" else ("RB" if pos in ("RB","FB") else ("WR/TE" if pos in ("WR","TE") else "OTHER"))
def calibrate(p):
    p = min(max(p,1e-6),1-1e-6); return 1/(1+math.exp(-(CAL_A+CAL_B*math.log(p/(1-p)))))
def _get(url, params):
    for _ in range(3):
        try:
            r = requests.get(url, params=params, timeout=30)
            if r.status_code==200: return r.json()
            if r.status_code==429: time.sleep(2); continue
        except Exception: time.sleep(1)
    return None

def current_week():
    sched = nfl.load_schedules([SEASON])
    played = sched.filter(pl.col("home_score").is_not_null())
    return (int(played["week"].max())+1) if played.height else 1

# ── weather (Open-Meteo, free) -- soft fade-context for pass-catcher longshots ───────
# Backtest (2024-25): bad weather = LOWER-SCORING game (fades all TDs, esp. pass-catchers),
# NOT a run/pass reallocation (RB rush-TD share barely moves). So this is fade-context only.
STADIUMS = {
 "ARI":(33.5276,-112.2626,"retract"),"ATL":(33.7554,-84.4008,"retract"),"BAL":(39.2780,-76.6227,"out"),
 "BUF":(42.7738,-78.7870,"out"),"CAR":(35.2258,-80.8528,"out"),"CHI":(41.8623,-87.6167,"out"),
 "CIN":(39.0955,-84.5161,"out"),"CLE":(41.5061,-81.6995,"out"),"DAL":(32.7473,-97.0945,"retract"),
 "DEN":(39.7439,-105.0201,"out"),"DET":(42.3400,-83.0456,"dome"),"GB":(44.5013,-88.0622,"out"),
 "HOU":(29.6847,-95.4107,"retract"),"IND":(39.7601,-86.1639,"retract"),"JAX":(30.3239,-81.6373,"out"),
 "KC":(39.0489,-94.4839,"out"),"LV":(36.0909,-115.1833,"dome"),"LAC":(33.9535,-118.3392,"fixed"),
 "LAR":(33.9535,-118.3392,"fixed"),"MIA":(25.9580,-80.2389,"out"),"MIN":(44.9736,-93.2578,"dome"),
 "NE":(42.0909,-71.2643,"out"),"NO":(29.9511,-90.0812,"dome"),"NYG":(40.8135,-74.0745,"out"),
 "NYJ":(40.8135,-74.0745,"out"),"PHI":(39.9008,-75.1675,"out"),"PIT":(40.4468,-80.0158,"out"),
 "SF":(37.4032,-121.9698,"out"),"SEA":(47.5952,-122.3316,"out"),"TB":(27.9759,-82.5033,"out"),
 "TEN":(36.1665,-86.7713,"out"),"WAS":(38.9077,-76.8645,"out"),
}
def wx_for(home, commence):
    st = STADIUMS.get(home)
    if not st: return {"tag":"?","precip_mm":None,"wind_mph":None}
    lat,lon,roof = st
    if roof != "out": return {"tag":"indoor","precip_mm":0.0,"wind_mph":0.0}
    try:
        h = requests.get("https://api.open-meteo.com/v1/forecast",
            {"latitude":lat,"longitude":lon,"hourly":"precipitation,wind_speed_10m","timezone":"UTC",
             "wind_speed_unit":"mph","precipitation_unit":"mm","forecast_days":8}, timeout=15).json()["hourly"]
        tgt = dt.datetime.fromisoformat(commence.replace("Z","+00:00")).replace(tzinfo=None)
        i = min(range(len(h["time"])), key=lambda k: abs((dt.datetime.fromisoformat(h["time"][k])-tgt).total_seconds()))
        pr,wd = h["precipitation"][i], h["wind_speed_10m"][i]
        tags=[];
        if pr>=0.8: tags.append("wet")
        if wd>=15: tags.append("windy")
        return {"tag":"+".join(tags) if tags else "clear","precip_mm":round(pr,2),"wind_mph":round(wd,1)}
    except Exception:
        return {"tag":"?","precip_mm":None,"wind_mph":None}

# ── leak-free role priors (trailing thru latest completed week + prior-yr shrink) ────
def priors_current():
    def load_opp(seasons):
        o = nfl.load_ff_opportunity(seasons, stat_type="weekly")
        for c in ("rush_touchdown_exp","rec_touchdown_exp","rush_touchdown_exp_team","rec_touchdown_exp_team"):
            if c in o.columns: o = o.with_columns(pl.col(c).cast(pl.Float64, strict=False))
        o = o.with_columns(
            (pl.col("rush_touchdown_exp").fill_null(0)+pl.col("rec_touchdown_exp").fill_null(0)).alias("scorer_exp"),
            (pl.col("rush_touchdown_exp_team").fill_null(0)+pl.col("rec_touchdown_exp_team").fill_null(0)).alias("team_exp"))
        return o.with_columns(
            pl.col("position").map_elements(bucket, return_dtype=pl.Utf8).alias("bkt"),
            (pl.when(pl.col("team_exp")>0).then(pl.col("scorer_exp")/pl.col("team_exp")).otherwise(None)).alias("share"))
    cur = load_opp([SEASON])
    py  = (load_opp([SEASON-1]).group_by("player_id").agg(
              pl.col("scorer_exp").mean().alias("py_exp"), pl.col("share").mean().alias("py_share")))
    g = (cur.group_by("player_id").agg(
            pl.col("full_name").last().alias("full_name"), pl.col("bkt").last().alias("bkt"),
            pl.col("posteam").last().alias("posteam"),
            pl.col("scorer_exp").mean().alias("ytd_exp"), pl.col("share").mean().alias("ytd_share"),
            pl.len().alias("gp"))
         .join(py, on="player_id", how="left"))
    K = 4.0
    g = g.with_columns(pl.col("py_share").is_not_null().alias("has_py"),
                       pl.col("full_name").map_elements(norm, return_dtype=pl.Utf8).alias("nkey"),
                       pl.col("ytd_share").fill_null(pl.col("py_share")).alias("ytd_share"))
    g = g.with_columns(((pl.col("ytd_share")*pl.col("gp")+pl.col("py_share").fill_null(0)*K)/(pl.col("gp")+K)).alias("share"))
    g = g.filter(pl.col("player_id").is_not_null() & pl.col("full_name").is_not_null() & (pl.col("gp")<=25))
    # snap-share role gate
    try:
        sc = nfl.load_snap_counts([SEASON]).filter(pl.col("offense_pct").is_not_null())
        snap = (sc.with_columns(pl.col("player").map_elements(norm, return_dtype=pl.Utf8).alias("nkey"))
                  .group_by("nkey").agg(pl.col("offense_pct").mean().alias("snap")))
        g = g.join(snap, on="nkey", how="left")
    except Exception:
        g = g.with_columns(pl.lit(None, dtype=pl.Float64).alias("snap"))
    return g.select(["nkey","full_name","bkt","posteam","share","has_py","snap","gp"])

# ── live odds ────────────────────────────────────────────────────────────────
def slate_events():
    evs = _get(f"{B}/sports/{S}/events", {"apiKey": KEY}) or []
    # 5 days, not 8: teams play weekly, so an 8-day window let a team appear TWICE (this Sunday
    # and next) which collapsed its implied total and game label. 5 days still covers Sun -> the
    # following Thursday for a build on any day, and the cron now runs daily.
    now = dt.datetime.now(dt.timezone.utc)
    horizon = now+dt.timedelta(days=5)
    out=[]
    for e in evs:
        c=dt.datetime.fromisoformat(e["commence_time"].replace("Z","+00:00"))
        if now < c < horizon:          # skip games already under way -- their prices are stale
            out.append(e)
    return out

def pull_atd(events, tmap):
    gl, atd = [], []
    for e in events:
        d = _get(f"{B}/sports/{S}/events/{e['id']}/odds",
                 {"apiKey":KEY,"regions":"us,us2",
                  # Anytime TD is split across TWO market keys and the books divide between them,
                  # so pulling one drops whole books silently -- the failure that hid DK/FD/MGM/
                  # Fanatics from the MLB board for a season (eb748e8). Measured 2026-11-04:
                  #   player_anytime_td -> ballybet, betmgm, draftkings, fanatics, fanduel,
                  #                        williamhill_us
                  #   player_tds_over Over 0.5 -> espnbet (theScore)
                  # "1+ TDs" and "anytime TD" are the same bet, so theScore belonged on this board
                  # and was missing from it entirely until now. Only the 0.5 rung qualifies;
                  # 1.5/2.5 are a different bet. Costs 1 extra credit per event.
                  "markets":"player_anytime_td,player_tds_over,totals,spreads",
                  "oddsFormat":"american","bookmakers":MA_BOOKS})
        if not d: continue
        home, away = e["home_team"], e["away_team"]
        for bk in d.get("bookmakers", []):
            total=spread=None
            for mk in bk.get("markets", []):
                if mk["key"]=="totals":
                    for o in mk["outcomes"]:
                        if o.get("name")=="Over": total=o.get("point")
                elif mk["key"]=="spreads":
                    for o in mk["outcomes"]:
                        if o.get("name")==home: spread=o.get("point")
                elif mk["key"] in ("player_anytime_td","player_tds_over"):
                    for o in mk["outcomes"]:
                        nm = str(o.get("name") or "")
                        if mk["key"]=="player_anytime_td":
                            if nm!="Yes": continue
                        else:
                            if nm.lower()!="over" or o.get("point") is None: continue
                            if abs(float(o["point"])-0.5)>1e-9: continue
                        if o.get("price") is None or o.get("description") is None: continue
                        atd.append({"nkey":norm(o["description"]),"player":o["description"],
                                    "book":bk["key"],"price":o["price"]})
            if total is not None and spread is not None:
                gl.append({"home":tmap.get(home),"away":tmap.get(away),
                           "commence":e.get("commence_time"),
                           "home_imp":total/2-spread/2,"away_imp":total/2+spread/2})
        time.sleep(0.25)
    return gl, atd

def implied_by_team(gl):
    """team -> {imp, opp, game, commence} for that team's SOONEST upcoming game.

    This used to group_by("team") and take the MEDIAN implied total. Over an 8-day horizon a team
    appears TWICE (it plays this Sunday and next), so the median blended two different games'
    totals into one number, and the game/commence label silently became whichever event was
    written last. On 2026-10-04 six teams were affected -- New England's players were tagged
    LV@NE (next week) instead of NE@BUF (that day), carrying a team total averaged across both.
    Keying on the earliest event per team fixes the label AND the model input.
    """
    rows=[]
    for r in gl:
        game=f'{r["away"]}@{r["home"]}'
        rows.append({"team":r["home"],"imp":r["home_imp"],"opp":r["away"],
                     "game":game,"commence":r.get("commence")})
        rows.append({"team":r["away"],"imp":r["away_imp"],"opp":r["home"],
                     "game":game,"commence":r.get("commence")})
    if not rows: return {}
    df=pl.DataFrame(rows)
    # median across BOOKS for the same event (that is the legitimate aggregation), then the
    # earliest event per team
    per_ev=df.group_by(["team","game","commence"]).agg(
        pl.col("imp").median().alias("imp"), pl.col("opp").first().alias("opp"))
    soonest=(per_ev.sort("commence").group_by("team").first())
    out={r["team"]:r for r in soonest.iter_rows(named=True)}
    dupes=per_ev.group_by("team").len().filter(pl.col("len")>1)
    if len(dupes):
        print(f"[board] {len(dupes)} team(s) have 2+ games in the horizon; using the soonest: "
              f"{sorted(dupes['team'].to_list())}")
    return out

# ── build board ───────────────────────────────────────────────────────────────
def build_board(events, tmap):
    pri = priors_current()
    gl, atd = pull_atd(events, tmap)
    imp = implied_by_team(gl)
    # game/commence come from the SAME per-team event the implied total came from, so the label
    # and the model input can never describe different games (they did, before implied_by_team
    # was keyed on the event).
    team_ev = {t: {"commence": v.get("commence"), "game": v.get("game")} for t, v in imp.items()}
    mkt = None
    if atd:
        a = pl.DataFrame(atd).with_columns(pl.col("price").map_elements(a2p, return_dtype=pl.Float64).alias("imp_p"))
        # One quote per (player, book), at that book's BEST price. Anytime TD now comes from two
        # market keys (player_anytime_td + player_tds_over Over 0.5) and a book may post the same
        # bet under both, which would otherwise drag the mkt_p median toward whichever book
        # duplicated and list it twice in `quotes`. n_books already used n_unique, so it was the
        # median and the per-book quote list that needed this. Sorted ascending by implied
        # probability, so "first" is the longest price.
        a = a.sort("imp_p").unique(subset=["nkey", "book"], keep="first", maintain_order=True)
        mkt = a.group_by("nkey").agg(
            pl.col("price").sort_by("imp_p").first().alias("best_price"),
            pl.col("book").sort_by("imp_p").first().alias("best_book"),
            pl.col("imp_p").median().alias("mkt_p"), pl.col("book").n_unique().alias("n_books"),
            # per-book quotes, so the app can filter to ONE book and judge where a profit boost is
            # best spent: a boost is worth most where that book is generous RELATIVE to the market,
            # not where the overall best price sits (often a different book entirely).
            pl.struct(["book", "price"]).alias("quotes"))
    rows=[]
    for r in pri.iter_rows(named=True):
        ti = imp.get(r["posteam"])
        if ti is None or r["share"] is None or r["share"]<=0: continue
        lam = r["share"]*ti["imp"]*TD_PER_POINT
        cal = calibrate(1-math.exp(-lam))
        role_ok = (r["snap"] is not None and r["snap"]>=0.5)
        thin = (not r["has_py"]) and (not role_ok) and (r["gp"]<2)
        te = team_ev.get(r["posteam"], {})
        rows.append({"player":r["full_name"],"nkey":r["nkey"],"pos":r["bkt"],"team":r["posteam"],
                     "opp":ti["opp"],"game":te.get("game"),"commence":te.get("commence"),
                     "implied_total":round(ti["imp"],2),"td_share":round(r["share"],3),
                     "model_p_cal":round(cal,3),"thin":bool(thin),"snap_share":round(r["snap"],2) if r["snap"] is not None else None})
    board = pl.DataFrame(rows)
    if mkt is not None:
        board = board.join(mkt, on="nkey", how="left")
    else:
        board = board.with_columns([pl.lit(None).alias(c) for c in ("best_price","best_book","mkt_p","n_books")]
                                   + [pl.lit(None).alias("quotes")])
    board = board.with_columns([
        pl.col("mkt_p").alias("mkt_p_consensus"),
        (pl.col("model_p_cal")-pl.col("mkt_p")).alias("edge"),
        # 🎯 focus slice = the ONE thing that replicated 2024+2025 (see nfl_td/GAMEPLAN): WR/TE
        # established-role deep-longshots (<7% implied) in season H1 hit ~11-14% vs ~5% priced
        # (+6-8pp). RB/QB longshots are priced right -> excluded. Filter to these, shop best price.
        pl.when(pl.col("mkt_p").is_null()).then(pl.lit("no price"))
          .when((~pl.col("thin"))&(pl.col("pos")=="WR/TE")&(pl.col("mkt_p")<0.07)).then(pl.lit("H1-longshot-watch"))
          .otherwise(pl.lit("")).alias("flag")]).sort("edge", descending=True, nulls_last=True)
    # weather: one lookup per unique game (home stadium + kickoff), attached to rows as context.
    wxc = {}
    for g, c in {(r["game"], r["commence"]) for r in board.iter_rows(named=True) if r["game"] and r["commence"]}:
        wxc[(g, c)] = wx_for(g.split("@")[1], c)
    board = board.with_columns(
        pl.struct(["game","commence"]).map_elements(
            lambda s: (wxc.get((s["game"], s["commence"])) or {}).get("tag"), return_dtype=pl.Utf8).alias("wx_tag"),
        pl.struct(["game","commence"]).map_elements(
            lambda s: (wxc.get((s["game"], s["commence"])) or {}).get("precip_mm"), return_dtype=pl.Float64).alias("wx_precip"),
        pl.struct(["game","commence"]).map_elements(
            lambda s: (wxc.get((s["game"], s["commence"])) or {}).get("wind_mph"), return_dtype=pl.Float64).alias("wx_wind"))
    # Stamp UTC EXPLICITLY. This was dt.datetime.now().isoformat() -- naive, and the runner is
    # UTC, so it emitted "2026-10-04T15:51" with no marker. JS new Date() parses a zoneless
    # datetime as LOCAL, so the app rendered it 4h late (EDT). Always carry the zone.
    meta={"generated":dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%MZ"),"season":SEASON,
          "best_book_rule":"shop DK+FD; Caesars runs rich",
          "note":"role x market implied total, Platt-calibrated. Efficient market -> decision aid, not edge."}
    out_rows = board.to_dicts()
    # quotes -> book_prices, matching the HR board's shape so the app can share one renderer
    for r in out_rows:
        qs = r.pop("quotes", None) or []
        best = r.get("best_price")
        r["book_prices"] = sorted(
            [{"book": q["book"], "price": q["price"], "best": q["price"] == best,
              "bettable": q["book"] in BETTABLE_BOOKS} for q in qs if q.get("price") is not None],
            key=lambda d: -d["price"])
    json.dump({"meta":meta,"rows":out_rows}, open(BOARD,"w"), indent=1)
    # COVERAGE GUARD: every team with a posted total (on the slate) must land >=1 player row.
    # A gap = an abbr join mismatch like LAR/LA silently dropping a whole team. (N<32 is normal:
    # games already kicked off drop from the pre-game odds feed; byes start ~wk5.)
    missing=sorted(set(imp.keys())-set(board["team"].to_list()))
    if missing: print(f"[board] !! WARN slate teams with ZERO player rows (abbr mismatch?): {missing}")
    else: print(f"[board] coverage OK: all {len(imp)} slate teams have >=1 player row")
    priced=board.filter(pl.col("mkt_p").is_not_null()&(~pl.col("thin")))
    print(f"[board] wrote {BOARD}: {board.height} rows, {priced.height} priced trusted")
    return board

# ── forward tracker (both leans) ────────────────────────────────────────────
def recv_current():
    cur=(nfl.load_player_stats([SEASON]).with_columns(pl.col("week").cast(pl.Int64))
         .filter(pl.col("position").is_in(["WR","TE","RB","FB"]))
         .with_columns(pl.col("receptions").fill_null(0).cast(pl.Float64),
                       pl.col("player_display_name").map_elements(norm,return_dtype=pl.Utf8).alias("nkey")))
    py=(nfl.load_player_stats([SEASON-1]).filter(pl.col("week")<=18)
        .with_columns(pl.col("receptions").fill_null(0).cast(pl.Float64),
                      pl.col("player_display_name").map_elements(norm,return_dtype=pl.Utf8).alias("nkey"))
        .group_by("nkey").agg(pl.col("receptions").mean().alias("py_rec")))
    g=cur.group_by("nkey").agg(pl.col("receptions").mean().alias("ytd"),pl.len().alias("g")).join(py,on="nkey",how="left")
    K=4.0
    return g.with_columns(pl.col("ytd").fill_null(pl.col("py_rec")).alias("ytd")).with_columns(
        ((pl.col("ytd")*pl.col("g")+pl.col("py_rec").fill_null(0)*K)/(pl.col("g")+K)).alias("proj")).select(["nkey","proj"])

def pull_recv(events):
    rows=[]
    for e in events:
        d=_get(f"{B}/sports/{S}/events/{e['id']}/odds",
               {"apiKey":KEY,"regions":"us,us2","markets":"player_receptions","oddsFormat":"american","bookmakers":MA_BOOKS})
        if not d: continue
        for bk in d.get("bookmakers",[]):
            for mk in bk.get("markets",[]):
                if mk["key"]!="player_receptions": continue
                for o in mk["outcomes"]:
                    rows.append({"book":bk["key"],"player":o.get("description"),"side":o.get("name"),
                                 "line":o.get("point"),"price":o.get("price"),
                                 "commence":e.get("commence_time"),
                                 "game":f'{e.get("away_team")} @ {e.get("home_team")}'})
        time.sleep(0.25)
    return pl.DataFrame(rows) if rows else pl.DataFrame()

def read_log(): return pl.read_csv(LOG) if os.path.exists(LOG) else None

def _snap_index(seasons):
    """(season, week, nkey) for every player who took an offensive snap -- the difference between
    'did not produce' and 'did not play'. nflverse player_stats only carries players who recorded
    a stat, so a WR who dressed, ran routes and was never targeted has NO row there. Grading used
    to skip those rows forever, which quietly deleted losses from the ATD log (114 of 300 wk4-9
    rows in 2026) and inflated every longshot hit rate. Snap counts let us tell the two apart."""
    try:
        sn=nfl.load_snap_counts(seasons).with_columns(pl.col("week").cast(pl.Int64),
             pl.col("player").map_elements(norm,return_dtype=pl.Utf8).alias("nkey"))
        sn=sn.filter(pl.col("offense_snaps").fill_null(0)>0)
        return set((r["season"],r["week"],r["nkey"])
                   for r in sn.select(["season","week","nkey"]).unique().iter_rows(named=True))
    except Exception as ex:
        print(f"[grade] snap counts unavailable ({ex}) -- falling back to skip-on-missing")
        return None

# Weeks whose logged PRICES are known bad and must never reach the performance numbers. The
# 2026-09-20 run quoted established starters at deep-longshot prices (Jalen Hurts +2500, Bijan
# Robinson +4000, Tee Higgins +3500; implied as low as 0.5%), the <7% flag then selected those
# players, and they scored at starter rates -- the cohort graded 23% hit at 3.2% implied, +1013%
# ROI. Root cause never identified; every run from wk4 on quotes sanely (median +2200, max +6000)
# and price_sanity() below now rejects the pattern at log time. The cohort stays in the CSV as a
# record, excluded from the grade.
CONTAMINATED = {(2026, 3)}

def tracker_grade():
    log=read_log()
    if log is None: return
    if "void" not in log.columns:
        log=log.with_columns(pl.lit(False).alias("void"))
    seasons=log["season"].unique().to_list()
    ps=nfl.load_player_stats(seasons).with_columns(pl.col("week").cast(pl.Int64),
        pl.col("player_display_name").map_elements(norm,return_dtype=pl.Utf8).alias("nkey"),
        (pl.col("rushing_tds").fill_null(0)+pl.col("receiving_tds").fill_null(0)).alias("td"),
        pl.col("receptions").fill_null(0).alias("rec"))
    played=_snap_index(seasons)
    done=set((r["season"],r["week"]) for r in ps.select(["season","week"]).unique().iter_rows(named=True))
    rows=log.to_dicts(); n=v=0
    for r in rows:
        if r["won"] is not None or r.get("void") or (r["season"],r["week"]) not in done: continue
        key=(r["season"],r["week"],norm(r["player"]))
        st=ps.filter((pl.col("season")==r["season"])&(pl.col("week")==r["week"])&(pl.col("nkey")==key[2]))
        if st.height:
            s=st.row(0,named=True); td,rec=s["td"],s["rec"]
        elif played is not None and key in played:
            td,rec=0,0          # dressed, played offensive snaps, recorded nothing: a real result
        elif played is not None:
            r["void"]=True; v+=1; continue   # inactive / DNP -> the book voids the bet, so do we
        else:
            continue            # snap data unavailable; leave it for the next run
        won=(1 if td>=1 else 0) if r["market"]=="ATD_longshot" else (1 if rec<r["line"] else 0)
        r["won"]=won; r["profit"]=win_prof(int(r["price"])) if won else -1.0; n+=1
    out=pl.DataFrame(rows)
    # older logs predate the focus_slice column -> derive it so the grade is always available
    if "focus_slice" not in out.columns:
        out=out.with_columns(pl.struct(["market","position","thin","mkt_p"]).map_elements(
            lambda s: is_focus(s["market"],s["position"],s["thin"],s["mkt_p"]),
            return_dtype=pl.Boolean).alias("focus_slice"))
    out.write_csv(LOG)
    print(f"[grade] settled +{n}, voided +{v} (inactive)")
    graded=out.filter(pl.col("won").is_not_null())
    for sea,wkno in CONTAMINATED:
        graded=graded.filter(~((pl.col("season")==sea)&(pl.col("week")==wkno)))
    perf={"updated":dt.date.today().isoformat(),
          "note":"played-but-no-stat graded as a result; inactive voided; "
                 f"excluded weeks {sorted(CONTAMINATED)} (bad logged prices)",
          "excluded_weeks":sorted(list(w) for w in CONTAMINATED),
          "markets":{},"focus_slice":{},"focus_by_price_band":{},"recv_by_line":{}}
    for r in graded.group_by("market").agg(pl.len().alias("n"),pl.col("won").mean().alias("hit"),
            pl.col("profit").mean().alias("roi")).iter_rows(named=True):
        perf["markets"][r["market"]]={"n":r["n"],"hit":round(r["hit"],4),"roi":round(r["roi"],4)}
        print(f"   {r['market']:<18} n={r['n']:<4} hit={r['hit']:.1%} ROI={r['roi']:+.1%}")
    # THE validated slice, graded on its own (established-role WR/TE ATD longshots <= ~7% implied)
    fs=graded.filter(pl.col("focus_slice")==True)
    if fs.height:
        perf["focus_slice"]={"n":fs.height,"hit":round(fs["won"].mean(),4),"roi":round(fs["profit"].mean(),4),
                             "wins":int(fs["won"].sum()),"units":round(float(fs["profit"].sum()),2)}
        print(f"   >> FOCUS SLICE (WR/TE estab <=7%): n={fs.height} hit={fs['won'].mean():.1%} "
              f"ROI={fs['profit'].mean():+.1%} ({fs['profit'].sum():+.2f}u)")
        # price-band split so the deep +6000..+40000 tail's contribution is explicit, not hidden in the pool
        fb=fs.with_columns(pl.when(pl.col("price")<=2000).then(pl.lit("core <=+2000"))
                             .when(pl.col("price")<=6000).then(pl.lit("mid +2000..6000"))
                             .otherwise(pl.lit("deep >+6000")).alias("band"))
        for r in fb.group_by("band").agg(pl.len().alias("n"),pl.col("won").mean().alias("hit"),
                pl.col("profit").mean().alias("roi")).iter_rows(named=True):
            perf["focus_by_price_band"][r["band"]]={"n":r["n"],"hit":round(r["hit"],4),"roi":round(r["roi"],4)}
            print(f"        {r['band']:<16} n={r['n']:<3} hit={r['hit']:.1%} ROI={r['roi']:+.1%}")
    else:
        print("   >> FOCUS SLICE: nothing settled yet")
    # receptions unders split by LINE: the >=4.5 band is the one that replicated across 2024 H1/H2,
    # 2025 H1/H2 and 2026 live (+5.9pp vs implied, ROI +12.5%, bootstrap 95% CI +6.0%..+19.2%).
    # The <=3.5 lines are efficient, so pooling them dilutes the only live lean we have.
    rv=graded.filter(pl.col("market")=="RECV_under_combo")
    if rv.height:
        rb=rv.with_columns(pl.when(pl.col("line")>=4.5).then(pl.lit("line >=4.5"))
                             .otherwise(pl.lit("line <=3.5")).alias("band"))
        for r in rb.group_by("band").agg(pl.len().alias("n"),pl.col("won").mean().alias("hit"),
                pl.col("mkt_p").mean().alias("impl"),pl.col("profit").mean().alias("roi")).iter_rows(named=True):
            perf["recv_by_line"][r["band"]]={"n":r["n"],"hit":round(r["hit"],4),
                                             "impl":round(r["impl"],4),"roi":round(r["roi"],4)}
            print(f"   RECV {r['band']:<12} n={r['n']:<4} hit={r['hit']:.1%} impl={r['impl']:.1%} ROI={r['roi']:+.1%}")
    json.dump(perf, open(PERF,"w"), indent=2)

SANITY_MIN_SNAP, SANITY_MAX_RATIO = 0.50, 3.5
def price_sanity(player, snap_share, model_p, mkt_p, price):
    """Reject the 2026-wk3 failure mode: an established starter quoted at longshot odds.
    That run priced Jalen Hurts +2500 and Bijan Robinson +4000; the <7% flag selected them and
    they scored at starter rates, booking a fake +1013% ROI for the cohort.

    The tell is NOT the price alone -- a real +2200 longshot and a corrupt Bijan quote sit in the
    same band. It is the CONJUNCTION of a starter's snap share with a model/market ratio that only
    a bad quote produces. The model legitimately over-rates bench players (Charlie Jones, 7% snaps,
    ratio 9x is a known over-concentration, not a bad price), so the snap gate is what keeps those
    bets alive. On the logged season this pair catches 45% of wk3 at 1 false positive in 439 wk4+
    rows -- it does not catch every corrupt row, it catches the signature at near-zero cost.
    Returns None if the row is fine, else the reason to print and skip."""
    if None in (snap_share, model_p, mkt_p) or mkt_p <= 0: return None
    if snap_share >= SANITY_MIN_SNAP and model_p/mkt_p >= SANITY_MAX_RATIO:
        return (f"{player}: snap_share {snap_share:.0%} but priced {price:+d} ({mkt_p:.1%}) "
                f"vs model {model_p:.0%} -- {model_p/mkt_p:.1f}x, reads as a bad quote")
    return None

def log_recv_quotes(od, wk):
    """Append every raw per-book receptions quote. WHY: the cron has only ever stored the
    consensus median and the single best price, which makes cross-book DISPERSION impossible to
    reconstruct after the fact. On 2024+2025 history, tight consensus (bottom half of hi-lo spread
    within a line) on >=4.5 unders ran +5.9pp vs implied / +12.5% ROI while the wide half was flat
    (-1.3pp) -- but the 2026 forward test can only be run on a one-sided proxy without this file,
    so the filter is unconfirmed live. These rows are what settle it. Append-only, deduped on
    (season, week, player, line, side, book, pulled_at)."""
    if od is None or not od.height: return
    stamp=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    q=od.select(["player","side","line","price","book","commence","game"]).with_columns(
        pl.lit(SEASON).alias("season"), pl.lit(wk).alias("week"), pl.lit(stamp).alias("pulled_at"))
    cols=["season","week","player","side","line","price","book","game","commence","pulled_at"]
    q=q.select(cols)
    if os.path.exists(QUOTES):
        old=pl.read_csv(QUOTES)
        q=pl.concat([old,q.cast(old.schema,strict=False)],how="diagonal_relaxed").unique(
            subset=["season","week","player","line","side","book","pulled_at"],keep="first")
    q.write_csv(QUOTES)
    print(f"[quotes] wk{wk}: receptions quote log now {q.height} rows -> {os.path.basename(QUOTES)}")

def tracker_log(board, events, wk):
    picks=[]
    for r in board.filter(pl.col("flag")=="H1-longshot-watch").iter_rows(named=True):
        if r["best_price"] is None: continue
        bad=price_sanity(r["player"], r.get("snap_share"), r.get("model_p_cal"),
                         r["mkt_p_consensus"], int(r["best_price"]))
        if bad: print(f"[log] SKIP bad quote -- {bad}"); continue
        # log position + role signal (snap_share / thin) so the flagged longshots can be filtered to
        # the VALIDATED slice -- established-role WR/TE -- instead of grading all longshots pooled.
        picks.append({"season":SEASON,"week":wk,"market":"ATD_longshot","side":"Yes","player":r["player"],
                      "position":r.get("pos"),"team":r.get("team"),
                      "snap_share":r.get("snap_share"),"thin":r.get("thin"),
                      "focus_slice":is_focus("ATD_longshot",r.get("pos"),r.get("thin"),r["mkt_p_consensus"]),
                      "line":0.5,"price":r["best_price"],"book":r["best_book"],
                      "model_p":r["model_p_cal"],"mkt_p":r["mkt_p_consensus"]})
    od=pull_recv(events)
    log_recv_quotes(od, wk)
    if od.height:
        od=od.with_columns(pl.col("player").map_elements(norm,return_dtype=pl.Utf8).alias("nkey"),
                           pl.col("price").map_elements(a2p,return_dtype=pl.Float64).alias("imp_p"))
        ln=od.group_by("nkey").agg(pl.col("line").median().alias("line"))
        un=(od.filter(pl.col("side")=="Under").join(ln,on="nkey").group_by(["nkey","line"]).agg(
              pl.col("imp_p").median().alias("mkt_p"),pl.col("price").sort_by("imp_p").first().alias("best_price"),
              pl.col("book").sort_by("imp_p").first().alias("best_book"),pl.col("player").first().alias("player"))
            .join(recv_current(),on="nkey",how="inner"))
        pu=poisson.cdf(np.floor(un["line"].to_numpy()),un["proj"].to_numpy())
        un=un.with_columns(pl.Series("model_p",pu)).with_columns((pl.col("model_p")-pl.col("mkt_p")).alias("edge"))
        for r in un.filter((pl.col("line")>=4.5)&(pl.col("edge")>0.03)).iter_rows(named=True):
            picks.append({"season":SEASON,"week":wk,"market":"RECV_under_combo","side":"Under","player":r["player"],
                          "position":None,"team":None,"snap_share":None,"thin":None,"focus_slice":False,
                          "line":r["line"],"price":r["best_price"],"book":r["best_book"],
                          "model_p":round(r["model_p"],3),"mkt_p":round(r["mkt_p"],3)})
    if not picks: print(f"[log] wk{wk}: no picks"); return
    new=pl.DataFrame(picks).with_columns(pl.lit(None,dtype=pl.Int64).alias("won"),
            pl.lit(None,dtype=pl.Float64).alias("profit"),pl.lit(dt.date.today().isoformat()).alias("logged"))
    old=read_log()
    if old is not None:
        new=new.join(old.select(["season","week","market","player"]).unique(),on=["season","week","market","player"],how="anti")
        out=pl.concat([old,new],how="diagonal_relaxed")
    else: out=new
    out.write_csv(LOG); print(f"[log] wk{wk}: +{new.height} picks -> {LOG}")

def main():
    if not KEY: print("no ODDS_API_KEY -- board will be role-only / unpriced")
    # nflverse disagrees with itself: load_teams() calls the Rams "LAR" but the priors/pbp feed
    # (posteam) codes them "LA" -> imp.get("LA") missed and silently dropped EVERY Rams player.
    # Canonicalize to the priors spelling. Chargers safe (both=LAC). Same class as accent-drops.
    TEAM_ABBR_FIX={"LAR":"LA"}
    tmap={r["team_name"]:TEAM_ABBR_FIX.get(r["team_abbr"],r["team_abbr"])
          for r in nfl.load_teams().select(["team_name","team_abbr"]).to_dicts()}
    events=slate_events()
    print(f"[cron] season {SEASON}, {len(events)} slate events")
    wk=current_week()
    tracker_grade()                       # settle last week first
    board=build_board(events, tmap)
    try: tracker_log(board, events, wk)   # fail-open: board is the priority artifact
    except Exception as ex: print(f"[log] skipped: {ex}")

if __name__=="__main__":
    main()
