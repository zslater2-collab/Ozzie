"""
NHL Anytime Goal-Scorer board -- cloud cron (GitHub Actions, inside the Ozzie repo).

Self-contained: no dependency on the standalone nhl_goals research project. Pulls the free NHL
stats REST API (point-in-time skater rates) + live anytime-goal odds (The Odds API), and writes
  nhl_board_latest.json    (the app's /api/nhl_board reads this)

MODEL
  lambda = role_share (point-in-time data) x team_exp_goals (from the market)
  P(anytime goal) = 1 - exp(-lambda)
  role_share = exp_goals / sum over the team's projected top-18 dressed skaters
  exp_goals  = g60_ev * toi_ev/3600 + g60_pp * toi_pp/3600
Role from data, magnitude from the line.

LEAK DISCIPLINE (Ozzie Rule #1): season-to-date aggregates are requested with an explicit
gameDate <= YESTERDAY window, so nothing from today's games can enter a feature for today's
games. That is the whole reason we do not call the plain season-summary endpoint, which would
silently include tonight's results on a re-run.

RESEARCH BASIS (nhl_goals/GAMEPLAN.md) -- this is a DECISION/SHOPPING AID, not an edge finder:
  * market is efficient: every price band lands within 0.4-3.6pp of implied, all negative
  * an 823-cell intersection search produced one candidate (PP defensemen) that FLIPPED sign
    out-of-sample (+1.49pp in 2025-26 -> -2.42pp in 2024-25). No selection edge is shipped.
  * the ONE durable effect is LINE SHOPPING: best-of-4 books -7.2% vs worst-of-4 -17.5%
    (+10.3pp). DK best on 45.8% of quotes, FD 43.4%, BetMGM 10.7%, Caesars 0.2% (rich, avoid).
  * model_p was verified already calibrated (pred .1518 vs actual .1548); the Platt constants
    below are a near-identity refit kept for consistency with calibrate_model.py.
"""
import os, sys, json, math, time, unicodedata, datetime as dt
from collections import defaultdict

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nhl_toi_store

REPO  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BOARD = os.path.join(REPO, "nhl_board_latest.json")
# Shots-on-goal LINE CAPTURE -- a separate artifact, deliberately not folded into the board
# payload (the board is served to the browser on every page load; ~1k SOG quotes would bloat it
# for no UI benefit). Committed by the same workflow, so git history gives the price panel the
# same way it did for the HR board.
SOG   = os.path.join(REPO, "nhl_sog_latest.json")
PTS   = os.path.join(REPO, "nhl_points_latest.json")

KEY = os.environ.get("ODDS_API_KEY", "")
OB, SPORT = "https://api.the-odds-api.com/v4", "icehockey_nhl"
MA_BOOKS = "draftkings,fanduel,betmgm,williamhill_us,fanatics,espnbet,ballybet"
REGIONS = "us,us2"
SOFT_BOOKS = {"draftkings", "fanduel"}      # the validated price leaders
# Books Zach can actually bet (MA-legal). Others are priced for reference//shopping context only.
BETTABLE_BOOKS = {"draftkings", "fanduel", "betmgm", "williamhill_us",
                  "espnbet", "fanatics", "ballybet"}

PRIOR_H = {"ev": 5.0, "pp": 1.2}            # Gamma-Poisson prior strength, in TOI hours
TOI_K   = 6.0                               # TOI shrinkage, in games
DRESSED = 18
MIN_GP  = 3
CAL_A, CAL_B = -0.0852, 0.9292              # near-identity; model verified already calibrated
LG = {"ev": 0.55, "pp": 1.6}                # league goals/60 fallbacks
LG_TOI = {"ev": 850.0, "pp": 79.0}          # league TOI/game fallbacks (seconds)

# ── 1+ POINTS model ─────────────────────────────────────────────────────────────────────────
# Same split as the goal model -- role from point-in-time data, magnitude from the market -- but
# on POINTS, because that is the market actually being bet. A defenseman's point is mostly "my
# team scored while I was out there", which is PP time, not his own shooting; ranking D by goal
# expectation therefore spends its resolution on the ~25% of the outcome that is his own goal.
#   lambda_pt = point_share x (team implied_total x points-per-goal)
#   point_share = exp_points / sum(team's top-18 by exp_points)
# Constants MEASURED over the 2025-26 and 2026-27 league totals, not assumed (both seasons agree
# to <3%): points/goal 2.680 and 2.691; points/60 ev 1.533/1.495, pp 4.554/4.744.
LG_P = {"ev": 1.51, "pp": 4.65}             # league POINTS/60 fallbacks
PTS_PER_GOAL = 2.685                        # point-credits generated per goal (goal + assists)
# Position lambda multipliers, fitted on 2026-10-01..10-17 and tested on 10-18..11-02:
# forwards k=1.207 -> OOS error +0.71pp (the top-18 share denominator understates how much a
# forward's points concentrate on his own line); defensemen k=0.935 -> OOS +3.51pp, and a
# full-sample fit lands at 1.004, so D is left UNSCALED -- the half-to-half move (.267 -> .296)
# is league scoring drifting, not a calibration defect. Validated leak-free: for every game date
# the skater state is requested with gameDate <= D-1.
PT_K = {"D": 1.00, "F": 1.22}

TEAM_ABBR = {
 "Anaheim Ducks": "ANA", "Boston Bruins": "BOS", "Buffalo Sabres": "BUF",
 "Calgary Flames": "CGY", "Carolina Hurricanes": "CAR", "Chicago Blackhawks": "CHI",
 "Colorado Avalanche": "COL", "Columbus Blue Jackets": "CBJ", "Dallas Stars": "DAL",
 "Detroit Red Wings": "DET", "Edmonton Oilers": "EDM", "Florida Panthers": "FLA",
 "Los Angeles Kings": "LAK", "Minnesota Wild": "MIN", "Montreal Canadiens": "MTL",
 "Montréal Canadiens": "MTL", "Nashville Predators": "NSH", "New Jersey Devils": "NJD",
 "New York Islanders": "NYI", "New York Rangers": "NYR", "Ottawa Senators": "OTT",
 "Philadelphia Flyers": "PHI", "Pittsburgh Penguins": "PIT", "San Jose Sharks": "SJS",
 "Seattle Kraken": "SEA", "St Louis Blues": "STL", "St. Louis Blues": "STL",
 "Tampa Bay Lightning": "TBL", "Toronto Maple Leafs": "TOR", "Utah Mammoth": "UTA",
 "Utah Hockey Club": "UTA", "Vancouver Canucks": "VAN", "Vegas Golden Knights": "VGK",
 "Washington Capitals": "WSH", "Winnipeg Jets": "WPG",
}


# -- helpers -----------------------------------------------------------------
def norm(s):
    """Accent/punct-insensitive key. The NHL is full of accents (Pettersson, Necas, Stutzle)
    and an unnormalized join silently drops them -- the Ozzie accent landmine."""
    if s is None:
        return ""
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    s = s.lower().replace(".", "").replace("-", " ").replace("’", "")
    s = s.replace("'", "")
    return " ".join(p for p in s.split() if p not in ("jr", "sr", "ii", "iii", "iv"))


def a2p(a):
    if a is None:
        return None
    a = float(a)
    return (-a) / (-a + 100.0) if a < 0 else 100.0 / (a + 100.0)


def calibrate(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return 1 / (1 + math.exp(-(CAL_A + CAL_B * math.log(p / (1 - p)))))


def season_id(today=None):
    d = today or dt.date.today()
    y = d.year if d.month >= 8 else d.year - 1
    return "%d%d" % (y, y + 1)


class UpstreamUnavailable(RuntimeError):
    """The NHL stats REST API refused a well-formed query -- not a transient blip, not our bug.

    Dec 17 2026: /stats/rest/en/{skater,goalie,team}/<report> began returning
    400 {"message":"Unsupported request (SEASON)"} for the seasonId filter. It is upstream:
      * it fails for EVERY season, settled historical ones included -- those cannot have changed;
      * an unknown field name answers (UNSUPPORTED) while seasonId answers (SEASON), so the API
        still recognises the field and is simply refusing to serve it;
      * it is circular -- gameTypeId alone answers MISSING_RANGE, then it rejects both seasonId
        and gameDate, the only two range fields its own /config advertises.
    /season, /config and /shiftcharts on the same host, and all of api-web.nhle.com, stay 200.
    Raised so main() can keep the last-good board instead of dying with a traceback."""


def skater_state(season, upto, repo=None):
    """Cumulative-through-`upto` per-skater totals, read from the point-in-time TOI store.

    Was two stats-REST reports (summary + timeonice) until 2026-12-17, when that endpoint family
    began refusing the seasonId filter outright (400 "Unsupported request (SEASON)", upstream --
    it fails for settled historical seasons too). The store rebuilds the same quantities from the
    NHL Event Summary report plus play-by-play; see scripts/nhl_toi_store.py.

    The leak guarantee is unchanged, only relocated: the store ingests a game solely when its
    gameDate is <= `upto`, which main() sets to YESTERDAY, so nothing from tonight can reach a
    feature for tonight. `upto` stays in the signature because it IS the point-in-time boundary.
    """
    path = nhl_toi_store.store_path(repo or REPO, season)
    st = nhl_toi_store.load(path)
    through = st.get("through")
    if through and through > upto:
        # Never serve a store built past the boundary this call asked for -- that would be exactly
        # the leak the old cayenne window existed to prevent.
        raise UpstreamUnavailable(
            "TOI store for %s is built through %s, past the requested %s" % (season, through, upto))
    out = {}
    for pid, p in st["players"].items():
        out[pid] = {
            "pid": pid, "name": p.get("name"), "pos": p.get("pos"),
            "teams": p.get("team") or "", "gp": p.get("gp") or 0,
            "g_ev": p.get("g_ev") or 0, "g_pp": p.get("g_pp") or 0,
            "p_ev": p.get("p_ev") or 0, "p_pp": p.get("p_pp") or 0,
            "toi_ev": p.get("ev") or 0, "toi_pp": p.get("pp") or 0,
        }
    return out


def rosters(season):
    """playerId -> CURRENT team, from the free per-team roster endpoint.

    Necessary, not cosmetic: at season start every skater's only stats row is last season's, so
    teamAbbrevs would assign every offseason-traded player to his OLD club -- wrong opponent and
    wrong team total, silently. In-season it also fixes trades faster than the stats feed."""
    out = {}
    for ab in sorted(set(TEAM_ABBR.values())):
        try:
            js = requests.get("https://api-web.nhle.com/v1/roster/%s/%s" % (ab, season),
                              timeout=25).json()
        except Exception:
            continue
        for grp in ("forwards", "defensemen"):
            for p in js.get(grp, []):
                if p.get("id"):
                    out[p["id"]] = ab
        time.sleep(0.05)
    return out


def rates(cur, anchor, team_of):
    """Gamma-Poisson shrunk goal rates + shrunk projected TOI -> expected goals.

    Universe is cur UNION anchor: a skater with no games yet this season still belongs on the
    board, carried entirely by his shrunk prior-season rate (weight_this_season = gp/(gp+K) = 0).
    Iterating only over `cur` emptied the whole board before opening night."""
    out = {}
    blank = {"gp": 0, "g_ev": 0, "g_pp": 0, "p_ev": 0, "p_pp": 0, "toi_ev": 0, "toi_pp": 0}
    for pid in set(cur) | set(anchor):
        c = cur.get(pid)
        if c is None:
            a0 = anchor[pid]
            c = dict(blank, pid=pid, name=a0["name"], pos=a0["pos"], teams=a0["teams"])
        a = anchor.get(pid)
        # Goals and POINTS run through identical machinery; only the league fallback differs.
        # The shrunk TOI is shared (it is a property of the skater, not of the rate), so it is
        # taken from the goal pass and reused rather than refitted.
        eg, ep, toi_out = {}, {}, {}
        for kind, LGK in (("g", LG), ("p", LG_P)):
            for s in ("ev", "pp"):
                b = PRIOR_H[s] * 3600.0
                if a and a["gp"] >= 10 and a["toi_" + s] > 0:
                    anch = ((a["%s_%s" % (kind, s)] + LGK[s] * b / 3600.0)
                            / ((a["toi_" + s] + b) / 3600.0))
                    anch_toi = a["toi_" + s] / a["gp"]
                else:
                    anch, anch_toi = LGK[s], LG_TOI[s]
                r60 = ((c["%s_%s" % (kind, s)] + anch * b / 3600.0)
                       / ((c["toi_" + s] + b) / 3600.0))
                w = c["gp"] / float(c["gp"] + TOI_K)
                trail = (c["toi_" + s] / c["gp"]) if c["gp"] else anch_toi
                toi = w * trail + (1 - w) * anch_toi
                (eg if kind == "g" else ep)[s] = r60 * toi / 3600.0
                toi_out[s] = toi
        team = team_of.get(pid) or (c["teams"].split(",")[-1].strip()
                                    if c["teams"] else None)
        out[pid] = dict(c, exp_goals=eg["ev"] + eg["pp"], exp_points=ep["ev"] + ep["pp"],
                        pp_min=round(toi_out["pp"] / 60, 1), team=team)
    return out


# -- odds --------------------------------------------------------------------
def _odds(url, params):
    try:
        r = requests.get(url, params=params, timeout=30)
    except Exception:
        return None
    if r.status_code != 200:
        print("  ! odds %s %s" % (r.status_code, r.text[:140]))
        return None
    _odds.rem = r.headers.get("x-requests-remaining", getattr(_odds, "rem", "?"))
    return r.json()


_odds.rem = "?"


def devig2(pa, pb):
    if pa is None or pb is None or (pa + pb) <= 0:
        return None
    return pa / (pa + pb)


def poisson_mean_from_over(line, p_over):
    k = int(math.floor(line))

    def f(mu):
        c = math.exp(-mu)
        s = c
        for i in range(1, k + 1):
            c *= mu / i
            s += c
        return 1.0 - s

    lo, hi = 1.0, 6.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if f(mid) < p_over:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _pwin(ma, mb, n=15):
    def pmf(mu):
        c = math.exp(-mu)
        o = [c]
        for i in range(1, n + 1):
            c *= mu / i
            o.append(c)
        return o

    pa, pb = pmf(ma), pmf(mb)
    w = t = 0.0
    for i, ai in enumerate(pa):
        for j, bj in enumerate(pb):
            if i > j:
                w += ai * bj
            elif i == j:
                t += ai * bj
    return w + 0.5 * t


def split_total(total, p_home):
    lo, hi = -3.0, 3.0
    for _ in range(40):
        m = (lo + hi) / 2
        if _pwin((total + m) / 2, (total - m) / 2) < p_home:
            lo = m
        else:
            hi = m
    m = (lo + hi) / 2
    return (total + m) / 2, (total - m) / 2


def _apiweb(path, tries=4):
    """GET api-web JSON, or None. Free -- no Odds API credits. Light backoff: api-web answers 429
    when a board run overlaps a TOI-store top-up, and these colour columns are not worth failing
    a board over."""
    delay = 2.0
    for _ in range(tries):
        try:
            r = requests.get("https://api-web.nhle.com/v1/" + path, timeout=30)
            if r.status_code == 200:
                return r.json()
            if r.status_code == 429:
                time.sleep(max(delay, 30))      # global throttle -- see nhl_points_track._apiweb
                delay = min(delay * 2, 120)
                continue
        except Exception as e:
            print("  ! apiweb %s: %s" % (path, str(e)[:60]))
        time.sleep(delay)
        delay = min(delay * 2, 20)
    return None


def _ikey(name):
    """first-initial + surname. The NHL's pre-game feed abbreviates ("J. Saros") while the stats
    REST summary spells names out ("Juuse Saros"), so a full-name join silently matches nothing."""
    t = norm(name).split()
    return "%s %s" % (t[0][0], t[-1]) if len(t) >= 2 else " ".join(t)


def context_layer(prev_season):
    """COLOUR COLUMNS, not model inputs. Free NHL-API context so a pick can be eyeballed the way
    the MLB hitters table uses HitHR / PitHR / Park / Wx:
      * the likely opposing goalie and his PRIOR-season save% (this season's is 2-game noise)
      * the opponent's penalty rate = how often this skater's team should get a power play

    Deliberately NOT fed into model_p. Tested 2026-10-06: the posted team total already prices the
    goalie (corr -0.317 with opposing save%) and leaves no residual (clustered t -0.32), and
    penalty VOLUME was previously found real but too small to clear the vig. Both are genuine
    decision context; neither is an edge, and wiring them into the model would be overfitting to
    information the market already holds.

    Returns {team_abbrev: {...}} describing what that team FACES.
    """
    # Both of these used to come from stats-REST reports (goalie/summary, team/penalties), which
    # have refused every query since 2026-12-17. api-web club-stats carries the same prior-season
    # material and is healthy. Still PRIOR season, so still nothing about tonight.
    #
    # One substitution to be aware of: the penalty column was penaltiesTakenPer60 and is now team
    # PIM per game, which club-stats can actually produce. It feeds `env` only as a z-score
    # (see the _pn block below), so the change of units is washed out; it stays monotone in
    # "this opponent takes penalties", which is the only thing the column ever claimed.
    sv, pen = {}, {}
    for ab in sorted(set(TEAM_ABBR.values())):
        js = _apiweb("club-stats/%s/%s/2" % (ab, prev_season))
        if not js:
            continue
        for g in js.get("goalies", []):
            nm = "%s %s" % ((g.get("firstName") or {}).get("default", ""),
                            (g.get("lastName") or {}).get("default", ""))
            # club-stats posts savePctg as null for EVERY goalie (checked both seasons), so it is
            # computed from the shot counts it does post. Reading savePctg directly is what left
            # this column empty on the first run after the migration ("0 prior-season goalies").
            sa, ga = g.get("shotsAgainst") or 0, g.get("goalsAgainst")
            if (g.get("gamesPlayed") or 0) >= 10 and sa > 0 and ga is not None:
                sv[_ikey(nm)] = round(1.0 - float(ga) / float(sa), 4)
        sk = js.get("skaters", [])
        gp = max((x.get("gamesPlayed") or 0) for x in sk) if sk else 0
        if gp:
            pen[ab] = round(sum(x.get("penaltyMinutes") or 0 for x in sk) / float(gp), 2)
        time.sleep(0.05)
    print("[cron] context: %d prior-season goalies, %d team penalty rates" % (len(sv), len(pen)))

    out = {}
    # EASTERN today, not the runner's UTC today. The scheduled runs all land 10:23-23:23Z so the
    # two agree, but a board_kick self-heal can fire any time -- and at 01:00Z (8pm ET, mid-slate)
    # the UTC date is already tomorrow, which would fetch tomorrow + the day after and drop the
    # colour columns for the games actually being played. Keys here must match _etdate().
    today = dt.date.fromisoformat(_etdate(
        dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")))
    for day in (today, today + dt.timedelta(days=1)):
        try:
            r = requests.get("https://api-web.nhle.com/v1/score/%s" % day.isoformat(), timeout=30)
            games = (r.json() or {}).get("games", []) if r.status_code == 200 else []
        except Exception:
            games = []
        for g in games:
            if g.get("gameType") != 2:
                continue
            try:
                L = requests.get("https://api-web.nhle.com/v1/gamecenter/%s/landing" % g["id"],
                                 timeout=30).json()
                gc = ((L or {}).get("matchup") or {}).get("goalieComparison") or {}
            except Exception:
                gc = {}
            for side, other in (("awayTeam", "homeTeam"), ("homeTeam", "awayTeam")):
                facing = (g.get(other) or {}).get("abbrev")      # the team that FACES this goalie
                if not facing:
                    continue
                ldrs = ((gc.get(side) or {}).get("leaders") or [])
                nm = None
                if ldrs:
                    n = ldrs[0].get("name")
                    nm = n.get("default") if isinstance(n, dict) else n
                # `facing` is the team on the OTHER side, so its power-play opportunity comes
                # from THIS side's penalty rate -- i.e. `side`, not `other`.
                # (date, team), not team: this loop walks today AND tomorrow, so a team on a
                # back-to-back would otherwise get tomorrow's goalie colour on tonight's row.
                out[(day.isoformat(), facing)] = {
                    "opp_goalie": nm,
                    "opp_goalie_sv": sv.get(_ikey(nm)) if nm else None,
                    "opp_pen60": pen.get((g.get(side) or {}).get("abbrev"))}
    print("[cron] context: %d team-games with opposing-goalie/penalty colour" % len(out))
    return out


def _etdate(commence):
    """UTC commence string -> the game's EASTERN calendar date ('2026-11-02').

    This is the key the app's date filter and the NHL score endpoint both use: a 2026-11-03T02:10Z
    puck drop is a Nov 2 9:10pm ET game, not a Nov 3 game. Uses the tz database when present and
    falls back to a flat EST offset, which is safe for DATE bucketing specifically -- EST and EDT
    only disagree about the date for starts in the 04:00-05:00Z hour (11pm-midnight ET), and the
    NHL schedules none.
    """
    try:
        c = dt.datetime.fromisoformat(commence.replace("Z", "+00:00"))
    except Exception:
        return None
    try:
        from zoneinfo import ZoneInfo
        return c.astimezone(ZoneInfo("America/New_York")).date().isoformat()
    except Exception:
        return (c.astimezone(dt.timezone(dt.timedelta(hours=-5)))).date().isoformat()


def slate(hours=30):
    """Events starting between NOW and now+`hours`.

    The lower bound is not cosmetic. Without it an in-progress game stayed in the window and its
    LIVE team total was consumed as though it were a pregame number: on 2026-11-03T02:02Z a build
    picked up DET@FLA (started 00:08Z) at a 5.63 implied total and published Arvidsson at
    model_p 0.532 against a +850 price. Across the first five weeks 7,129 of 64,241 snapshot-rows
    were priced after their own puck drop. Nobody can bet a started game, the app hides them
    anyway, and letting them through would log live prices as pregame in the tracker.
    """
    js = _odds(OB + "/sports/" + SPORT + "/events", {"apiKey": KEY}) or []
    now = dt.datetime.now(dt.timezone.utc)
    cut = now + dt.timedelta(hours=hours)
    out, started = [], 0
    for e in js:
        c = dt.datetime.fromisoformat(e["commence_time"].replace("Z", "+00:00"))
        if c <= now:
            started += 1
            continue
        if c <= cut:
            out.append(e)
    if started:
        print("[cron] skipped %d event(s) already under way" % started)
    return out


def _med(v):
    v = sorted(x for x in v if x is not None)
    if not v:
        return None
    n = len(v)
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2


def game_lines(ev):
    """-> {abbr: {implied, opp, commence, src}} using POSTED team totals where available."""
    d = _odds(OB + "/sports/" + SPORT + "/events/" + ev["id"] + "/odds",
              {"apiKey": KEY, "regions": REGIONS, "markets": "totals,h2h,team_totals",
               "oddsFormat": "american", "bookmakers": MA_BOOKS})
    if not d:
        return {}
    home, away = ev["home_team"], ev["away_team"]
    tt = {home: [], away: []}
    derived = {home: [], away: []}
    for b in d.get("bookmakers", []):
        m = dict((x["key"], x) for x in b.get("markets", []))
        if "team_totals" in m:
            by = {}
            for o in m["team_totals"]["outcomes"]:
                by.setdefault(o.get("description"), {})[o["name"]] = o
            for team, sides in by.items():
                if "Over" in sides and "Under" in sides and team in tt:
                    fair = devig2(a2p(sides["Over"]["price"]), a2p(sides["Under"]["price"]))
                    if fair:
                        tt[team].append(poisson_mean_from_over(sides["Over"]["point"], fair))
        total = h_ml = a_ml = None
        if "totals" in m:
            for o in m["totals"]["outcomes"]:
                if o["name"] == "Over":
                    total = o["point"]
        if "h2h" in m:
            for o in m["h2h"]["outcomes"]:
                if o["name"] == home:
                    h_ml = o["price"]
                elif o["name"] == away:
                    a_ml = o["price"]
        if total and h_ml and a_ml:
            ph = devig2(a2p(h_ml), a2p(a_ml))
            if ph:
                h, a = split_total(total, ph)
                derived[home].append(h)
                derived[away].append(a)

    out = {}
    for team, opp in ((home, away), (away, home)):
        val, src = _med(tt[team]), "posted"
        if val is None:
            val, src = _med(derived[team]), "derived"
        ab = TEAM_ABBR.get(team)
        if ab and val:
            out[ab] = {"implied": val, "opp": TEAM_ABBR.get(opp), "src": src,
                       "commence": ev["commence_time"],
                       "game": "%s@%s" % (TEAM_ABBR.get(away), TEAM_ABBR.get(home))}
    return out


# Anytime goal is posted under TWO market keys and the books split across them, so pulling one
# silently drops whole books -- the same failure that hid DraftKings/FanDuel/BetMGM/Fanatics from
# the MLB board for a season (batter_home_runs vs _alternate, commit eb748e8).
#   player_goal_scorer_anytime  -> ballybet, betmgm, draftkings, fanatics, fanduel, williamhill_us
#   player_goals Over 0.5       -> espnbet (theScore), fanduel
# "1+ goals" and "anytime goal" are the same bet, so theScore's price belongs on this board and was
# absent from it entirely until 2026-11-04. FanDuel quotes both, hence the per-book de-dupe below.
GOAL_MARKETS = "player_goal_scorer_anytime,player_goals"


def props(ev):
    d = _odds(OB + "/sports/" + SPORT + "/events/" + ev["id"] + "/odds",
              {"apiKey": KEY, "regions": REGIONS,
               "markets": GOAL_MARKETS,
               "oddsFormat": "american", "bookmakers": MA_BOOKS})
    out = {}
    if not d:
        return out
    # {norm_player: {"player": display, "best": {book: price}}} -- keyed by book so a book quoting
    # the same bet under both keys contributes once, at the better price.
    acc = {}
    for b in d.get("bookmakers", []):
        for mk in b.get("markets", []):
            key = mk["key"]
            if key not in ("player_goal_scorer_anytime", "player_goals"):
                continue
            for o in mk.get("outcomes", []):
                nm = str(o.get("name") or "")
                if key == "player_goal_scorer_anytime":
                    if nm != "Yes":
                        continue
                else:
                    # only the 0.5 OVER rung of player_goals is "1+ goals"; 1.5/2.5 are a
                    # different bet and must never be mixed in
                    if nm.lower() != "over" or o.get("point") is None:
                        continue
                    if abs(float(o["point"]) - 0.5) > 1e-9:
                        continue
                if o.get("price") is None or o.get("description") is None:
                    continue
                k = norm(o["description"])
                e = acc.setdefault(k, {"player": o["description"], "best": {}})
                cur = e["best"].get(b["key"])
                if cur is None or o["price"] > cur:
                    e["best"][b["key"]] = o["price"]
    for k, e in acc.items():
        out[k] = {"player": e["player"],
                  "q": [(px, bk) for bk, px in e["best"].items()]}
    return out


# Shots on goal is a TWO-WAY market: measured median vig 6.51%, against 17-29% on first-scorer
# and 5-8% on anytime-goal. It also sits on an outcome our role signal predicts far better than
# goals (model_p vs SOG r=0.412 / pp_min r=0.370, against 0.246 / 0.202 for goals), because
# goals = shots x shooting% and game-level shooting% is mostly noise.
# We have ZERO history of these lines, so nothing can be backtested until a record exists --
# that is the only purpose of this capture. No model, no flag, no claim: just the prices.
# Cost: ~1 credit per event-market-region, so 2 markets x 2 regions = ~4/event (~52 a run on a
# 13-game slate). Set NHL_SOG=0 to switch the capture off if that ever matters.
SOG_MARKETS = "player_shots_on_goal,player_shots_on_goal_alternate"


# ── 1+ POINTS capture ────────────────────────────────────────────────────────
# WHY: Zach bets boosted parlays of "Over 0.5 points", and we had no coverage of that market at
# all. Measured 2026-10-16: two-way overround 6.95% median (BetMGM 7.11% = 3.56% per side).
# The number that matters: a boosted parlay is +EV iff (1+boost) > (1+vig)^legs, so at a 15%
# boost the break-even per-leg vig is 2.83% at 5 legs vs 4.77% at 3 -- i.e. LEG COUNT is the
# lever, and that is only checkable with a price history. We have none, so this starts one.
#
# REGION, re-measured 2026-11-04: this used to be "us" alone, on the 2026-10-16 finding that all
# seven books quoting the 0.5 line were in "us" so us2 "would be pure cost". That premise expired
# -- book coverage drifts. Probing four events now, us2 adds FIVE books quoting the 0.5 line, two
# of them MA-legal: espnbet (81 quotes) and ballybet (103), plus courtside/fliff/hardrockbet for
# shop context. That takes the market Zach actually bets from 5 bettable books to 7, and line
# shopping is the one validated effect on this board, so the region is worth its cost here.
# ⚠ Do not treat this as settled either: re-probe both regions every few months rather than
# assuming a book list, which is exactly how espnbet stayed invisible for three weeks.
# Cost: 2 markets x 2 regions x ~13 events = ~52 credits/run, ~310/day at the 6x cadence, against
# a measured total burn of ~1,100/day. Set NHL_PTS=0 to switch the capture off.
PTS_MARKETS = "player_points,player_points_alternate"
PTS_REGIONS = REGIONS            # us,us2 -- see the note above before narrowing this again


def points_props(ev):
    """Long-form 1+ points quotes for one event (all books; dispersion is part of the study)."""
    if os.environ.get("NHL_PTS", "1") != "1":
        return []
    d = _odds(OB + "/sports/" + SPORT + "/events/" + ev["id"] + "/odds",
              {"apiKey": KEY, "regions": PTS_REGIONS, "markets": PTS_MARKETS,
               "oddsFormat": "american"})
    if not d:
        return []
    game = "%s@%s" % (TEAM_ABBR.get(d.get("away_team"), d.get("away_team")),
                      TEAM_ABBR.get(d.get("home_team"), d.get("home_team")))
    out = []
    for b in d.get("bookmakers", []):
        for mk in b.get("markets", []):
            if not mk["key"].startswith("player_points"):
                continue
            for o in mk.get("outcomes", []):
                if o.get("description") is None or o.get("point") is None:
                    continue
                out.append({"game": game, "commence": ev.get("commence_time"),
                            "book": b["key"], "market": mk["key"],
                            "player": o.get("description"), "pn": norm(o.get("description")),
                            "line": o.get("point"), "side": str(o.get("name", "")).lower(),
                            "price": o.get("price"),
                            "bettable": b["key"] in BETTABLE_BOOKS})
    return out


def sog_props(ev):
    """Long-form SOG quotes for one event. All books, not just MA-legal: dispersion across books
    is part of what we want to study, and cost is per market-region, not per book."""
    if os.environ.get("NHL_SOG", "1") != "1":
        return []
    d = _odds(OB + "/sports/" + SPORT + "/events/" + ev["id"] + "/odds",
              {"apiKey": KEY, "regions": REGIONS, "markets": SOG_MARKETS,
               "oddsFormat": "american"})
    if not d:
        return []
    game = "%s@%s" % (TEAM_ABBR.get(d.get("away_team"), d.get("away_team")),
                      TEAM_ABBR.get(d.get("home_team"), d.get("home_team")))
    out = []
    for b in d.get("bookmakers", []):
        for mk in b.get("markets", []):
            if not mk["key"].startswith("player_shots_on_goal"):
                continue
            for o in mk.get("outcomes", []):
                if o.get("description") is None or o.get("point") is None:
                    continue
                out.append({"game": game, "commence": ev.get("commence_time"),
                            "book": b["key"], "market": mk["key"],
                            "player": o.get("description"), "pn": norm(o.get("description")),
                            "line": o.get("point"), "side": str(o.get("name", "")).lower(),
                            "price": o.get("price"),
                            "bettable": b["key"] in BETTABLE_BOOKS})
    return out


# -- build -------------------------------------------------------------------
def _upstream_outage(err):
    """Fail soft: keep the last-good board instead of exiting non-zero.

    Every board page view self-heals a stale artifact (app._kick_async -> board_kick), so a hard
    exit here turns ONE upstream outage into a doomed workflow run every BOARD_KICK_COOLDOWN_S,
    indefinitely. Nothing is hidden by exiting 0: the board still carries the last numbers we
    legitimately computed, the stamp below says why it stopped, and the watchdog keeps reporting
    it stale in board_health.json (escalate=true once it has been stale 8 checks running).

    Recovery needs no deploy -- the first scheduled run after the API serves seasonId again
    rebuilds meta from scratch, which drops the stamp."""
    print("[cron] UPSTREAM DOWN -- %s" % err)
    print("[cron] keeping last-good %s and exiting 0 (no workflow failure)."
          % os.path.basename(BOARD))
    print("[cron] nothing to fix on our side; resumes by itself when the NHL API recovers.")
    try:
        with open(BOARD) as f:
            payload = json.load(f)
    except Exception as ex:
        print("[cron] could not stamp the board (%s) -- leaving it exactly as-is." % ex)
        return
    meta = payload.get("meta") or {}
    note = str(err)[:200]
    if meta.get("upstream_outage") == note:
        print("[cron] board already stamped with this outage -- writing nothing.")
        return                              # idempotent: the workflow then commits no churn
    meta["upstream_outage"] = note
    meta.setdefault("upstream_outage_since",
                    dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%MZ"))
    payload["meta"] = meta
    with open(BOARD, "w") as f:
        json.dump(payload, f, indent=1)
    print("[cron] stamped meta.upstream_outage on the last-good board.")


def main():
    if not KEY:
        print("no ODDS_API_KEY -- cannot price the board")
        sys.exit(0)
    today = dt.date.today()
    yday = (today - dt.timedelta(days=1)).isoformat()
    sid = season_id(today)
    prev = "%d%d" % (int(sid[:4]) - 1, int(sid[4:]) - 1)
    print("[cron] season %s (anchor %s); features through %s" % (sid, prev, yday))

    # Top up the point-in-time TOI store with any game finished since the last run, then read it.
    # Incremental: a normal day adds ~10 games, so this is a handful of requests, not a rebuild.
    anchor_upto = "%d-08-01" % int(sid[:4])
    try:
        nhl_toi_store.update(sid, yday, nhl_toi_store.store_path(REPO, sid))
        cur = skater_state(sid, yday)
        anchor = skater_state(prev, anchor_upto)
    except UpstreamUnavailable as e:
        _upstream_outage(e)
        sys.exit(0)
    except Exception as e:
        _upstream_outage(UpstreamUnavailable("TOI store update failed -- %s" % e))
        sys.exit(0)
    if len(anchor) < 200:
        # The anchor is a FIXED full prior season, backfilled once and committed. The cron must
        # never try to build it: 1,300 games is not a cron-sized job, and silently running with no
        # anchor would swap every skater's prior-season rate for a league fallback.
        _upstream_outage(UpstreamUnavailable(
            "anchor store %s has only %d skaters -- backfill it with "
            "`python scripts/nhl_toi_store.py %s %s`" % (prev, len(anchor), prev, anchor_upto)))
        sys.exit(0)
    team_of = rosters(sid)
    st = rates(cur, anchor, team_of)
    print("[cron] %d skaters (%d with games this season, %d anchored, %d on rosters)"
          % (len(st), len(cur), len(anchor), len(team_of)))

    # ambiguous normalized names (VAN dressed two Elias Petterssons) -> cannot attribute a price
    byname = {}
    for p in st.values():
        byname.setdefault((norm(p["name"]), p["team"]), []).append(p)
    ambiguous = set(k for k, v in byname.items() if len(v) > 1)
    if ambiguous:
        print("[cron] %d ambiguous name/team keys excluded: %s"
              % (len(ambiguous), sorted(n for n, _ in ambiguous)))

    events = slate(30)
    print("[cron] %d events in window" % len(events))
    # free NHL-API colour columns (no Odds API credits) -- see context_layer's docstring for why
    # these are display-only and deliberately NOT model inputs
    try:
        ctx = context_layer(prev)
    except Exception as e:
        print("[cron] context layer failed (non-fatal): %s" % e)
        ctx = {}

    # KEYED BY (event_id, team) and (event_id, player) -- NOT by team or player alone.
    # WHY: a 30-hour window holds back-to-backs, so a team appears in TWO events. Team-keyed,
    # `imp.update()` let the later game silently overwrite the earlier one, while player-keyed
    # `pr` kept whichever event last posted a market -- and the two disagreed. On 2026-11-02
    # that pulled every COL/DET/VGK skater off tonight's slate (COL@CHI, DET@FLA, VGK@BOS) and
    # restamped tonight's 4-book prices with TOMORROW's opponent, start time and implied total:
    # the 11/2 date filter went blank and 11/3 showed prices nobody could bet.
    # Same lesson as the MLB board -- key on (entity, event), never entity.
    imp, pr, sog, pts = {}, {}, [], []
    for e in events:
        for _ab, _ti in game_lines(e).items():
            imp[(e["id"], _ab)] = _ti
        for k, v in props(e).items():
            pr[(e["id"], k)] = v
        sog.extend(sog_props(e))
        pts.extend(points_props(e))
    print("[cron] %d teams priced, %d skaters quoted, %d SOG quotes, %d points quotes "
          "(credits %s)" % (len(imp), len(pr), len(sog), len(pts), _odds.rem))

    # SOG line capture -- written even when empty, so a run that returned nothing is visible in
    # git rather than looking like the job never ran.
    try:
        with open(SOG, "w") as f:
            json.dump({"meta": {
                "generated": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%MZ"),
                "n_events": len(events), "n_quotes": len(sog),
                "books": sorted({q["book"] for q in sog}),
                "credits_left": _odds.rem,
                "note": "line capture only -- no model, no flag, no claimed edge"},
                "quotes": sog}, f, indent=1)
        print("[cron] wrote %s: %d quotes across %d books"
              % (SOG, len(sog), len({q["book"] for q in sog})))
    except Exception as e:
        print("[cron] SOG write failed (non-fatal): %s" % e)

    # 1+ points capture -- written even when empty so a dead run is visible in git, same as SOG
    try:
        with open(PTS, "w") as f:
            json.dump({"meta": {
                "generated": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%MZ"),
                "n_events": len(events), "n_quotes": len(pts),
                "books": sorted({q["book"] for q in pts}),
                "credits_left": _odds.rem,
                "note": "line capture only -- no model, no flag, no claimed edge"},
                "quotes": pts}, f, indent=1)
        print("[cron] wrote %s: %d quotes across %d books"
              % (PTS, len(pts), len({q["book"] for q in pts})))
    except Exception as e:
        print("[cron] points write failed (non-fatal): %s" % e)

    # role-share denominator = the team's projected top-18 by exp_goals, INDEPENDENT of which
    # players a book happened to post (books post partial rosters; dividing by the posted subset
    # inflates every share on thin teams and manufactures fake edge -- caught in research).
    # Early season nobody clears MIN_GP, so the gate is applied only once a team actually has
    # players who clear it; otherwise the roster carries the denominator on prior-season rates.
    byteam = {}
    for p in st.values():
        if p["team"]:
            byteam.setdefault(p["team"], []).append(p)
    for t, v in list(byteam.items()):
        seasoned = [p for p in v if p["gp"] >= MIN_GP]
        if len(seasoned) >= DRESSED:
            byteam[t] = seasoned
    denom, denom_p = {}, {}
    for t, v in byteam.items():
        top = sorted(v, key=lambda z: -z["exp_goals"])[:DRESSED]
        denom[t] = sum(x["exp_goals"] for x in top)
        # the POINTS denominator is its own top-18: the 18 skaters who soak up a team's points
        # are not identical to the 18 who soak up its goals (PP defensemen move up).
        topp = sorted(v, key=lambda z: -z["exp_points"])[:DRESSED]
        denom_p[t] = sum(x["exp_points"] for x in topp)

    # ---- 1+ POINTS prices, folded in from the capture above so the board carries the market
    # that is actually bet. Only the 0.5 line, only the OVER, only MA-legal books (an unbettable
    # best price is noise when the point of the column is where to place the leg).
    # Over 0.5 and "1+ points" are the SAME bet, and books post that line under both
    # player_points and player_points_alternate -- so one book yields two quotes for it (DK at
    # -230 and -235 on the same skater). Keyed by (skater, book) and kept at the best price, which
    # is the one you would actually take there. Appending to a list instead double-counted a book
    # in pt_books and dragged the pt_mkt_p median toward whichever book happened to duplicate:
    # 82 of 153 priced skaters were affected, one showing "8 books" against a 7-book universe.
    ptbest = defaultdict(dict)
    ptpair = defaultdict(dict)
    for q in pts:
        if abs(float(q.get("line") or -1) - 0.5) > 1e-9 or q.get("price") is None:
            continue
        # the OVER side at MA-legal books is what gets bet and shopped
        if q.get("side") == "over" and q.get("bettable"):
            cur = ptbest[q["pn"]].get(q["book"])
            if cur is None or q["price"] > cur:
                ptbest[q["pn"]][q["book"]] = q["price"]
        # both sides at ANY book feed the de-vig, which is a fair-value question, not a
        # where-to-bet question -- a book we cannot use still tells us where the true line sits
        if q.get("side") in ("over", "under"):
            ptpair[(q["pn"], q["book"])][q["side"]] = q["price"]
    # pt_fair = median two-way de-vigged P(1+ point) across every book quoting BOTH sides. This is
    # the number model_pt must be compared against: pt_mkt_p is the raw median implied and so
    # carries the vig, which made the old pt_edge negative by construction (the measured overround
    # is 6.9% two-way = 3.43% a side, flat across every price band).
    ptfair = defaultdict(list)
    for (pn, _bk), sides in ptpair.items():
        if "over" in sides and "under" in sides:
            f = devig2(a2p(sides["over"]), a2p(sides["under"]))
            if f:
                ptfair[pn].append(f)
    ptq = {pn: [(px, bk) for bk, px in d.items()] for pn, d in ptbest.items()}
    print("[cron] 1+ points: over quotes for %d skaters at bettable books (%d book-quotes after "
          "de-duplicating the main/alternate overlap), two-way de-vig for %d"
          % (len(ptq), sum(len(v) for v in ptq.values()), len(ptfair)))

    rows, unmatched = [], []
    for (eid, key), m in pr.items():
        cands = [p for p in st.values()
                 if norm(p["name"]) == key and (eid, p["team"]) in imp]
        if len(cands) != 1:
            unmatched.append(m["player"])
            continue
        p = cands[0]
        if (norm(p["name"]), p["team"]) in ambiguous:
            unmatched.append(m["player"] + " (ambiguous name)")
            continue
        ti = imp[(eid, p["team"])]
        dn = denom.get(p["team"])
        if not dn:
            unmatched.append(m["player"] + " (no team prior)")
            continue
        share = p["exp_goals"] / dn
        model_p = calibrate(1 - math.exp(-(share * ti["implied"])))
        # ---- 1+ POINTS projection (see LG_P / PT_K for the derivation and the validation)
        model_pt = None
        dnp = denom_p.get(p["team"])
        if dnp:
            lam_pt = ((p["exp_points"] / dnp) * ti["implied"] * PTS_PER_GOAL
                      * PT_K["D" if p["pos"] == "D" else "F"])
            model_pt = 1.0 - math.exp(-lam_pt)
        pq = ptq.get(key) or []
        pt_best, pt_book, pt_mkt, pt_books, pt_fair = None, None, None, 0, None
        if pq:
            pt_best, pt_book = max(pq, key=lambda t: t[0])
            _pp = sorted(a2p(x) for x, _ in pq)
            _n = len(_pp)
            pt_mkt = _pp[_n // 2] if _n % 2 else (_pp[_n // 2 - 1] + _pp[_n // 2]) / 2
            pt_books = _n
            _fv = sorted(ptfair.get(key) or [])
            if _fv:
                _m = len(_fv)
                pt_fair = _fv[_m // 2] if _m % 2 else (_fv[_m // 2 - 1] + _fv[_m // 2]) / 2
            # else: no book posted both sides -> pt_fair stays None. Deliberately NOT estimated
            # from pt_mkt: dividing the vigged median by a flat relative factor overstates fair
            # value on short prices by 2-4pp a leg (Hughes at -235: .698 estimated vs .659 true),
            # which compounds to ~19% on a five-leg win probability and can turn a +24.9%
            # breakeven negative. The board shows a blank instead.
        prices = [(x, bk) for x, bk in m["q"] if x is not None]
        if not prices:
            continue
        best_price, best_book = max(prices, key=lambda t: t[0])
        worst = min(x for x, _ in prices)
        probs = sorted(a2p(x) for x, _ in prices)
        n = len(probs)
        mkt_p = probs[n // 2] if n % 2 else (probs[n // 2 - 1] + probs[n // 2]) / 2
        # per-book prices, so the app can filter to ONE book and judge where a profit boost is
        # best spent: a boost is worth most where that book is generous RELATIVE to the market,
        # not where the overall best price happens to live (which may be a different book).
        book_prices = sorted(
            [{"book": bk, "price": x, "best": x == best_price,
              "bettable": bk in BETTABLE_BOOKS} for x, bk in prices],
            key=lambda d: -d["price"])
        rows.append({
            "book_prices": book_prices,
            "player": p["name"], "pos": p["pos"], "team": p["team"], "opp": ti["opp"],
            "game": ti["game"], "commence": ti["commence"],
            "gp": p["gp"], "pp_min": p["pp_min"],
            "implied_total": round(ti["implied"], 2), "tt_source": ti["src"],
            "model_p": round(model_p, 4), "mkt_p": round(mkt_p, 4),
            "edge": round(model_p - mkt_p, 4),
            # 1+ points: the market Zach actually bets. pt_edge is shown for completeness but the
            # points model has NO graded price history yet (the capture only starts 2026-11-02),
            # so it is a projection-vs-price comparison, NOT a validated edge.
            "model_pt": None if model_pt is None else round(model_pt, 4),
            "pt_price": pt_best, "pt_book": pt_book,
            "pt_mkt_p": None if pt_mkt is None else round(pt_mkt, 4),
            "pt_fair": None if pt_fair is None else round(pt_fair, 4),
            "pt_books": pt_books,
            # vs FAIR, not vs the vigged median: an edge measured against the price you pay is
            # guaranteed negative and tells you nothing about the projection
            "pt_edge": (None if (model_pt is None or pt_fair is None)
                        else round(model_pt - pt_fair, 4)),
            "pt_book_prices": sorted(
                [{"book": bk, "price": x, "best": x == pt_best,
                  "bettable": True} for x, bk in pq], key=lambda d: -d["price"]),
            "best_price": best_price, "best_book": best_book,
            "worst_price": worst, "n_books": len(prices),
            # Shop gain = best price vs the MARKET AVERAGE, not vs the worst book. The worst book
            # is a single lazy quote you would never bet into, so best-vs-worst measures an
            # outlier rather than value you can capture -- and it skewed the column badly:
            # sorted by the old definition the top rows averaged +1738 and scored 5.0%, versus
            # +1116 and 15.0% under this one (2026-10-06 test, 851 graded player-games).
            # This also matches hr_board_cron's edge_shop (avg_impl - best_impl); the NHL board
            # was the inconsistent one.
            "shop_gain": round(sum(probs) / n - a2p(best_price), 4),
            "soft_best": best_book in SOFT_BOOKS,
            "thin": p["gp"] < 10,
            **{k: (ctx.get((_etdate(ti["commence"]), p["team"])) or {}).get(k)
               for k in ("opp_goalie", "opp_goalie_sv", "opp_pen60")},
        })
    # ---- ENV: the three colour columns collapsed into one scannable 0-100 slate percentile.
    # READABILITY, NOT A SIGNAL, and the tooltip says so. Tested 2026-10-06 (1,287 skater-games):
    # env IS strongly predictive alone (worst quartile 8.7% -> best 22.1%, monotonic) but it is
    # ~half the price already (corr +0.506 with market-implied) and adds NOTHING once model_p and
    # the price are controlled for (coef +0.0097, clustered t +0.33 across 74 clusters). So it
    # orders plays you have already decided to consider; it does not find them.
    # Components: softer opposing goalie, opponent takes more penalties (= more PP), more PP time.
    def _z(vals):
        good = [v for v in vals if v is not None]
        if len(good) < 8:
            return None
        mu = sum(good) / len(good)
        sd = (sum((v - mu) ** 2 for v in good) / len(good)) ** 0.5
        return (mu, sd) if sd > 1e-9 else None

    _sv = _z([r.get("opp_goalie_sv") for r in rows])
    _pn = _z([r.get("opp_pen60") for r in rows])
    _pp = _z([r.get("pp_min") for r in rows])
    raws = []
    for r in rows:
        parts = []
        if _sv and r.get("opp_goalie_sv") is not None:
            parts.append(-(r["opp_goalie_sv"] - _sv[0]) / _sv[1])   # softer goalie = better
        if _pn and r.get("opp_pen60") is not None:
            parts.append((r["opp_pen60"] - _pn[0]) / _pn[1])        # they take more penalties
        if _pp and r.get("pp_min") is not None:
            parts.append((r["pp_min"] - _pp[0]) / _pp[1])           # more PP time
        raws.append(sum(parts) / len(parts) if parts else None)
    ok = sorted(v for v in raws if v is not None)
    for r, v in zip(rows, raws):
        if v is None or not ok:
            r["env"] = None
        else:
            below = sum(1 for x in ok if x < v)
            r["env"] = int(round(100.0 * below / max(len(ok) - 1, 1)))

    rows.sort(key=lambda r: -r["model_p"])
    payload = {
        "meta": {
            "generated": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%MZ"),
            "season": sid, "features_through": yday,
            "n_rows": len(rows), "n_teams": len({_ab for _, _ab in imp}),
            "n_games": len(events),
            "unmatched": unmatched[:30], "credits_left": _odds.rem,
        },
        "rows": rows,
    }
    with open(BOARD, "w") as f:
        json.dump(payload, f, indent=1)
    print("[cron] wrote %s: %d skaters, %d unmatched" % (BOARD, len(rows), len(unmatched)))
    for r in rows[:10]:
        print("   %-24s %s v%s  pp%4.1fm  model %.3f  mkt %.3f  %+5d %s"
              % (r["player"][:22], r["team"], r["opp"], r["pp_min"],
                 r["model_p"], r["mkt_p"], r["best_price"], r["best_book"]))


if __name__ == "__main__":
    main()
