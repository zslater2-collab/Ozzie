"""
Cumulative per-skater EV/PP TOI + strength-split scoring, stored point-in-time.

WHY THIS EXISTS
  2026-12-17 the legacy stats REST reports (api.nhle.com/stats/rest/en/skater/{summary,timeonice})
  began refusing the seasonId filter with 400 "Unsupported request (SEASON)" -- for every season,
  settled historical ones included, so it is upstream and not a query we can repair. That pair was
  the board's ONLY source of evTimeOnIce / ppTimeOnIce, and PP TOI is the entire lever of the model
  (AUC .672 PP vs .527 EV). Nothing in the healthy api-web surface carries the split: game-log
  `toi` is total only, and club-stats and boxscore have no split at all.

SOURCES (both verified working)
  * TOI split        -- the NHL Event Summary HTML report, via nhl_es_toi. These are the NHL's own
                        official EV/PP/SH numbers. Primary.
  * TOI fallback     -- reconstruct the split from shiftcharts x play-by-play situationCode, used
                        only when the report is missing or unparsable for a game.
  * strength scoring -- play-by-play goal events, classified by the same goalie-aware strength rule.
                        Validated against the boxscore: PP goals and points matched exactly.

  The report is primary and the reconstruction is the fallback, not the other way round, because
  shiftcharts is EMPTY for roughly a third of this season's games (9 of 24 sampled, reproducible
  across retries, not a throttle artifact) and because between-event strength snapping leaves a
  few seconds of avoidable error per game. Where both exist they agree closely (PP mean 1.1s,
  max 4s), which is what earns the fallback its place.

LEAK DISCIPLINE (Ozzie Rule #1)
  A game enters the store only when its gameDate is <= the `upto` passed in, which the cron sets
  to YESTERDAY. The store is cumulative-through-a-date by construction, so nothing from tonight's
  games can reach a feature for tonight's games. This replaces the old explicit
  `gameDate<="yesterday"` cayenne window and preserves exactly the same guarantee.

  The store is append-only per game id, so a re-run cannot double-count a game, and a game is
  ingested only once it is actually final.
"""
import bisect, json, os, time
import requests

import nhl_es_toi

SHIFTS   = "https://api.nhle.com/stats/rest/en/shiftcharts"
PBP      = "https://api-web.nhle.com/v1/gamecenter/%d/play-by-play"
SCHEDULE = "https://api-web.nhle.com/v1/club-schedule-season/%s/%s"
STANDING = "https://api-web.nhle.com/v1/standings/now"
FINAL    = {"FINAL", "OFF"}

COUNTS = ("ev", "pp", "sh", "tot", "g_ev", "g_pp", "p_ev", "p_pp")
MIN_SKATERS = 30          # a real game dresses ~36; below this the TOI source is not trustworthy


def _json(get, url, tries=5, **kw):
    """GET -> parsed JSON, with backoff. Both feeds intermittently answer a 429 or a truncated
    body under sustained paging, and a 1,900-game backfill hits that often enough to matter."""
    delay, last = 1.5, None
    for _ in range(tries):
        try:
            r = get(url, timeout=60, **kw)
            if r.status_code == 200:
                return r.json()
            last = "HTTP %d" % r.status_code
            if r.status_code == 429:
                # A global throttle, not a per-URL one: retrying quickly just deepens it.
                time.sleep(max(delay, 30))
                delay = min(delay * 2, 120)
                continue
        except Exception as e:
            last = str(e)[:80]
        time.sleep(delay)
        delay = min(delay * 2, 30)
    raise RuntimeError("%s unreachable (%s)" % (url.split("/")[-1][:40], last))


def _ms(t):
    m, s = str(t).split(":")
    return int(m) * 60 + int(s)


def _abs(period, t):
    return (period - 1) * 1200 + _ms(t)


def _sides(sc):
    """situationCode -> (away_on_ice, home_on_ice), GOALIES INCLUDED.

    Digits are [awayGoalie, awaySkaters, homeSkaters, homeGoalie], verified against a known 5v3
    and an offsetting-penalty 4v4. The goalie digits are not decoration: comparing SKATERS alone
    scores a pulled goalie (6v5, code 0651) as a power play, which it is not -- that mislabelled
    93s for one skater in the very first game tested. Counting the goalie as an on-ice man makes
    6v5 read EVEN while a genuine 6v4 still reads as an advantage.
    """
    sc = str(sc)
    return int(sc[1]) + int(sc[0]), int(sc[2]) + int(sc[3])


def timeline(pbp):
    """[(start, end, away_on_ice, home_on_ice)]; strength is constant between events."""
    pts = []
    for p in pbp.get("plays", []):
        per = (p.get("periodDescriptor") or {}).get("number")
        sc = str(p.get("situationCode") or "")
        if not per or per >= 5 or len(sc) != 4:
            continue                       # period 5 = shootout, which carries no TOI
        a, h = _sides(sc)
        pts.append((_abs(per, p["timeInPeriod"]), a, h))
    pts.sort(key=lambda x: x[0])
    segs = []
    for i, (t, a, h) in enumerate(pts):
        nxt = pts[i + 1][0] if i + 1 < len(pts) else t
        if nxt > t:
            segs.append((t, nxt, a, h))
    return segs


def shift_toi(game_id, pbp, sess=None):
    """FALLBACK TOI: {pid: {ev,pp,sh,tot}} reconstructed from shiftcharts x situationCode.

    Returns {} when shiftcharts has no rows for the game, which is common this season."""
    get = (sess or requests).get
    sh = _json(get, SHIFTS, params={"cayenneExp": "gameId=%d" % game_id})["data"]
    if not sh:
        return {}
    home_ab = pbp["homeTeam"]["abbrev"]
    goalies = {r["playerId"] for r in pbp.get("rosterSpots", [])
               if r.get("positionCode") == "G"}
    segs = timeline(pbp)
    starts = [s[0] for s in segs]
    out = {}
    for r in sh:
        pid = r["playerId"]
        if (r.get("typeCode") != 517 or pid in goalies
                or not r.get("startTime") or not r.get("endTime")):
            continue                       # 517 = a shift; 505 rows are goals, not ice time
        per = r["period"]
        if per >= 5:
            continue
        a, b = _abs(per, r["startTime"]), _abs(per, r["endTime"])
        if b <= a:
            continue
        is_home = (r["teamAbbrev"] == home_ab)
        d = out.setdefault(pid, {"ev": 0, "pp": 0, "sh": 0, "tot": 0})
        d["tot"] += b - a
        i = max(bisect.bisect_right(starts, a) - 1, 0)
        for s0, s1, aw, hm in segs[i:]:
            if s0 >= b:
                break
            ov = min(b, s1) - max(a, s0)
            if ov <= 0:
                continue
            mine, theirs = (hm, aw) if is_home else (aw, hm)
            d["pp" if mine > theirs else "sh" if mine < theirs else "ev"] += ov
    return out


def game_state(game_id, season, sess=None):
    """{pid: per-game record} for one game, plus the TOI source used. Skaters only.

    Validated against the boxscore on every game tested: total TOI matched to the second for all
    36 skaters, and PP goals and points matched exactly.
    """
    get = (sess or requests).get
    pbp = _json(get, PBP % game_id)
    home_ab, home_id = pbp["homeTeam"]["abbrev"], pbp["homeTeam"]["id"]
    away_ab = pbp["awayTeam"]["abbrev"]
    spots = {r["playerId"]: r for r in pbp.get("rosterSpots", [])}
    goalies = {p for p, r in spots.items() if r.get("positionCode") == "G"}
    team_ab = {pbp["homeTeam"]["id"]: home_ab, pbp["awayTeam"]["id"]: away_ab}

    src = "es"
    try:
        toi = nhl_es_toi.game_toi(game_id, season, pbp, sess=sess)
    except Exception:
        toi = {}
    if len(toi) < MIN_SKATERS:
        alt = shift_toi(game_id, pbp, sess=sess)
        if len(alt) > len(toi):
            toi, src = alt, "shifts"

    out = {}

    def rec(pid):
        """Get-or-create a skater record, or None for a goalie.

        The goalie test lives HERE rather than only on the TOI loop because goalies pick up
        assists: 19 of them had entered the store through the scoring loop with a game played and
        zero ice time, and since rosters() only maps forwards and defencemen they would then be
        carried onto the board as skaters on league-fallback rates."""
        if pid in goalies:
            return None
        r = spots.get(pid, {})
        nm = "%s %s" % ((r.get("firstName") or {}).get("default", ""),
                        (r.get("lastName") or {}).get("default", ""))
        return out.setdefault(pid, {
            "ev": 0, "pp": 0, "sh": 0, "tot": 0, "g_ev": 0, "g_pp": 0, "p_ev": 0, "p_pp": 0,
            "pos": r.get("positionCode"), "name": nm.strip(),
            "team": team_ab.get(r.get("teamId"))})

    for pid, d in toi.items():
        r = rec(pid)
        if r is None:
            continue
        for k in ("ev", "pp", "sh", "tot"):
            r[k] += d.get(k) or 0

    for p in pbp.get("plays", []):
        if p.get("typeDescKey") != "goal":
            continue
        per = (p.get("periodDescriptor") or {}).get("number")
        sc = str(p.get("situationCode") or "")
        if not per or per >= 5 or len(sc) != 4:
            continue
        dt = p.get("details") or {}
        aw, hm = _sides(sc)
        scorer_home = (dt.get("eventOwnerTeamId") == home_id)
        mine, theirs = (hm, aw) if scorer_home else (aw, hm)
        k = "pp" if mine > theirs else "sh" if mine < theirs else "ev"
        if k == "sh":
            continue                       # g_ev/g_pp only, mirroring the old summary split
        sr = rec(dt.get("scoringPlayerId")) if dt.get("scoringPlayerId") else None
        if sr is not None:
            sr["g_" + k] += 1
        for who in (dt.get("scoringPlayerId"), dt.get("assist1PlayerId"),
                    dt.get("assist2PlayerId")):
            pr = rec(who) if who else None
            if pr is not None:
                pr["p_" + k] += 1
    return out, src


def schedule(season, sess=None):
    """{game_id: (gameDate, gameState)} for the season's REGULAR-SEASON games."""
    get = (sess or requests).get
    teams = sorted(x["teamAbbrev"]["default"] for x in _json(get, STANDING)["standings"])
    out = {}
    for ab in teams:
        try:
            js = _json(get, SCHEDULE % (ab, season))
        except Exception:
            continue
        for g in js.get("games", []):
            if g.get("gameType") == 2:
                out[g["id"]] = (g.get("gameDate"), g.get("gameState"))
    return out


def load(path):
    if os.path.exists(path):
        with open(path) as f:
            s = json.load(f)
        s["players"] = {int(k): v for k, v in s.get("players", {}).items()}
        return s
    return {"season": None, "through": None, "games": {}, "players": {}, "src": {}}


def save(path, store):
    with open(path, "w") as f:
        json.dump(store, f, separators=(",", ":"), sort_keys=True)


def update(season, upto, path, sess=None, log=print, limit=None, sched=None):
    """Ingest every final regular-season game dated <= `upto` the store does not already have.

    Returns (n_added, n_pending). Append-only per game id, so a re-run cannot double-count.
    """
    sess = sess or requests.Session()
    store = load(path)
    store["season"] = season
    store.setdefault("src", {})
    if store.get("through") == upto and store.get("pending") == 0 and sched is None:
        # Already complete for this exact boundary. Worth short-circuiting: the board runs several
        # times a day against the same `upto` (yesterday), and the schedule costs 33 requests to
        # rebuild. Guarded on pending == 0 so a game that was still LIVE on an earlier run is not
        # skipped for the rest of the day.
        log("[toi] %s: already complete through %s -- nothing to fetch" % (season, upto))
        return 0, 0
    sched = sched or schedule(season, sess=sess)
    todo = sorted(g for g, (d, st) in sched.items()
                  if d and d <= upto and st in FINAL and str(g) not in store["games"])
    if limit:
        todo = todo[:limit]
    log("[toi] %s: store has %d games, %d to ingest (through %s)"
        % (season, len(store["games"]), len(todo), upto))

    added = 0
    for i, gid in enumerate(todo, 1):
        try:
            st, src = game_state(gid, season, sess=sess)
        except Exception as e:
            log("[toi]   ! game %s failed (%s) -- left for the next run" % (gid, e))
            continue
        if len(st) < MIN_SKATERS:
            log("[toi]   ! game %s only %d skaters -- not ingested, left for a later run"
                % (gid, len(st)))
            continue
        for pid, d in st.items():
            p = store["players"].setdefault(pid, {
                "gp": 0, "ev": 0, "pp": 0, "sh": 0, "tot": 0, "g_ev": 0, "g_pp": 0,
                "p_ev": 0, "p_pp": 0, "pos": None, "name": "", "team": None})
            p["gp"] += 1
            for k in COUNTS:
                p[k] += d[k]
            p["pos"] = d["pos"] or p["pos"]
            p["name"] = d["name"] or p["name"]
            p["team"] = d["team"] or p["team"]       # last game seen -> survives a trade
        store["games"][str(gid)] = sched[gid][0]
        store["src"][src] = store["src"].get(src, 0) + 1
        added += 1
        if i % 100 == 0 or i == len(todo):
            log("[toi]   %d/%d games (%d skaters, sources %s)"
                % (i, len(todo), len(store["players"]), store["src"]))
            save(path, store)
        time.sleep(0.03)

    store["through"] = upto
    pending = sum(1 for g, (d, st) in sched.items()
                  if d and d <= upto and st in FINAL and str(g) not in store["games"])
    store["pending"] = pending
    save(path, store)
    log("[toi] %s: +%d games, %d skaters, %d still pending, sources %s"
        % (season, added, len(store["players"]), pending, store["src"]))
    return added, pending


def store_path(repo, season):
    return os.path.join(repo, "data", "nhl_toi_%s.json" % season)


if __name__ == "__main__":
    # Backfill / top-up entry point:  python scripts/nhl_toi_store.py <season> <upto> [limit]
    import sys
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    season = sys.argv[1]
    upto = sys.argv[2]
    lim = int(sys.argv[3]) if len(sys.argv) > 3 else None
    update(season, upto, store_path(repo, season), limit=lim)
