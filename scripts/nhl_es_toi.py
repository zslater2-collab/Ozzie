"""
Official per-skater EV/PP/SH time on ice, parsed from the NHL's Event Summary HTML report.

WHY THIS AND NOT THE STATS API
  The legacy stats REST report pair (skater/summary + skater/timeonice) was the board's only
  source of evTimeOnIce / ppTimeOnIce and has refused the seasonId filter since 2026-12-17
  ("Unsupported request (SEASON)" for every season, settled ones included -- upstream, not us).
  Nothing in the healthy api-web surface carries the split: game-log `toi` is total only, and
  club-stats and boxscore have no split at all.

  The Event Summary report does carry it, per skater, as the NHL's own official numbers:
      .../htmlreports/<season>/ES<gamecode>.HTM   columns TOI: TOT | SHF | AVG | PP | SH | EV

WHY NOT THE SHIFTCHART RECONSTRUCTION
  Reconstructing the split from shiftcharts x play-by-play situationCode does work and agrees with
  this report (McDavid 5:11 PP both ways), but it is strictly worse on two counts:
    * shiftcharts is EMPTY for roughly a third of this season's games (9 of 24 sampled, reproducible
      across retries, not a throttle artifact), so it cannot cover the season;
    * snapping strength to event times leaves a few seconds per game of avoidable error.
  So the report is the source of record; nhl_toi_store keeps the reconstruction as a fallback.

THE JOIN
  Rows are joined to playerIds by (teamId, sweaterNumber) via the play-by-play rosterSpots, NOT by
  name. That is deliberate: this report is latin-1 and mangles accented names ("B?CK, OSKAR"), and
  a name join against accented names has silently dropped players in this codebase before.
  Sweater+team is exact and encoding-proof.

NO THIRD-PARTY PARSER ON PURPOSE
  This started on pandas.read_html, which works, but the nhl-board workflow installs only
  `requests` and runs many times a day; pandas + lxml is a ~25s install on every one of those runs
  for a single fixed-format legacy table. The stdlib parser below was checked against the
  pandas version on real games and agrees exactly.
"""
from html.parser import HTMLParser

ES = "https://www.nhl.com/scores/htmlreports/%s/ES%s.HTM"
UA = {"User-Agent": "Mozilla/5.0"}
HDR = {"TOI", "TOT", "SHF", "AVG", "PP", "SH", "EV", "G", "A", "P", "NAME", "NUMBER", "POS",
       "+/-", "PN", "PIM", "S", "A/B", "MS", "HT", "GV", "TK", "BS", "FW", "FL", "F%"}


class _Tables(HTMLParser):
    """Collect every <table> as a list of rows, each row a list of cell texts.

    Tables nest in this report, so rows are attributed to the innermost open table via a stack --
    flattening all <tr> globally would interleave the layout tables with the real one.
    """

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tables, self._stack, self._cell, self._span = [], [], None, 1

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.tables.append([])
            self._stack.append(self.tables[-1])
        elif tag == "tr" and self._stack:
            self._stack[-1].append([])
        elif tag in ("td", "th") and self._stack and self._stack[-1]:
            self._cell = []
            # colspan MUST be expanded: the TOI group header is one cell spanning six columns, so
            # without this the header reads as a single "TOI" and the TOT/PP/SH/EV sub-columns
            # never line up with their data columns.
            try:
                self._span = max(1, int(dict(attrs).get("colspan") or 1))
            except Exception:
                self._span = 1

    def handle_endtag(self, tag):
        if tag == "table" and self._stack:
            self._stack.pop()
        elif tag in ("td", "th"):
            if self._cell is not None and self._stack and self._stack[-1]:
                txt = " ".join("".join(self._cell).split())
                self._stack[-1][-1].extend([txt] * self._span)
            self._cell, self._span = None, 1

    def handle_data(self, data):
        if self._cell is not None:
            self._cell.append(data)


def _secs(x):
    try:
        m, s = str(x).strip().split(":")
        return int(m) * 60 + int(s)
    except Exception:
        return None


def game_code(game_id):
    """2026020557 -> '020557' (the report filename uses the last six digits)."""
    return str(game_id)[-6:]


def fetch(game_id, season, sess=None):
    import requests
    get = (sess or requests).get
    r = get(ES % (season, game_code(game_id)), timeout=45, headers=UA)
    if r.status_code != 200:
        raise RuntimeError("ES report HTTP %d" % r.status_code)
    r.encoding = r.apparent_encoding or "latin-1"   # the report is NOT utf-8
    return r.text


def parse(html_text):
    """-> [(block, sweater, tot, pp, sh, ev)] for skaters only; block 0 = visitor, 1 = home.

    The report holds the VISITOR block then the HOME block in one wide table, each introduced by a
    team-name header row and closed by TEAM TOTALS. Goalies carry a blank TOI and drop out on
    their own.
    """
    p = _Tables()
    p.feed(html_text)
    cand = [t for t in p.tables if len(t) > 8 and max((len(r) for r in t), default=0) >= 15]
    if not cand:
        raise RuntimeError("no event-summary table in report")
    t = max(cand, key=lambda x: sum(len(r) for r in x))

    cols = None
    for i in range(min(6, len(t) - 1)):
        vals = [c.strip().upper() for c in t[i]]
        toi = [j for j, v in enumerate(vals) if v == "TOI"]
        if len(toi) < 4:
            continue
        # The sub-header row is NOT index-aligned with the row above it: every non-TOI column
        # carries rowspan=2, so that row holds ONLY the six TOI labels. Pair them positionally
        # with the TOI column run instead of by index, which is what makes this work without
        # pandas doing the rowspan bookkeeping.
        sub = [c.strip().upper() for c in t[i + 1]]
        if len(sub) == len(vals):
            pairs = [(sub[j], j) for j in toi]            # already aligned
        elif len(sub) >= len(toi):
            pairs = list(zip(sub, toi))
        else:
            continue
        idx = {a: j for a, j in pairs if a in ("TOT", "PP", "SH", "EV")}
        if {"TOT", "PP", "SH", "EV"} <= set(idx):
            cols = idx
            break
    if not cols:
        raise RuntimeError("could not locate TOI TOT/PP/SH/EV columns")

    out, block, cur = [], -1, None
    need = max(cols.values())
    for row in t:
        if not row:
            continue
        c0 = row[0].strip()
        c0u = c0.upper()
        if not c0u or c0u == "TEAM TOTALS":
            continue
        if not c0.isdigit():
            # A team-name header row opens a block, but the NHL repeats the name on BOTH header
            # rows ("DALLAS STARS" twice), so advance only when the NAME ITSELF changes --
            # counting every non-numeric row put the visitor block at index 1 and silently joined
            # half the skaters to the wrong team.
            if c0u not in HDR and c0u != cur:
                block += 1
                cur = c0u
            continue
        if block < 0 or len(row) <= need:
            continue                     # unassignable, or a short layout row
        tot = _secs(row[cols["TOT"]])
        if tot is None:
            continue                     # goalies have no TOI split in this report
        out.append((block, int(c0), tot, _secs(row[cols["PP"]]),
                    _secs(row[cols["SH"]]), _secs(row[cols["EV"]])))
    return out


def game_toi(game_id, season, pbp, sess=None):
    """{pid: {'ev','pp','sh','tot'}} for one game, joined by (teamId, sweaterNumber)."""
    rows = parse(fetch(game_id, season, sess=sess))
    home_id, away_id = pbp["homeTeam"]["id"], pbp["awayTeam"]["id"]
    by_team = {}
    for r in pbp.get("rosterSpots", []):
        by_team[(r["teamId"], r.get("sweaterNumber"))] = r["playerId"]

    out = {}
    for block, num, tot, pp, sh, ev in rows:
        tid = away_id if block == 0 else home_id   # visitor block first, then home
        pid = by_team.get((tid, num))
        if pid is None:
            continue
        out[pid] = {"tot": tot, "pp": pp or 0, "sh": sh or 0, "ev": ev or 0}
    return out
