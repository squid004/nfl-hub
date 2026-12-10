"""Pull PFF player grades into the local cache (research/cache/pff/, gitignored), 2016 onward. Safe to rerun: anything already
cached is skipped and costs nothing.

What is pulled, all regular season:
  * weekly: /v2/nfl/positions/reports/{offense,defense} per week. One week league-wide = one game per player (byes aside):
    grades (overall and by facet) and snap counts by role, keyed by PFF player id and franchise id.
  * season: /v2/nfl/positions/reports/{passing,rushing,receiving,blocking,defense} per season, for WAR / WAA. WAR is a
    season-level player total (null in weekly reports); it is identical across a player's reports, and these five cover every
    position (QB, HB/FB, WR/TE, OL, all defenders).
  * the season reports for first_season - 1 too (WAR only, no weekly), since season S's player values come from S-1.
Budget: 100 calls per fixed one-minute window; the run pauses for the reset when 10 or fewer are left. A 502/504 or a partial
table (missing columns) is logged and skipped so a rerun can fill it; any other error stops the run.

Run: PYTHONPATH=. python research/pff_fetch.py [first_season] [last_season]   (default 2016 2025)
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import pff_api  # noqa: E402

WEEKLY = {"offense": ("playerId", "franchiseId", "gradesOffense", "snapCountsTotal"),
          "defense": ("playerId", "franchiseId", "gradesDefense", "snapCountsDefense")}
SEASON = {r: ("playerId", "war", "waa") for r in ("passing", "rushing", "receiving", "blocking", "defense")}


def reg_weeks(season: int) -> int:
    """Regular-season weeks: 17 through 2020, 18 from 2021 (17-game schedule)."""
    return 17 if season <= 2020 else 18


def main() -> None:
    first = int(sys.argv[1]) if len(sys.argv) > 1 else 2016
    last = int(sys.argv[2]) if len(sys.argv) > 2 else 2025
    jobs = [(r, req, {"season": first - 1, "weekGroup": "REG"}) for r, req in SEASON.items()]
    for s in range(first, last + 1):
        jobs += [(r, req, {"season": s, "weekGroup": "REG"}) for r, req in SEASON.items()]
        jobs += [(r, req, {"season": s, "weekGroup": "REG", "week": w}) for w in range(1, reg_weeks(s) + 1)
                 for r, req in WEEKLY.items()]
    todo = [j for j in jobs if not pff_api.cached(f"/v2/nfl/positions/reports/{j[0]}", **j[2])]
    print(f"{len(jobs)} reports in scope, {len(jobs) - len(todo)} already cached, {len(todo)} to fetch")
    skipped = []
    for i, (report, req, params) in enumerate(todo, 1):
        pff_api.wait_for_budget()
        try:
            j = pff_api.get(f"/v2/nfl/positions/reports/{report}", require=req, **params)
            print(f"[{i}/{len(todo)}] {report} {params}: {len(j.get('rows', []))} rows")
        except pff_api.PffPartial as e:
            skipped.append(str(e))
            print(f"[{i}/{len(todo)}] PARTIAL {e}")
        except pff_api.PffStop as e:
            if e.status in (502, 504):          # transient upstream failures (seen 2026-12-10); a rerun fills them
                skipped.append(f"{e.status} {report} {params}")
                print(f"[{i}/{len(todo)}] TIMEOUT {report} {params}")
                continue
            sys.exit(f"stopping at {report} {params}: {e}")
    print(f"done; {len(skipped)} skipped (rerun to retry):")
    for s in skipped:
        print("  ", s)


if __name__ == "__main__":
    main()
