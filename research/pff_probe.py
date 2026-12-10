"""PFF API probe: confirm the key works and show the shape of the per-week player grade reports.

At most four API calls, each made once ever: responses are cached by pff_api (research/cache/pff/, gitignored), so rerunning
this costs nothing, and the cached week is reused by the full fetcher later. whoami is not counted against PFF's budget (per the
API spec) and is not cached, so it runs every time.

Checks, in order (the run stops at the first error):
  1. /v1/auth/whoami: is the key accepted and entitled (PFF Pro, not trial)?
  2. /v1/leagues: which NFL seasons the account can read.
  3. /v2/nfl/positions/reports/{offense,defense} for one week: columns, row count, id format, snap and grade columns.
     One week league-wide = one game per player (byes aside), the grain the roster weighting needs.

Run: PYTHONPATH=. python research/pff_probe.py [season] [week]   (default 2024 week 1)
"""
from __future__ import annotations

import json
import os
import sys

import requests
from dotenv import load_dotenv

sys.path.insert(0, os.path.dirname(__file__))
import pff_api  # noqa: E402


def whoami() -> None:
    """Uncounted credential check; prints only the response's field names, not account details."""
    load_dotenv(os.path.join(pff_api.ROOT, ".env"))
    key = os.environ.get("PFF_API_KEY")
    if not key:
        sys.exit("PFF_API_KEY is not set in nfl-hub/.env")
    r = requests.get(pff_api.BASE + "/v1/auth/whoami", timeout=60,
                     headers={"Authorization": f"Bearer {key}", "Accept": "application/json"})
    print(f"whoami -> {r.status_code}")
    if r.status_code != 200:
        sys.exit(f"  stopping: {r.text[:500]}")
    print("  fields:", sorted(r.json().keys()))


def main() -> None:
    season = int(sys.argv[1]) if len(sys.argv) > 1 else 2024
    week = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    whoami()
    try:
        lg = pff_api.get("/v1/leagues")
        for x in lg.get("leagues", []):
            if str(x.get("slug", "")).lower() == "nfl" or str(x.get("abbreviation", "")).lower() == "nfl":
                s = x.get("seasons")
                print("NFL seasons:", json.dumps(s)[:300])
        for report in ("offense", "defense"):
            j = pff_api.get(f"/v2/nfl/positions/reports/{report}", season=season, weekGroup="REG", week=week)
            cols = [c.get("name", c) if isinstance(c, dict) else c for c in j.get("columns", [])]
            rows = j.get("rows", [])
            print(f"\n{report} {season} week {week}: {len(rows)} rows, {len(cols)} columns, section {j.get('section')}")
            print("columns:", cols)
            if rows:
                print("first row:", json.dumps(rows[0])[:1500])
    except pff_api.PffStop as e:
        sys.exit(f"stopping: {e}")


if __name__ == "__main__":
    main()
