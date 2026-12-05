"""Keep MoneyPuck history as it was when the live-test rules were frozen.

MoneyPuck revises its published numbers (expected goals and related columns)
for games already played. The probable-starter game model behind the frozen
puck-line rule uses MoneyPuck team features, so revised history would change
its predictions for games before the freeze and src/live/track.py would stop
(decision 42, approved by the owner on 2026-12-05).

In the newest refresh folder, every MoneyPuck row of a game that the freeze
snapshot holds is replaced by the snapshot's row; games after the snapshot keep
the new rows. The unchanged download is kept as
data/live/<date>/unpinned/moneypuck_all_teams_2018_plus.parquet and the number
of revised values is written to docs/live/moneypuck_revisions.json.

Usage: python3 src/live/pin_moneypuck_snapshot.py <date> [snapshot_date]
       (snapshot_date defaults to the freeze date in docs/live/frozen_rules_v2.json)
"""

from __future__ import annotations

import json
import os
import shutil
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RULES = json.load(open(os.path.join(ROOT, "docs/live/frozen_rules_v2.json")))
NAME = "moneypuck_all_teams_2018_plus.parquet"
KEY = ["gameId", "team", "situation"]


def main(date: str, snap: str) -> int:
    new_dir = os.path.join(ROOT, f"data/live/{date}")
    old_path = os.path.join(ROOT, f"data/live/{snap}/{NAME}")
    if date == snap:
        print("refresh is the freeze snapshot: nothing to pin")
        return 0
    if not os.path.exists(old_path):
        print(f"freeze snapshot data/live/{snap}/{NAME} is missing: restore it first")
        return 1
    keep = os.path.join(new_dir, "unpinned", NAME)
    if not os.path.exists(keep):
        os.makedirs(os.path.dirname(keep), exist_ok=True)
        shutil.copy2(os.path.join(new_dir, NAME), keep)
    new = pd.read_parquet(keep)
    old = pd.read_parquet(old_path)
    pinned = set(old.gameId)
    later = new[~new.gameId.isin(pinned)]
    out = pd.concat([old[new.columns], later], ignore_index=True)
    out.to_parquet(os.path.join(new_dir, NAME), index=False)

    key = [k for k in KEY if k in new.columns]
    m = old.merge(new[new.gameId.isin(pinned)], on=key, suffixes=("_o", "_n"))
    revised = {}
    for c in new.columns:
        if c in key or f"{c}_o" not in m:
            continue
        a, b = m[f"{c}_o"], m[f"{c}_n"]
        if pd.api.types.is_numeric_dtype(a):
            n = int((~np.isclose(a.astype(float), b.astype(float), equal_nan=True)).sum())
        else:
            n = int((a.astype(str) != b.astype(str)).sum())
        if n:
            revised[c] = n
    report = {"refresh": date, "snapshot": snap, "pinned_games": len(pinned), "pinned_rows": len(old),
              "newer_rows_kept": len(later), "rows_compared": len(m), "revised_values_by_column": revised}
    json.dump(report, open(os.path.join(ROOT, "docs/live/moneypuck_revisions.json"), "w"), indent=2)
    print(f"{len(pinned)} games pinned to {snap}, {len(later)} newer rows kept, "
          f"{sum(revised.values())} revised values set back to the freeze snapshot")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else RULES["frozen_on"]))
