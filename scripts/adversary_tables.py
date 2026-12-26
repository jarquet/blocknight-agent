"""Markdown tables (one per statistic) from `train.adversary.match` results: Players across, dealers down.

    python scripts/adversary_tables.py docs/results/adversary/final/*.json
"""
import json
import sys

STATS = {
    "Median pieces survived (mean)": lambda r: f"{r['median_pieces']:g} ({r['mean_pieces']:.0f})",
    "Games reaching the cap": lambda r: f"{r['capped']}/{r['games']}",
    "Penalties per 100 pieces": lambda r: f"{r['penalties_per_100']:.1f}",
    "Share of picks made by the Player": lambda r: f"{100 * r['player_pick_share']:.1f}%",
}
rows = [r for path in sys.argv[1:] for r in json.load(open(path))["results"]]
players = list(dict.fromkeys(r["player"] for r in rows))
dealers = list(dict.fromkeys(r["dealer"] for r in rows))
cell = {(r["player"], r["dealer"]): r for r in rows}
for title, show in STATS.items():
    print(f"### {title}\n\n| dealer | " + " | ".join(players) + " |\n|---|" + "---|" * len(players))
    for d in dealers:
        print(f"| {d} | " + " | ".join(show(cell[p, d]) if (p, d) in cell else "" for p in players) + " |")
    print()
