"""E3 figure: client TTFT p50 and p99 against offered load, one line per arm (two panels, shared x).

Plain SVG (no plotting dependency); legend plus direct end labels; white surface.

  python3 -m analysis.rebuttal_e3_figure      # reads results/rebuttal/e3/report.json, writes docs/figures/e3-ttft-load.svg
"""
import json
from pathlib import Path

ARMS = [("local", "Local (Dynamo)", "#257de0"), ("joint", "Joint (submitted)", "#f47230"),
        ("qjoint", "Queue-aware Joint", "#00b894"), ("qord", "Queue-aware ordinary", "#f2a600")]
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
W, H = 1000, 430
PW, PH, TOP, LEFT, GAP = 300, 270, 70, 60, 180


def nice(v):
    for step in (50, 100, 200, 250, 500):
        if v / step <= 6:
            return step
    return 1000


def main():
    r = json.loads(Path("results/rebuttal/e3/report.json").read_text())
    loads = sorted({b["load"] for b in r["blocks"]})
    seeds = {l: len({b["seed"] for b in r["blocks"] if b["load"] == l}) for l in loads}
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
           f'font-family="Helvetica, Arial, sans-serif">',
           f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
           f'<text x="16" y="28" font-size="17" fill="{INK}">E3 pilot: client time to first token vs offered load '
           f'(two H100s, ContractNLI question-first)</text>']
    xs = {l: i for i, l in enumerate(loads)}
    for k, (m, title) in enumerate((("p50", "Median TTFT (p50)"), ("p99", "Tail TTFT (p99)"))):
        x0 = LEFT + k * (PW + GAP)
        vals = {a: [r["by_arm"][f"{int(l * 100)}%:{a}"][m] for l in loads] for a, _, _ in ARMS}
        top = max(max(v) for v in vals.values())
        step = nice(top)
        ymax = step * (int(top // step) + 1)
        X = lambda l: x0 + 30 + xs[l] * (PW - 60) / max(1, len(loads) - 1)  # noqa: E731
        Y = lambda v: TOP + PH - v / ymax * PH  # noqa: E731
        out.append(f'<text x="{x0}" y="{TOP - 16}" font-size="14" fill="{INK}">{title}</text>')
        for t in range(0, int(ymax) + 1, step):
            out.append(f'<line x1="{x0}" x2="{x0 + PW}" y1="{Y(t):.1f}" y2="{Y(t):.1f}" stroke="{GRID}" stroke-width="1"/>')
            out.append(f'<text x="{x0 - 8}" y="{Y(t) + 4:.1f}" font-size="11" fill="{INK2}" text-anchor="end">{t}</text>')
        out.append(f'<text x="{x0 - 44}" y="{TOP + PH / 2}" font-size="11" fill="{INK2}" '
                   f'transform="rotate(-90 {x0 - 44} {TOP + PH / 2})" text-anchor="middle">ms</text>')
        for l in loads:
            out.append(f'<text x="{X(l):.1f}" y="{TOP + PH + 20}" font-size="12" fill="{INK}" text-anchor="middle">{int(100 * l)}%</text>')
            out.append(f'<text x="{X(l):.1f}" y="{TOP + PH + 35}" font-size="10" fill="{INK2}" text-anchor="middle">'
                       f'{seeds[l]} seed{"s" if seeds[l] > 1 else ""}</text>')
        out.append(f'<text x="{x0 + PW / 2}" y="{TOP + PH + 54}" font-size="11" fill="{INK2}" text-anchor="middle">'
                   f'Offered load (share of Local capacity)</text>')
        ends = sorted(((vals[a][-1], name, c) for a, name, c in ARMS), reverse=True)
        for a, name, c in ARMS:
            pts = " ".join(f"{X(l):.1f},{Y(v):.1f}" for l, v in zip(loads, vals[a]))
            out.append(f'<polyline points="{pts}" fill="none" stroke="{c}" stroke-width="2"/>')
            for l, v in zip(loads, vals[a]):
                out.append(f'<circle cx="{X(l):.1f}" cy="{Y(v):.1f}" r="4.5" fill="{c}" stroke="#ffffff" stroke-width="2">'
                           f'<title>{name}, {int(100 * l)}% load: {m} {v:.0f} ms</title></circle>')
        # direct end labels, de-collided vertically
        last_y = -1e9
        for v, name, c in ends:
            y = max(Y(v) + 4, last_y + 14)
            last_y = y
            out.append(f'<text x="{X(loads[-1]) + 10:.1f}" y="{y:.1f}" font-size="11" fill="{INK}">{v:.0f} '
                       f'<tspan fill="{INK2}">{name.split(" (")[0]}</tspan></text>')
    lx = 16
    for _, name, c in ARMS:
        out.append(f'<line x1="{lx}" x2="{lx + 18}" y1="{H - 14}" y2="{H - 14}" stroke="{c}" stroke-width="3"/>')
        out.append(f'<text x="{lx + 24}" y="{H - 10}" font-size="12" fill="{INK}">{name}</text>')
        lx += 34 + 7.2 * len(name)
    out.append("</svg>")
    path = Path("docs/figures/e3-ttft-load.svg")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out) + "\n")
    print(path)


if __name__ == "__main__":
    main()
