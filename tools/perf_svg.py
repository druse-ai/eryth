#!/usr/bin/env python3
"""Draw the speed charts: decode and prefill tok/s by prompt length, one panel each (two scales, so two charts,
never a dual axis), one SVG per machine. Static SVG for GitHub, dark only. The charts are specified by
tools/canon_publish.py from the published rows (docs/bench/canon-2026-12-17.jsonl); only numbers measured on the
public, pinned prompts go here (docs/benchmarks.md section 1).

  tools/perf_svg.py              # same as tools/canon_publish.py: redraws every chart (and the generated docs)
"""
import sys

# Categorical slots, fixed per engine in every chart (dark steps of the palette's slots 1-6). Bars are drawn in the
# order a chart lists its series; the README order (s0, s5, s4, s3, s2) passes the adjacent-pair colour-vision checks.
#   s0 eryth speculative exact  s1 mlx-vlm  s2 llama.cpp  s3 filliptm  s4 mometal  s5 eryth --exact-plain
# Dark only. An SVG shown as <img> sees the OS color scheme, not the page's (GitHub in dark theme on a light-mode
# Mac rendered the light variant: white chart on a dark page), so there is no light variant.
STYLE = """<style>
.surf{fill:#191919}.ink{fill:#efefef}.ink2{fill:#9c9c9c}.grid{stroke:#2e2e2e}.s0{fill:#338ced}.s1{fill:#e76624}
.s2{fill:#00a888}.s3{fill:#d28e05}.s4{fill:#e24d8b}.s5{fill:#0aac23}
</style>"""
INK, INK2, GRID, SURF = "ink", "ink2", "grid", "surf"
W, H, PW, PH, PX0, PY0 = 900, 384, 360, 220, 70, 90


def nice_max(v):
    for m in (10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000):
        if v <= m * 4:
            return m * 4, m
    return v, v / 4


def bar(x, y0, w, h, color):
    """Vertical bar anchored at the baseline y0, 4px rounded top."""
    r = min(4, h / 2, w / 2)
    top = y0 - h
    return (f'<path d="M{x:.1f},{y0:.1f} V{top + r:.1f} Q{x:.1f},{top:.1f} {x + r:.1f},{top:.1f} '
            f'H{x + w - r:.1f} Q{x + w:.1f},{top:.1f} {x + w:.1f},{top + r:.1f} V{y0:.1f} Z" class="{color}"/>')


def panel(c, name, ox):
    d = c["data"][name]
    PROMPTS, SERIES = c["prompts"], c["series"]
    vmax, step = nice_max(max(v for s in d.values() for v in s if v is not None))
    y0 = PY0 + PH
    out = [f'<text x="{ox}" y="{PY0 - 16}" font-size="14" font-weight="600" class="{INK}">{name}, tok/s</text>']
    for k in range(5):
        y = y0 - PH * k / 4
        out.append(f'<line x1="{ox}" x2="{ox + PW}" y1="{y:.1f}" y2="{y:.1f}" class="{GRID}" stroke-width="1"/>')
        out.append(f'<text x="{ox - 8}" y="{y + 4:.1f}" font-size="11" text-anchor="end" class="{INK2}">'
                   f'{int(step * k):,}</text>')
    gw = PW / len(PROMPTS)
    bw = min(28, (gw - 24 - 2 * (len(SERIES) - 1)) / len(SERIES))  # >=24px between groups
    for i, p in enumerate(PROMPTS):
        cx = ox + gw * (i + 0.5)
        out.append(f'<text x="{cx:.1f}" y="{y0 + 18}" font-size="12" text-anchor="middle" class="{INK2}">{p}</text>')
        for j, (s, color) in enumerate(SERIES):
            x = cx - (len(SERIES) * bw + 2 * (len(SERIES) - 1)) / 2 + j * (bw + 2)  # 2px surface gap between bars
            v = d[s][i]
            if v is None:
                out.append(f'<text x="{x + bw / 2:.1f}" y="{y0 - 6}" font-size="10" text-anchor="middle" '
                           f'class="{INK2}">n/m</text>')
                continue
            out.append(bar(x, y0, bw, PH * v / vmax, color))
    out.append(f'<text x="{ox + PW / 2}" y="{y0 + 36}" font-size="11" text-anchor="middle" class="{INK2}">'
               f'prompt tokens</text>')
    return out


def draw(path, c):
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
             f'font-family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif">',
             STYLE, f'<rect width="{W}" height="{H}" rx="6" class="{SURF}"/>',
             f'<text x="{PX0 - 50}" y="24" font-size="13" class="{INK}">{c["title"]}</text>']
    lx = PX0 - 50
    for s, color in c["series"]:                               # legend, top left
        parts.append(f'<rect x="{lx}" y="38" width="12" height="12" rx="2" class="{color}"/>')
        parts.append(f'<text x="{lx + 18}" y="48" font-size="12" class="{INK}">{s}</text>')
        lx += 18 + 6.6 * len(s) + 24
    parts.append(f'<text x="{PX0 - 50}" y="{H - 12}" font-size="11" class="{INK2}">'
                 f'{c.get("note", "n/m = not measured; greedy, 128 tokens")}</text>')
    parts += panel(c, "Decode", PX0)
    parts += panel(c, "Prefill", PX0 + PW + 90)
    parts.append("</svg>")
    open(path, "w").write("\n".join(parts) + "\n")


def main():
    import canon_publish
    canon_publish.render()


if __name__ == "__main__":
    main()
