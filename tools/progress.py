#!/usr/bin/env python3
"""LeetGPU progress graph — OTW style (terminal green on black).
Reads README.md (status) + git history (timestamps), emits progress.html + PROGRESS.md.
Run from /home/jaherrero/leetgpu-solutions."""
import json, re, subprocess, datetime, os

def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, cwd=os.getcwd()).stdout.strip()

# parse README progress rows: | num | name | Diff | slug | cuda | harness | sm90 | sm100 | triton | pytorch | mojo |
rows = []
inprog = False
for line in open('README.md'):
    if line.startswith('## '):
        inprog = (line.strip() == '## Progress')
        continue
    if inprog:
        m = re.match(r'^\|\s*(\d+)\s*\|\s*([^|]+)\|\s*(Easy|Medium|Hard)\s*\|\s*([^|]+)\|(.*)$', line.strip())
        if m:
            num, name, diff, slug, rest = m.groups()
            cells = [c.strip() for c in rest.split('|')]
            def st(c): return 1 if c.startswith('done') else 0
            rows.append(dict(num=int(num), name=name.strip(), diff=diff, slug=slug.strip(),
                             cuda=st(cells[0]) if cells else 0,
                             triton=st(cells[4]) if len(cells)>4 else 0,
                             pytorch=st(cells[5]) if len(cells)>5 else 0,
                             mojo=st(cells[6]) if len(cells)>6 else 0))

# first-commit timestamps per slug (phase 1 = solution.cu, phase 2 = triton.py)
def first_ts(path):
    out = sh(f"git log --reverse --format=%at -- {path}")
    return int(out.splitlines()[0]) if out else None

for r in rows:
    s = r['slug']
    r['t_cuda'] = first_ts(f"solutions/{s}/solution.cu") or first_ts(f"solutions/{s}/")
    r['t_p2']   = first_ts(f"solutions/{s}/triton.py")

allts = []
for r in rows:
    if r.get('t_cuda'): allts.append(r['t_cuda'])
    if r.get('t_p2'): allts.append(r['t_p2'])
t0 = min(allts); t1 = max(allts)
span = t1 - t0

def x(ts):  # fraction 0..1
    return (ts - t0) / span

def dt(ts):
    return datetime.datetime.fromtimestamp(ts, datetime.timezone.utc)

# ---------- cumulative series by difficulty ----------
series = {'Easy': [], 'Medium': [], 'Hard': []}
for diff in ('Easy','Medium','Hard'):
    ev = sorted([r['t_cuda'] for r in rows if r['diff']==diff and r['cuda']], key=lambda v: v)
    total = sum(1 for r in rows if r['diff']==diff)
    pts = []
    n = 0
    for ts in ev:
        n += 1
        pts.append((ts, n))
    series[diff] = pts
    series[diff + '_total'] = total

# phase-2 cumulative (all solved-in-p2 rows, any difficulty)
p2ev = sorted([(r['t_p2'], r['diff']) for r in rows if r['triton'] and r['t_p2']], key=lambda v: v[0])

# ---------- svg helpers ----------
def path(points, color, width=2.2, area=False, yscale=None, ymax=1.0):
    if not points:
        return ''
    d = f"M {points[0][0]:.2f} {points[0][1]:.2f}"
    for p in points[1:]:
        d += f" L {p[0]:.2f} {p[1]:.2f}"
    if area and len(points) > 1:
        d += f" L {points[-1][0]:.2f} {0:.2f} L {points[0][0]:.2f} {0:.2f} Z"
    return f'<path d="{d}" fill="{"rgba(51,255,102,0.08)" if area else "none"}" stroke="{color}" stroke-width="{width}"/>'

DIFFCOL = {'Easy': '#33ff66', 'Medium': '#ffd233', 'Hard': '#ff5f56'}

def build_chart(title, points, colors, ylabels, W=940, H=300, padl=52, padr=14, padt=26, padb=34):
    """points: list of (tfrac, y01) per series; colors: list; ylabels for gridlines."""
    pw = W - padl - padr
    ph = H - padt - padb
    def X(f): return padl + f * pw
    def Y(v): return padt + (1 - v) * ph
    out = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{title}">']
    out.append(f'<rect x="0" y="0" width="{W}" height="{H}" fill="#000"/>')
    # grid + y labels
    for v in ylabels:
        y = Y(v)
        out.append(f'<line x1="{padl}" y1="{y:.1f}" x2="{W-padr}" y2="{y:.1f}" stroke="#123a1f" stroke-width="1"/>')
        out.append(f'<text x="{padl-8}" y="{y+4:.1f}" fill="#1fae4a" font-size="12" text-anchor="end" font-family="ui-monospace, Menlo, monospace">{int(v*100)}%</text>')
    # x ticks: 8 time marks
    for i in range(9):
        f = i / 8
        tx = X(f)
        ts = t0 + f * span
        lab = dt(ts).strftime('%d/%m %H:%M')
        out.append(f'<line x1="{tx:.1f}" y1="{padt}" x2="{tx:.1f}" y2="{H-padb}" stroke="#0f1f0f" stroke-width="1"/>')
        out.append(f'<text x="{tx:.1f}" y="{H-padb+16}" fill="#1fae4a" font-size="11" text-anchor="middle" font-family="ui-monospace, Menlo, monospace">{lab}</text>')
    # axis frame
    out.append(f'<rect x="{padl}" y="{padt}" width="{pw}" height="{ph}" fill="none" stroke="#14532d"/>')
    for pts, col in zip(points, colors):
        if not pts: continue
        mapped = [(X(f), Y(v)) for (f, v) in pts]
        out.append(path(mapped, col, area=True))
        out.append(path(mapped, col))
    # title
    out.append(f'<text x="{padl}" y="{padt-8}" fill="#eaffea" font-size="14" font-family="ui-monospace, Menlo, monospace">{title}</text>')
    out.append('</svg>')
    return '\n'.join(out)

# chart 1: per-difficulty CUDA solve rate
def cum_series(diff):
    ev = sorted(r['t_cuda'] for r in rows if r['diff']==diff and r['cuda'])
    tot = sum(1 for r in rows if r['diff']==diff)
    pts = []
    for ts in ev:
        pts.append((x(ts), (len([e for e in ev if e <= ts]) / tot)))
    return pts

chart1 = build_chart(
    'CUDA phase — solve rate by difficulty (cumulative % of that tier)',
    [cum_series(d) for d in ('Easy','Medium','Hard')],
    [DIFFCOL[d] for d in ('Easy','Medium','Hard')],
    [0.0, 0.25, 0.5, 0.75, 1.0])

# chart 2: phase-2 stacked cumulative
p2ev_by = {'Easy': [], 'Medium': [], 'Hard': []}
for ts, diff in p2ev:
    p2ev_by[diff].append(ts)
def p2_cum(up_to_diff):
    diffs = ['Easy'] + (['Medium'] if up_to_diff >= 1 else []) + (['Hard'] if up_to_diff >= 2 else [])
    allts = sorted(t for d in diffs for t in p2ev_by[d])
    tot = sum(len(p2ev_by[d]) for d in diffs)
    pts = []
    for ts in allts:
        pts.append((x(ts), len([e for e in allts if e <= ts]) / tot))
    return pts
p2_total = len(p2ev)
p2pts = p2_cum(2)
chart2 = build_chart(
    f'Phase 2 — Triton+PyTorch+Mojo completions (cumulative, {p2_total}/147)',
    [p2pts],
    ['#7dff9e'],
    [0.0, 0.25, 0.5, 0.75, 1.0])

# ---------- legend ----------
def legend(items):
    out = []
    for col, lab in items:
        out.append(f'<span class="lg"><span class="sw" style="background:{col}"></span>{lab}</span>')
    return ' '.join(out)

# ---------- bars ----------
def bars():
    out = []
    for diff in ('Easy','Medium','Hard'):
        tot = sum(1 for r in rows if r['diff']==diff)
        c = sum(r['cuda'] for r in rows if r['diff']==diff)
        t = sum(r['triton'] for r in rows if r['diff']==diff)
        py = sum(r['pytorch'] for r in rows if r['diff']==diff)
        mj = sum(r['mojo'] for r in rows if r['diff']==diff)
        def bar(v, tot, col):
            pct = 100.0 * v / tot
            return (f'<div class="bwrap"><span class="blab">{v}/{tot}</span>'
                    f'<div class="bar"><div style="width:{pct:.1f}%;background:{col}"></div></div></div>')
        out.append(f'''<div class="tier">
<div class="tierhead" style="color:{DIFFCOL[diff]}">{diff} <span class="dim">({tot})</span></div>
<table class="btable">
<tr><td class="dim">CUDA</td>{bar(c, tot, DIFFCOL[diff])}</tr>
<tr><td class="dim">Triton</td>{bar(t, tot, '#7dff9e')}</tr>
<tr><td class="dim">PyTorch</td>{bar(py, tot, '#7dff9e')}</tr>
<tr><td class="dim">Mojo</td>{bar(mj, tot, '#7dff9e')}</tr>
</table></div>''')
    return '\n'.join(out)

now = dt(t1)
n_cuda = sum(r['cuda'] for r in rows)
n_p2 = sum(r['triton'] for r in rows)
html = f'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LeetGPU — 147 challenges on GB10, progress</title>
<style>
  :root {{ --green:#33ff66; --dim:#1fae4a; --bg:#050805; --panel:#0a0f0a; }}
  * {{ box-sizing: border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--green);
         font-family: ui-monospace, "SF Mono", Menlo, Consolas, monospace; }}
  .wrap {{ max-width: 1020px; margin: 0 auto; padding: 24px 16px 48px; }}
  h1 {{ font-size: 22px; margin: 0 0 4px; font-weight: 700; }}
  .sub {{ color: var(--dim); font-size: 13px; margin-bottom: 16px; line-height:1.5; }}
  .term {{ background:#000; border:1px solid #14532d; border-radius:8px;
          box-shadow: 0 0 24px rgba(51,255,102,.12), inset 0 0 60px rgba(51,255,102,.04);
          padding: 16px; margin: 14px 0; }}
  svg {{ width: 100%; height: auto; display:block; }}
  .stat {{ display:flex; flex-wrap:wrap; gap:10px; margin:10px 0 2px; }}
  .cell {{ background:var(--panel); border:1px solid #14532d; border-radius:6px; padding:8px 14px; }}
  .cell .v {{ font-size:20px; font-weight:700; }}
  .cell .k {{ color:var(--dim); font-size:11px; }}
  .lg {{ color:#b6ffc7; font-size:12px; margin-right:14px; display:inline-flex; align-items:center; gap:6px; }}
  .sw {{ width:14px; height:4px; display:inline-block; }}
  .legend {{ margin:4px 0 10px; }}
  .tier {{ display:inline-block; vertical-align:top; width:230px; margin:6px 12px 6px 0; }}
  .tierhead {{ font-size:14px; font-weight:700; margin-bottom:4px; }}
  .dim {{ color:var(--dim); }}
  table.btable {{ border-collapse:collapse; font-size:12px; }}
  table.btable td {{ padding:2px 4px; }}
  table.btable td:first-child {{ width:58px; }}
  .bwrap {{ display:flex; align-items:center; gap:8px; }}
  .blab {{ width:44px; text-align:right; color:#b6ffc7; }}
  .bar {{ height:6px; background:#0f1f0f; border-radius:3px; overflow:hidden; flex:1; }}
  .bar > div {{ height:100%; }}
  footer {{ color:var(--dim); font-size:12px; margin-top:18px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>LeetGPU — 147 challenges, solved live on a GB10</h1>
  <div class="sub">Every level solved against the live GB10 (sm_121, CUDA 13.0) in
  <code>solutions/</code>, then re-implemented in Triton, PyTorch and Modular Mojo
  (Phase 2). Data: <code>README.md</code> progress table + git history, rendered
  {now.strftime('%Y-%m-%d %H:%M UTC')} by <code>tools/progress.py</code>.
  Style follows <a href="https://jaher.github.io/overthewire-solutions/">overthewire-solutions</a>.</div>

  <div class="term">
    <div class="stat">
      <div class="cell"><div class="v">{n_cuda}/147</div><div class="k">CUDA done-verified</div></div>
      <div class="cell"><div class="v">{n_p2}/147</div><div class="k">Phase 2 (Triton+PyTorch+Mojo)</div></div>
      <div class="cell"><div class="v">{p2_total}</div><div class="k">slugs in 3 languages</div></div>
      <div class="cell"><div class="v">{(t1-t0)/3600:.0f} h</div><div class="k">first solve → last commit</div></div>
    </div>
    {chart1}
    <div class="legend">{legend([(DIFFCOL[d], d + ' CUDA') for d in ('Easy','Medium','Hard')])}</div>
    {chart2}
    <div class="legend">{legend([('#7dff9e', 'Phase-2 slug (triton.py first seen)')])}</div>
  </div>

  <div class="term">
    <div class="tierhead" style="color:#eaffea">Status by tier</div>
    {bars()}
  </div>

  <footer>Generated from git + README — no manual numbers. Regenerate: <code>python3 tools/progress.py</code></footer>
</div>
</body>
</html>
'''
open('progress.html', 'w').write(html)

# ---------- PROGRESS.md (OTW-style log) ----------
lines = ['# LeetGPU solve progress', '',
         'Live solves on GB10 (sm_121, CUDA 13.0.88), recorded in git. '
         'Format: # | challenge | difficulty | solved (UTC) | status.',
         '',
         '| # | Challenge | Diff | Solved (UTC) | Status |',
         '|---|---|---|---|---|']
for r in sorted(rows, key=lambda r: (r['diff'], r['num'])):
    st = 'done-verified' if r['cuda'] else '—'
    p2 = ''
    if r['triton'] and r['t_p2']:
        p2 = f' · P2 {dt(r["t_p2"]).strftime("%d/%m %H:%M")}'
    lines.append(f"| {r['num']} | {r['name']} | {r['diff'][0]} | "
                 f"{dt(r['t_cuda']).strftime('%Y-%m-%d %H:%M')}{p2} | {st} |")
open('PROGRESS.md', 'w').write('\n'.join(lines) + '\n')
print('wrote progress.html + PROGRESS.md')
print('cuda', n_cuda, 'p2', n_p2, 'p2_total', p2_total)
