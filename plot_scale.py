"""Render all settings; common symmetric count scale across panels."""
import json
import sys
from pathlib import Path


def render(summary):
    rows=summary["cells"]
    maximum=max(max(r["wins"],r["losses"]) for r in rows)
    colors=("#b34841","#267366")
    out=['<svg xmlns="http://www.w3.org/2000/svg" width="1140" height="645" viewBox="0 0 1140 645" role="img" aria-labelledby="title desc">',
         '<title id="title">Anticipatory minus ordinary replanning: paired wins and losses</title>',
         '<desc id="desc">At all twelve horizon and sensor settings, the figure counts paired wins and losses separately for three truth groups. Each row has 4,096 starts.</desc>',
         '<rect width="1140" height="645" fill="#fff"/>','<g font-family="sans-serif" fill="#172e43">',
         '<text x="32" y="42" font-size="25" font-weight="bold">Does planning ahead for a replan help?</text>',
         '<text x="32" y="69" font-size="14">Paired starts where choosing the first action anticipatorily changes the realized expected cost. Ties omitted.</text>',
         '<rect x="32" y="86" width="14" height="12" fill="#b34841"/><text x="52" y="97" font-size="13">Worse than ordinary replan</text>',
         '<rect x="254" y="86" width="14" height="12" fill="#267366"/><text x="274" y="97" font-size="13">Better than ordinary replan</text>',
         '<text x="32" y="140" font-size="13" font-weight="bold">Horizon · bin · noise</text>']
    names=[("nominal","Nominal mixture"),("mixed","Mixed friction"),("strong_mixed","Stronger mixed friction")]
    cfgs=sorted({tuple(r[k] for k in ("horizon","width","noise")) for r in rows})
    for i,(h,w,p) in enumerate(cfgs):
        y=171+36*i
        if (h,w,p)==(5,.4,.3):
            out.append(f'<rect x="23" y="{y-18}" width="1081" height="29" rx="4" fill="#edf3f8"/>')
        out.append(f'<text x="32" y="{y}" font-size="13">{h} · {w:.2f} rad/s · {p:.0%}</text>')
        for j,(truth,name) in enumerate(names):
            cx=340+300*j
            if i==0:
                out.append(f'<text x="{cx}" y="140" font-size="15" text-anchor="middle" font-weight="bold">{name}</text>')
            r=next(row for row in rows if tuple(row[k] for k in ("horizon","width","noise","truth"))==(h,w,p,truth))
            out.append(f'<line x1="{cx-110}" x2="{cx+110}" y1="{y-4}" y2="{y-4}" stroke="#e2e7eb"/>')
            out.append(f'<line x1="{cx}" x2="{cx}" y1="{y-11}" y2="{y+3}" stroke="#8797a4"/>')
            for sign,count,c in ((-1,r["losses"],colors[0]),(1,r["wins"],colors[1])):
                length=count*100/maximum
                if count:
                    x=cx-length if sign<0 else cx
                    pos=cx+sign*(length+7)
                    anchor="end" if sign<0 else "start"
                    out.append(f'<rect x="{x:.3f}" y="{y-10}" width="{length:.3f}" height="12" fill="{c}"/>')
                    out.append(f'<text x="{pos:.3f}" y="{y}" text-anchor="{anchor}" font-size="11">{count}</text>')
    out.append('<text x="32" y="624" font-size="13">Shaded row: primary setting. Each row uses the same 4,096 starts. Bars count events, not their cost magnitude.</text>')
    out.append('</g></svg>')
    return '\n'.join(out)+'\n'


if __name__=="__main__":
    src,dst=map(Path,sys.argv[1:])
    dst.write_text(render(json.loads(src.read_text())))
