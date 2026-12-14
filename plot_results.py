"""Render the paired outcome counts as a dependency-free SVG."""
import json
import sys
from pathlib import Path


def draw(result):
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 440" role="img" aria-labelledby="title desc">',
             '<title id="title">Does anticipating replanning improve on ordinary replanning?</title>',
             '<desc id="desc">Paired wins, ties, and losses by sensor bin width and true dynamics.</desc>',
             '<rect width="920" height="440" fill="#fff"/>',
             '<g font-family="sans-serif">',
             '<text x="28" y="43" font-size="24" font-weight="bold" fill="#182235">Anticipating the replan vs. ordinary replanning</text>',
             '<text x="28" y="72" font-size="14" fill="#4b5563">Paired outcomes by velocity bin width. Both planners get the same observation.</text>']
    colors = ('#12645c', '#d8dfe7', '#9c312b')
    for x, color, label in zip((28, 126, 215), colors, ('Win', 'Tie', 'Loss')):
        lines += [f'<rect x="{x}" y="97" width="14" height="14" fill="{color}"/>',
                  f'<text x="{x+20}" y="109" font-size="14" fill="#182235">{label}</text>']
    for col, (condition, label) in enumerate((('in_support', 'Nominal worst case'), ('heldout_mixed', 'Off-model mixed friction'))):
        left = 28 + col * 455
        lines.append(f'<text x="{left}" y="156" font-size="18" font-weight="bold" fill="#182235">{label}</text>')
        for i, row in enumerate(r for r in result["summaries"] if r["condition"] == condition):
            y = 189 + 70*i
            counts = [row["paired_" + k] for k in ('wins', 'ties', 'losses')]
            lines.append(f'<text x="{left}" y="{y}" font-size="14" fill="#182235">{row["width"]:.2f} rad/s</text>')
            x = left
            for n, color in zip(counts, colors):
                w = 392*n/row["starts"]
                lines.append(f'<rect x="{x:.4f}" y="{y+9}" width="{w:.4f}" height="16" fill="{color}"/>')
                x += w
            lines.append(f'<text x="{left}" y="{y+43}" font-size="13" fill="#4b5563">{counts[0]} wins / {counts[1]} ties / {counts[2]} losses</text>')
    lines.extend(['<text x="28" y="419" font-size="13" fill="#4b5563">Win = lower realized objective at the same start. Synthetic experiment, not a physical-control result.</text>',
                  '</g></svg>'])
    return '\n'.join(lines) + '\n'


if __name__ == "__main__":
    source, target = (Path(s) for s in sys.argv[1:])
    target.write_text(draw(json.loads(source.read_text())))
