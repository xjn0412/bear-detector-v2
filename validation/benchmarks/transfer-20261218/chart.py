"""Rebuild the GitHub comparison plot from the unrounded records."""
import math
from pathlib import Path

import csv

COLORS = {"BEAR":"#065F54", "YOLO":"#2359BC", "RT-D":"#A24716", "H2-D":"#8438A8"}


def render(rows):
    elements = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 645" role="img" '
        'aria-labelledby="title desc">',
        '<title id="title">Transfer accuracy and RTX 4090 throughput</title>',
        '<desc id="desc">Box mAP50–95 across fourteen datasets versus images per second. '
        'Higher and farther right are better. The horizontal scale is logarithmic.</desc>',
        '<rect width="1040" height="645" fill="#fff"/>',
        '<g font-family="DejaVu Sans, sans-serif" fill="#152C41">',
    ]

    def text(x, y, s, size=15, color="#152C41", anchor="start", weight=400):
        elements.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                        f'text-anchor="{anchor}" font-weight="{weight}">{s}</text>')

    def line(x1, y1, x2, y2, color="#E1E8EE"):
        elements.append(f'<path d="M{x1} {y1} L{x2} {y2}" stroke="{color}"/>')

    text(44, 45, "Transfer accuracy and throughput", 27, weight=700)
    text(44, 76, "15 models  ·  14 datasets  ·  10-epoch patience  ·  640 × 640  ·  PyTorch on RTX 4090", 16, "#4B6075")
    text(44, 118, "Box mAP50–95", 15, weight=700)
    lo = math.floor((rows[-1]["mean_ap"]-0.25)/2)*2
    hi = math.ceil((rows[0]["mean_ap"]+.5)/2)*2
    x = lambda v: round(92 + math.log(v/42)/math.log(1490/42)*875)
    y = lambda v: round(542 - (v-lo)/(hi-lo)*399)
    for value in range(lo, hi+1, 2):
        line(88, y(value), 973, y(value))
        text(70, y(value)+5, str(value), color="#476076", anchor="end")
    for value in (50, 75, 100, 150, 200, 300, 400, 600, 800, 1000, 1300):
        line(x(value), 143, x(value), 542)
        text(x(value), 569, str(value), color="#476076", anchor="middle")
    text(530, 614, "FP16 images per second at batch 16  ·  log scale", 16, anchor="middle", weight=700)
    points = [(x(r["fp16_ips"]), y(r["mean_ap"]), r["model"]) for r in rows]
    reserved = [(a-12,b-12,a+12,b+12) for a,b,_ in points]
    for a,b,name in points:
        color = COLORS[name[:4]]
        width = 11 * len(name)
        for dy in (0, -23, 23, -43, 43, -64, 64):
            for side in (1, -1):
                tx = a+side*15
                ty = b+dy
                left = tx if side > 0 else tx-width
                right = left+width
                if (left >= 83 and right <= 1010 and 139 <= ty <= 538 and
                    not any(left < r and right > l and ty-12 < d and ty+12 > u
                            for l,u,r,d in reserved)):
                    break
            else:
                continue
            break
        else:
            raise ValueError(f"Reposition label for {name}")
        reserved.append((left,ty-13,right,ty+13))
        if dy:
            line(a,b,tx-side*4,ty,color)
        gap = min(math.hypot(a-x0,b-y0) for x0,y0,other in points if other != name)
        radius = max(3, min(8, int(gap/2)))
        elements.append(f'<circle cx="{a}" cy="{b}" r="{radius}" fill="{color}" stroke="white" stroke-width="2"/>')
        text(tx,ty+5,name,15,color,"start" if side > 0 else "end",700)
    elements.append("</g></svg>")
    return "\n".join(elements)+"\n"


if __name__ == "__main__":
    with open("throughput.csv", newline="", encoding="utf-8") as f:
        rates = {r["model"]:float(r["fp16_ips"]) for r in csv.DictReader(f)}
    with open("summary.csv", newline="", encoding="utf-8") as f:
        rows = [dict(model=r["model"], mean_ap=float(r["mean_ap"]), fp16_ips=rates[r["model"]])
                for r in csv.DictReader(f)]
    Path("tradeoff.svg").write_text(render(rows))
