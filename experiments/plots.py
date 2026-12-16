"""Render the published HNSW 128 comparisons from the exported tables."""

import csv
import json
from argparse import ArgumentParser
from math import log10
from pathlib import Path
from xml.sax.saxutils import escape

INK, MUTED, GRID = "#142F48", "#486076", "#DCE6EB"
BLUE, GREEN, GOLD = "#4269B0", "#007A70", "#C05926"


class Chart:
    def __init__(self, title, subtitle, height):
        self.items = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="960" height="{height}" '
            f'viewBox="0 0 960 {height}" role="img"><title>{escape(title)}</title>',
            '<rect width="100%" height="100%" fill="#fff"/>',
            '<g font-family="Arial, Helvetica, sans-serif">',
        ]
        self.text(32, 40, title, 24, bold=True)
        self.text(32, 68, subtitle, 16, MUTED)

    def text(self, x, y, value, size=16, color=INK, anchor="start", bold=False):
        self.items.append(f'<text x="{x:.2f}" y="{y:.2f}" fill="{color}" font-size="{size}" '
                          f'text-anchor="{anchor}" font-weight="{700 if bold else 400}">'
                          f'{escape(str(value))}</text>')

    def bar(self, x, y, w, h, color=GRID):
        self.items.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" '
                          f'height="{h:.2f}" fill="{color}"/>')

    def dot(self, x, y, color):
        self.items.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="6" fill="{color}"/>')

    def save(self, path):
        path.write_text("\n".join(self.items + ["</g></svg>", ""]), encoding="utf-8")


def similarity(data, output):
    c = Chart("Cosine similarity of question pairs", "Cosine bins of width 0.05 across 5,000 dev queries", 370)
    for pct in range(0, 31, 10):
        y = 319 - 7 * pct
        c.text(68, y + 5, f"{pct}%", 14, MUTED, "end")
        c.bar(80, y, 840, 1)
    for i in range(5):
        c.text(80 + 210*i, 345, f"{i/2 - 1:g}", 14, MUTED, "middle")
    for key, label, color, y in [("duplicate_cosines", "Labeled duplicates", GREEN, 140),
                                 ("random_cosines", "Random pairs", BLUE, 171)]:
        dist = data[key]
        for i, count in enumerate(dist["counts"]):
            height = 700 * count / dist["count"]
            c.bar(81 + 21*i, 319-height, 19, height, color)
        c.dot(112, y-5, color)
        c.text(130, y, f"{label}   mean {dist['mean']:.4f}", 16, color, bold=True)
    c.save(output / "similarity.svg")


def tradeoff(quality, latency, output):
    c = Chart("Ranking quality and request latency",
              "Vertical axis shows nDCG@10 on 10,000 queries. Latency uses 1,000 requests.", 424)
    for n in range(74, 90, 2):
        y = 338 - (n-74)*16
        c.bar(76, y, 838, 1)
        c.text(63, y+5, f"{n/100:.2f}", 14, MUTED, "end")
    def xpos(ms):
        return 76 + 838 * log10(ms/3) / log10(160/3)
    for ms in (3, 5, 10, 20, 40, 80, 160):
        x = xpos(ms)
        c.bar(x, 100, 1, 252)
        c.text(x, 374, ms, 14, MUTED, "middle")
    c.text(491, 403, "End-to-end p95 in ms (log scale)", 16, MUTED, "middle")
    for key, label, dx, dy in [
        ("flat", "Flat", 11, 5), ("hnsw_128", "HNSW 128", -12, -16),
        ("ivf_64", "IVF-Flat 64", 0, 27), ("ivfpq_64", "IVF-PQ 64", 12, 6),
        ("ivfpq_64_rescore", "PQ + rescore", 12, 5), ("bm25", "BM25", 12, 5),
        ("rrf_hnsw_128", "RRF", 12, 5), ("rerank_hnsw_128", "RRF + CE", -12, 5)
    ]:
        x = xpos(latency[key]["end_to_end_p95_ms"])
        y = 338 - (quality[key]["ndcg@10"] - .74)*1600
        color = GREEN if key == "hnsw_128" else GOLD if key.startswith(("rrf_", "rerank_")) else BLUE
        c.dot(x, y, color)
        anchor = "middle" if dx == 0 or dy < 0 else "end" if dx < 0 else "start"
        c.text(x+dx, y+dy, label, 16, color, anchor, True)
    c.save(output / "quality-latency.svg")


def compare(path, title, subtitle, rows, columns):
    c = Chart(title, subtitle, 144 + len(rows)*52)
    for j, (name, fmt) in enumerate(columns):
        x = 245 + j*236
        c.text(x, 112, name, 16, MUTED, bold=True)
        maximum = max(values[j] for _, values in rows)
        for i, (label, values) in enumerate(rows):
            y = 152 + i*52
            if j == 0:
                c.text(32, y+5, label, bold=True)
            c.bar(x, y-6, 132, 12, "#EDF2F5")
            c.bar(x, y-6, 132*values[j]/maximum, 12, [BLUE, GREEN, GOLD][j])
            c.text(x+207, y+5, format(values[j], fmt), 16, INK, "end")
    c.save(path)


def render(source, output):
    def table(name):
        with (source / name).open() as f:
            return {r.pop("method"): {k: float(v) for k, v in r.items() if v}
                    for r in csv.DictReader(f)}
    q, t = table("test.csv"), table("latency.csv")
    output.mkdir(parents=True, exist_ok=True)
    similarity(json.loads((source / "vectors.json").read_text()), output)
    tradeoff(q, t, output)
    p95 = ("Total p95 (ms)", ".2f")
    ndcg = ("nDCG@10", ".4f")
    compare(output / "hnsw.svg", "HNSW search depth",
            "ANN Recall@100 measures overlap with exact Flat neighbors.",
            [(f"efSearch {n}", (q[k]["ann_recall@100"], t[k]["index_p95_ms"], t[k]["end_to_end_p95_ms"]))
             for n in (128, 256, 512) for k in [f"hnsw_{n}"]],
            [("ANN Recall@100", ".5f"), ("Index p95 (ms)", ".2f"), p95])
    compare(output / "compression.svg", "IVF compression at 64 probes",
            "Exact rescoring also reads the original 766 MiB vector matrix.",
            [(label, (t[k]["index_mib"], q[k]["ndcg@10"], t[k]["end_to_end_p95_ms"]))
             for label, k in [("IVF-Flat", "ivf_64"), ("IVF-PQ", "ivfpq_64"),
                              ("IVF-PQ + rescore", "ivfpq_64_rescore")]],
            [("Index (MiB)", ".1f"), ndcg, p95])
    compare(output / "cascade.svg", "Adding fusion and reranking to HNSW",
            "Each hybrid uses BM25 and HNSW 128. The cross-encoder reranks the same 50 candidates.",
            [(label, (q[k]["precision@1"], q[k]["ndcg@10"], t[k]["end_to_end_p95_ms"]))
             for label, k in [("HNSW 128", "hnsw_128"), ("RRF", "rrf_hnsw_128"),
                              ("RRF + cross-encoder", "rerank_hnsw_128")]],
            [("Precision@1", ".4f"), ndcg, p95])
    lex = json.loads((source / "lexical_recovery.json").read_text())
    c = Chart("Where BM25 recovered labeled duplicates",
              "The last two rows count query–document pairs from the same fused pool.", 365)
    for i, (label, key) in enumerate([("Missing from HNSW top 100", "missed_by_dense"),
                                      ("Found in BM25 top 100", "found_by_bm25"),
                                      ("Kept in RRF top 50", "in_fused_pool"),
                                      ("RRF top 10", "in_rrf_top10"),
                                      ("Reranked top 10", "in_reranked_top10")]):
        y = 110 + 53*i
        c.text(32, y+6, label, 17, bold=True)
        c.bar(329, y-10, 528*lex[key]/lex["missed_by_dense"], 20, BLUE if i < 3 else GREEN)
        c.text(912, y+6, lex[key], 18, INK, "end", True)
    c.bar(32, 243, 884, 1)
    c.save(output / "recovery.svg")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.source, args.output)
