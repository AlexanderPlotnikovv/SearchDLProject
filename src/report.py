"""Portable experiment reports without plotting or web-server dependencies."""

import csv
import json
from html import escape
from math import ceil, floor, log10, sqrt
from pathlib import Path

from .analysis import lexical_recovery, traces
from .significance import compare, save

MIB = 1024**2


def comparison(results: dict) -> list[dict]:
    """Use recorded sample percentiles and keep the two RSS peaks separate."""
    rows = []
    for name, result in results.items():
        times = result["latency_ms"]
        row = dict(method=name, **result["quality"])
        row.setdefault("ann_recall@100", None)
        for stage in ("index", "end_to_end", "rerank"):
            for percentile in ("p50", "p95"):
                row[f"{stage}_{percentile}_ms"] = times.get(stage, {}).get(percentile)
        row["index_mib"] = sum(result["index_bytes"].values()) / MIB
        for key in ("peak_rss_bytes", "worker_peak_rss_bytes", "mapped_vectors_bytes"):
            value = result.get(key)
            row[key.replace("_bytes", "_mib")] = value / MIB if value is not None else None
        rows.append(row)
    return sorted(rows, key=lambda x: (-x["ndcg@10"], x["end_to_end_p95_ms"]))


def scatter(rows: list[dict], selected: str) -> str:
    """Plot all measured configurations. Focus a table row to isolate its point."""
    xs = [log10(max(row["end_to_end_p95_ms"], 0.001)) for row in rows]
    ys = [row["ndcg@10"] for row in rows]
    left, right = min(xs) - 0.1, max(xs) + 0.1
    low, high = max(0, floor(min(ys)*100)/100 - .01), min(1, ceil(max(ys)*100)/100 + .01)
    parts = ['<svg viewBox="0 0 920 320" role="img" aria-label="Quality versus latency">']
    for i in range(6):
        x, y = 75 + i * 160, 260 - i * 46
        parts.extend([f'<path d="M75 {y}h800 M{x} 30v230" stroke="#dce4ea"/>',
                      f'<text x="64" y="{y+4}" text-anchor="end">{low+(high-low)*i/5:.3f}</text>',
                      f'<text x="{x}" y="281" text-anchor="middle">{10**(left+(right-left)*i/5):.2f}</text>'])
    parts.extend(['<text x="75" y="17">nDCG@10</text>',
                  '<text x="475" y="310" text-anchor="middle">End-to-end p95 (ms, log scale)</text>'])
    for i, row in sorted(enumerate(rows), key=lambda item: item[1]["method"] == selected):
        x = 75 + 800*(xs[i]-left)/(right-left)
        y = 260 - 230*(ys[i]-low)/(high-low)
        radius = sqrt((row["peak_rss_mib"] or 100)/6)
        name = escape(row["method"])
        color = "#c45315" if name == selected else "#036c76"
        parts.append(f'<circle id="p{i}" cx="{x}" cy="{y}" r="{radius}" fill="{color}" '
                     f'fill-opacity=".38" stroke="{color}"><title>{name}</title></circle>')
    return "".join(parts) + "</svg>"


def resources_html(summary: dict) -> str:
    """Summarize hardware, index construction and dev-only vector checks."""
    env = summary["environment"]
    ram = env["ram_bytes"]
    memory = f" · {ram / 1024**3:.1f} GiB RAM" if ram else ""
    parts = [f'<h2>Resources</h2><p>{escape(env["cpu"])}{memory} · '
             f'{escape(summary["device"])} · {summary["threads"]} FAISS threads · '
             f'Python {escape(env["python"])}</p>']
    if summary["build"]:
        parts.append("<table><thead><tr><th>Build stage</th><th>Seconds</th>"
                     "<th>Peak RSS (MiB)</th><th>Files (MiB)</th></tr></thead><tbody>")
        for stage in ("bm25", "encode", "flat", "hnsw", "ivf"):
            build = summary["build"][stage]
            entry = build["stages"][stage]
            rss = build["peak_rss_bytes"]
            value = f"{rss / MIB:.1f}" if rss is not None else "—"
            title = "IVF-Flat + IVF-PQ" if stage == "ivf" else stage
            parts.append(f'<tr><td>{title}</td><td>{entry["seconds"]:.2f}</td>'
                         f'<td>{value}</td><td>{sum(entry["files_bytes"].values()) / MIB:.1f}</td></tr>')
        enc = summary["build"]["encode"]["stages"]["encode"]
        parts.append(f'</tbody></table><p>Encoding took {enc["encode_seconds"]:.2f} s within the '
                     'encode stage. Each build stage ran in a separate process.</p>')
    if summary["vectors"]:
        stats = summary["vectors"]
        norms = stats["corpus_norms"]
        pos, rand = stats["duplicate_cosines"], stats["random_cosines"]
        parts.append(f"""<h2>MiniLM vectors</h2>
<p>{norms['count']:,} corpus vectors · L2 norms {norms['min']:.7f} to {norms['max']:.7f}.
Mean cosine over {pos['count']:,} pairs per group
· <b style="color:#036c76">labeled duplicates {pos['mean']:.3f}</b>
· <b style="color:#c45315">random pairs {rand['mean']:.3f}</b>.</p>
<svg viewBox="0 0 920 180" role="img" aria-label="Cosine similarity histograms">""")
        peak = max(pos["counts"] + rand["counts"])
        for stats, color in ((rand, "#c45315"), (pos, "#036c76")):
            for i, count in enumerate(stats["counts"]):
                h = 132 * count / peak
                parts.append(f'<rect x="{40+21*i}" y="{144-h}" width="20" height="{h}" '
                             f'fill="{color}" opacity=".72"><title>{count} pairs</title></rect>')
        for i in range(5):
            parts.append(f'<text x="{40+i*210}" y="165" text-anchor="middle">{-1+i/2:g}</text>')
        parts.append("</svg>")
    return "".join(parts)


def html(summary: dict) -> str:
    rows, selected = summary["rows"], summary["selection"]["selected"]
    label = "Smoke check" if summary["smoke"] else summary["split"].upper()
    body = [f"""<!doctype html><html lang="en"><meta charset="utf-8">
<title>Quora search · {label}</title>
<style>
body{{font:16px/1.5 system-ui;color:#183748;max-width:1120px;margin:36px auto;padding:0 20px}}
svg{{max-height:360px;width:100%;font-size:13px}}table{{border-collapse:collapse;width:100%;
font-size:14px;font-variant-numeric:tabular-nums}}td,th{{padding:7px;text-align:right;border-bottom:1px solid #dae3e8}}
td:first-child,th:first-child{{text-align:left}}tr:hover,tr:focus{{background:#e2f2ef}}
.selected{{color:#ae450b;font-weight:650}}circle.active{{stroke-width:3;fill-opacity:1}}
</style><h1>Quora duplicate search · {label}</h1>
<p>{summary['queries']} queries · {summary['warmup']} warmups · {summary['timed']} timed requests.
Dev choice <strong class="selected">{escape(selected)}</strong>.</p>
<p>Circle area shows peak main-process RSS. Hover or focus a row to highlight its point.
Worker memory is shown separately. Lower latency and higher nDCG are better.</p>""",
            scatter(rows, selected), '<div style="overflow:auto"><table><thead><tr>']
    columns = ["method", "ndcg@10", "mrr@10", "precision@1", "recall@50", "ann_recall@100",
               "index_p50_ms", "index_p95_ms", "end_to_end_p50_ms", "end_to_end_p95_ms",
               "index_mib", "peak_rss_mib", "worker_peak_rss_mib"]
    titles = ["Method", "nDCG@10", "MRR@10", "Precision@1", "Recall@50", "ANN@100", "Index p50", "Index p95",
              "Total p50", "Total p95", "Index MiB", "RSS MiB", "Worker MiB"]
    body.append("".join(f"<th>{title}</th>" for title in titles) + "</tr></thead><tbody>")
    for i, row in enumerate(rows):
        cls = "selected" if row["method"] == selected else ""
        body.append(f'<tr tabindex="0" data-id="p{i}" class="{cls}">')
        for col in columns:
            value = row[col]
            if isinstance(value, float):
                value = f"{value:.5f}" if "@" in col else f"{value:.2f}"
            body.append("<td>" + (escape(str(value)) if value is not None else "—") + "</td>")
        body.append("</tr>")
    body.append("</tbody></table></div><p>All latency columns use milliseconds. "
                "IVF-PQ rescoring also reads the original vectors through a memory map. "
                "That file is excluded from index sizes.</p>")
    plan = summary["selection"]
    if "hnsw" in plan:
        body.append(f"""<h2>Selection on dev</h2>
<p>The HNSW sweep retained {escape(plan['hnsw'])} with ANN Recall@100 of
{plan['hnsw_recall']:.5f} (target 0.95, shortfall {plan['hnsw_shortfall']:.5f}).
IVF settings below the same target were excluded: {escape(', '.join(plan.get('below_recall', [])) or 'none')}.
Among the remaining dense branches within 0.01 nDCG@10 of the best, {escape(plan['dense'])}
had the lowest index p95. Dense branches share query encoding and text lookup. The final choice
minimizes end-to-end p95 within 0.01 nDCG@10 of the best among BM25, this branch and both hybrids.</p>""")
    body.append("<h2>Paired nDCG@10 differences</h2><table><thead><tr><th>Method</th>"
                "<th>Baseline</th><th>Mean Δ</th><th>95% bootstrap interval</th>"
                "<th>Wins / ties / losses</th><th>Sign test p</th></tr></thead><tbody>")
    for row in summary["paired"]:
        body.append(f"<tr><td>{escape(row['method'])}</td><td>{escape(row['baseline'])}</td>"
                    f"<td>{row['delta_ndcg']:+.5f}</td>"
                    f"<td>{row['ci_low']:+.5f} to {row['ci_high']:+.5f}</td>"
                    f"<td>{row['wins']} / {row['ties']} / {row['losses']}</td>"
                    f"<td>{row['sign_p']:.3g}</td></tr>")
    body.append("</tbody></table><p>Each interval resamples queries with replacement 10,000 times. "
                "The exact sign test counts only queries whose score changed. When few queries "
                "change, trust the counts and the sign test over the interval.</p>")
    lex = summary["lexical_recovery"]
    body.append(f"""<h2>Duplicates found only by BM25</h2>
<p>Of {lex['positives']:,} labeled duplicates, the dense branch missed {lex['missed_by_dense']:,}
in its top 100. BM25 found {lex['found_by_bm25']:,} of them in its top 100
({lex['queries_with_recovery']:,} queries). {lex['in_fused_pool']:,} entered the fused pool,
{lex['in_rrf_top10']:,} reached the RRF top 10 and {lex['in_reranked_top10']:,} the reranked top 10.
RRF removed {lex['dropped_by_rrf']:,} of the {lex['dense_top10']:,} duplicates in the dense top 10.</p>""")
    ce = summary["reranking"]
    body.append(f"""<h2>Reranking the same RRF pool</h2>
<p>Δ nDCG@10 {ce['delta']['ndcg@10']:+.5f}, Δ MRR@10 {ce['delta']['mrr@10']:+.5f},
Δ Precision@1 {ce['delta']['precision@1']:+.5f}.
The reranking stage took {ce['stage_ms']['p50']:.2f} ms at p50 and {ce['stage_ms']['p95']:.2f} ms at p95.
Across the two full runs, end-to-end p50 changed by {ce['end_to_end_delta_ms']['p50']:+.2f} ms and
p95 by {ce['end_to_end_delta_ms']['p95']:+.2f} ms.</p>
<p>{escape(ce['limitation'])}</p>""")
    for case, example in summary["examples"].items():
        r = example["ranks"]
        ranks = (f"BM25 {r['bm25'] or '—'} + dense {r['dense'] or '—'} → "
                 f"RRF {r['fused'] or '—'} → reranked {r['final'] or '—'}")
        body.append(f"<h3>{case.title()} · {escape(example['query'])}</h3>"
                    f"<p>{escape(example['text'])} (ID {escape(example['doc_id'])})<br>{ranks}</p>")
    body.append(resources_html(summary))
    body.append("""<script>
for(const row of document.querySelectorAll('[data-id]')){
 const point=document.getElementById(row.dataset.id);
 row.onmouseenter=row.onfocus=()=>{point.parentNode.append(point);point.classList.add('active')};
 row.onmouseleave=row.onblur=()=>point.classList.remove('active');
}
</script></html>""")
    return "\n".join(body)


def report(run: Path, cfg: dict, results: dict, selection: dict) -> None:
    """Generate an ordered comparison, paired differences, BM25 recovery and query traces."""
    rows = comparison(results)
    name = "rerank_" + selection["dense"]
    ce = results[name]
    rrf = results["rrf_" + selection["dense"]]
    with (run / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    paired_rows = compare(run, selection, cfg["query_ids"])
    save(run / "paired.csv", paired_rows)
    paired = dict(before=ce["before_rerank"], after=ce["quality"], delta=ce["delta"],
                  stage_ms=ce["latency_ms"]["rerank"],
                  end_to_end_delta_ms={p: ce["latency_ms"]["end_to_end"][p]
                                       - rrf["latency_ms"]["end_to_end"][p] for p in ("p50", "p95")},
                  limitation="The cross-encoder was trained on Quora. Overlap with BEIR Quora "
                             "evaluation pairs has not been verified.")
    builds = {p.stem: json.loads(p.read_text()) for p in (run / "build").glob("*.json")}
    vectors = run / "vectors.json"
    environment = json.loads((run / "flat" / "config.json").read_text())["environment"]
    summary = dict(environment=environment, threads=cfg["threads"], device=results["flat"]["device"],
                   vectors=json.loads(vectors.read_text()) if vectors.exists() else None,
                   split=cfg["split"], smoke=cfg["smoke"], queries=cfg["limit"],
                   warmup=cfg["warmup"], timed=cfg["timed"], selection=selection,
                   rows=rows, reranking=paired, paired=paired_rows, build=builds,
                   lexical_recovery=lexical_recovery(run, selection["dense"], cfg),
                   examples=traces(run / name / "rankings.jsonl", cfg))
    (run / "report.html").write_text(html(summary), encoding="utf-8")
    (run / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Dev selection {selection['selected']}. Report saved to {run / 'report.html'}")
