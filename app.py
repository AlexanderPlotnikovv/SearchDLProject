"""Interactive Quora retrieval demo. Run from the repository root with Streamlit."""

from html import escape
from threading import Lock

import streamlit as st

from src.pipeline import SearchEngine
from src.search import lookup

INDEXES = {"hnsw": "HNSW", "flat": "Flat", "ivf": "IVF-Flat", "ivfpq": "IVF-PQ"}
EXAMPLES = [
    "How can I learn Python fast?",
    "Why is the sky blue?",
    "What is the difference between AI and machine learning?",
]


@st.cache_resource(max_entries=1, show_spinner=False)
def load_engine(method, ef, probes, rescore):
    return SearchEngine(method, ef_search=ef, nprobe=probes, rescore=rescore), Lock()


def run_search(query, method, ef, probes, rescore, rerank):
    engine, lock = load_engine(method, ef, probes, rescore)
    with lock:
        result = engine.search(query, k=50, rerank=rerank)
        texts = {h.row_id: h.text for h in result.hits}
        extra = {h.row_id: h for h in result.bm25[:10] + result.dense[:10]
                 if h.row_id not in texts}
        texts.update(zip(extra, lookup(engine.root, list(extra.values())), strict=True))
    return result, texts


def show_results(result, texts, method, rerank):
    if not result.hits:
        st.info("No matches found. Try another question.")
        return
    times = result.timings_ms
    st.caption(f"{len(result.bm25)} BM25 hits  ·  {len(result.dense)} {INDEXES[method]} hits"
               f"  ·  {len(result.fused)} fused candidates  ·  {times['total']:.1f} ms search time")
    results, compare, latency = st.tabs(["Top matches", "Compare rankings", "Stage timings"])
    with results:
        st.caption("Duplicate scores come from the Quora cross-encoder. Arrows show movement from RRF."
                   if rerank else "Ranked by reciprocal rank fusion (RRF). Higher scores rank first.")
        rows = []
        for rank, hit in enumerate(result.hits[:10], 1):
            delta = hit.rrf_rank - rank
            change = (f"↑ {delta}" if delta > 0 else f"↓ {-delta}" if delta else "–") if rerank else ""
            score = f"{hit.ce_score:.4f}" if rerank else f"{hit.rrf_score:.5f}"
            rows.append(f"""
            <div class="qrow"><b>{rank:02}</b>
            <div><strong>{escape(hit.text)}</strong><br>
            <small>BM25 #{hit.bm25_rank or '—'} &nbsp; · &nbsp; Dense #{hit.dense_rank or '—'}
            &nbsp; · &nbsp; RRF #{hit.rrf_rank} &nbsp; · &nbsp; ID {escape(hit.doc_id)}</small></div>
            <div style="text-align:right"><b>{score}</b><br><small>{change}</small></div></div>""")
        st.html("".join(rows))
    with compare:
        branches = [("BM25", result.bm25), (INDEXES[method], result.dense), ("RRF", result.fused)]
        if rerank:
            branches.append(("Reranked", result.hits))
        st.caption("Each column shows its own top 10. The document ID identifies the same question across rankings.")
        for col, (name, hits) in zip(st.columns(len(branches)), branches):
            col.subheader(name)
            if not hits:
                col.caption("No lexical matches")
            for rank, hit in enumerate(hits[:10], 1):
                col.html(f'<div class="qitem"><small>#{rank} · ID {escape(hit.doc_id)}</small>'
                         f'<br>{escape(texts[hit.row_id])}</div>')
    with latency:
        for key, label in [("bm25", "BM25"), ("dense", "Query encoding + dense retrieval"),
                           ("fusion", "Reciprocal rank fusion"), ("lookup", "SQLite lookup"),
                           ("rerank", "Cross-encoder")]:
            if key == "rerank" and not rerank:
                continue
            st.progress(min(1., times[key] / max(times["total"], 1e-9)),
                        text=f"{label} · {times[key]:.2f} ms")
        st.caption("Single request. First use includes model loading. Index loading and extra text "
                   "lookups for the comparison view are excluded.")


def main():
    st.set_page_config(page_title="Quora · Duplicate search", layout="wide")
    st.html("""<style>
    .block-container{max-width:1120px;padding-top:3.6rem}
    .qrow,.qitem{padding:16px 0;border-bottom:1px solid #d5e1de;overflow-wrap:anywhere}
    .qrow{display:grid;grid-template-columns:2rem 1fr 5rem;gap:.6rem;font-size:1.04rem}
    .qrow b,.qitem small{color:#08695e;font-variant-numeric:tabular-nums}
    .qrow small{color:#566a70;font-size:.81rem}
    </style><strong style="letter-spacing:.14em;color:#08695e;font-size:12px">QUORA / BEIR</strong>""")
    st.title("Find duplicate questions")
    st.write("Search English questions by wording and meaning. Compare how each method ranks the matches.")
    with st.sidebar:
        st.header("Search settings")
        method = st.selectbox("Dense index", list(INDEXES), format_func=INDEXES.get)
        ef = st.select_slider("efSearch", [128, 256, 512]) if method == "hnsw" else 128
        probes = st.select_slider("nprobe", [8, 32, 64], value=32) if method.startswith("ivf") else 32
        rescore = method == "ivfpq" and st.toggle("Exact rescoring", value=True,
                                                help="Rescore up to 1,000 candidates with original vectors.")
        rerank = st.toggle("Cross-encoder", value=True, help="Rerank the top 50 fused candidates.")
        st.divider()
        st.caption("RETRIEVAL")
        st.write("BM25 + MiniLM · 100 each")
        st.caption("FUSION")
        st.write("RRF · up to 50")
        st.caption("FINAL RANKING")
        st.write("Quora DistilRoBERTa · 10" if rerank else "RRF · 10")
    st.session_state.setdefault("question", EXAMPLES[0])
    with st.form("search"):
        query = st.text_input("Question", key="question", max_chars=512).strip()
        submitted = st.form_submit_button("Search", type="primary")
    st.caption("Or run an example")
    def select_example(example):
        st.session_state.question = example
    for col, label, example in zip(st.columns(3), ["Learning Python", "Sky color", "AI vs. ML"], EXAMPLES):
        if col.button(label, on_click=select_example, args=(example,), use_container_width=True):
            submitted = True
    settings = (method, ef, probes, rescore, rerank)
    if submitted:
        st.session_state.pop("last", None)
        if not query:
            st.warning("Enter a question first.")
            return
        try:
            with st.spinner("Searching Quora…"):
                result, texts = run_search(query, *settings)
            st.session_state.last = (query, settings, result, texts)
        except (OSError, RuntimeError, ValueError) as exc:
            st.error(str(exc))
            st.info("Check the indexes and model cache. For a missing cross-encoder, "
                    "disable reranking or run `python -m src.rerank --download`.")
            return
    if "last" in st.session_state:
        previous, options, result, texts = st.session_state.last
        if options != settings or previous != query:
            st.info("Press Search to apply the new settings.")
        else:
            show_results(result, texts, method, rerank)


if __name__ == "__main__":
    main()
