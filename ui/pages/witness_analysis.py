"""Step 1 · Witness reports: a cited, verified timeline."""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from config.settings import SAMPLE_REPORTS_DIR, get_settings
from core.document_processor import parse_any
from core.embeddings import build_embedder
from core.evaluation import evaluate_multi_run, evaluate_summary, rouge_summary_line
from core.llm_client import get_llm_client
from core.retriever import (
    DPRRetriever,
    EmbeddingRetriever,
    average_retrieval_score,
    benchmark_retrievers,
    benchmark_to_csv,
    chunk_word_counts,
    distinct_witnesses_in_results,
    filter_chunks_by_keyword,
    filter_results_by_min_score,
    project_embeddings_2d,
    retrieval_results_to_csv,
    top_keywords,
)
from core.semantic_chunker import (
    build_chunks,
    category_counts,
    chunks_missing_time,
    chunks_to_csv,
    classify_categories,
    witness_chunk_counts,
)
from core.source_attribution import (
    claims_by_section_status,
    lowest_support_claims,
    strip_unsupported,
    support_rate_label,
    verification_to_csv,
    verify_summary,
)
from core.state import log_activity, reset_module_a
from core.summarizer import (
    DEFAULT_QUERY,
    format_evidence_block,
    generate_no_retrieval_baseline,
    generate_summary,
    sections_with_no_evidence,
    summary_word_count,
)
from core.temporal import count_time_confidences, format_timeline_span
from ui.components import empty, label, page_header, section, source, stats, styled_plot, table
from ui.theme import BAD, BODY, DEBRIS, MUTED, SCAR, tokens

QUESTIONS = [
    DEFAULT_QUERY,
    "What happened before the landslide?",
    "Were there any warning signs?",
    "Was water seepage reported?",
    "What damage was reported?",
]


def _samples() -> list[Path]:
    files = [p for p in SAMPLE_REPORTS_DIR.glob("*")
             if p.suffix.lower() in {".pdf", ".txt"} and "REFERENCE" not in p.name]
    return sorted(files, key=lambda p: ("SCANNED" in p.name.upper(), p.name))


def _ingest(path: Path) -> None:
    settings = get_settings()
    client = get_llm_client()
    reset_module_a()
    with st.spinner("Reading the report"):
        doc = parse_any(path, enable_ocr=True)
        chunks, engine, warns = build_chunks(doc, client)
        embedder = build_embedder(settings)
        st.session_state.update(
            doc=doc, chunks=chunks, chunk_engine=engine, chunk_warnings=warns,
            embedder=embedder, retriever=EmbeddingRetriever(chunks, embedder))
        st.session_state.reports_processed += 1
    log_activity(f"Ingested {path.name}: {len(chunks)} chunks")


def _render_chunk_review(doc, chunks) -> None:
    """Human-in-the-loop review and refinement of witness chunks before retrieval."""
    source(st.session_state.get("chunk_engine") or "deterministic")
    for w in (doc.warnings or []) + (st.session_state.get("chunk_warnings") or []):
        st.caption(f"Note: {w}")

    with st.expander("Review & edit witness chunks (human-in-the-loop)"):
        wc = chunk_word_counts(chunks)
        st.caption(
            f"{len(chunks)} statements · {wc['total_words']:,} total words "
            f"(avg {wc['avg_words']} words/statement, range {wc['min_words']}–{wc['max_words']})."
        )
        kws = top_keywords(chunks, top_n=8)
        if kws:
            kw_text = ", ".join(f"{word} ({cnt})" for word, cnt in kws)
            st.caption(f"Top mentioned words: {kw_text}")
        cats = category_counts(chunks)
        if cats:
            cat_text = ", ".join(f"{k.replace('_', ' ')} ({v})" for k, v in cats.items())
            st.caption(f"Topics found: {cat_text}")
        empty_pg = doc.empty_pages()
        src_counts = doc.source_counts()
        src_text = ", ".join(f"{k}: {v}" for k, v in src_counts.items())
        st.caption(
            f"Pages: {src_text} · Avg {doc.average_chars_per_page} chars/page · "
            f"Tables found: {doc.total_tables}"
            + (f" · Blank pages: {empty_pg}" if empty_pg else "")
        )
        no_time_n = len(chunks_missing_time(chunks))
        time_conf = count_time_confidences([c.statement for c in chunks])
        st.caption(
            f"Statements with no time hint: **{no_time_n}** of {len(chunks)} · "
            + f"{format_timeline_span([c.statement for c in chunks])}"
            + (f" · Time clues: {time_conf}" if time_conf else "")
        )
        w_counts = witness_chunk_counts(chunks)
        if w_counts:
            top_w = ", ".join(f"W{w} ({n})" for w, n in list(w_counts.items())[:6])
            st.caption(f"Most active witnesses: {top_w}")
        page_q = st.text_input(
            "Search inside PDF pages",
            placeholder="Find a word across pages...",
            key=f"pdf_page_search_{doc.filename}",
        )
        if page_q.strip():
            hits = doc.search_pages(page_q)
            if hits:
                st.caption(f"Found on {len(hits)} page(s):")
                for h in hits[:5]:
                    st.caption(f"Page {h['page']}: …{h['snippet']}…")
            else:
                st.caption("No matching text found in the pages.")
        st.download_button(
            "Download all statements (CSV)",
            data=chunks_to_csv(chunks).encode("utf-8"),
            file_name=f"{Path(doc.filename).stem}_chunks.csv",
            mime="text/csv",
            key=f"dl_chunks_csv_{doc.filename}",
        )
        search_kw = st.text_input(
            "Quick filter statements",
            placeholder="Type a word or witness number (e.g. rain, W1)...",
            key=f"chunk_filter_{doc.filename}",
        )
        if search_kw.strip():
            matched = filter_chunks_by_keyword(chunks, search_kw)
            st.caption(f"Showing {len(matched)} of {len(chunks)} matching statements.")
            if matched:
                st.dataframe(
                    pd.DataFrame([
                        {
                            "Witness": c.witness_number,
                            "Identity": c.witness_identity,
                            "Page": c.page_number,
                            "Statement": c.statement,
                        }
                        for c in matched
                    ]),
                    use_container_width=True,
                    hide_index=True,
                )
        st.caption(
            "Verify or refine extracted witness statements and metadata before indexing "
            "(Paper §3.1.1, Fig. 2). Untick a row to exclude it from the vector store."
        )
        df = pd.DataFrame([
            {
                "Use": True,
                "Witness": c.witness_number,
                "Name": c.witness_name,
                "Identity": c.witness_identity,
                "Page": c.page_number,
                "Time": c.time_reference or "",
                "Statement": c.statement,
            }
            for c in chunks
        ])
        edited = st.data_editor(
            df,
            use_container_width=True,
            hide_index=True,
            height=300,
            key=f"chunk_editor_{doc.filename}_{len(chunks)}",
            disabled=["Page"],
        )
        if st.button("Apply chunk edits & rebuild vector index"):
            kept = []
            for chunk, (_, row) in zip(chunks, edited.iterrows()):
                if not bool(row["Use"]):
                    continue
                stmt = str(row["Statement"]).strip()
                if not stmt:
                    continue
                chunk.witness_number = str(row["Witness"]).strip() or chunk.witness_number
                chunk.witness_name = str(row["Name"]).strip() or "Not stated"
                chunk.witness_identity = str(row["Identity"]).strip() or "unspecified"
                chunk.time_reference = str(row["Time"]).strip() or None
                if stmt != chunk.statement:
                    chunk.statement = stmt
                    chunk.categories = classify_categories(stmt)
                kept.append(chunk)
            if not kept:
                st.error("At least one witness statement must remain enabled.")
            else:
                for idx, ch in enumerate(kept, start=1):
                    ch.chunk_id = idx
                st.session_state.chunks = kept
                st.session_state.retriever = EmbeddingRetriever(kept, st.session_state.embedder)
                st.session_state.retrieved = []
                st.session_state.all_scores = None
                st.session_state.embedding_projection = None
                st.session_state.benchmark = None
                st.session_state.summary = None
                st.session_state.baseline_summary = None
                st.session_state.verification = None
                st.session_state.baseline_verification = None
                st.session_state.evaluation = None
                st.session_state.multi_evaluation = None
                log_activity(f"Updated chunks ({len(kept)} kept) and rebuilt vector index")
                st.rerun()


def _render_similarity_curve(all_scores: np.ndarray, chunks, top_k: int) -> None:
    """Plot ranked cosine similarity across all chunks (Paper §3.1.1 / Fig. 11a)."""
    if all_scores is None or len(all_scores) == 0:
        return
    scores = np.asarray(all_scores, dtype=float)
    order = np.argsort(-scores)
    ordered = scores[order]
    labels_x = [
        f"#{i + 1} W{chunks[idx].witness_number}·p{chunks[idx].page_number}"
        for i, idx in enumerate(order)
    ]
    k_idx = min(max(int(top_k), 1), len(ordered)) - 1
    stats([
        (f"{ordered[0]:.3f}", "best cosine score"),
        (f"{ordered[k_idx]:.3f}", f"cutoff score (K={int(top_k)})"),
        (f"{float(np.median(ordered)):.3f}", "median score"),
    ])
    colors = [SCAR if i < int(top_k) else DEBRIS for i in range(len(ordered))]
    fig = go.Figure(go.Bar(x=labels_x, y=ordered, marker_color=colors))
    if 0 < int(top_k) < len(ordered):
        fig.add_vline(
            x=int(top_k) - 0.5,
            line_dash="dot",
            line_color=BAD,
            annotation_text=f"Top-K cutoff (K={int(top_k)})",
        )
    fig.update_layout(
        title="Test retriever: ranked cosine similarity across all chunks",
        xaxis_title="Ranked witness chunks",
        yaxis_title="Cosine similarity",
        showlegend=False,
    )
    styled_plot(fig, height=300, key="sim_curve_plot")


def _render_benchmark(chunks, query: str, top_k: int) -> None:
    """Benchmark Embedding retrieval against BM25 and DPR (Paper §5.1.2, Fig. 11)."""
    with st.expander("Benchmark retrieval methods (Embedding vs BM25 vs DPR)"):
        dpr_stat = DPRRetriever.status()
        include_dpr = st.checkbox(
            "Include DPR (dense passage retrieval)",
            value=dpr_stat.available,
            help=dpr_stat.detail,
        )
        if not dpr_stat.available:
            st.caption(dpr_stat.detail)
        if st.button("Run benchmark"):
            with st.spinner("Benchmarking retrievers"):
                st.session_state.benchmark = benchmark_retrievers(
                    chunks, query, st.session_state.embedder,
                    top_k=int(top_k), include_dpr=include_dpr,
                )
            log_activity("Ran retrieval benchmark (Embedding vs BM25" + (" vs DPR)" if include_dpr else ")"))

        outcomes = st.session_state.get("benchmark")
        if not outcomes:
            empty("Compare semantic embeddings against BM25 (sparse) and DPR (dense) on this query.")
            return

        rows = []
        for o in outcomes:
            if o.available and o.stats:
                rows.append([
                    o.method,
                    f"{o.stats['min']:.3f}",
                    f"{o.stats['max']:.3f}",
                    f"{o.stats['mean']:.3f}",
                    f"{o.stats['std']:.3f}",
                    f"{o.stats['spread']:.3f}",
                    f"{o.stats['zero_fraction']:.0%}",
                    o.note,
                ])
            else:
                rows.append([o.method, "—", "—", "—", "—", "—", "—", o.note])
        table(["Method", "Min", "Max", "Mean", "SD", "Spread", "Zero %", "Note"],
              rows, mono=(1, 2, 3, 4, 5, 6))
        st.download_button(
            "Download benchmark results (CSV)",
            data=benchmark_to_csv(outcomes).encode("utf-8"),
            file_name="retrieval_benchmark.csv",
            mime="text/csv",
            key="dl_benchmark_csv",
        )

        avail = [o for o in outcomes if o.available and len(o.scores) == len(chunks)]
        if avail:
            order = np.argsort(-np.asarray(avail[0].scores))
            x_labels = [f"C{chunks[i].chunk_id} (W{chunks[i].witness_number})" for i in order]
            fig = make_subplots(specs=[[{"secondary_y": True}]])
            palette = [SCAR, DEBRIS, BODY]
            for idx, o in enumerate(avail):
                is_bm25 = o.method.upper().startswith("BM25")
                fig.add_trace(
                    go.Scatter(
                        x=x_labels,
                        y=np.asarray(o.scores)[order],
                        mode="lines+markers",
                        name=o.method,
                        line=dict(color=palette[idx % len(palette)], width=2),
                    ),
                    secondary_y=is_bm25,
                )
            fig.update_layout(
                title="Similarity score distribution across witness chunks (Paper Fig. 11)",
                xaxis_title="Witness chunks (ordered by proposed method)",
            )
            fig.update_yaxes(title_text="Cosine similarity (Embedding / DPR)", secondary_y=False)
            fig.update_yaxes(
                title_text="BM25 score",
                secondary_y=True,
                gridcolor="rgba(0,0,0,0)",
                tickfont=dict(color=MUTED),
            )
            styled_plot(fig, height=340, key="benchmark_plot")


def _render_embedding_map(chunks) -> None:
    """2D semantic embedding projection (Paper §5.1.1, Fig. 8)."""
    with st.expander("2D semantic embedding map (UMAP / PCA, Paper Fig. 8)"):
        anchor = st.text_input(
            "Reference phrase",
            value="landslide failure features",
            key="umap_anchor_phrase",
        )
        if st.button("Project chunk embeddings"):
            with st.spinner("Computing 2D projection"):
                st.session_state.embedding_projection = project_embeddings_2d(
                    st.session_state.retriever, anchor_phrase=anchor.strip() or "landslide failure features"
                )
            log_activity("Computed 2D embedding projection")

        proj = st.session_state.get("embedding_projection")
        if proj is None:
            empty("Visualise how witness statements cluster semantically around the reference phrase.")
            return

        t = tokens()
        fig = go.Figure()
        categories = sorted(set(proj.categories))
        symbols = ["circle", "triangle-up", "triangle-down", "square", "diamond",
                   "triangle-left", "triangle-right", "cross", "hexagon"]
        for i, cat in enumerate(categories):
            idxs = [j for j, c in enumerate(proj.categories) if c == cat]
            fig.add_trace(
                go.Scatter(
                    x=[proj.x[j] for j in idxs],
                    y=[proj.y[j] for j in idxs],
                    mode="markers",
                    name=cat,
                    marker=dict(
                        symbol=symbols[i % len(symbols)],
                        size=10,
                        color=[proj.similarities[j] for j in idxs],
                        coloraxis="coloraxis",
                        line=dict(width=1, color=t["TEXT"]),
                    ),
                    text=[f"{proj.labels[j]}<br>Sim: {proj.similarities[j]:.3f}<br>{proj.snippets[j]}"
                          for j in idxs],
                    hoverinfo="text",
                )
            )
        fig.add_trace(
            go.Scatter(
                x=[proj.anchor_x],
                y=[proj.anchor_y],
                mode="markers+text",
                name=f'"{proj.anchor_phrase}"',
                text=[f'"{proj.anchor_phrase}"'],
                textposition="top center",
                marker=dict(symbol="star", size=16, color=BAD, line=dict(width=1, color=t["TEXT"])),
            )
        )
        fig.update_layout(
            title=f"2D {proj.method} embedding projection of witness chunks",
            xaxis_title="Projected coordinate 1",
            yaxis_title="Projected coordinate 2",
            coloraxis=dict(
                colorscale=[[0.0, "#2b5c8f"], [0.5, SCAR], [1.0, BAD]],
                colorbar=dict(title="Cosine sim"),
            ),
        )
        styled_plot(fig, height=400, key="umap_plot")
        st.caption(proj.note)


def _select_reference_summary(doc) -> str | None:
    """Choose a reference summary without hardcoding the bundled reference for unrelated files."""
    malin_ref = SAMPLE_REPORTS_DIR / "Malin_2014_REFERENCE_SUMMARY.txt"
    is_malin = bool(doc and "malin_2014" in doc.filename.lower())
    options = ["None (reference-free LLM judge only)", "Paste / upload custom reference"]
    if malin_ref.exists():
        options.insert(0 if is_malin else 1, "Bundled Malin 2014 reference")

    choice = st.radio(
        "Reference summary",
        options,
        horizontal=True,
        key=f"eval_ref_choice_{doc.filename if doc else 'none'}",
    )
    if choice == "Bundled Malin 2014 reference" and malin_ref.exists():
        if not is_malin:
            st.warning("Loaded report is not the 2014 Malin demo report — ROUGE/BERTScore against this reference will not be meaningful.")
        return malin_ref.read_text(encoding="utf-8")
    if choice == "Paste / upload custom reference":
        up_ref = st.file_uploader("Upload reference summary (.txt / .md)", type=["txt", "md"], key="eval_ref_file")
        pasted = st.text_area("Or paste reference summary text", height=120, key="eval_ref_text")
        if up_ref is not None:
            return up_ref.getvalue().decode("utf-8", errors="replace")
        return pasted.strip() or None
    return None


def _render_evaluation(doc, results, summary, client, chunks) -> None:
    """Single-run + 5-run stochastic evaluation and full 5-dimension judge table."""
    with st.expander("Score the timeline (ROUGE, BERTScore, LLM-as-a-judge)"):
        reference = _select_reference_summary(doc)
        settings = get_settings()
        source_text = format_evidence_block(results)

        col_s1, col_s2 = st.columns([1, 1])
        if col_s1.button("Score this timeline"):
            with st.spinner("Scoring"):
                st.session_state.evaluation = evaluate_summary(
                    summary.markdown,
                    reference=reference,
                    source_statements=source_text,
                    client=client,
                    bertscore_model=settings.bertscore_model,
                    enable_bertscore=settings.enable_bertscore,
                )
            log_activity("Evaluated summary (ROUGE / BERTScore / Judge)")

        n_runs = 5 if client.available else 1
        if col_s2.button(f"Run {n_runs}-trial evaluation (mean ± SD, Paper §5.1.3)"):
            bar = st.progress(0.0)
            with st.spinner(f"Running {n_runs} evaluation trial(s)"):
                rag_multi = evaluate_multi_run(
                    lambda: generate_summary(results, client, st.session_state.retrieval_query,
                                             reflect=client.available),
                    n_runs=n_runs,
                    method_label=f"RAG ({summary.engine})",
                    reference=reference,
                    source_statements=source_text,
                    client=client,
                    bertscore_model=settings.bertscore_model,
                    enable_bertscore=settings.enable_bertscore,
                    progress=lambda frac: bar.progress(frac),
                )
                multi_list = [rag_multi]
                if client.available:
                    bar2 = st.progress(0.0)
                    base_multi = evaluate_multi_run(
                        lambda: generate_no_retrieval_baseline(
                            chunks, client, st.session_state.retrieval_query
                        ),
                        n_runs=n_runs,
                        method_label="LLM-only (no retrieval)",
                        reference=reference,
                        source_statements=source_text,
                        client=client,
                        bertscore_model=settings.bertscore_model,
                        enable_bertscore=settings.enable_bertscore,
                        progress=lambda frac: bar2.progress(frac),
                    )
                    bar2.empty()
                    multi_list.append(base_multi)
                bar.empty()
                st.session_state.multi_evaluation = multi_list
            log_activity(f"Ran {n_runs}-trial evaluation (Paper Tables 2 & 3)")

        ev = st.session_state.get("evaluation")
        if ev is None:
            empty("Score the summary with ROUGE / BERTScore (if reference supplied) and 5-dimension LLM-as-a-judge.")
        else:
            st.caption(rouge_summary_line(ev))
            metrics = list(ev.rouge) + ([ev.bertscore] if ev.bertscore else [])
            table(["Metric", "Score", "Notes"], [
                [m.name, f"{m.value:.4f}" if m.available and m.value is not None else "—", m.detail]
                for m in metrics], mono=(1,))
            label("LLM-as-a-judge (5 dimensions, 1–5 scale)")
            if ev.judge_available:
                st.caption(f"Mean score: {ev.judge_mean:.2f} / 5 ({ev.judge_model})")
                table(
                    ["Dimension", "Score / 5", "Rationale"],
                    [[dim, str(score), ev.judge_rationales.get(dim, "")]
                     for dim, score in ev.judge_scores.items()],
                    mono=(1,),
                )
            else:
                st.caption(ev.judge_detail)

        multi = st.session_state.get("multi_evaluation")
        if multi:
            label("Multi-run evaluation (mean ± SD, Paper Tables 2 & 3)")
            if not client.available:
                st.caption("Local Mode is deterministic across runs (SD = 0.00). Configure an API key for 5-run stochastic LLM + LLM-only comparison.")
            nlp_rows = []
            for rep in multi:
                row = [rep.method_label] + [m.format_mean_sd(4) for m in rep.nlp_metrics]
                nlp_rows.append(row)
            if multi[0].nlp_metrics:
                table(["Method"] + [m.name for m in multi[0].nlp_metrics],
                      nlp_rows, mono=tuple(range(1, 1 + len(multi[0].nlp_metrics))))
            if any(rep.judge_available for rep in multi):
                j_headers = ["Method"] + [m.name for m in multi[0].judge_metrics]
                j_rows = [
                    [rep.method_label] + [m.format_mean_sd(2) for m in rep.judge_metrics]
                    for rep in multi if rep.judge_available
                ]
                table(j_headers, j_rows, mono=tuple(range(1, len(j_headers))))


def render() -> None:
    page_header("Step 1 of 4", "Witness reports",
                "Load a report, ask a question, get a timeline where every line names its source.")

    section(1, "Load a report")
    left, right = st.columns(2, gap="large")
    with left:
        up = st.file_uploader("Witness report (PDF or text)", type=["pdf", "txt"])
        if up is not None and st.button("Read upload", type="primary"):
            tmp = Path(tempfile.gettempdir()) / f"lsai_{up.name}"
            tmp.write_bytes(up.getbuffer())
            _ingest(tmp)
    with right:
        pick = st.selectbox("Or a sample report", _samples(), format_func=lambda p: p.name)
        if st.button("Use sample"):
            _ingest(pick)
        st.caption("Samples are reconstructions written for this project.")

    doc = st.session_state.get("doc")
    chunks = st.session_state.get("chunks") or []
    if doc is None:
        return
    stats([(doc.page_count, "pages"), (len(chunks), "statements"),
           (len({c.witness_number for c in chunks}), "witnesses")])
    _render_chunk_review(doc, chunks)

    section(2, "Ask a question")
    col_q, col_k = st.columns([4, 1])
    preset = col_q.selectbox("Question", QUESTIONS + ["Custom question..."])
    if preset == "Custom question...":
        query = st.text_input("Custom question", value=DEFAULT_QUERY)
    else:
        query = preset
    top_k = col_k.number_input("Top K", 1, max(len(chunks), 1),
                               min(get_settings().top_k, len(chunks)))

    btn_test, btn_find = st.columns([1, 1])
    if btn_test.button("Test retriever (score all chunks)"):
        st.session_state.all_scores = st.session_state.retriever.score_all(query)
        st.session_state.retrieval_query = query
        st.session_state.benchmark = None
        log_activity(f"Tested retriever over {len(chunks)} chunks")

    if btn_find.button("Find statements", type="primary"):
        st.session_state.all_scores = st.session_state.retriever.score_all(query)
        st.session_state.retrieved = st.session_state.retriever.retrieve(query, top_k=int(top_k))
        st.session_state.retrieval_query = query
        st.session_state.summary = st.session_state.baseline_summary = None
        st.session_state.verification = st.session_state.baseline_verification = None
        st.session_state.evaluation = st.session_state.multi_evaluation = None
        st.session_state.benchmark = None
        log_activity(f"Retrieved Top-{int(top_k)} for: {query[:48]}")

    all_scores = st.session_state.get("all_scores")
    if all_scores is not None and len(all_scores) == len(chunks):
        _render_similarity_curve(all_scores, chunks, int(top_k))

    _render_embedding_map(chunks)
    _render_benchmark(chunks, query, int(top_k))

    results = st.session_state.get("retrieved") or []
    if not results:
        return
    with st.expander(f"{len(results)} closest statements"):
        min_sc = st.slider(
            "Hide statements below score",
            0.0, 1.0, 0.0, 0.05,
            key="min_retrieval_score",
        )
        shown = filter_results_by_min_score(results, min_score=float(min_sc))
        st.caption(
            f"Showing {len(shown)} of {len(results)} · "
            f"Avg score: **{average_retrieval_score(shown):.3f}** · "
            f"Witnesses covered: **{distinct_witnesses_in_results(shown)}**"
        )
        st.dataframe(pd.DataFrame([r.to_row() for r in shown]),
                     use_container_width=True, hide_index=True)
        st.download_button(
            "Download retrieved statements (CSV)",
            data=retrieval_results_to_csv(shown).encode("utf-8"),
            file_name="retrieved_statements.csv",
            mime="text/csv",
            key="dl_retrieved_csv",
        )

    section(3, "Timeline")
    client = get_llm_client()
    col_gen1, col_gen2 = st.columns([1, 1])
    if col_gen1.button("Write timeline (RAG)", type="primary"):
        with st.spinner("Writing"):
            summary = generate_summary(results, client, st.session_state.retrieval_query,
                                       reflect=client.available)
            st.session_state.summary = summary
            st.session_state.verification = verify_summary(
                summary, embedder=st.session_state.embedder)
            st.session_state.evaluation = None
            st.session_state.multi_evaluation = None
        log_activity(f"Generated summary ({summary.engine} engine)")
    if col_gen2.button("Compare with no-retrieval baseline"):
        with st.spinner("Writing baseline without retrieval"):
            base = generate_no_retrieval_baseline(chunks, client, st.session_state.retrieval_query)
            st.session_state.baseline_summary = base
            st.session_state.baseline_verification = verify_summary(
                base, embedder=st.session_state.embedder)
        log_activity(f"Generated no-retrieval baseline ({base.engine})")

    summary = st.session_state.get("summary")
    if summary is None:
        return
    v = st.session_state.get("verification")
    source(summary.engine)
    stats([(f"{v.supported}/{v.total_claims}", "lines backed by their source"),
           (f"{v.support_rate:.0%}", f"support ({support_rate_label(v.support_rate)})")] if v else [])
    empty_secs = sections_with_no_evidence(summary)
    extra_note = f" · No evidence found for: {', '.join(empty_secs)}" if empty_secs else ""
    st.caption(f"Timeline length: **{summary_word_count(summary):,} words**{extra_note}")
    text = strip_unsupported(summary, v) if v and v.flagged else summary.markdown
    st.container(key="summary_doc").markdown(text)
    if v is not None:
        with st.expander("Source check details & CSV"):
            st.download_button(
                "Download source checks (CSV)",
                data=verification_to_csv(summary).encode("utf-8"),
                file_name="verification_checks.csv",
                mime="text/csv",
                key="dl_verification_csv",
            )
            sec_status = claims_by_section_status(summary)
            if sec_status:
                label("Check status by section")
                table(
                    ["Section", "Backed", "Flagged"],
                    [[sec.replace("_", " "), str(d["supported"]), str(d["flagged"])]
                     for sec, d in sec_status.items()],
                    mono=(1, 2),
                )
            weak = lowest_support_claims(summary, limit=3)
            if weak:
                label("Lowest-scoring lines to check first")
                for c in weak:
                    st.caption(f"Score {c.support_score:.2f} · {c.text}")

    base = st.session_state.get("baseline_summary")
    if base is not None:
        bv = st.session_state.get("baseline_verification")
        with st.expander(f"No-retrieval baseline ({base.engine}) — support rate {bv.support_rate:.0%}" if bv else f"No-retrieval baseline ({base.engine})"):
            btext = strip_unsupported(base, bv) if bv and bv.flagged else base.markdown
            st.markdown(btext)

    _render_evaluation(doc, results, summary, client, chunks)
