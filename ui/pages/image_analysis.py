"""Photograph (Module B): segmentation, scale, geometry and volume."""
from __future__ import annotations

import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from config.settings import SAMPLE_IMAGES_DIR, get_settings
from core.geometry_calculator import (
    SOIL_DENSITIES_T_M3,
    GeometryError,
    angle_sensitivity_table,
    angle_table_to_csv,
    classify_landslide_size,
    compare_perspectives,
    compute_geometry,
    correction_factor,
    density_for_material,
    estimate_error_for_scale_change,
    estimate_excavator_hours,
    estimated_mass_tonnes,
    geometry_summary_bullets,
    horizontal_pixel_scale,
    scale_ratio_warning,
    vertical_pixel_scale,
    volume_conversions,
)
from core.llm_client import get_llm_client
from core.photo_check import check_photo, image_aspect_label, image_resolution_warning
from core.monte_carlo import (
    mc_plain_text_summary,
    sample_count_warning,
    simulate_from_ensemble,
    simulate_parametric,
    uncertainty_confidence_label,
    volume_range_summary,
)
from core.reference_detection import (
    ReferenceObject,
    build_llm_ensemble,
    detect_coco_objects,
    format_reference_summary,
    manual_library_for,
    propose_from_coco,
    reference_oversight_warnings,
    select_median_reference,
)
from core.state import log_activity, reset_module_b
from core.yolo_segmentation import (
    DEBRIS_CLASS,
    SCAR_CLASS,
    bbox_from_mask,
    keep_largest_component,
    mask_solidity_warning,
    model_status,
    render_overlay,
    segment_image,
    touches_image_border,
)
from ui.components import empty, formula, label, page_header, section, source, stats, styled_plot
from ui.theme import DEBRIS, SCAR, tokens

#: Photographs in which the fine-tuned model segments BOTH a scar and debris,
#: which is what the geometry chain needs. They are listed first so the default
#: selection runs the whole pipeline rather than stopping at a missing scar.
_WITH_SCAR_AND_DEBRIS = (
    "Phakding_Himalayan_Slide",
    "Amami_Urban_Slope_Failure",
    "Kyoto_R477_Slope_Debris",
)


def _sample_images() -> list[Path]:
    files = [
        p for p in SAMPLE_IMAGES_DIR.glob("*")
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]
    return sorted(
        files, key=lambda p: (not p.name.startswith(_WITH_SCAR_AND_DEBRIS), p.name)
    )


def _run_segmentation(path: Path, conf: float) -> None:
    reset_module_b()
    with st.spinner("Segmenting"):
        seg = segment_image(path, conf=conf)
        try:
            coco = detect_coco_objects(str(path), conf=0.30)
        except Exception:  # noqa: BLE001 - the gate must never block a valid photo
            coco = []
    verdict = check_photo(seg, coco)
    if not verdict.ok:
        st.session_state.photo_rejected = (verdict.title, verdict.message)
        log_activity(f"Rejected {path.name}: {verdict.title}")
        return
    st.session_state.image_path = str(path)
    st.session_state.segmentation = seg
    st.session_state.coco_candidates = coco
    st.session_state.images_processed += 1
    log_activity(f"Segmented {path.name}: {len(seg.detections)} instance(s)")


def _upload_section() -> None:
    settings = get_settings()
    ms = model_status(settings)

    section(1, "Segment the photograph", "Find the landslide scar and the debris.")
    if ms.kind == "fine-tuned-landslide":
        source("model", "the authors' released weights")
    elif ms.available:
        st.error(f"These weights are not a landslide model. {ms.detail}")
    else:
        st.error(ms.detail)
        return

    left, right = st.columns(2, gap="large")
    with left:
        uploaded = st.file_uploader("Site photograph", type=["jpg", "jpeg", "png"])
        if uploaded is not None and st.button("Segment upload", type="primary"):
            tmp = Path(tempfile.gettempdir()) / f"lsai_{uploaded.name}"
            tmp.write_bytes(uploaded.getbuffer())
            _run_segmentation(tmp, st.session_state.get("seg_conf", settings.yolo_conf))
            st.rerun()
    with right:
        samples = _sample_images()
        if samples:
            choice = st.selectbox("Or a sample photograph", samples, format_func=lambda p: p.name)
            if st.button("Use sample"):
                _run_segmentation(choice, st.session_state.get("seg_conf", settings.yolo_conf))
                st.rerun()
            st.caption("Openly licensed photographs from Wikimedia Commons.")
    st.slider("Confidence threshold", 0.05, 0.90, float(settings.yolo_conf), 0.05,
              key="seg_conf", help="The paper uses 0.25.")


def _segmentation_section() -> None:
    seg = st.session_state.get("segmentation")
    if seg is None:
        return

    stats([
        (f"{seg.best_confidence(SCAR_CLASS):.2f}" if seg.has_scar else "none", "scar confidence",
         "" if seg.has_scar else "warn"),
        (f"{seg.best_confidence(DEBRIS_CLASS):.2f}" if seg.has_debris else "none",
         "debris confidence", "" if seg.has_debris else "warn"),
        (f"{seg.mask_area(DEBRIS_CLASS):,}", "debris pixels"),
        (len(seg.detections), "instances"),
    ])

    overlay = render_overlay(seg)
    st.image(overlay, use_container_width=True,
             caption=f"{Path(seg.image_path).name} · amber = scar, blue = debris")
    orient = image_aspect_label(seg.image_width, seg.image_height)
    st.caption(
        f"Photo size: {seg.image_width} × {seg.image_height} px ({orient}) · "
        f"Scar covers {seg.coverage_percent(SCAR_CLASS):.1f}% · "
        f"Debris covers {seg.coverage_percent(DEBRIS_CLASS):.1f}% of the photo."
    )
    res_warn = image_resolution_warning(seg.image_width, seg.image_height)
    if res_warn:
        st.warning(res_warn)
    for det in seg.active():
        fill_warn = mask_solidity_warning(det)
        if fill_warn:
            st.caption(f"Heads up: {fill_warn}")
        if touches_image_border(det.mask):
            st.caption(
                f"Heads up: the {det.class_name} mask touches the photo edge, "
                "so part of it may be cut off."
            )

    with st.expander("Edit instances"):
        st.caption("Untick an instance to leave it out of the geometry.")
        editor = st.data_editor(
            pd.DataFrame([d.to_row() for d in seg.detections]),
            use_container_width=True, hide_index=True, key="det_editor",
            disabled=["#", "Class", "Confidence", "Width (px)", "Height (px)", "Mask area (px)"],
        )
        changed = False
        for det, (_, row) in zip(seg.detections, editor.iterrows()):
            if bool(row["Use"]) != det.enabled:
                det.enabled = bool(row["Use"])
                changed = True
            new_box = (float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"]))
            # The table rounds coordinates to 0.1 px; only a larger change is an edit.
            if any(abs(n - o) > 0.06 for n, o in zip(new_box, det.bbox)):
                det.bbox = new_box
                changed = True
        if changed:
            st.session_state.geometry = None
            st.session_state.monte_carlo = None
            st.caption("Edited. Recompute the geometry below.")
        if st.button("Remove speckle"):
            removed = 0
            for det in seg.detections:
                cleaned = keep_largest_component(det.mask)
                if cleaned.sum() < det.mask.sum():
                    removed += int(det.mask.sum() - cleaned.sum())
                    det.mask = cleaned
                    nb = bbox_from_mask(cleaned)
                    if nb:
                        det.bbox = nb
            st.caption(f"Removed {removed:,} stray pixels, as the paper does by hand (§5.2.2).")
            log_activity("Cleaned speckle from segmentation masks")

    if not seg.has_scar:
        st.warning("No scar found, so the scar height and the volume cannot be computed. "
                   "Try a lower threshold or a photo that shows the whole scar.")
    if seg.has_debris and (seg.best_confidence(DEBRIS_CLASS) or 0.0) < 0.6:
        st.warning(
            "Human oversight recommended (Paper §5.3): YOLO debris mask confidence is below 0.60. "
            "Inspect for over- or under-segmentation, edit instances, or run 'Remove speckle' above."
        )


def _plot_reference_frequencies(ensemble: dict) -> None:
    """Plot identified reference-object frequency bar charts (Paper Figs. 14–19)."""
    cols = st.columns(2)
    for col, role, color in ((cols[0], "vertical", SCAR), (cols[1], "horizontal", DEBRIS)):
        refs = [r for r in (ensemble.get(role) or []) if getattr(r, "enabled", True)]
        if not refs:
            continue
        counts = Counter(r.name for r in refs)
        names, freqs = zip(*counts.most_common())
        fig = go.Figure(go.Bar(x=list(names), y=list(freqs), marker_color=color))
        fig.update_layout(
            title=f"{role.title()} reference objects ({len(refs)} active)",
            yaxis_title="Count",
            showlegend=False,
        )
        with col:
            styled_plot(fig, height=240, key=f"ref_freq_{role}")


def _llm_references(seg, client, settings) -> None:
    if not client.available:
        st.info("Needs a vision-capable LLM. Set OPENAI_API_KEY, or use another method.")
        return
    st.caption(f"Model: `{settings.vision_model}` · Endpoint: `{settings.openai_base_url}`")
    n_runs = st.number_input("Runs (the paper uses 30)", 1, 50, settings.llm_ensemble_size)
    st.caption(f"Up to {int(n_runs) * 6} vision API calls.")
    if st.button("Run", type="primary", key="run_llm_refs"):
        bar = st.progress(0.0)
        ensemble = {}
        client._last_error = None
        for axis_i, role in enumerate(("vertical", "horizontal")):
            def cb(frac, ok, role=role, axis_i=axis_i):
                bar.progress((axis_i + frac) / 2, text=f"{role}: {ok} responses")
            ensemble[role] = build_llm_ensemble(
                seg.image_path, role, client, seg.image_width, seg.image_height,
                n=int(n_runs), progress=cb,
            )
        bar.empty()
        st.session_state.llm_ensemble = ensemble
        st.session_state["llm_ensemble_error"] = client.last_error
        refs = [
            m for m in (select_median_reference(v) for v in ensemble.values()) if m is not None
        ]
        if refs:
            found_roles = {r.role for r in refs}
            kept = [r for r in (st.session_state.references or []) if r.role not in found_roles]
            st.session_state.references = kept + refs
        st.session_state.geometry = None
        st.session_state.monte_carlo = None
        log_activity(f"LLM ensemble: {len(ensemble.get('vertical', []))} vertical / "
                     f"{len(ensemble.get('horizontal', []))} horizontal responses")

    err = st.session_state.get("llm_ensemble_error")
    ensemble = st.session_state.get("llm_ensemble") or {}
    if err and not any(ensemble.values()):
        st.error(f"Vision LLM call failed: {err}")
        return
    if "llm_ensemble" in st.session_state and st.session_state.llm_ensemble and not any(ensemble.values()):
        st.warning("The vision model did not identify a clear reference object in this image. "
                   "Try another photograph, or set the scale using Manual / Object detector.")
        return
    if not any(ensemble.values()):
        return

    missing_axes = [role for role in ("vertical", "horizontal") if not ensemble.get(role)]
    if missing_axes:
        st.warning(
            f"No {', '.join(missing_axes)} reference object was found by the vision model. "
            "You can set that axis separately in Manual mode or try more runs."
        )

    _plot_reference_frequencies(ensemble)

    st.caption("Inspect individual ensemble runs and untick outlier detections (Paper §5.2.1) before applying.")
    updated_any = False
    for role, refs in ensemble.items():
        if not refs:
            continue
        active_n = sum(1 for r in refs if getattr(r, "enabled", True))
        label(f"{role.title()}: {active_n} active of {len(refs)} returned ({int(n_runs)} requested)")
        df = pd.DataFrame([
            {"Use": getattr(r, "enabled", True), **r.to_row()} for r in refs
        ])
        edited = st.data_editor(
            df,
            use_container_width=True,
            hide_index=True,
            height=220,
            key=f"ensemble_editor_{role}_{len(refs)}",
            disabled=[c for c in df.columns if c != "Use"],
        )
        for r, (_, row) in zip(refs, edited.iterrows()):
            if bool(row["Use"]) != getattr(r, "enabled", True):
                r.enabled = bool(row["Use"])
                updated_any = True
    if st.button("Apply ensemble selection (median reference)") or updated_any:
        chosen = [
            m for m in (select_median_reference(v) for v in ensemble.values()) if m is not None
        ]
        if chosen:
            st.session_state.references = chosen
            st.session_state.geometry = None
            st.session_state.monte_carlo = None
            log_activity("Updated reference objects to median of active ensemble responses")
            st.rerun()


def _coco_references(seg, settings) -> None:
    st.caption("Everyday objects found by a COCO detector, sized with published averages. "
               "Not a measurement.")
    if st.button("Find objects"):
        with st.spinner("Detecting"):
            proposals, candidates, notes = propose_from_coco(
                seg.image_path, weights=settings.coco_weights)
        st.session_state["coco_proposals"] = proposals
        st.session_state["coco_notes"] = notes
        st.session_state["coco_candidates"] = candidates
    for note in st.session_state.get("coco_notes") or []:
        st.caption(note)
    proposals = st.session_state.get("coco_proposals") or []
    if proposals:
        st.dataframe(pd.DataFrame([p.to_row() for p in proposals]),
                     use_container_width=True, hide_index=True)
        if st.button("Use these"):
            st.session_state.references = list(proposals)
            st.session_state.geometry = None
            st.session_state.monte_carlo = None
            log_activity("Adopted COCO-derived reference objects")
            st.rerun()


# Default (nominal, low, high, (x1_frac, y1_frac, x2_frac, y2_frac)) for Custom
# manual references: vertical starts tall & narrow, horizontal starts wide & short
# so both boxes and their pixel W x H are clearly distinct.
_MANUAL_DEFAULTS: dict[str, tuple[float, float, float, tuple[float, float, float, float]]] = {
    "vertical": (1.70, 1.60, 1.80, (0.10, 0.50, 0.16, 0.78)),
    "horizontal": (4.50, 4.00, 5.00, (0.25, 0.65, 0.58, 0.74)),
}


def _matching_coco_box(pick: str, role: str):
    """Return the best COCO candidate matching a preset like 'car (vertical)'."""
    suffix = f" ({role})"
    if not pick.endswith(suffix):
        return None
    target_cls = pick[: -len(suffix)]
    candidates = [
        c for c in (st.session_state.get("coco_candidates") or [])
        if c.class_name == target_cls
    ]
    if not candidates:
        return None

    def score(c):
        extent = (c.bbox[3] - c.bbox[1]) if role == "vertical" else (c.bbox[2] - c.bbox[0])
        return c.confidence * (max(extent, 0.0) ** 0.5)

    return max(candidates, key=score)


def _init_manual_role_state(role: str, seg) -> None:
    """Seed manual widget session-state keys once per image so presets can update them."""
    def_nom, def_lo, def_hi, (fx1, fy1, fx2, fy2) = _MANUAL_DEFAULTS[role]
    w, h = float(seg.image_width), float(seg.image_height)
    defaults = {
        f"lib_{role}": "Custom",
        f"name_{role}": "",
        f"dim_{role}": float(def_nom),
        f"low_{role}": float(def_lo),
        f"high_{role}": float(def_hi),
        f"x1_{role}": round(w * fx1, 1),
        f"y1_{role}": round(h * fy1, 1),
        f"x2_{role}": round(w * fx2, 1),
        f"y2_{role}": round(h * fy2, 1),
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _on_manual_object_change(role: str) -> None:
    """Sync Name, real-world size, bounds, and COCO bbox when 'Known object' changes."""
    pick = st.session_state.get(f"lib_{role}", "Custom")
    library = manual_library_for(role)
    if pick != "Custom" and pick in library:
        nom, lo, hi, _note = library[pick]
        st.session_state[f"name_{role}"] = pick
        st.session_state[f"dim_{role}"] = float(nom)
        st.session_state[f"low_{role}"] = float(lo)
        st.session_state[f"high_{role}"] = float(hi)
        match = _matching_coco_box(pick, role)
        if match is not None:
            bx1, by1, bx2, by2 = match.bbox
            st.session_state[f"x1_{role}"] = round(float(bx1), 1)
            st.session_state[f"y1_{role}"] = round(float(by1), 1)
            st.session_state[f"x2_{role}"] = round(float(bx2), 1)
            st.session_state[f"y2_{role}"] = round(float(by2), 1)
    else:
        def_nom, def_lo, def_hi, _ = _MANUAL_DEFAULTS[role]
        st.session_state[f"name_{role}"] = ""
        st.session_state[f"dim_{role}"] = float(def_nom)
        st.session_state[f"low_{role}"] = float(def_lo)
        st.session_state[f"high_{role}"] = float(def_hi)


def _manual_box_picker(seg) -> None:
    """Interactive Plotly image allowing drag-to-select box coordinates for manual objects."""
    target = st.radio(
        "Drag a rectangle on the photo below to set coordinates for:",
        ["vertical", "horizontal"],
        format_func=lambda r: f"{r.title()} object ({'Height y2-y1' if r == 'vertical' else 'Width x2-x1'})",
        horizontal=True,
        key="manual_draw_role",
    )

    with Image.open(seg.image_path) as im:
        rgb = np.asarray(im.convert("RGB"))

    fig = go.Figure()
    fig.add_trace(go.Image(z=rgb, hovertemplate="x: %{x:.0f} px<br>y: %{y:.0f} px<extra></extra>"))
    # Invisible corner markers ensure Plotly exposes Cartesian box selection reliably.
    fig.add_trace(
        go.Scatter(
            x=[0, seg.image_width],
            y=[0, seg.image_height],
            mode="markers",
            marker=dict(opacity=0, size=1),
            hoverinfo="skip",
            showlegend=False,
        )
    )

    for role, color, dash in (("vertical", "#e2a75a", "solid"), ("horizontal", "#7fa6c4", "dash")):
        bx1 = float(st.session_state[f"x1_{role}"])
        by1 = float(st.session_state[f"y1_{role}"])
        bx2 = float(st.session_state[f"x2_{role}"])
        by2 = float(st.session_state[f"y2_{role}"])
        fig.add_shape(
            type="rect",
            x0=bx1, y0=by1, x1=bx2, y1=by2,
            line=dict(color=color, width=2, dash=dash),
        )
        fig.add_annotation(
            x=bx1, y=max(0.0, by1 - 6),
            text=f"{role}: {abs(bx2 - bx1):.0f}×{abs(by2 - by1):.0f} px",
            showarrow=False,
            xanchor="left",
            font=dict(color=color, size=11),
            bgcolor="rgba(16, 18, 22, 0.72)",
        )

    fig.update_xaxes(range=[0, seg.image_width], showgrid=False, zeroline=False, title_text="x (px)")
    fig.update_yaxes(
        range=[seg.image_height, 0],
        scaleanchor="x",
        scaleratio=1,
        showgrid=False,
        zeroline=False,
        title_text="y (px)",
    )
    fig.update_layout(
        dragmode="select",
        margin=dict(l=10, r=10, t=10, b=10),
        height=420,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )

    event = st.plotly_chart(
        fig,
        width="stretch",
        key="manual_box_picker",
        on_select="rerun",
        selection_mode="box",
    )
    boxes = getattr(getattr(event, "selection", None), "box", None) or []
    if boxes:
        latest = boxes[-1]
        xs = latest.get("x") or []
        ys = latest.get("y") or []
        if len(xs) >= 2 and len(ys) >= 2:
            nx1 = round(max(0.0, min(float(xs[0]), float(xs[1]))), 1)
            nx2 = round(min(float(seg.image_width), max(float(xs[0]), float(xs[1]))), 1)
            ny1 = round(max(0.0, min(float(ys[0]), float(ys[1]))), 1)
            ny2 = round(min(float(seg.image_height), max(float(ys[0]), float(ys[1]))), 1)
            drawn = (target, nx1, ny1, nx2, ny2)
            if nx2 - nx1 >= 2.0 and ny2 - ny1 >= 2.0 and st.session_state.get("_last_plotly_box") != drawn:
                st.session_state["_last_plotly_box"] = drawn
                st.session_state[f"x1_{target}"] = nx1
                st.session_state[f"y1_{target}"] = ny1
                st.session_state[f"x2_{target}"] = nx2
                st.session_state[f"y2_{target}"] = ny2
                st.rerun()


def _manual_references(seg) -> None:
    st.caption("Select or draw separate vertical (Height) and horizontal (Width/Length) objects. "
               "The lower and upper bounds become the Monte Carlo range.")
    for role in ("vertical", "horizontal"):
        _init_manual_role_state(role, seg)

    _manual_box_picker(seg)

    for role in ("vertical", "horizontal"):
        library = manual_library_for(role)
        with st.expander(f"{role.title()} object", expanded=True):
            pick = st.selectbox(
                "Known object",
                ["Custom"] + list(library),
                key=f"lib_{role}",
                on_change=_on_manual_object_change,
                args=(role,),
            )
            note = library[pick][3] if pick != "Custom" and pick in library else ""
            match = _matching_coco_box(pick, role) if pick != "Custom" else None
            if match is not None:
                st.caption(
                    f"Auto-matched COCO detection for '{match.class_name}' "
                    f"(confidence {match.confidence:.2f}). Adjust by dragging on the photo or editing coordinates."
                )
            elif pick != "Custom":
                st.caption("Drag a box on the photo above (or type x1, y1, x2, y2) to match this object in the image.")

            name = st.text_input("Name", key=f"name_{role}")
            c1, c2, c3 = st.columns(3)
            dim = c1.number_input(
                f"{'Height' if role == 'vertical' else 'Length'} (m)",
                0.01, 500.0, step=0.05, key=f"dim_{role}",
            )
            low = c2.number_input("Lower (m)", 0.01, 500.0, step=0.05, key=f"low_{role}")
            high = c3.number_input("Upper (m)", 0.01, 500.0, step=0.05, key=f"high_{role}")
            b1, b2, b3, b4 = st.columns(4)
            x1 = b1.number_input("x1 (px)", 0.0, float(seg.image_width), key=f"x1_{role}")
            y1 = b2.number_input("y1 (px)", 0.0, float(seg.image_height), key=f"y1_{role}")
            x2 = b3.number_input("x2 (px)", 0.0, float(seg.image_width), key=f"x2_{role}")
            y2 = b4.number_input("y2 (px)", 0.0, float(seg.image_height), key=f"y2_{role}")

            box_w = float(x2 - x1)
            box_h = float(y2 - y1)
            if box_w > 0 and box_h > 0:
                extent = box_h if role == "vertical" else box_w
                axis_label = "Height (y2 - y1)" if role == "vertical" else "Width (x2 - x1)"
                scale_sym = "s_v" if role == "vertical" else "s_h"
                st.caption(
                    f"Box size: **{box_w:.1f} px (W) × {box_h:.1f} px (H)** · "
                    f"Uses {axis_label} = {extent:.1f} px → {scale_sym} = {dim / extent:.5f} m/px"
                )

            if st.button(f"Set {role} object", key=f"set_{role}"):
                other_role = "horizontal" if role == "vertical" else "vertical"
                other_ref = next(
                    (r for r in (st.session_state.references or []) if r.role == other_role),
                    None,
                )
                same_box = False
                same_wh = False
                if other_ref is not None:
                    ox1, oy1, ox2, oy2 = other_ref.bbox
                    ow, oh = ox2 - ox1, oy2 - oy1
                    same_box = (
                        abs(x1 - ox1) < 1.0
                        and abs(y1 - oy1) < 1.0
                        and abs(x2 - ox2) < 1.0
                        and abs(y2 - oy2) < 1.0
                    )
                    same_wh = abs(box_w - ow) < 1.0 and abs(box_h - oh) < 1.0

                if not name.strip():
                    st.error("Name the object. No size is assumed for an unnamed object.")
                elif box_h <= 0 or box_w <= 0:
                    st.error("The box needs a positive width and height.")
                elif same_box or same_wh:
                    st.error(
                        f"The {role} box has the same Width × Height ({box_w:.1f} × {box_h:.1f} px) "
                        f"as the {other_role} box. Select or draw a different object for each axis."
                    )
                else:
                    ref = ReferenceObject(
                        role=role, name=name.strip(), bbox=(x1, y1, x2, y2),
                        dimension_m=dim, dimension_low=min(low, dim),
                        dimension_high=max(high, dim), confidence=10.0,
                        reasoning=note or "Entered manually by the engineer.",
                        source="manual",
                    )
                    others = [r for r in (st.session_state.references or []) if r.role != role]
                    st.session_state.references = others + [ref]
                    st.session_state.geometry = None
                    st.session_state.monte_carlo = None
                    log_activity(f"Set manual {role} reference: {name}")
                    st.rerun()


def _reference_section() -> None:
    seg = st.session_state.get("segmentation")
    if seg is None:
        return
    settings = get_settings()
    client = get_llm_client()

    section(2, "Set the scale",
            "One vertical and one horizontal object of known size turn pixels into metres.")
    # A radio, not tabs: number inputs rerun the script and tab state can be lost.
    method = st.radio("Method", ["Manual", "Multimodal LLM (paper)", "Object detector"],
                      horizontal=True, key="ref_method", label_visibility="collapsed")
    if method == "Manual":
        _manual_references(seg)
    elif method == "Object detector":
        _coco_references(seg, settings)
    else:
        _llm_references(seg, client, settings)

    refs = st.session_state.get("references") or []
    if refs:
        label("Reference objects in use")
        st.dataframe(pd.DataFrame([r.to_row() for r in refs]),
                     use_container_width=True, hide_index=True)
        for r in refs:
            source(r.source, f"{r.role}: {r.name}")
            st.caption(format_reference_summary(r))
            for w in r.warnings + reference_oversight_warnings(r):
                st.warning(w)
        v_ref = next((r for r in refs if r.role == "vertical"), None)
        h_ref = next((r for r in refs if r.role == "horizontal"), None)
        if v_ref and h_ref and v_ref.pixel_scale and h_ref.pixel_scale:
            ratio_warn = scale_ratio_warning(v_ref.pixel_scale, h_ref.pixel_scale)
            if ratio_warn:
                st.warning(ratio_warn)
        extra = [(f"{r.role}: {r.name}", r.bbox,
                  (237, 237, 237) if r.role == "vertical" else (224, 121, 107)) for r in refs]
        st.image(render_overlay(seg, extra_boxes=extra), use_container_width=True,
                 caption="Reference boxes: white = vertical, red = horizontal")


def _geometry_section() -> None:
    seg = st.session_state.get("segmentation")
    refs = st.session_state.get("references") or []
    if seg is None:
        return

    section(3, "Geometry and volume")
    formula("V<sub>d</sub> = A<sub>pixel</sub> · s<sub>v</sub> · s<sub>h</sub> · "
            "H<sub>d,ave</sub> · α")
    settings = get_settings()

    vertical = next((r for r in refs if r.role == "vertical"), None)
    horizontal = next((r for r in refs if r.role == "horizontal"), None)
    if vertical is None or horizontal is None:
        empty("Set both a vertical and a horizontal object first.")
        return

    col_a, col_b, col_c = st.columns(3)
    perspective = col_a.selectbox("Photo taken from", ["ground", "above"])
    angle = col_b.number_input("Debris angle α (°)", 1.0, 89.0,
                               float(settings.debris_deposition_angle_deg), 1.0,
                               disabled=(perspective == "above"),
                               help="The paper uses 25°.")
    col_c.number_input("Correction 1/sin α", value=round(correction_factor(perspective, angle), 4),
                       disabled=True, format="%.4f")

    if st.button("Compute", type="primary"):
        try:
            s_v = vertical_pixel_scale(vertical.dimension_m, vertical.bbox)
            s_h = horizontal_pixel_scale(horizontal.dimension_m, horizontal.bbox)
            st.session_state.geometry = compute_geometry(
                scar_bbox=seg.union_bbox(SCAR_CLASS), debris_bbox=seg.union_bbox(DEBRIS_CLASS),
                debris_area_px=seg.mask_area(DEBRIS_CLASS),
                s_v=s_v, s_h=s_h, perspective=perspective, deposition_angle_deg=angle,
            )
            st.session_state.monte_carlo = None
            log_activity("Computed landslide geometry")
        except GeometryError as exc:
            st.error(str(exc))

    geom = st.session_state.get("geometry")
    if geom is None:
        return
    stats([
        (f"{geom.scar_height_m:.1f} m", "scar height"),
        (f"{geom.scar_width_m:.1f} m", "scar width"),
        (f"{geom.debris_height_avg_m:.2f} m", "average debris depth"),
        (f"{geom.debris_volume_m3:,.0f} m³", "debris volume"),
    ])
    material = st.selectbox(
        "Soil / debris type (for mass estimate)",
        list(SOIL_DENSITIES_T_M3.keys()),
        key="geom_soil_type",
    )
    density = density_for_material(material)
    size_label = classify_landslide_size(geom.debris_volume_m3)
    mass_t = estimated_mass_tonnes(geom.debris_volume_m3, density_t_m3=density)
    conv = volume_conversions(geom.debris_volume_m3)
    exc_hours = estimate_excavator_hours(geom.debris_volume_m3)
    comp = compare_perspectives(geom)
    st.caption(
        f"Estimated size class: **{size_label}** · "
        f"Approx. debris mass (at {density:.1f} t/m³): **{mass_t:,.0f} tonnes** · "
        f"Scar area: **{geom.scar_area_m2:,.1f} m²** · "
        f"About **{conv['truck_loads']:,.0f} dump truck loads** (10 m³ each) · "
        f"Roughly **{exc_hours:,.1f} excavator hours** to clear"
    )
    st.caption(
        f"If taken from overhead: **{comp['overhead_m3']:,.0f} m³** · "
        f"If taken from ground level ({geom.deposition_angle_deg:g}°): **{comp['ground_m3']:,.0f} m³**"
    )
    err10 = estimate_error_for_scale_change(geom.debris_volume_m3, pct=10.0)
    st.caption(
        f"If both reference sizes are off by 10%, volume swings from "
        f"**{err10['low_m3']:,.0f}** to **{err10['high_m3']:,.0f} m³**."
    )
    with st.expander("Plain-language summary & slope angle table"):
        for bullet in geometry_summary_bullets(geom):
            st.caption(f"• {bullet}")
        st.dataframe(pd.DataFrame(angle_sensitivity_table(geom)), use_container_width=True, hide_index=True)
        st.download_button(
            "Download slope angle table (CSV)",
            data=angle_table_to_csv(geom).encode("utf-8"),
            file_name="slope_angle_sensitivity.csv",
            mime="text/csv",
            key="dl_angle_table_csv",
        )
    with st.expander("Calculation steps"):
        st.dataframe(pd.DataFrame(geom.steps()), use_container_width=True, hide_index=True)
        import json

        st.download_button(
            "Download geometry (JSON)",
            data=json.dumps(geom.to_dict(), indent=2).encode("utf-8"),
            file_name="landslide_geometry.json",
            mime="application/json",
        )
    for w in geom.warnings:
        st.warning(w)


def _plot_distribution_hist(dist, ci_level: float, color: str, key: str) -> None:
    """Plot one Monte Carlo distribution with median and CI markers."""
    if dist.samples.size == 0:
        empty(f"No valid samples for {dist.name}.")
        return
    t = tokens()
    lo, hi = dist.ci(ci_level)
    fig = go.Figure(go.Histogram(x=dist.samples, nbinsx=60, marker_color=color, opacity=0.85))
    fig.add_vline(x=dist.median, line_color=t["TEXT"], line_width=1.5, annotation_text="median")
    fig.add_vline(x=lo, line_dash="dot", line_color=t["BODY"])
    fig.add_vline(x=hi, line_dash="dot", line_color=t["BODY"])
    fig.update_layout(
        title=f"{dist.name} (median {dist.median:,.1f} {dist.unit})",
        xaxis_title=dist.unit,
        yaxis_title="count",
        showlegend=False,
    )
    styled_plot(fig, height=260, key=key)


def _monte_carlo_section() -> None:
    geom = st.session_state.get("geometry")
    seg = st.session_state.get("segmentation")
    refs = st.session_state.get("references") or []
    if geom is None or seg is None:
        return

    section(4, "Uncertainty", "Repeat the calculation many times to get a range.")
    ensemble = st.session_state.get("llm_ensemble") or {}
    v_ens = [r for r in (ensemble.get("vertical") or []) if getattr(r, "enabled", True)]
    h_ens = [r for r in (ensemble.get("horizontal") or []) if getattr(r, "enabled", True)]
    has_ensemble = bool(v_ens) and bool(h_ens)
    modes = (["LLM ensemble (paper)"] if has_ensemble else []) + ["Monte Carlo"]
    mode = st.radio("Mode", modes, horizontal=True, label_visibility="collapsed")
    col_a, col_b = st.columns(2)
    n_samples = col_a.number_input("Samples", 1000, 200000,
                                   get_settings().monte_carlo_samples, 1000)
    tolerance = col_b.number_input("Box tolerance (px)", 0.0, 200.0, 10.0, 1.0,
                                   disabled=mode.startswith("LLM"))

    if st.button("Run", type="primary", key="run_mc"):
        common = dict(scar_bbox=seg.union_bbox(SCAR_CLASS),
                      debris_bbox=seg.union_bbox(DEBRIS_CLASS),
                      debris_area_px=seg.mask_area(DEBRIS_CLASS),
                      perspective=geom.perspective,
                      deposition_angle_deg=geom.deposition_angle_deg,
                      n_samples=int(n_samples))
        try:
            with st.spinner("Sampling"):
                if mode.startswith("LLM"):
                    mc = simulate_from_ensemble(v_ens, h_ens, **common)
                else:
                    mc = simulate_parametric(
                        vertical_ref=next(r for r in refs if r.role == "vertical"),
                        horizontal_ref=next(r for r in refs if r.role == "horizontal"),
                        bbox_tolerance_px=float(tolerance), **common)
            st.session_state.monte_carlo = mc
            log_activity(f"Monte Carlo ({mc.mode}): {mc.n_valid:,} valid samples")
        except GeometryError as exc:
            st.error(str(exc))

    mc = st.session_state.get("monte_carlo")
    if mc is None:
        return
    source(mc.mode)
    lo, hi = mc.debris_volume.ci(mc.ci_level)
    stats([
        (f"{mc.debris_volume.median:,.0f} m³", "median volume"),
        (f"{lo:,.0f} – {hi:,.0f} m³", f"{int(mc.ci_level * 100)}% interval"),
        (f"{mc.n_valid:,}", "valid samples"),
    ])

    if mc.n_rejected_hs_outliers > 0 or mc.n_rejected_ws_outliers > 0:
        st.warning(
            f"Human oversight recommended (Paper §5.3): detected {mc.n_rejected_hs_outliers:,} "
            f"scar-height and {mc.n_rejected_ws_outliers:,} scar-width outliers beyond Mean ± 3 SD."
        )

    row1 = st.columns(2)
    with row1[0]:
        _plot_distribution_hist(mc.scar_height, mc.ci_level, SCAR, "mc_hs")
    with row1[1]:
        _plot_distribution_hist(mc.scar_width, mc.ci_level, SCAR, "mc_ws")
    row2 = st.columns(2)
    with row2[0]:
        _plot_distribution_hist(mc.debris_height_avg, mc.ci_level, DEBRIS, "mc_hd")
    with row2[1]:
        _plot_distribution_hist(mc.debris_volume, mc.ci_level, DEBRIS, "mc_vd")

    rel_width = mc.debris_volume.relative_ci_width_pct(mc.ci_level)
    st.caption(
        f"{volume_range_summary(mc)} · Spread: **{uncertainty_confidence_label(rel_width)}**"
    )
    low_warn = sample_count_warning(mc.n_valid)
    if low_warn:
        st.warning(low_warn)
    st.caption(
        f"{mc.n_rejected_invalid:,} invalid and {mc.n_rejected_outlier:,} volume outlier "
        f"samples removed ({mc.rejection_rate_pct:.1f}% dropped)."
    )
    with st.expander("All quantities"):
        st.dataframe(pd.DataFrame(mc.summary_table()), use_container_width=True, hide_index=True)
        st.download_button(
            "Download summary (CSV)",
            data=mc.to_summary_csv().encode("utf-8"),
            file_name="monte_carlo_summary.csv",
            mime="text/csv",
            key="dl_mc_summary_csv",
        )
        st.download_button(
            "Download percentiles (CSV)",
            data=mc.percentiles_to_csv().encode("utf-8"),
            file_name="monte_carlo_percentiles.csv",
            mime="text/csv",
            key="dl_mc_pct_csv",
        )
        st.text_area(
            "Short summary to copy",
            value=mc_plain_text_summary(mc),
            height=105,
            key="mc_copy_summary",
        )
        st.download_button(
            "Download summary (JSON)",
            data=mc.to_json().encode("utf-8"),
            file_name="monte_carlo_summary.json",
            mime="application/json",
            key="dl_mc_summary_json",
        )
        limit = st.number_input(
            "Check chance debris volume is above (m³)",
            min_value=0.0,
            value=round(float(mc.debris_volume.median), 0),
            step=100.0,
            key="mc_limit_check",
        )
        chance = mc.debris_volume.probability_above(float(limit)) * 100.0
        st.caption(f"About **{chance:.1f}%** of samples are above {float(limit):,.0f} m³.")
        for note in mc.notes:
            st.caption(note)


@st.dialog("Wrong image")
def _rejected_dialog(title: str, message: str) -> None:
    st.markdown(f"**{title}**")
    st.write(message)
    if st.button("OK", type="primary"):
        st.rerun()


def render() -> None:
    rejected = st.session_state.pop("photo_rejected", None)
    if rejected:
        _rejected_dialog(*rejected)
    page_header("Step 2 of 4", "Site photograph",
                "Find the scar and debris, set the scale, estimate the debris volume.")
    _upload_section()
    _segmentation_section()
    _reference_section()
    _geometry_section()
    _monte_carlo_section()
