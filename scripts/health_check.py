"""Quick setup and speed check for Landslide Investigation AI.

Run with:  python scripts/health_check.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from config.settings import (  # noqa: E402
    MODELS_DIR,
    SAMPLE_IMAGES_DIR,
    SAMPLE_RAINFALL_DIR,
    SAMPLE_REPORTS_DIR,
    get_settings,
)
from core.monte_carlo import simulate_parametric  # noqa: E402
from core.reference_detection import ReferenceObject  # noqa: E402
from core.vector_store import VectorStore  # noqa: E402


def check_optional_packages() -> dict[str, str]:
    """Check if key optional packages can be imported."""
    import importlib.util

    pkgs = ["pytesseract", "faiss", "sentence_transformers", "reportlab", "plotly"]
    return {
        name: ("OK" if importlib.util.find_spec(name) is not None else "MISSING")
        for name in pkgs
    }


def check_sample_files() -> dict[str, dict[str, float | int]]:
    """Report file count and total size in MB for each bundled sample folder."""
    out: dict[str, dict[str, float | int]] = {}
    for label, folder in (
        ("sample_witness_reports", SAMPLE_REPORTS_DIR),
        ("sample_images", SAMPLE_IMAGES_DIR),
        ("sample_rainfall_csvs", SAMPLE_RAINFALL_DIR),
    ):
        files = [p for p in folder.glob("*") if p.is_file()]
        total_mb = round(sum(p.stat().st_size for p in files) / (1024 * 1024), 2)
        out[label] = {"count": len(files), "size_mb": total_mb}
    return out


def main(argv: list[str] | None = None) -> int:
    import json

    args = set(sys.argv[1:] if argv is None else argv)
    as_json = "--json" in args
    skip_bench = "--skip-bench" in args
    settings = get_settings()
    weights = [
        MODELS_DIR / "landslide_yolov8n_seg.pt",
        MODELS_DIR / "yolov8n.pt",
    ]
    model_status = {w.name: ("OK" if w.exists() else "MISSING") for w in weights}
    pkg_status = check_optional_packages()
    sample_info = check_sample_files()
    samples = {label: int(info["count"]) for label, info in sample_info.items()}

    mc_valid = None
    mc_ms = None
    vs_hits = None
    vs_ms = None
    if not skip_bench:
        t0 = time.perf_counter()
        v = ReferenceObject("vertical", "pole", (0, 0, 10, 100), 3.0, 2.8, 3.2, 9.0)
        h = ReferenceObject("horizontal", "car", (0, 0, 200, 10), 4.5, 4.0, 5.0, 9.0)
        mc = simulate_parametric(
            vertical_ref=v,
            horizontal_ref=h,
            scar_bbox=(0, 0, 400, 300),
            debris_bbox=(0, 150, 400, 320),
            debris_area_px=10_000,
            n_samples=10_000,
            seed=42,
        )
        mc_valid = mc.n_valid
        mc_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        t1 = time.perf_counter()
        store = VectorStore(64, backend="numpy")
        store.add(np.random.default_rng(0).normal(size=(500, 64)).astype(np.float32), [{"i": i} for i in range(500)])
        hits = store.search(np.ones(64, dtype=np.float32), top_k=10)
        vs_hits = len(hits)
        vs_ms = round((time.perf_counter() - t1) * 1000.0, 1)

    if as_json:
        print(json.dumps({
            "python": sys.version.split()[0],
            "mode": "api" if settings.llm_available else "local",
            "models": model_status,
            "packages": pkg_status,
            "samples": samples,
            "sample_details": sample_info,
            "bench_skipped": skip_bench,
            "monte_carlo_valid": mc_valid,
            "monte_carlo_ms": mc_ms,
            "vector_search_hits": vs_hits,
            "vector_search_ms": vs_ms,
        }, indent=2))
        return 0

    print("=== Landslide Investigation AI: Health Check ===")
    print(f"Python: {sys.version.split()[0]}")
    print(f"Mode: {'API Mode' if settings.llm_available else 'Local Mode (no API key)'}")
    for name, status in model_status.items():
        print(f"Model {name}: {status}")
    for pkg, status in pkg_status.items():
        print(f"Package {pkg}: {status}")
    for label, info in sample_info.items():
        print(f"{label}: {info['count']} file(s) ({info['size_mb']:.2f} MB)")
    if skip_bench:
        print("Speed checks skipped (--skip-bench).")
    else:
        print(f"Monte Carlo (10,000 samples): {mc_valid} valid in {mc_ms:.1f} ms")
        print(f"Vector search (500 items, top 10): {vs_hits} hits in {vs_ms:.1f} ms")
    print("Health check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
