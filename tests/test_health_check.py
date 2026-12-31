"""Tests for the setup health check script."""
from __future__ import annotations

import json

from scripts.health_check import check_optional_packages, check_sample_files, main


def test_health_check_json_skip_bench(capsys):
    code = main(["--json", "--skip-bench"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["bench_skipped"] is True
    assert payload["monte_carlo_ms"] is None
    assert "packages" in payload
    assert "sample_details" in payload
    assert set(check_optional_packages().values()) <= {"OK", "MISSING"}
    assert "sample_images" in check_sample_files()
