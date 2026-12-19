from __future__ import annotations

from types import SimpleNamespace

import pytest

from config.settings import Settings
from core.llm_client import LLMClient, _extract_json


def _make_mock_client(outputs: list[str] | None = None, fail_response_format: bool = False):
    calls: list[dict] = []
    responses = list(outputs or ['{"ok": true}'])

    def create(**kwargs):
        calls.append(dict(kwargs))
        if fail_response_format and "response_format" in kwargs:
            raise RuntimeError("Unsupported parameter: response_format")
        text = responses.pop(0) if responses else "{}"
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
        )

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return client, calls


def test_extract_json_handles_plain_fenced_and_prose():
    assert _extract_json('{"a": 1}') == {"a": 1}
    assert _extract_json('```json\n[1, 2, 3]\n```') == [1, 2, 3]
    assert _extract_json('Here is the result:\n{"x": "y"}\nThanks!') == {"x": "y"}


def test_extract_json_rejects_empty_and_non_json():
    with pytest.raises(ValueError):
        _extract_json(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        _extract_json("not json at all")


def test_encode_image_normalises_jpg_mime(tmp_path):
    img = tmp_path / "photo.jpg"
    img.write_bytes(b"\xff\xd8\xff")
    uri = LLMClient.encode_image(img)
    assert uri.startswith("data:image/jpeg;base64,")

    png = tmp_path / "mask.png"
    png.write_bytes(b"\x89PNG")
    assert LLMClient.encode_image(png).startswith("data:image/png;base64,")


def test_chat_returns_error_when_offline():
    settings = Settings(openai_api_key="", offline_mode=True)
    client = LLMClient(settings=settings)
    assert not client.available
    resp = client.chat("sys", "usr")
    assert not resp.ok
    assert client.last_error is not None


def test_chat_json_falls_back_when_response_format_unsupported():
    settings = Settings(openai_api_key="test-key", offline_mode=False)
    llm = LLMClient(settings=settings)
    mock_client, calls = _make_mock_client(['{"score": 4}'], fail_response_format=True)
    llm._client = mock_client

    data, resp = llm.chat_json("sys", "usr")
    assert resp.ok
    assert data == {"score": 4}
    assert len(calls) == 2
    assert "response_format" in calls[0]
    assert "response_format" not in calls[1]


def test_vision_json_forwards_max_tokens_and_handles_fallback(tmp_path):
    img = tmp_path / "site.png"
    img.write_bytes(b"\x89PNG")

    settings = Settings(openai_api_key="test-key", offline_mode=False)
    llm = LLMClient(settings=settings)
    mock_client, calls = _make_mock_client(['{"object": "pole"}'], fail_response_format=True)
    llm._client = mock_client

    data, resp = llm.vision_json("sys", "usr", img)
    assert resp.ok
    assert data == {"object": "pole"}
    assert calls[0]["max_tokens"] == 500
    assert "response_format" not in calls[1]

    mock_client2, calls2 = _make_mock_client(['{"object": "car"}'])
    llm._client = mock_client2
    data2, resp2 = llm.vision_json("sys", "usr", img, max_tokens=None)
    assert resp2.ok
    assert data2 == {"object": "car"}
    assert "max_tokens" not in calls2[0]


def test_encode_image_caches_data_uri(tmp_path):
    LLMClient._IMAGE_URI_CACHE.clear()
    img = tmp_path / "photo.jpg"
    img.write_bytes(b"abc123")
    uri1 = LLMClient.encode_image(img)
    uri2 = LLMClient.encode_image(img)
    assert uri1 == uri2
    assert uri1.startswith("data:image/jpeg;base64,")
    assert len(LLMClient._IMAGE_URI_CACHE) == 1


def test_build_llm_ensemble_runs_and_reports_progress(tmp_path):
    from core.llm_client import LLMResponse
    from core.reference_detection import build_llm_ensemble

    img = tmp_path / "photo.png"
    img.write_bytes(b"\x89PNG")

    class FakeEnsembleClient:
        available = True
        settings = Settings(openai_api_key="test-key", offline_mode=False)

        def vision_json(self, system, user, image_path, *, temperature=None):
            if "Step 1 of 3" in user:
                return {"found": True, "object": "car", "bbox": [10, 20, 110, 70], "occluded": False}, LLMResponse("ok", "m")
            if "Step 2 of 3" in user:
                return {"confidence": 9, "bbox": [10, 20, 110, 70], "revised": False, "occluded": False}, LLMResponse("ok", "m")
            return {"dimension_m": 1.5, "low_m": 1.4, "high_m": 1.6, "reasoning": "sedan"}, LLMResponse("ok", "m")

    progress_steps = []
    refs = build_llm_ensemble(
        str(img), "vertical", FakeEnsembleClient(), 800, 600, n=4,
        progress=lambda frac, count: progress_steps.append((frac, count)),
    )
    assert len(refs) == 4
    assert len(progress_steps) == 4
    assert progress_steps[-1][0] == 1.0


