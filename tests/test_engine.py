"""Oxen.ai generation, with the provider faked."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine_oxen import Engine, EngineError, InputFile  # noqa: E402
from engine_oxen.transport import ProviderError  # noqa: E402

PNG = b"\x89PNG\r\n\x1a\n" + b"pixels"
MP4 = b"\x00\x00\x00\x18ftypmp42" + b"pixels"
MODEL = "black-forest-labs-flux-2-klein-4b"
VIDEO = "bytedance-seedance-2-5-text-to-video"


class FakeClient:
    def __init__(self, script):
        self.script = list(script)
        self.calls = []
        self.downloads = []

    def request_json(self, method, path, payload=None, *, headers=None, params=None):
        self.calls.append({"method": method, "path": path, "payload": payload})
        if not self.script:
            raise AssertionError(f"unexpected request: {method} {path}")
        response = self.script.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    def download(self, url):
        self.downloads.append(url)
        return PNG if url.endswith(".png") else MP4

    def request_form(self, *a, **k):
        raise AssertionError("Oxen takes JSON, never a form")

    def request_bytes(self, *a, **k):
        return PNG


def make_engine(tmp_path, monkeypatch, client, **profile):
    monkeypatch.setattr(Engine, "_client", lambda self: client)
    base = {
        "platform": "oxen",
        "endpoint": MODEL,
        "media_type": "image",
        "parameters": {},
        "poll_interval": 0,
        "timeout_seconds": 0,
        "retry_on_429": 0,
    }
    base.update(profile)
    return Engine(base, tmp_path, api_key="oxen-test")


def an_input(tmp_path, prompt="a paper lantern"):
    path = tmp_path / "shot.md"
    path.write_text(prompt + "\n")
    return InputFile(path=path, prompt=prompt)


def test_a_sync_image_is_saved(tmp_path, monkeypatch):
    client = FakeClient([{"images": [{"url": "https://cdn.invalid/out.png"}]}])
    results = make_engine(tmp_path, monkeypatch, client).run([an_input(tmp_path)])
    assert [r.status for r in results] == ["ok"]
    assert results[0].path.read_bytes() == PNG
    assert client.calls[0]["path"] == "api/ai/images/generate"
    assert client.calls[0]["payload"]["model"] == MODEL
    assert client.calls[0]["payload"]["prompt"] == "a paper lantern"


def test_reference_images_ride_as_a_list(tmp_path, monkeypatch):
    client = FakeClient([{"images": [{"url": "https://cdn.invalid/out.png"}]}])
    item = an_input(tmp_path, prompt="make it night")
    item.reference_urls = ["https://cdn.invalid/a.png", "https://cdn.invalid/b.png"]
    make_engine(tmp_path, monkeypatch, client).run([item])
    assert client.calls[0]["payload"]["input_image"] == [
        "https://cdn.invalid/a.png", "https://cdn.invalid/b.png"]


def test_an_empty_prompt_fails_before_spending(tmp_path, monkeypatch):
    client = FakeClient([])
    results = make_engine(tmp_path, monkeypatch, client).run([an_input(tmp_path, prompt="")])
    assert results[0].status == "error"
    assert client.calls == []


def test_an_empty_answer_is_an_error_not_a_success(tmp_path, monkeypatch):
    client = FakeClient([{"images": []}])
    results = make_engine(tmp_path, monkeypatch, client).run([an_input(tmp_path)])
    assert results[0].status == "error"
    assert "No output" in results[0].error_msg


def test_a_fatal_error_stops_the_batch(tmp_path, monkeypatch):
    client = FakeClient([ProviderError(401, "unauthenticated")])
    results = make_engine(tmp_path, monkeypatch, client).run([an_input(tmp_path), an_input(tmp_path)])
    assert len(results) == 1


def test_a_missing_key_is_a_preflight_error(tmp_path):
    engine = Engine({"endpoint": MODEL}, tmp_path)
    try:
        engine.run([an_input(tmp_path)])
    except EngineError as exc:
        assert "OXEN_API_KEY" in str(exc)
    else:
        raise AssertionError("expected EngineError")


def test_video_enqueues_and_polls_until_it_succeeds(tmp_path, monkeypatch):
    client = FakeClient([
        {"generations": [{"generation_id": "gen-1", "status": "queued"}]},
        {"generation_id": "gen-1", "status": "processing", "result_url": None},
        {"generation_id": "gen-1", "status": "succeeded",
         "result_url": "https://cdn.invalid/out.mp4"},
    ])
    engine = make_engine(tmp_path, monkeypatch, client, endpoint=VIDEO, media_type="video",
                         parameters={"duration": 5, "resolution": "4k"})
    results = engine.run([an_input(tmp_path, prompt="a fox in the snow")])
    assert [r.status for r in results] == ["ok"]
    submit = client.calls[0]
    assert submit["path"] == "api/ai/queue"
    assert submit["payload"] == {"model": VIDEO, "prompt": "a fox in the snow",
                                 "duration": 5, "resolution": "4k"}
    assert client.calls[1]["method"] == "GET"
    assert client.calls[1]["path"] == "api/ai/queue/gen-1"
    assert client.downloads == ["https://cdn.invalid/out.mp4"]


def test_a_failed_generation_is_reported_with_its_reason(tmp_path, monkeypatch):
    client = FakeClient([
        {"generations": [{"generation_id": "gen-2", "status": "queued"}]},
        {"generation_id": "gen-2", "status": "failed", "error_message": "Insufficient credits"},
    ])
    engine = make_engine(tmp_path, monkeypatch, client, endpoint=VIDEO, media_type="video")
    results = engine.run([an_input(tmp_path)])
    assert results[0].status == "error"
    assert "Insufficient credits" in results[0].error_msg


def test_an_unknown_parameter_is_dropped_with_a_warning(tmp_path, monkeypatch):
    client = FakeClient([{"images": [{"url": "https://cdn.invalid/out.png"}]}])
    engine = make_engine(tmp_path, monkeypatch, client, parameters={"not_a_param": 1})
    seen = []
    engine._on_progress = lambda event: seen.append(str(event))
    engine.run([an_input(tmp_path)])
    assert "not_a_param" not in client.calls[0]["payload"]
    assert any("not_a_param" in text for text in seen)


def test_a_draft_is_always_480p(tmp_path, monkeypatch):
    client = FakeClient([
        {"generations": [{"generation_id": "draft-1", "status": "queued"}]},
        {"generation_id": "draft-1", "status": "succeeded", "result_url": "https://cdn.invalid/d.mp4",
         "enqueued_at": 1794000000,
         "videos": [{"draft_task_id": "cgt-1", "draft_expires_at": "2026-11-18T14:07:11Z"}]},
    ])
    engine = make_engine(tmp_path, monkeypatch, client, endpoint=VIDEO, media_type="video",
                         parameters={"draft": True, "resolution": "4k"})
    item = an_input(tmp_path, prompt="a fox")
    out = engine.run([item])[0]
    assert out.status == "ok"
    assert client.calls[0]["payload"]["draft"] is True
    assert client.calls[0]["payload"]["resolution"] == "480p"
    assert out.metadata["draft_task"] == {"id": "cgt-1", "created_at": 1794000000,
                                          "expires_at": 1795010831}


def test_finishing_a_draft_reuses_it_at_1080p(tmp_path, monkeypatch):
    client = FakeClient([
        {"generations": [{"generation_id": "final-1", "status": "queued"}]},
        {"generation_id": "final-1", "status": "succeeded", "result_url": "https://cdn.invalid/f.mp4"},
    ])
    engine = make_engine(tmp_path, monkeypatch, client, endpoint=VIDEO, media_type="video",
                         parameters={"resolution": "720p"})
    item = an_input(tmp_path, prompt="")
    item.metadata["draft_task_id"] = "draft-1"
    out = engine.run([item])[0]
    assert out.status == "ok"
    assert client.calls[0]["payload"] == {"model": VIDEO, "draft_task_id": "draft-1",
                                          "resolution": "1080p"}
    assert out.metadata["finished_from"] == "draft-1"


def test_finishing_a_draft_at_4k_is_honoured(tmp_path, monkeypatch):
    client = FakeClient([
        {"generations": [{"generation_id": "final-2", "status": "queued"}]},
        {"generation_id": "final-2", "status": "succeeded", "result_url": "https://cdn.invalid/f.mp4"},
    ])
    engine = make_engine(tmp_path, monkeypatch, client, endpoint=VIDEO, media_type="video",
                         parameters={"resolution": "4k", "watermark": False})
    item = an_input(tmp_path, prompt="")
    item.metadata["draft_task_id"] = "draft-1"
    engine.run([item])
    assert client.calls[0]["payload"] == {
        "model": VIDEO, "draft_task_id": "draft-1", "resolution": "4k", "watermark": False}


def _finish_payload(tmp_path, monkeypatch, parameters, meta):
    client = FakeClient([
        {"generations": [{"generation_id": "final-3", "status": "queued"}]},
        {"generation_id": "final-3", "status": "succeeded", "result_url": "https://cdn.invalid/f.mp4"},
    ])
    engine = make_engine(tmp_path, monkeypatch, client, endpoint=VIDEO, media_type="video",
                         parameters=parameters)
    item = an_input(tmp_path, prompt="")
    item.metadata.update(meta)
    engine.run([item])
    return client.calls[0]["payload"]


def test_finish_sends_the_drafts_duration(tmp_path, monkeypatch):
    payload = _finish_payload(tmp_path, monkeypatch, {"resolution": "1080p", "duration": 10},
                              {"draft_task_id": "draft-1", "draft_duration": 4})
    assert payload["duration"] == 4


def test_finish_falls_back_to_the_profile_duration(tmp_path, monkeypatch):
    payload = _finish_payload(tmp_path, monkeypatch, {"resolution": "1080p", "duration": 6},
                              {"draft_task_id": "draft-1"})
    assert payload["duration"] == 6




def _body(tmp_path, monkeypatch, mode, urls):
    client = FakeClient([
        {"generations": [{"generation_id": "gen-1", "status": "queued"}]},
        {"generation_id": "gen-1", "status": "succeeded", "result_url": "https://cdn.invalid/out.mp4"},
    ])
    engine = make_engine(tmp_path, monkeypatch, client, endpoint=f"bytedance-seedance-2-5-{mode}-to-video",
                         media_type="video", parameters={"draft": True})
    item = an_input(tmp_path, prompt="a fox")
    item.reference_urls = urls
    return client.calls, engine.run([item])


def test_image_to_video_routes_start_and_end_frames(tmp_path, monkeypatch):
    calls, _ = _body(tmp_path, monkeypatch, "image", ["http://x/a.png", "http://x/b.jpg"])
    body = calls[0]["payload"]
    assert body["input_image"] == "http://x/a.png" and body["tail_image_url"] == "http://x/b.jpg"


def test_reference_to_video_routes_by_file_type(tmp_path, monkeypatch):
    calls, _ = _body(tmp_path, monkeypatch, "reference", ["http://x/a.png", "http://x/w.mp4", "http://x/r.mp3"])
    body = calls[0]["payload"]
    assert body["input_images"] == ["http://x/a.png"]
    assert body["input_videos"] == ["http://x/w.mp4"] and body["input_audios"] == ["http://x/r.mp3"]


def test_text_to_video_refuses_media_and_names_image_to_video(tmp_path, monkeypatch):
    calls, out = _body(tmp_path, monkeypatch, "text", ["http://x/a.png"])
    assert not calls and "image to video" in out[0].error_msg


def _failed_run(tmp_path, monkeypatch, script, prompt="a fox", key="ox-secret-key"):
    monkeypatch.setenv("OXEN_API_KEY", key)
    engine = Engine({"endpoint": VIDEO, "poll_interval": 0, "retry_on_429": 0}, tmp_path)
    fake = FakeClient(script)
    engine._client_instance = fake
    src = tmp_path / "S01_fox.md"
    src.write_text(prompt)
    return engine.run([InputFile(path=src, prompt=prompt)])[0]


def test_a_failed_generation_writes_its_own_error_log(tmp_path, monkeypatch):
    queued = {"generations": [{"generation_id": "gen-9", "status": "queued"}]}
    failed = {"status": "failed", "error_message": "Content rejected by the safety check"}
    result = _failed_run(tmp_path, monkeypatch, [queued, failed])
    log = Path(result.metadata["error_log"])
    text = log.read_text()
    assert log.parent == tmp_path and log.name.endswith("-0_ERROR.log")
    assert "item: 1 of 1" in text and "S01_fox.md" in text and "gen-9" in text
    assert "Content rejected by the safety check" in text and VIDEO in text
    assert "ox-secret-key" not in text


def test_a_refused_create_and_an_empty_prompt_write_logs(tmp_path, monkeypatch):
    result = _failed_run(tmp_path, monkeypatch, [ProviderError(400, "bad request")])
    assert "bad request" in Path(result.metadata["error_log"]).read_text()
    result = _failed_run(tmp_path, monkeypatch, [], prompt="")
    assert "Empty prompt" in Path(result.metadata["error_log"]).read_text()


def test_an_unwritable_error_log_does_not_hide_the_failure(tmp_path, monkeypatch):
    monkeypatch.setattr("engine_oxen.errorlog.datetime", None)
    result = _failed_run(tmp_path, monkeypatch, [ProviderError(400, "bad request")])
    assert result.status == "error" and "error_log" not in result.metadata


def test_a_failed_download_leaves_only_the_error_log(tmp_path, monkeypatch):
    class Broken(FakeClient):
        def download(self, url):
            raise ProviderError(500, "the result URL expired")

    monkeypatch.setenv("OXEN_API_KEY", "ox-secret-key")
    engine = Engine({"endpoint": VIDEO, "poll_interval": 0, "retry_on_429": 0}, tmp_path)
    engine._client_instance = Broken([
        {"generations": [{"generation_id": "gen-9", "status": "queued"}]},
        {"status": "succeeded", "result_url": "http://x/a.mp4"},
    ])
    result = engine.run([an_input(tmp_path)])[0]
    assert result.status == "error" and result.metadata["error_log"]
    files = sorted(p.name for p in tmp_path.iterdir() if p.is_file() and p.name != "shot.md")
    assert files == [Path(result.metadata["error_log"]).name]


def test_a_reference_download_failure_fails_only_that_take(tmp_path, monkeypatch):
    submit = ("failed to download the image from https://cdn.invalid/ref.png, "
              "http status 403 Forbidden")
    task = ("Failed to download image url https://cdn.invalid/ref.png: 403 Forbidden, "
            "the resource is not allowed")
    client = FakeClient([
        ProviderError(400, submit),
        {"generations": [{"generation_id": "gen-3", "status": "queued"}]},
        {"generation_id": "gen-3", "status": "failed", "error_message": task},
        {"generations": [{"generation_id": "gen-4", "status": "queued"}]},
        {"generation_id": "gen-4", "status": "succeeded", "result_url": "https://cdn.invalid/out.mp4"},
    ])
    engine = make_engine(tmp_path, monkeypatch, client, endpoint=VIDEO, media_type="video")
    results = engine.run([an_input(tmp_path), an_input(tmp_path), an_input(tmp_path)])
    assert [r.status for r in results] == ["error", "error", "ok"]
    for r in results[:2]:
        assert "could not download a reference" in r.error_msg
        assert "https://cdn.invalid/ref.png" in r.error_msg
        assert "key, balance" not in r.error_msg
