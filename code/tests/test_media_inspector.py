"""Unit tests for GeminiClient (code/llm_client.py) and MediaInspector (code/media_inspector.py)."""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import Config, estimate_cost_usd  # noqa: E402
from llm_client import GeminiClient, LLMResponse  # noqa: E402
from media_inspector import MediaInspector, align_shots_with_segments  # noqa: E402
from schemas import UsageRecord  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers / Fakes
# ---------------------------------------------------------------------------


class FakeAPIError(Exception):
    """Minimal stand-in mimicking google.genai.errors.APIError status codes."""

    def __init__(self, code: int, message: str = "API error") -> None:
        super().__init__(f"{code} {message}")
        self.code = code
        self.status_code = code
        self.message = message


def _make_fake_response(
    text: str = "",
    prompt_tokens: int = 100,
    output_tokens: int = 50,
    function_calls: list[dict[str, Any]] | None = None,
) -> SimpleNamespace:
    fc_objs = None
    parts = []
    if function_calls:
        fc_objs = [SimpleNamespace(name=fc["name"], args=fc.get("args", {})) for fc in function_calls]
        parts = [SimpleNamespace(function_call=fc, text=None) for fc in fc_objs]
    elif text:
        parts = [SimpleNamespace(text=text, function_call=None)]

    candidate = SimpleNamespace(content=SimpleNamespace(role="model", parts=parts))
    usage = SimpleNamespace(
        prompt_token_count=prompt_tokens,
        candidates_token_count=output_tokens,
        total_token_count=prompt_tokens + output_tokens,
    )
    return SimpleNamespace(
        text=text,
        function_calls=fc_objs,
        candidates=[candidate],
        usage_metadata=usage,
    )


class FakeModelsAPI:
    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, *, model: str, contents: Any, config: Any = None) -> Any:
        self.calls.append({"model": model, "contents": contents, "config": config})
        if not self._responses:
            raise AssertionError("No more fake responses configured")
        nxt = self._responses.pop(0)
        if isinstance(nxt, BaseException):
            raise nxt
        return nxt


class FakeGenAIClient:
    def __init__(self, responses: list[Any]) -> None:
        self.models = FakeModelsAPI(responses)


def _test_config(tmp_path: Path, **overrides: Any) -> Config:
    defaults: dict[str, Any] = {
        "gemini_api_key": "test-key",
        "fast_model": "gemini-2.5-flash",
        "strong_model": "gemini-2.5-pro",
        "media_model": "gemini-2.5-flash",
        "eval_model": "gemini-2.5-flash-lite",
        "extractor_model": "gemini-2.0-flash",
        "max_api_retries": 3,
        "rpm_limit": 60,
        "cache_dir": tmp_path / ".cache",
        "dataset_dir": tmp_path / "dataset",
    }
    defaults.update(overrides)
    return Config(**defaults)


# ---------------------------------------------------------------------------
# GeminiClient Tests
# ---------------------------------------------------------------------------


class TestGeminiClient:
    def test_per_stage_model_selection(self, tmp_path: Path) -> None:
        cfg = _test_config(tmp_path)
        fake = FakeGenAIClient([_make_fake_response("ok") for _ in range(6)])
        client = GeminiClient(cfg, client=fake, sleep_fn=lambda _: None)

        assert client.model_for_stage("fast") == "gemini-2.5-flash"
        assert client.model_for_stage("strong") == "gemini-2.5-pro"
        assert client.model_for_stage("repair") == "gemini-2.5-pro"
        assert client.model_for_stage("media") == "gemini-2.5-flash"
        assert client.model_for_stage("eval") == "gemini-2.5-flash-lite"
        assert client.model_for_stage("extractor") == "gemini-2.0-flash"

        client.generate("hello", stage="strong", case_id="case_01")
        client.generate("hello", stage="eval", case_id="case_01")
        client.generate("hello", stage="fast", model="gemini-3-pro-preview", case_id="case_01")

        assert fake.models.calls[0]["model"] == "gemini-2.5-pro"
        assert fake.models.calls[1]["model"] == "gemini-2.5-flash-lite"
        assert fake.models.calls[2]["model"] == "gemini-3-pro-preview"

    def test_usage_record_logging_and_cost(self, tmp_path: Path) -> None:
        cfg = _test_config(tmp_path)
        fake = FakeGenAIClient([_make_fake_response("result", prompt_tokens=1000, output_tokens=500)])
        recorded: list[UsageRecord] = []
        client = GeminiClient(cfg, client=fake, usage_callback=recorded.append, sleep_fn=lambda _: None)

        resp = client.generate("hi", stage="strong", case_id="case_42", asset_id="ad_13")
        assert isinstance(resp, LLMResponse)
        assert resp.text == "result"
        assert resp.model == "gemini-2.5-pro"

        expected_cost = estimate_cost_usd("gemini-2.5-pro", 1000, 500)
        assert resp.usage.case_id == "case_42"
        assert resp.usage.asset_id == "ad_13"
        assert resp.usage.provider == "google-ai-studio"
        assert resp.usage.model == "gemini-2.5-pro"
        assert resp.usage.stage == "strong"
        assert resp.usage.input_tokens == 1000
        assert resp.usage.output_tokens == 500
        assert resp.usage.total_tokens == 1500
        assert resp.usage.estimated_cost_usd == expected_cost
        assert len(client.get_usage_records()) == 1
        assert len(recorded) == 1

    def test_retry_exponential_backoff_on_429_and_503(self, tmp_path: Path) -> None:
        cfg = _test_config(tmp_path, max_api_retries=4)
        fake = FakeGenAIClient([
            FakeAPIError(429, "RESOURCE_EXHAUSTED"),
            FakeAPIError(503, "UNAVAILABLE"),
            _make_fake_response("recovered", prompt_tokens=20, output_tokens=10),
        ])
        sleeps: list[float] = []
        client = GeminiClient(cfg, client=fake, sleep_fn=sleeps.append, base_backoff_seconds=1.0)

        resp = client.generate("test", stage="fast")
        assert resp.text == "recovered"
        assert len(fake.models.calls) == 3
        assert len(sleeps) == 2
        assert sleeps[0] >= 1.0
        assert sleeps[1] > sleeps[0]

    def test_non_retryable_400_raises_immediately(self, tmp_path: Path) -> None:
        cfg = _test_config(tmp_path, max_api_retries=4)
        fake = FakeGenAIClient([FakeAPIError(400, "INVALID_ARGUMENT")])
        sleeps: list[float] = []
        client = GeminiClient(cfg, client=fake, sleep_fn=sleeps.append)

        with pytest.raises(FakeAPIError):
            client.generate("bad request", stage="fast")
        assert len(fake.models.calls) == 1
        assert sleeps == []

    def test_exhausting_retries_raises_last_error(self, tmp_path: Path) -> None:
        cfg = _test_config(tmp_path, max_api_retries=2)
        fake = FakeGenAIClient([
            FakeAPIError(429, "rate limited"),
            FakeAPIError(429, "rate limited"),
            FakeAPIError(429, "rate limited"),
        ])
        sleeps: list[float] = []
        client = GeminiClient(cfg, client=fake, sleep_fn=sleeps.append, base_backoff_seconds=0.5)

        with pytest.raises(FakeAPIError):
            client.generate("still limited", stage="fast")
        assert len(fake.models.calls) == 3  # 1 initial + 2 retries
        assert len(sleeps) == 2

    def test_rpm_throttling_enforces_window(self, tmp_path: Path) -> None:
        cfg = _test_config(tmp_path, rpm_limit=2)
        fake = FakeGenAIClient([_make_fake_response("ok") for _ in range(3)])

        now = [100.0]
        sleeps: list[float] = []

        def fake_time() -> float:
            return now[0]

        def fake_sleep(sec: float) -> None:
            sleeps.append(sec)
            now[0] += sec

        client = GeminiClient(cfg, client=fake, time_fn=fake_time, sleep_fn=fake_sleep)
        client.generate("1", stage="fast")
        now[0] += 10.0  # t=110
        client.generate("2", stage="fast")
        now[0] += 5.0   # t=115 -> 2 requests in [55, 115], 3rd must wait until t=160
        client.generate("3", stage="fast")

        assert len(sleeps) == 1
        assert sleeps[0] == pytest.approx(45.0, abs=0.2)

    def test_generate_with_tools_loop(self, tmp_path: Path) -> None:
        cfg = _test_config(tmp_path)
        fake = FakeGenAIClient([
            _make_fake_response(
                text="",
                prompt_tokens=200,
                output_tokens=30,
                function_calls=[{"name": "add_numbers", "args": {"a": 17, "b": 25}}],
            ),
            _make_fake_response(
                text='{"answer": 42}',
                prompt_tokens=260,
                output_tokens=15,
            ),
        ])
        client = GeminiClient(cfg, client=fake, sleep_fn=lambda _: None)

        def add_numbers(a: int, b: int) -> dict[str, int]:
            return {"sum": a + b}

        resp, tool_calls, records = client.generate_with_tools(
            contents="What is 17 + 25?",
            tool_handlers={"add_numbers": add_numbers},
            tools=[add_numbers],
            stage="fast",
            case_id="case_99",
        )

        assert resp.text == '{"answer": 42}'
        assert len(tool_calls) == 1
        assert tool_calls[0]["name"] == "add_numbers"
        assert tool_calls[0]["args"] == {"a": 17, "b": 25}
        assert tool_calls[0]["result"] == {"sum": 42}
        assert len(records) == 2
        assert len(fake.models.calls) == 2

    def test_missing_api_key_raises_on_lazy_init(self, tmp_path: Path) -> None:
        cfg = _test_config(tmp_path, gemini_api_key="")
        client = GeminiClient(cfg)
        with pytest.raises(ValueError, match="GEMINI_API_KEY"):
            client.generate("hello", stage="fast")


# ---------------------------------------------------------------------------
# MediaInspector Tests
# ---------------------------------------------------------------------------


class TestMediaInspector:
    def test_image_cache_miss_then_hit_and_atomic_write(self, tmp_path: Path) -> None:
        img_path = tmp_path / "dataset" / "media" / "brand" / "hero.jpg"
        img_path.parent.mkdir(parents=True)
        img_path.write_bytes(b"\xff\xd8\xff\xe0FAKEJPEG")

        payload = {
            "media_type": "image",
            "detected_language": "English",
            "summary": "Blue smartphone next to coffee cup with 20% off banner.",
            "visual_inventory": ["blue smartphone", "coffee cup", "20% off banner"],
            "on_screen_text": ["20% OFF TODAY", "Shop Now"],
            "cta_elements": ["Shop Now button"],
            "brand_elements": ["Acme logo"],
            "duration_sec": None,
            "shots": [],
        }
        fake = FakeGenAIClient([_make_fake_response(json.dumps(payload), prompt_tokens=300, output_tokens=120)])
        cfg = _test_config(tmp_path)
        client = GeminiClient(cfg, client=fake, sleep_fn=lambda _: None)
        cache_path = tmp_path / "media_atlas.json"

        inspector = MediaInspector(client=client, cache_path=cache_path)

        # 1) Cache miss -> 1 API call
        res1 = inspector.inspect_asset("ad_01", img_path, ad_copy="Save 20% today!")
        assert res1["cache_hit"] is False
        assert res1["ad_id"] == "ad_01"
        assert res1["detected_language"] == "English"
        assert "20% OFF TODAY" in res1["on_screen_text"]
        assert "blue smartphone" in res1["visual_inventory"]
        assert len(fake.models.calls) == 1
        assert fake.models.calls[0]["model"] == cfg.media_model
        assert cache_path.exists()
        # No leftover atomic temp files
        assert list(cache_path.parent.glob("*.tmp")) == []

        # 2) Same inspector, different ad_id sharing same media file -> 0 extra API calls
        res2 = inspector.inspect_asset("ad_02", img_path, ad_copy="Different copy")
        assert res2["cache_hit"] is True
        assert res2["ad_id"] == "ad_02"
        assert len(fake.models.calls) == 1

        # 3) Fresh inspector reloaded from disk -> 0 API calls
        inspector2 = MediaInspector(client=client, cache_path=cache_path)
        res3 = inspector2.inspect_asset("ad_03", img_path, ad_copy=None)
        assert res3["cache_hit"] is True
        assert res3["ad_id"] == "ad_03"
        assert len(fake.models.calls) == 1

    def test_video_shot_timeline_and_segment_alignment(self, tmp_path: Path) -> None:
        vid_path = tmp_path / "dataset" / "media" / "starbucks" / "iced-latte.mp4"
        vid_path.parent.mkdir(parents=True)
        vid_path.write_bytes(b"\x00\x00\x00\x18ftypmp42FAKEVIDEO")

        video_payload = {
            "media_type": "video",
            "detected_language": "English",
            "summary": "Barista pours iced latte then phone shows order app CTA.",
            "visual_inventory": ["iced latte", "barista", "smartphone app"],
            "on_screen_text": ["Order Ahead", "Tap to Order"],
            "cta_elements": ["Tap to Order end card"],
            "brand_elements": ["Starbucks green cup"],
            "duration_sec": 6.0,
            "shots": [
                {
                    "start_sec": 0.0,
                    "end_sec": 3.0,
                    "timestamp_label": "00:00-00:03",
                    "visual": "Close-up of iced latte being poured.",
                    "on_screen_text": "Order Ahead",
                    "audio_or_narration": "Skip the line.",
                    "cta_moment": False,
                },
                {
                    "start_sec": 3.0,
                    "end_sec": 4.0,
                    "timestamp_label": "00:03-00:04",
                    "visual": "Hand holding smartphone showing mobile order screen.",
                    "on_screen_text": "Tap to Order",
                    "audio_or_narration": "Order on your phone.",
                    "cta_moment": True,
                },
                {
                    "start_sec": 4.0,
                    "end_sec": 6.0,
                    "timestamp_label": "00:04-00:06",
                    "visual": "Brand logo end card.",
                    "on_screen_text": "Starbucks",
                    "audio_or_narration": "",
                    "cta_moment": True,
                },
            ],
        }
        # Wrap in markdown code fence to test resilient JSON parsing
        fenced = f"```json\n{json.dumps(video_payload)}\n```"
        fake = FakeGenAIClient([_make_fake_response(fenced, prompt_tokens=800, output_tokens=250)])
        cfg = _test_config(tmp_path)
        client = GeminiClient(cfg, client=fake, sleep_fn=lambda _: None)
        inspector = MediaInspector(client=client, cache_path=tmp_path / "atlas.json")

        segments = [
            {
                "segment_report_id": "video-segment_01",
                "delivery_id": "delivery_03",
                "segment_start_ms": 0,
                "segment_end_ms": 3000,
                "playbacks_at_start": 1180,
                "playbacks_at_end": 690,
                "cta_clicks": 14,
            },
            {
                "segment_report_id": "video-segment_02",
                "delivery_id": "delivery_03",
                "segment_start_ms": 3000,
                "segment_end_ms": 4000,
                "playbacks_at_start": 690,
                "playbacks_at_end": 580,
                "cta_clicks": 36,
            },
        ]

        res = inspector.inspect_asset("ad_13", vid_path, ad_copy="Order ahead", video_segments=segments)
        assert res["media_type"] == "video"
        assert len(res["shots"]) == 3
        assert len(res["segment_alignments"]) == 2

        seg2 = res["segment_alignments"][1]
        assert seg2["segment_report_id"] == "video-segment_02"
        assert seg2["timestamp_label"] == "00:03-00:04"
        assert seg2["cta_clicks_per_100_playbacks"] == pytest.approx(5.22, abs=0.01)
        assert len(seg2["overlapping_shots"]) == 1
        assert "smartphone" in seg2["overlapping_shots"][0]["visual"]

        # Cache hit with different segments still recomputes alignments cleanly without API call
        res_hit = inspector.inspect_asset("ad_13", vid_path, ad_copy="Order ahead", video_segments=segments[:1])
        assert res_hit["cache_hit"] is True
        assert len(res_hit["segment_alignments"]) == 1
        assert len(fake.models.calls) == 1

    def test_carousel_multiline_media_path(self, tmp_path: Path) -> None:
        media_dir = tmp_path / "dataset" / "media" / "tea"
        media_dir.mkdir(parents=True)
        p1 = media_dir / "slide-01.jpg"
        p2 = media_dir / "slide-02.jpg"
        p1.write_bytes(b"\xff\xd8\xff\xe0SLIDE1")
        p2.write_bytes(b"\xff\xd8\xff\xe0SLIDE2")

        carousel_payload = {
            "media_type": "carousel",
            "detected_language": "English",
            "summary": "Two-slide tea promotion.",
            "visual_inventory": ["iced tea", "tiramisu foam"],
            "on_screen_text": ["Slide 1: New Tea", "Slide 2: Try Today"],
            "cta_elements": ["Try Today"],
            "brand_elements": ["TeaCo"],
            "duration_sec": None,
            "shots": [
                {
                    "start_sec": 0.0,
                    "end_sec": 1.0,
                    "timestamp_label": "slide-01",
                    "visual": "Tea cup close-up",
                    "on_screen_text": "Slide 1: New Tea",
                    "audio_or_narration": "",
                    "cta_moment": False,
                },
                {
                    "start_sec": 1.0,
                    "end_sec": 2.0,
                    "timestamp_label": "slide-02",
                    "visual": "Offer card",
                    "on_screen_text": "Slide 2: Try Today",
                    "audio_or_narration": "",
                    "cta_moment": True,
                },
            ],
        }
        fake = FakeGenAIClient([_make_fake_response(json.dumps(carousel_payload))])
        cfg = _test_config(tmp_path)
        client = GeminiClient(cfg, client=fake, sleep_fn=lambda _: None)
        inspector = MediaInspector(client=client, cache_path=tmp_path / "atlas.json")

        multiline = f"{p1}\n{p2}"
        res = inspector.inspect_asset("ad_103", multiline, ad_copy="Try our new tea")
        assert res["media_type"] == "carousel"
        assert res["cache_hit"] is False
        assert len(fake.models.calls) == 1

        # Second call hits cache
        res2 = inspector.inspect_asset("ad_104", multiline, ad_copy="Try our new tea")
        assert res2["cache_hit"] is True
        assert len(fake.models.calls) == 1

    def test_missing_media_file_returns_graceful_error(self, tmp_path: Path) -> None:
        fake = FakeGenAIClient([])
        cfg = _test_config(tmp_path)
        client = GeminiClient(cfg, client=fake, sleep_fn=lambda _: None)
        inspector = MediaInspector(client=client, cache_path=tmp_path / "atlas.json")

        res = inspector.inspect_asset("ad_missing", tmp_path / "does_not_exist.jpg", ad_copy="Hi")
        assert res["error"] is not None
        assert res["cache_hit"] is False
        assert len(fake.models.calls) == 0

    def test_prewarm_all_deduplicates_and_caches(self, tmp_path: Path) -> None:
        dataset_dir = tmp_path / "dataset"
        media_dir = dataset_dir / "media" / "demo"
        media_dir.mkdir(parents=True)
        (media_dir / "a.jpg").write_bytes(b"\xff\xd8\xff\xe0A")
        (media_dir / "b.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42B")
        (media_dir / "c-01.jpg").write_bytes(b"\xff\xd8\xff\xe0C1")
        (media_dir / "c-02.jpg").write_bytes(b"\xff\xd8\xff\xe0C2")

        ads_db = dataset_dir / "ads.sqlite"
        conn = sqlite3.connect(ads_db)
        conn.execute(
            """
            CREATE TABLE ads (
                ad_id TEXT PRIMARY KEY,
                campaign_id TEXT,
                ad_copy TEXT,
                cta TEXT,
                media_path TEXT,
                ad_source TEXT,
                brand TEXT
            )
            """
        )
        rows = [
            ("ad_1", "c1", "Copy 1", "Shop", "media/demo/a.jpg", "campaign", "Demo"),
            ("ad_2", "c1", "Copy 2", "Shop", "media/demo/a.jpg", "campaign", "Demo"),  # shared!
            ("ad_3", "c1", "Copy 3", "Watch", "media/demo/b.mp4", "campaign", "Demo"),
            ("ad_4", "c1", "Copy 4", "See", "media/demo/c-01.jpg\nmedia/demo/c-02.jpg", "campaign", "Demo"),
            ("ad_5", "c1", "No media", "Go", "", "campaign", "Demo"),
        ]
        conn.executemany("INSERT INTO ads VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
        conn.commit()
        conn.close()

        stub_json = json.dumps({
            "media_type": "image",
            "detected_language": "English",
            "summary": "Demo asset",
            "visual_inventory": ["product"],
            "on_screen_text": [],
            "cta_elements": [],
            "brand_elements": ["Demo"],
            "duration_sec": None,
            "shots": [],
        })
        fake = FakeGenAIClient([_make_fake_response(stub_json) for _ in range(3)])
        cfg = _test_config(tmp_path)
        client = GeminiClient(cfg, client=fake, sleep_fn=lambda _: None)
        inspector = MediaInspector(client=client, cache_path=tmp_path / "atlas.json")

        stats1 = inspector.prewarm_all(ads_db_path=ads_db, media_root=dataset_dir)
        assert stats1["total_assets"] == 3
        assert stats1["inspected"] == 3
        assert stats1["cached"] == 0
        assert stats1["failed"] == 0
        assert len(fake.models.calls) == 3

        # Running prewarm_all again should hit cache for all 3 assets (0 API calls)
        stats2 = inspector.prewarm_all(ads_db_path=ads_db, media_root=dataset_dir)
        assert stats2["total_assets"] == 3
        assert stats2["inspected"] == 0
        assert stats2["cached"] == 3
        assert stats2["failed"] == 0
        assert len(fake.models.calls) == 3

    def test_align_shots_with_segments_handles_zero_playbacks(self) -> None:
        shots = [
            {
                "start_sec": 0.0,
                "end_sec": 5.0,
                "timestamp_label": "00:00-00:05",
                "visual": "Intro",
                "on_screen_text": "",
                "audio_or_narration": "",
                "cta_moment": False,
            }
        ]
        segments = [
            {
                "segment_report_id": "seg_zero",
                "segment_start_ms": 0,
                "segment_end_ms": 2000,
                "playbacks_at_start": 0,
                "playbacks_at_end": 0,
                "cta_clicks": None,
            }
        ]
        aligned = align_shots_with_segments(shots, segments)
        assert aligned[0]["cta_clicks_per_100_playbacks"] is None
        assert aligned[0]["retention_pct"] is None
        assert len(aligned[0]["overlapping_shots"]) == 1
