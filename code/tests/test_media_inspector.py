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

    def test_video_window_keyed_caching_and_prompt_focus(self, tmp_path: Path) -> None:
        vid_path = tmp_path / "dataset" / "media" / "starbucks" / "foo.mp4"
        vid_path.parent.mkdir(parents=True)
        vid_path.write_bytes(b"\x00\x00\x00\x18ftypmp42FAKEVIDEO")

        win1_payload = {
            "media_type": "video",
            "detected_language": "English",
            "summary": "Forward-facing barista holds two iced latte cups.",
            "visual_inventory": ["2 iced latte cups", "forward-facing barista"],
            "on_screen_text": ["Summer Sips"],
            "cta_elements": [],
            "brand_elements": ["Starbucks logo"],
            "duration_sec": 36.0,
            "shots": [
                {
                    "start_sec": 0.4,
                    "end_sec": 4.4,
                    "timestamp_label": "00:00-00:04",
                    "visual": "Medium forward-facing shot of barista holding 2 green-straw cups.",
                    "on_screen_text": "Summer Sips",
                    "audio_or_narration": "Cool down today.",
                    "cta_moment": False,
                }
            ],
        }
        win2_payload = {
            "media_type": "video",
            "detected_language": "English",
            "summary": "Side-profile hands-only smartphone app order demo with Order Now button.",
            "visual_inventory": ["side-profile hand", "matte black smartphone", "Order Now button"],
            "on_screen_text": ["Order Now", "20% Off"],
            "cta_elements": ["Order Now button"],
            "brand_elements": ["Starbucks App"],
            "duration_sec": 36.0,
            "shots": [
                {
                    "start_sec": 31.7,
                    "end_sec": 35.8,
                    "timestamp_label": "00:32-00:36",
                    "visual": "Side-profile close-up of hand tapping Order Now in mobile app demo.",
                    "on_screen_text": "Order Now",
                    "audio_or_narration": "Tap to order ahead.",
                    "cta_moment": True,
                }
            ],
        }
        fake = FakeGenAIClient([
            _make_fake_response(json.dumps(win1_payload), prompt_tokens=500, output_tokens=150),
            _make_fake_response(json.dumps(win2_payload), prompt_tokens=500, output_tokens=150),
        ])
        cfg = _test_config(tmp_path)
        client = GeminiClient(cfg, client=fake, sleep_fn=lambda _: None)
        cache_path = tmp_path / "media_atlas.json"
        inspector = MediaInspector(client=client, cache_path=cache_path)

        # Window 1: 0.4s-4.4s -> cache miss (1 API call)
        res_w1 = inspector.inspect_asset("ad_early", vid_path, window_bounds=(400, 4400))
        assert res_w1["cache_hit"] is False
        assert res_w1["cache_key"] == "media/starbucks/foo.mp4@400-4400ms"
        assert res_w1["window_label"] == "0.4s-4.4s"
        assert res_w1["window_bounds"] == [400, 4400]
        assert "Forward-facing" in res_w1["summary"]
        assert len(fake.models.calls) == 1
        prompt1 = fake.models.calls[0]["contents"][0]
        assert "0.4s-4.4s" in prompt1
        assert "forward-facing" in prompt1.lower()

        # Window 2 on SAME MP4: 31.7s-35.8s -> separate cache miss (2nd API call)
        res_w2 = inspector.inspect_asset("ad_late", vid_path, window_bounds=(31700, 35800))
        assert res_w2["cache_hit"] is False
        assert res_w2["cache_key"] == "media/starbucks/foo.mp4@31700-35800ms"
        assert res_w2["window_label"] == "31.7s-35.8s"
        assert res_w2["window_bounds"] == [31700, 35800]
        assert "Side-profile" in res_w2["summary"]
        assert len(fake.models.calls) == 2
        prompt2 = fake.models.calls[1]["contents"][0]
        assert "31.7s-35.8s" in prompt2

        # Re-querying both windows on a fresh inspector reloaded from disk -> 0 extra API calls
        inspector2 = MediaInspector(client=client, cache_path=cache_path)
        hit_w1 = inspector2.inspect_asset("ad_early_2", vid_path, window_bounds=(400, 4400))
        hit_w2 = inspector2.inspect_asset("ad_late_2", vid_path, window_bounds=(31700, 35800))
        assert hit_w1["cache_hit"] is True
        assert hit_w1["summary"] == res_w1["summary"]
        assert hit_w1["window_label"] == "0.4s-4.4s"
        assert hit_w2["cache_hit"] is True
        assert hit_w2["summary"] == res_w2["summary"]
        assert hit_w2["window_label"] == "31.7s-35.8s"
        assert len(fake.models.calls) == 2

        # Verify persisted atlas JSON has both distinct keys
        persisted = json.loads(cache_path.read_text(encoding="utf-8"))
        assert "media/starbucks/foo.mp4@400-4400ms" in persisted
        assert "media/starbucks/foo.mp4@31700-35800ms" in persisted

    def test_backward_compatible_full_asset_cache_key_coexists_with_windows(self, tmp_path: Path) -> None:
        vid_path = tmp_path / "dataset" / "media" / "starbucks" / "legacy.mp4"
        vid_path.parent.mkdir(parents=True)
        vid_path.write_bytes(b"\x00\x00\x00\x18ftypmp42LEGACY")

        # Pre-populate legacy media_atlas.json entry without window_bounds/window_label
        cache_path = tmp_path / "media_atlas.json"
        legacy_atlas = {
            "media/starbucks/legacy.mp4": {
                "media_type": "video",
                "detected_language": "English",
                "summary": "Legacy full-video inspection from existing media_atlas.json.",
                "visual_inventory": ["iced coffee cup"],
                "on_screen_text": ["Try Today"],
                "cta_elements": ["Try Today"],
                "brand_elements": ["Starbucks"],
                "duration_sec": 15.0,
                "shots": [],
                "media_files": ["legacy.mp4"],
                "model_used": "gemini-2.5-flash",
            }
        }
        cache_path.write_text(json.dumps(legacy_atlas), encoding="utf-8")

        win_payload = {
            "media_type": "video",
            "detected_language": "English",
            "summary": "Window-specific inspection for 2.0s-6.0s.",
            "visual_inventory": ["close-up cup"],
            "on_screen_text": ["20% OFF"],
            "cta_elements": ["Claim Offer"],
            "brand_elements": ["Starbucks"],
            "duration_sec": 15.0,
            "shots": [],
        }
        fake = FakeGenAIClient([_make_fake_response(json.dumps(win_payload))])
        cfg = _test_config(tmp_path)
        client = GeminiClient(cfg, client=fake, sleep_fn=lambda _: None)
        inspector = MediaInspector(client=client, cache_path=cache_path)

        # Full-asset lookup hits legacy key with 0 API calls
        full_res = inspector.inspect_asset("ad_legacy", "media/starbucks/legacy.mp4")
        assert full_res["cache_hit"] is True
        assert full_res["cache_key"] == "media/starbucks/legacy.mp4"
        assert full_res["window_label"] == "full"
        assert full_res["window_bounds"] is None
        assert "Legacy full-video" in full_res["summary"]
        assert len(fake.models.calls) == 0

        # Windowed lookup on the same file caches under its own key without overwriting legacy key
        win_res = inspector.inspect_asset(
            "ad_win", "media/starbucks/legacy.mp4", window_bounds=(2000, 6000)
        )
        assert win_res["cache_hit"] is False
        assert win_res["cache_key"] == "media/starbucks/legacy.mp4@2000-6000ms"
        assert win_res["window_label"] == "2.0s-6.0s"
        assert len(fake.models.calls) == 1

        # Legacy key is still intact
        persisted = json.loads(cache_path.read_text(encoding="utf-8"))
        assert "media/starbucks/legacy.mp4" in persisted
        assert "media/starbucks/legacy.mp4@2000-6000ms" in persisted

    def test_inspect_case_media_dossier_and_cache_reuse(self, tmp_path: Path) -> None:
        dataset_dir = tmp_path / "dataset"
        media_dir = dataset_dir / "media" / "starbucks"
        media_dir.mkdir(parents=True)
        (media_dir / "hero.jpg").write_bytes(b"\xff\xd8\xff\xe0HERO")
        (media_dir / "clip.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42CLIP")
        (media_dir / "peer.jpg").write_bytes(b"\xff\xd8\xff\xe0PEER")

        img_payload = {
            "media_type": "image",
            "detected_language": "English",
            "summary": "Two matte ceramic cups on wooden table with Order Now badge.",
            "visual_inventory": ["2 matte ceramic cups", "wooden table"],
            "on_screen_text": ["Order Now", "Limited Time"],
            "cta_elements": ["Order Now badge"],
            "brand_elements": ["Starbucks"],
            "duration_sec": None,
            "shots": [],
        }
        vid_payload = {
            "media_type": "video",
            "detected_language": "English",
            "summary": "Overhead shot of iced latte pour followed by Tap to Order CTA.",
            "visual_inventory": ["1 iced latte cup", "overhead camera angle"],
            "on_screen_text": ["Tap to Order"],
            "cta_elements": ["Tap to Order"],
            "brand_elements": ["Starbucks"],
            "duration_sec": 12.0,
            "shots": [
                {
                    "start_sec": 1.0,
                    "end_sec": 5.5,
                    "timestamp_label": "00:01-00:06",
                    "visual": "Overhead close-up of iced latte pour.",
                    "on_screen_text": "Tap to Order",
                    "audio_or_narration": "Refresh now.",
                    "cta_moment": True,
                }
            ],
        }
        peer_payload = {
            "media_type": "image",
            "detected_language": "Spanish",
            "summary": "Competitor cold brew bottle on marble counter.",
            "visual_inventory": ["cold brew bottle"],
            "on_screen_text": ["Compra Hoy"],
            "cta_elements": ["Compra Hoy"],
            "brand_elements": ["PeerBrand"],
            "duration_sec": None,
            "shots": [],
        }
        fake = FakeGenAIClient([
            _make_fake_response(json.dumps(vid_payload)),
            _make_fake_response(json.dumps(img_payload)),
            _make_fake_response(json.dumps(peer_payload)),
        ])
        cfg = _test_config(tmp_path)
        client = GeminiClient(cfg, client=fake, sleep_fn=lambda _: None)
        cache_path = tmp_path / "atlas.json"
        inspector = MediaInspector(client=client, cache_path=cache_path)

        raw_evidence = {
            "deliveries": [
                {
                    "delivery_id": "del_vid_1",
                    "ad_id": "ad_vid",
                    "ad_source": "campaign",
                    "media_path": "media/starbucks/clip.mp4",
                    "ad_copy": "Try iced latte",
                },
                {
                    "delivery_id": "del_vid_2",
                    "ad_id": "ad_vid",
                    "ad_source": "campaign",
                    "media_path": "media/starbucks/clip.mp4",
                    "ad_copy": "Try iced latte",
                },
                {
                    "delivery_id": "del_img_1",
                    "ad_id": "ad_img",
                    "ad_source": "campaign",
                    "media_path": "media/starbucks/hero.jpg",
                    "ad_copy": "Two cups special",
                },
            ],
            "video_segments": {
                "del_vid_1": [
                    {"segment_start_ms": 1000, "segment_end_ms": 3000},
                ],
                "del_vid_2": [
                    {"segment_start_ms": 3000, "segment_end_ms": 5500},
                ],
            },
            "peer_ads": [
                {
                    "ad_id": "ad_peer",
                    "media_path": "media/starbucks/peer.jpg",
                    "ad_copy": "Compra hoy",
                    "deliveries": [],
                }
            ],
        }

        dossier = inspector.inspect_case_media(raw_evidence, media_root=dataset_dir, max_assets=8)
        assert list(dossier.keys()) == ["ad_vid", "ad_img", "ad_peer"]
        assert len(fake.models.calls) == 3

        # Video ad uses min(segment_start_ms)=1000 to max(segment_end_ms)=5500
        assert dossier["ad_vid"]["window_label"] == "1.0s-5.5s"
        assert dossier["ad_vid"]["detected_language"] == "English"
        assert "Overhead shot" in dossier["ad_vid"]["visual_summary"]
        assert dossier["ad_vid"]["on_screen_text"] == ["Tap to Order"]
        assert dossier["ad_vid"]["cta_elements"] == ["Tap to Order"]
        assert len(dossier["ad_vid"]["shots"]) == 1
        assert dossier["ad_vid"]["shots"][0]["cta_moment"] is True

        # Static image uses full asset
        assert dossier["ad_img"]["window_label"] == "full"
        assert dossier["ad_img"]["on_screen_text"] == ["Order Now", "Limited Time"]
        assert dossier["ad_img"]["shots"] == []

        # Second call hits cache with 0 extra API calls
        dossier2 = inspector.inspect_case_media(raw_evidence, media_root=dataset_dir, max_assets=8)
        assert dossier2 == dossier
        assert len(fake.models.calls) == 3

        # Respects max_assets cap (campaign deliveries come first)
        dossier_capped = inspector.inspect_case_media(raw_evidence, media_root=dataset_dir, max_assets=2)
        assert list(dossier_capped.keys()) == ["ad_vid", "ad_img"]

    def test_inspect_case_media_handles_missing_files_and_offline_client(self, tmp_path: Path) -> None:
        dataset_dir = tmp_path / "dataset"
        media_dir = dataset_dir / "media" / "demo"
        media_dir.mkdir(parents=True)
        (media_dir / "cached.jpg").write_bytes(b"\xff\xd8\xff\xe0CACHED")
        (media_dir / "uncached.jpg").write_bytes(b"\xff\xd8\xff\xe0UNCACHED")

        cache_path = tmp_path / "atlas.json"
        cache_path.write_text(
            json.dumps({
                "media/demo/cached.jpg": {
                    "media_type": "image",
                    "detected_language": "English",
                    "summary": "Pre-cached hero image.",
                    "visual_inventory": ["hero product"],
                    "on_screen_text": ["Buy Now"],
                    "cta_elements": ["Buy Now"],
                    "brand_elements": ["Demo"],
                    "duration_sec": None,
                    "shots": [],
                }
            }),
            encoding="utf-8",
        )

        raw_evidence = {
            "deliveries": [
                {
                    "delivery_id": "d1",
                    "ad_id": "ad_cached",
                    "ad_source": "campaign",
                    "media_path": "media/demo/cached.jpg",
                },
                {
                    "delivery_id": "d2",
                    "ad_id": "ad_missing",
                    "ad_source": "campaign",
                    "media_path": "media/demo/does_not_exist.jpg",
                },
                {
                    "delivery_id": "d3",
                    "ad_id": "ad_uncached",
                    "ad_source": "campaign",
                    "media_path": "media/demo/uncached.jpg",
                },
            ],
            "video_segments": {},
        }

        # 1) Disabled client (client=None): serves cached entry, skips missing & uncached without raising
        disabled_inspector = MediaInspector(client=None, cache_path=cache_path)
        dossier_disabled = disabled_inspector.inspect_case_media(raw_evidence, media_root=dataset_dir)
        assert list(dossier_disabled.keys()) == ["ad_cached"]
        assert dossier_disabled["ad_cached"]["visual_summary"] == "Pre-cached hero image."
        assert dossier_disabled["ad_cached"]["window_label"] == "full"

        # 2) Offline/failing client (raises API error on uncached): serves cached entry, skips failure without raising
        failing_fake = FakeGenAIClient([FakeAPIError(503, "OFFLINE")])
        cfg = _test_config(tmp_path, max_api_retries=0)
        failing_client = GeminiClient(cfg, client=failing_fake, sleep_fn=lambda _: None)
        offline_inspector = MediaInspector(client=failing_client, cache_path=cache_path)
        dossier_offline = offline_inspector.inspect_case_media(raw_evidence, media_root=dataset_dir)
        assert list(dossier_offline.keys()) == ["ad_cached"]
        assert dossier_offline["ad_cached"]["visual_summary"] == "Pre-cached hero image."
