"""Free-tier guard, per-task model chains and daily-quota memory in call_gemini."""
import dataclasses
import sys
from datetime import datetime

import pytest
from google.genai.errors import ClientError

import recreate_video as rv

CHAINS = {
    "analysis": ("gemini-3.6-flash", "gemini-3.5-flash-lite"),
    "text": ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite"),
    "metadata": ("gemini-3.6-flash", "gemini-3.5-flash-lite"),
    "story": ("gemini-3.6-flash", "gemini-3.5-flash-lite"),
}
NOV_11 = datetime(2026, 11, 11, 12, 0, tzinfo=rv._PACIFIC)


@pytest.fixture
def env(tmp_path, monkeypatch):
    cfg = dataclasses.replace(
        rv.CONFIG, api_key="test-key-1", extra_api_keys=(),
        work_dir=tmp_path, max_wait_seconds=600, task_models=dict(CHAINS),
    )
    monkeypatch.setattr(rv, "CONFIG", cfg)
    monkeypatch.setattr(rv._STATE, "quota", None)
    monkeypatch.setattr(rv._STATE, "cooldowns", {})
    monkeypatch.setattr(rv, "_pacific_now", lambda: NOV_11)
    waits = []
    monkeypatch.setattr(rv, "_wait_with_countdown", lambda seconds, reason, notify: waits.append(seconds))
    return waits


def quota_error(quota_id, value="20", retry="37s"):
    body = {"error": {
        "code": 429,
        "message": "You exceeded your current quota, please check your plan and billing details.",
        "status": "RESOURCE_EXHAUSTED",
        "details": [
            {"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": [
                {"quotaMetric": "generativelanguage.googleapis.com/generate_content_free_tier_requests",
                 "quotaId": quota_id, "quotaValue": value},
            ]},
            {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": retry},
        ],
    }}
    return ClientError(429, body)


PER_DAY = "GenerateRequestsPerDayPerProjectPerModel-FreeTier"
PER_MINUTE = "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"


def failing_on(errors):
    """fn for call_gemini: raises errors[model] (once per entry) else returns the model."""
    calls = []

    def fn(model):
        calls.append(model)
        queue = errors.get(model)
        if queue:
            raise queue.pop(0)
        return model

    return fn, calls


class TestDailyQuota:
    def test_switches_to_next_model(self, env):
        fn, calls = failing_on({"gemini-3.6-flash": [quota_error(PER_DAY)]})
        assert rv.call_gemini(fn, task="analysis", throttle=False) == "gemini-3.5-flash-lite"
        assert calls == ["gemini-3.6-flash", "gemini-3.5-flash-lite"]

    def test_used_up_model_is_not_retried_by_later_calls(self, env):
        fn, _ = failing_on({"gemini-3.6-flash": [quota_error(PER_DAY)]})
        rv.call_gemini(fn, task="analysis", throttle=False)
        fn2, calls2 = failing_on({})
        rv.call_gemini(fn2, task="analysis", throttle=False)
        assert calls2 == ["gemini-3.5-flash-lite"]

    def test_all_used_up_raises_without_sending_a_request(self, env):
        for model in CHAINS["analysis"]:
            rv._mark_unavailable(model, "daily free quota used up")
        fn, calls = failing_on({})
        with pytest.raises(rv.QuotaExhaustedError, match="midnight Pacific"):
            rv.call_gemini(fn, task="analysis", throttle=False)
        assert calls == []

    def test_memory_survives_restart(self, env):
        rv._mark_unavailable("gemini-3.6-flash", "daily free quota used up")
        rv._STATE.quota = None  # new process: state is re-read from disk
        assert "gemini-3.6-flash" in rv._unavailable_models()

    def test_memory_clears_on_next_pacific_day(self, env, monkeypatch):
        rv._mark_unavailable("gemini-3.6-flash", "daily free quota used up")
        monkeypatch.setattr(rv, "_pacific_now", lambda: datetime(2026, 11, 12, 0, 1, tzinfo=rv._PACIFIC))
        assert rv._unavailable_models() == {}

    def test_calls_are_counted_per_model(self, env):
        fn, _ = failing_on({"gemini-3.6-flash": [quota_error(PER_DAY)]})
        rv.call_gemini(fn, task="analysis", throttle=False)
        assert rv.quota_snapshot()["calls"] == {"gemini-3.6-flash": 1, "gemini-3.5-flash-lite": 1}


class TestUnusableModels:
    def test_limit_zero_means_not_on_free_tier(self, env):
        fn, _ = failing_on({"gemini-3.6-flash": [quota_error(PER_DAY, value="0")]})
        rv.call_gemini(fn, task="analysis", throttle=False)
        assert rv._unavailable_models()["gemini-3.6-flash"] == "not available on the free tier"

    def test_model_not_found_skips_instead_of_failing(self, env):
        missing = ClientError(404, {"error": {"code": 404, "status": "NOT_FOUND",
                                              "message": "models/gemini-3.6-flash is not found"}})
        fn, calls = failing_on({"gemini-3.6-flash": [missing]})
        assert rv.call_gemini(fn, task="analysis", throttle=False) == "gemini-3.5-flash-lite"
        assert rv._unavailable_models()["gemini-3.6-flash"] == "model not found"

    def test_other_client_errors_stay_fatal(self, env):
        bad = ClientError(400, {"error": {"code": 400, "status": "INVALID_ARGUMENT", "message": "bad schema"}})
        fn, calls = failing_on({"gemini-3.6-flash": [bad]})
        with pytest.raises(rv.GeminiCallError):
            rv.call_gemini(fn, task="analysis", throttle=False)
        assert calls == ["gemini-3.6-flash"]
        assert rv._unavailable_models() == {}


def busy_error():
    from google.genai.errors import ServerError
    return ServerError(503, {"error": {"code": 503, "status": "UNAVAILABLE",
                                       "message": "The model is overloaded. Please try again later."}})


def server_error():
    from google.genai.errors import ServerError
    return ServerError(500, {"error": {"code": 500, "status": "INTERNAL", "message": "Internal error encountered."}})


def single_model_chain(monkeypatch):
    monkeypatch.setattr(rv, "CONFIG", dataclasses.replace(
        rv.CONFIG, task_models={**rv.CONFIG.task_models, "analysis": ("gemini-3.6-flash",)}))


class TestPerMinute:
    def test_switches_at_once_when_another_model_is_free(self, env):
        fn, calls = failing_on({"gemini-3.6-flash": [quota_error(PER_MINUTE, retry="37s")]})
        assert rv.call_gemini(fn, task="analysis", throttle=False) == "gemini-3.5-flash-lite"
        assert calls == ["gemini-3.6-flash", "gemini-3.5-flash-lite"] and env == []  # no waiting
        assert rv._cooling_models()["gemini-3.6-flash"] == pytest.approx(rv.MAX_RETRY_DELAY_SECONDS, abs=1)
        assert rv._unavailable_models() == {}  # only a short cooldown, not "used up"

    def test_waits_google_retry_delay_when_no_other_model(self, env, monkeypatch):
        single_model_chain(monkeypatch)
        fn, calls = failing_on({"gemini-3.6-flash": [quota_error(PER_MINUTE, retry="37s")]})
        assert rv.call_gemini(fn, task="analysis", throttle=False) == "gemini-3.6-flash"
        assert calls == ["gemini-3.6-flash", "gemini-3.6-flash"]
        assert len(env) == 1 and env[0] == pytest.approx(rv.MAX_RETRY_DELAY_SECONDS)


class TestBusyModels:
    def test_other_server_error_gets_one_quick_retry(self, env):
        fn, calls = failing_on({"gemini-3.6-flash": [server_error()]})
        assert rv.call_gemini(fn, task="analysis", throttle=False) == "gemini-3.6-flash"
        assert calls == ["gemini-3.6-flash", "gemini-3.6-flash"]
        assert len(env) == 1 and env[0] <= 2.5

    def test_other_server_error_twice_switches_and_cools_down(self, env):
        fn, calls = failing_on({"gemini-3.6-flash": [server_error(), server_error()]})
        assert rv.call_gemini(fn, task="analysis", throttle=False) == "gemini-3.5-flash-lite"
        assert calls == ["gemini-3.6-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite"]
        assert rv._cooling_models()["gemini-3.6-flash"] == pytest.approx(rv.COOLDOWN_BUSY_SECONDS, abs=2)

    def test_high_demand_switches_at_once(self, env):
        fn, calls = failing_on({"gemini-3.6-flash": [busy_error()]})
        assert rv.call_gemini(fn, task="analysis", throttle=False) == "gemini-3.5-flash-lite"
        assert calls == ["gemini-3.6-flash", "gemini-3.5-flash-lite"] and env == []  # no retry, no wait
        assert rv._cooling_models()["gemini-3.6-flash"] == pytest.approx(rv.COOLDOWN_BUSY_SECONDS, abs=2)

    def test_next_call_starts_on_a_model_that_is_answering(self, env):
        rv._cool_down("gemini-3.6-flash", 300)
        fn, calls = failing_on({})
        rv.call_gemini(fn, task="analysis", throttle=False)
        assert calls == ["gemini-3.5-flash-lite"]

    def test_cooldown_ends(self, env, monkeypatch):
        rv._cool_down("gemini-3.6-flash", 300)
        clock = rv.time.monotonic() + 301
        monkeypatch.setattr(rv.time, "monotonic", lambda: clock)
        fn, calls = failing_on({})
        rv.call_gemini(fn, task="analysis", throttle=False)
        assert calls == ["gemini-3.6-flash"]

    def test_every_model_busy_backs_off_instead_of_failing(self, env):
        fn, calls = failing_on({"gemini-3.6-flash": [busy_error()], "gemini-3.5-flash-lite": [busy_error()] * 2})
        # Last model standing: it backs off (capped at MAX_RETRY_DELAY_SECONDS = 5s) until it answers.
        assert rv.call_gemini(fn, task="analysis", throttle=False) == "gemini-3.5-flash-lite"
        assert calls == ["gemini-3.6-flash", "gemini-3.5-flash-lite", "gemini-3.5-flash-lite",
                         "gemini-3.5-flash-lite"]
        assert len(env) == 2 and all(w <= rv.MAX_RETRY_DELAY_SECONDS for w in env)

    def test_sidebar_shows_cooling_models(self, env):
        rv._cool_down("gemini-3.6-flash", 120)
        assert "gemini-3.6-flash" in rv.quota_snapshot()["cooling"]


class TestFilesCalls:
    def test_task_none_ignores_daily_memory(self, env):
        for model in rv.CONFIG.all_models():
            rv._mark_unavailable(model, "daily free quota used up")
        fn, calls = failing_on({})
        assert rv.call_gemini(fn, task=None, throttle=False) == ""
        assert rv.quota_snapshot()["calls"] == {}


class TestFreeTierGuard:
    def test_paid_model_is_rejected(self, env):
        cfg = dataclasses.replace(rv.CONFIG, task_models={**CHAINS, "text": ("gemini-3.8-flash",)})
        problems = cfg.problems()
        assert any("gemini-3.8-flash" in p and "free tier" in p for p in problems)

    def test_default_chains_are_all_free(self):
        for _, default in rv.TASK_MODEL_ENV.values():
            assert set(default.split(",")) <= rv.FREE_TIER_MODELS

    def test_shut_down_model_is_dropped_from_chains(self, env, monkeypatch):
        assert "gemini-3.6-flash" in rv.CONFIG.models_for("analysis")
        monkeypatch.setitem(rv.MODEL_SHUTDOWN, "gemini-3.6-flash", datetime(2026, 12, 1, tzinfo=rv._PACIFIC).date())
        monkeypatch.setattr(rv, "_pacific_now", lambda: datetime(2026, 12, 1, 0, 0, tzinfo=rv._PACIFIC))
        assert rv.CONFIG.models_for("analysis") == ["gemini-3.5-flash-lite"]


class TestModelOrder:
    def test_newest_working_model_leads_and_slow_lite_is_last(self):
        chain = rv.DEFAULT_MODEL_CHAIN.split(",")
        assert chain == ["gemini-3.6-flash", "gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]
        assert all("2.5" not in m for m in rv.FREE_TIER_MODELS)
        assert "gemini-3.8-flash" not in chain and "gemini-3.7-flash" not in chain

    def test_only_3x_models_in_all_default_chains(self):
        assert rv.FREE_SEARCH_MODELS == frozenset()
        assert rv.TASK_MODEL_ENV["metadata"][1] == rv.METADATA_MODEL_CHAIN
        assert rv.TASK_MODEL_ENV["story"][1] == rv.STORY_MODEL_CHAIN
        assert rv.TASK_MODEL_ENV["analysis"][1] == rv.TASK_MODEL_ENV["text"][1] == rv.DEFAULT_MODEL_CHAIN

    def test_deprecated_25_models_are_filtered_from_env_lists(self, monkeypatch):
        monkeypatch.setenv("GEMINI_METADATA_MODELS", "gemini-2.5-flash,gemini-2.5-flash-lite,gemini-3.6-flash")
        assert rv._env_models("GEMINI_METADATA_MODELS", rv.METADATA_MODEL_CHAIN) == ("gemini-3.6-flash",)

    def test_metadata_list_without_a_search_model_is_reported(self, monkeypatch):
        monkeypatch.setattr(rv, "FREE_SEARCH_MODELS", frozenset({"gemini-3.6-flash"}))
        cfg = dataclasses.replace(rv.CONFIG, task_models={
            **rv.CONFIG.task_models, "metadata": ("gemini-3.5-flash", "gemini-3.5-flash-lite")})
        assert any("GEMINI_METADATA_MODELS has no model that can use Google Search" in p for p in cfg.problems())

    def test_every_default_model_is_accepted(self):
        for _, default in rv.TASK_MODEL_ENV.values():
            assert set(default.split(",")) <= rv.FREE_TIER_MODELS


class TestStaleModules:
    @pytest.fixture(autouse=True)
    def restore_app_modules(self, monkeypatch):
        """drop_stale_app_modules removes the app modules from sys.modules;
        registering them first makes pytest put every one of them back, so
        later tests keep using the same module objects."""
        for name in rv.APP_MODULES:
            if name in sys.modules:
                monkeypatch.setitem(sys.modules, name, sys.modules[name])
            else:
                monkeypatch.delitem(sys.modules, name, raising=False)

    def test_changed_files_are_reimported(self, monkeypatch):
        import types
        stale = types.ModuleType("summary_short")
        stale.__file__ = rv.__file__
        stale._LOADED_MTIME = 0.0  # loaded before the file last changed
        monkeypatch.setitem(sys.modules, "summary_short", stale)
        assert "summary_short" in rv.drop_stale_app_modules()
        assert "summary_short" not in sys.modules

    def test_nothing_dropped_when_up_to_date(self, monkeypatch):
        for name in rv.APP_MODULES:
            monkeypatch.delitem(sys.modules, name, raising=False)
        monkeypatch.setitem(sys.modules, "recreate_video", rv)
        monkeypatch.setattr(rv, "_LOADED_MTIME", rv.Path(rv.__file__).stat().st_mtime)
        assert rv.drop_stale_app_modules() == []


class TestYoutubeFormat:
    def test_limit_is_on_the_short_side(self):
        fmt = rv.video_format(720)
        assert "[height<=1280][width<=1280]" in fmt and "[height<=720]" not in fmt


class TestMultiKeyRotation:
    @pytest.fixture
    def multi_env(self, tmp_path, monkeypatch):
        extra = (("gemini1", "secret-key-2"), ("gemini2", "secret-key-3"))
        cfg = dataclasses.replace(
            rv.CONFIG,
            api_key="secret-key-1",
            extra_api_keys=extra,
            soft_daily_limit=0,
            rpm=8,
            work_dir=tmp_path,
            max_wait_seconds=600,
            task_models=dict(CHAINS),
        )
        monkeypatch.setattr(rv, "CONFIG", cfg)
        monkeypatch.setattr(rv._STATE, "quota", None)
        monkeypatch.setattr(rv._STATE, "cooldowns", {})
        monkeypatch.setattr(rv._STATE, "clients", {})
        monkeypatch.setattr(rv._STATE, "last_calls", {})
        monkeypatch.setattr(rv._STATE, "recent_calls", {})
        monkeypatch.setattr(rv, "_pacific_now", lambda: NOV_11)
        waits = []
        monkeypatch.setattr(rv, "_wait_with_countdown", lambda seconds, reason, notify: waits.append(seconds))
        return waits

    def test_collects_and_deduplicates_keys(self, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "k1")
        monkeypatch.setenv("gemini", "k1")  # duplicate of GEMINI_API_KEY
        monkeypatch.setenv("gemini1", "k2")
        monkeypatch.setenv("gemini2", "k3")
        cfg = rv.Config(
            api_key=rv._primary_api_key_from_env(),
            extra_api_keys=rv._extra_api_keys_from_env(),
        )
        keys = cfg.configured_keys()
        assert [secret for _, secret in keys] == ["k1", "k2", "k3"]
        assert [rv._key_label(k_id) for k_id, _ in keys] == ["GEMINI_API_KEY", "gemini1", "gemini2"]

    def test_daily_quota_finishes_first_key_models_before_moving_to_second_key(self, multi_env):
        seen = []

        def fn(model):
            label = rv._key_label(rv._active_key_id())
            seen.append((label, model))
            if label == "GEMINI_API_KEY":
                raise quota_error(PER_DAY)
            return f"{label}:{model}"

        result = rv.call_gemini(fn, task="analysis", throttle=False)
        assert result == "gemini1:gemini-3.6-flash"
        assert seen == [
            ("GEMINI_API_KEY", "gemini-3.6-flash"),
            ("GEMINI_API_KEY", "gemini-3.5-flash-lite"),
            ("gemini1", "gemini-3.6-flash"),
        ]

    def test_sequential_three_key_exhaustion_no_auto_swap(self, multi_env):
        seen = []

        def fn(model):
            label = rv._key_label(rv._active_key_id())
            seen.append((label, model))
            if label in ("GEMINI_API_KEY", "gemini1"):
                raise quota_error(PER_DAY)
            return f"{label}:{model}"

        assert rv.call_gemini(fn, task="analysis", throttle=False) == "gemini2:gemini-3.6-flash"
        assert seen == [
            ("GEMINI_API_KEY", "gemini-3.6-flash"),
            ("GEMINI_API_KEY", "gemini-3.5-flash-lite"),
            ("gemini1", "gemini-3.6-flash"),
            ("gemini1", "gemini-3.5-flash-lite"),
            ("gemini2", "gemini-3.6-flash"),
        ]

    def test_no_auto_swap_keeps_using_first_key_when_not_exhausted(self, multi_env, monkeypatch):
        key_ids = rv._configured_key_ids()
        now = rv.time.monotonic()
        rv._STATE.last_calls[key_ids[0]] = now
        rv._STATE.recent_calls[key_ids[0]] = [now] * (rv.CONFIG.rpm - 1)
        seen = []

        def fn(model):
            seen.append(rv._key_label(rv._active_key_id()))
            return model

        assert rv.call_gemini(fn, task="analysis", throttle=False) == "gemini-3.6-flash"
        assert seen == ["GEMINI_API_KEY"]

    def test_rate_limit_tries_next_model_on_same_key_then_next_key(self, multi_env):
        seen = []

        def fn(model):
            label = rv._key_label(rv._active_key_id())
            seen.append((label, model))
            if label == "GEMINI_API_KEY":
                raise quota_error(PER_MINUTE, retry="30s")
            return f"{label}:{model}"

        assert rv.call_gemini(fn, task="analysis", throttle=False) == "gemini1:gemini-3.6-flash"
        assert multi_env == []
        assert seen == [
            ("GEMINI_API_KEY", "gemini-3.6-flash"),
            ("GEMINI_API_KEY", "gemini-3.5-flash-lite"),
            ("gemini1", "gemini-3.6-flash"),
        ]
        # Cooldown was capped at MAX_RETRY_DELAY_SECONDS (5s), never 30s
        cd = rv._cooling_models_for_key(rv._configured_key_ids()[0])
        assert cd["gemini-3.6-flash"] <= rv.MAX_RETRY_DELAY_SECONDS

    def test_invalid_key_fails_over_to_next_key(self, multi_env):
        bad_key = ClientError(403, {"error": {"code": 403, "status": "PERMISSION_DENIED",
                                              "message": "API key not valid. Please pass a valid API key."}})
        seen = []

        def fn(model):
            label = rv._key_label(rv._active_key_id())
            seen.append(label)
            if label == "GEMINI_API_KEY":
                raise bad_key
            return label

        assert rv.call_gemini(fn, task="analysis", throttle=False) == "gemini1"
        assert seen == ["GEMINI_API_KEY", "gemini1"]
        assert len(rv._invalid_keys()) == 1

    def test_search_quota_exhaustion_fails_over_across_keys(self, multi_env, monkeypatch):
        monkeypatch.setattr(rv, "FREE_SEARCH_MODELS", frozenset({"gemini-3.6-flash"}))
        search_err = ClientError(429, {"error": {
            "code": 429, "status": "RESOURCE_EXHAUSTED",
            "details": [{"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": [
                {"quotaMetric": "generativelanguage.googleapis.com/grounding_search", "quotaId": "SearchPerDay"}
            ]}],
        }})
        from types import SimpleNamespace

        class FakeModels:
            def generate_content(self, model, contents, config):
                label = rv._key_label(rv._active_key_id())
                if label == "GEMINI_API_KEY":
                    raise search_err
                chunk = SimpleNamespace(web=SimpleNamespace(title="Example", uri="https://example.com"))
                meta = SimpleNamespace(web_search_queries=["test query"], grounding_chunks=[chunk])
                cand = SimpleNamespace(grounding_metadata=meta, finish_reason="STOP")
                return SimpleNamespace(text='{"items": ["ok"]}', candidates=[cand])

        class Schema(rv.BaseModel):
            items: list[str]

        monkeypatch.setattr(rv, "get_client", lambda: SimpleNamespace(models=FakeModels()))
        res, queries, sources, model = rv.generate_with_optional_search(
            lambda s: "prompt", Schema, task="metadata", label="meta", require_search=True,
        )
        assert res.items == ["ok"]
        assert queries == ["test query"]
        assert not rv._search_used_up()  # key2 and key3 still have search quota

    def test_uploaded_video_cleans_up_and_reuploads_on_key_failover(self, multi_env, tmp_path):
        from types import SimpleNamespace

        video = tmp_path / "clip.mp4"
        video.write_bytes(b"fake")
        events = []

        def fake_upload(path, notify):
            label = rv._key_label(rv._active_key_id())
            events.append(("upload", label))
            return SimpleNamespace(uri=f"https://files/{label}", mime_type="video/mp4", name=f"files/{label}")

        def fake_client():
            label = rv._key_label(rv._active_key_id())
            return SimpleNamespace(files=SimpleNamespace(delete=lambda name: events.append(("delete", label, name))))

        def use_uploaded(uploaded, key_id):
            label = rv._key_label(key_id)
            events.append(("use", label, uploaded.uri))
            if label == "GEMINI_API_KEY":
                raise rv.QuotaExhaustedError("key1 exhausted")
            return f"ok:{label}"

        out = rv.run_with_uploaded_video(
            video, use_uploaded, task="analysis", upload_fn=fake_upload, client_fn=fake_client,
        )
        assert out == "ok:gemini1"
        assert events == [
            ("upload", "GEMINI_API_KEY"),
            ("use", "GEMINI_API_KEY", "https://files/GEMINI_API_KEY"),
            ("delete", "GEMINI_API_KEY", "files/GEMINI_API_KEY"),
            ("upload", "gemini1"),
            ("use", "gemini1", "https://files/gemini1"),
            ("delete", "gemini1", "files/gemini1"),
        ]
