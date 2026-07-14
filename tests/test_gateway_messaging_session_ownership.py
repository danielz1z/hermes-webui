"""Gateway-backed messaging sessions keep Hermes state.db transcript ownership.

These tests pin the narrow exception used by Hermex: WebUI may materialize a
lightweight messaging sidecar only when the Gateway owns chat execution. The
sidecar remains presentation metadata; completed turns are read from state.db
and are never copied into the WebUI transcript.
"""
import ast
import json
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace

import pytest

import api.config as config
import api.gateway_chat as gateway_chat
import api.models as models
import api.routes as routes
import api.streaming as streaming
from api.config import STREAMS, create_stream_channel


def _isolate_session_store(tmp_path, monkeypatch):
    session_dir = tmp_path / "sessions"
    session_dir.mkdir()
    sessions = OrderedDict()
    monkeypatch.setattr(models, "SESSION_DIR", session_dir)
    monkeypatch.setattr(models, "SESSION_INDEX_FILE", session_dir / "_index.json")
    monkeypatch.setattr(models, "SESSIONS", sessions)
    monkeypatch.setattr(config, "SESSION_DIR", session_dir)
    monkeypatch.setattr(config, "SESSION_INDEX_FILE", session_dir / "_index.json")
    monkeypatch.setattr(config, "SESSIONS", sessions)
    return session_dir


def _messaging_metadata(session_id, *, read_only=False):
    return {
        "session_id": session_id,
        "title": "Telegram conversation",
        "model": "test-model",
        "source_tag": "telegram",
        "raw_source": "telegram",
        "session_source": "messaging",
        "source_label": "Telegram",
        "read_only": read_only,
    }


def _missing_sidecar(monkeypatch, metadata):
    sid = metadata["session_id"]

    def missing(_sid):
        raise KeyError(_sid)

    monkeypatch.setattr(routes, "get_session", missing)
    monkeypatch.setattr(routes, "_lookup_cli_session_metadata", lambda _sid: dict(metadata))
    monkeypatch.setattr(routes, "get_cli_session_messages", lambda _sid, **_kwargs: [])
    monkeypatch.setattr(routes, "get_last_workspace", lambda: "/tmp")
    monkeypatch.setattr(routes, "get_config", lambda: {})
    assert sid


def test_gateway_backend_materializes_messaging_viewport(tmp_path, monkeypatch):
    session_dir = _isolate_session_store(tmp_path, monkeypatch)
    sid = "telegram_gateway_materialize"
    _missing_sidecar(monkeypatch, _messaging_metadata(sid))

    session = routes._get_or_materialize_session(
        sid,
        allow_messaging_viewport=True,
    )

    assert session.session_id == sid
    assert session.session_source == "messaging"
    assert session.source_tag == "telegram"
    assert session.messages == []
    assert (session_dir / f"{sid}.json").exists()


def test_legacy_backend_keeps_messaging_session_read_only(tmp_path, monkeypatch):
    session_dir = _isolate_session_store(tmp_path, monkeypatch)
    sid = "telegram_legacy_read_only"
    _missing_sidecar(monkeypatch, _messaging_metadata(sid))

    with pytest.raises(PermissionError, match="read-only"):
        routes._get_or_materialize_session(sid)

    assert not (session_dir / f"{sid}.json").exists()


def test_materialized_messaging_viewport_relocks_when_gateway_is_disabled(
    tmp_path, monkeypatch
):
    _isolate_session_store(tmp_path, monkeypatch)
    session = models.new_session()
    session.session_source = "messaging"
    session.source_tag = "telegram"
    session.raw_source = "telegram"
    session.read_only = False
    session.save()
    # A live Gateway config is not itself a mutation capability. Only the
    # chat-start admission path may pass allow_messaging_viewport=True.
    monkeypatch.setattr(routes, "webui_gateway_chat_enabled", lambda _cfg: True)
    monkeypatch.setattr(routes, "get_config", lambda: {})

    with pytest.raises(PermissionError, match="read-only"):
        routes._get_or_materialize_session(session.session_id)


def test_gateway_backend_never_overrides_explicit_read_only(tmp_path, monkeypatch):
    session_dir = _isolate_session_store(tmp_path, monkeypatch)
    sid = "telegram_explicit_read_only"
    _missing_sidecar(monkeypatch, _messaging_metadata(sid, read_only=True))

    with pytest.raises(PermissionError, match="read-only"):
        routes._get_or_materialize_session(
            sid,
            allow_messaging_viewport=True,
        )

    assert not (session_dir / f"{sid}.json").exists()


def test_gateway_messaging_completion_uses_state_db_once_without_sidecar_copy(
    tmp_path, monkeypatch
):
    _isolate_session_store(tmp_path, monkeypatch)

    canonical_messages = [
        {
            "role": "user",
            "content": "Say hello",
            "timestamp": 200.0,
            "message_id": "gateway-user-1",
        },
        {
            "role": "assistant",
            "content": "hello",
            "timestamp": 201.0,
            "message_id": "gateway-assistant-1",
        },
    ]

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def __iter__(self):
            yield b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n'
            yield b"data: [DONE]\n\n"

    monkeypatch.setenv("HERMES_WEBUI_GATEWAY_BASE_URL", "http://gateway.local")
    monkeypatch.setattr(gateway_chat, "RunJournalWriter", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(gateway_chat, "gateway_approval_unavailable_reason", lambda *_args: None)
    monkeypatch.setattr(gateway_chat.urllib.request, "urlopen", lambda _req, timeout=0: FakeResponse())
    monkeypatch.setattr(gateway_chat, "_cleanup_gateway_pending_mirror", lambda _sid: None)
    monkeypatch.setattr(
        streaming,
        "_load_webui_prefill_context",
        lambda _cfg: {
            "status": "not_configured",
            "source": "none",
            "label": "",
            "message_count": 0,
            "messages": [],
        },
    )
    monkeypatch.setattr(streaming, "_prefill_messages_with_webui_context", lambda _ctx, _cfg: [])
    canonical_reads = iter([[], canonical_messages])
    monkeypatch.setattr(
        models,
        "get_cli_session_messages",
        lambda _sid, **_kwargs: list(next(canonical_reads, canonical_messages)),
    )

    session = models.new_session()
    session.session_source = "messaging"
    session.source_tag = "telegram"
    session.raw_source = "telegram"
    session.source_label = "Telegram"
    stream_id = "stream-gateway-messaging-canonical"
    session.active_stream_id = stream_id
    session.pending_user_message = "Say hello"
    session.pending_attachments = []
    session.pending_started_at = 123.75
    session.pending_user_source = "webui"
    session.messages = []
    session.context_messages = []
    session.save()

    channel = create_stream_channel()
    subscriber = channel.subscribe()
    STREAMS[stream_id] = channel

    gateway_chat._run_gateway_chat_streaming(
        session.session_id,
        "Say hello",
        "test-model",
        str(tmp_path),
        stream_id,
        [],
        canonical_messaging_session=True,
    )

    saved = models.get_session(session.session_id)
    assert saved.messages == []
    assert list(saved.context_messages or []) == []

    events = []
    while not subscriber.empty():
        events.append(subscriber.get_nowait())
    done = next(item for item in events if item[0] == "done")
    done_messages = done[1]["session"]["messages"]
    assert [(m["role"], m["content"]) for m in done_messages] == [
        ("user", "Say hello"),
        ("assistant", "hello"),
    ]
    assert len(done_messages) == 2
    assert done[1]["session"]["message_count"] == 2


def test_late_cancel_after_canonical_commit_clears_messaging_pending_state(
    tmp_path, monkeypatch
):
    _isolate_session_store(tmp_path, monkeypatch)

    canonical_messages = [
        {"role": "user", "content": "Say hello", "timestamp": 200.0},
        {"role": "assistant", "content": "hello", "timestamp": 201.0},
    ]

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def __iter__(self):
            yield b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n'
            yield b"data: [DONE]\n\n"

    monkeypatch.setenv("HERMES_WEBUI_GATEWAY_BASE_URL", "http://gateway.local")
    monkeypatch.setattr(gateway_chat, "RunJournalWriter", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(gateway_chat, "gateway_approval_unavailable_reason", lambda *_args: None)
    monkeypatch.setattr(
        gateway_chat.urllib.request,
        "urlopen",
        lambda _req, timeout=0: FakeResponse(),
    )
    monkeypatch.setattr(gateway_chat, "_cleanup_gateway_pending_mirror", lambda _sid: None)
    monkeypatch.setattr(
        streaming,
        "_load_webui_prefill_context",
        lambda _cfg: {
            "status": "not_configured",
            "source": "none",
            "label": "",
            "message_count": 0,
            "messages": [],
        },
    )
    monkeypatch.setattr(
        streaming,
        "_prefill_messages_with_webui_context",
        lambda _ctx, _cfg: [],
    )
    monkeypatch.setattr(models, "get_cli_session_messages", lambda *_args, **_kwargs: [])

    session = models.new_session()
    session.session_source = "messaging"
    session.source_tag = "telegram"
    session.raw_source = "telegram"
    session.source_label = "Telegram"
    stream_id = "stream-gateway-messaging-late-cancel"
    session.active_stream_id = stream_id
    session.pending_user_message = "Say hello"
    session.pending_attachments = []
    session.pending_started_at = 123.75
    session.pending_user_source = "webui"
    session.messages = []
    session.context_messages = []
    session.save()

    channel = create_stream_channel()
    subscriber = channel.subscribe()
    STREAMS[stream_id] = channel

    def confirm_then_cancel(*_args, **_kwargs):
        gateway_chat.CANCEL_FLAGS[stream_id].set()
        return list(canonical_messages)

    monkeypatch.setattr(
        gateway_chat,
        "_wait_for_canonical_gateway_turn",
        confirm_then_cancel,
    )

    gateway_chat._run_gateway_chat_streaming(
        session.session_id,
        "Say hello",
        "test-model",
        str(tmp_path),
        stream_id,
        [],
        canonical_messaging_session=True,
    )

    saved = models.get_session(session.session_id)
    assert saved.active_stream_id is None
    assert saved.pending_user_message is None
    assert saved.pending_attachments is None
    assert saved.pending_started_at is None
    assert saved.pending_user_source is None
    assert saved.messages == []
    assert list(saved.context_messages or []) == []

    events = []
    while not subscriber.empty():
        events.append(subscriber.get_nowait())
    assert any(item[0] == "cancel" for item in events)
    assert not any(item[0] == "done" for item in events)


def test_canonical_turn_proof_rejects_stale_nonempty_history(monkeypatch):
    before = [
        {"role": "user", "content": "old", "timestamp": 1.0},
        {"role": "assistant", "content": "old reply", "timestamp": 2.0},
    ]
    monkeypatch.setattr(
        models,
        "get_cli_session_messages",
        lambda _sid, **_kwargs: list(before),
    )

    result = gateway_chat._wait_for_canonical_gateway_turn(
        "telegram_stale",
        before,
        user_text="new prompt",
        profile=None,
        timeout=0,
    )

    assert result is None


def test_canonical_turn_proof_accepts_new_user_then_assistant(monkeypatch):
    before = [
        {"role": "user", "content": "old", "timestamp": 1.0},
        {"role": "assistant", "content": "old reply", "timestamp": 2.0},
    ]
    after = before + [
        {"role": "user", "content": "new prompt", "timestamp": 3.0},
        {"role": "assistant", "content": "new reply", "timestamp": 4.0},
    ]
    monkeypatch.setattr(
        models,
        "get_cli_session_messages",
        lambda _sid, **_kwargs: list(after),
    )

    result = gateway_chat._wait_for_canonical_gateway_turn(
        "telegram_fresh",
        before,
        user_text="new prompt",
        profile=None,
        timeout=0,
    )

    assert result == after


def test_canonical_turn_proof_treats_state_db_error_as_unconfirmed(monkeypatch):
    def unavailable(_sid, **_kwargs):
        raise OSError("state db unavailable")

    monkeypatch.setattr(models, "get_cli_session_messages", unavailable)

    result = gateway_chat._wait_for_canonical_gateway_turn(
        "telegram_error",
        [],
        user_text="new prompt",
        profile=None,
        timeout=0,
    )

    assert result is None


def test_messaging_classifier_exception_fails_before_sidecar_creation(
    tmp_path, monkeypatch
):
    session_dir = _isolate_session_store(tmp_path, monkeypatch)
    sid = "telegram_classifier_error"
    _missing_sidecar(monkeypatch, _messaging_metadata(sid))

    def classifier_failed(_record):
        raise RuntimeError("classifier unavailable")

    monkeypatch.setattr(routes, "_is_messaging_session_record", classifier_failed)

    with pytest.raises(RuntimeError, match="classifier unavailable"):
        routes._get_or_materialize_session(
            sid,
            allow_messaging_viewport=True,
        )

    assert not (session_dir / f"{sid}.json").exists()


def test_parallel_first_materialization_reuses_canonical_session(
    tmp_path, monkeypatch
):
    _isolate_session_store(tmp_path, monkeypatch)
    sid = "telegram_parallel_materialize"
    metadata = _messaging_metadata(sid)
    monkeypatch.setattr(
        routes,
        "_lookup_cli_session_metadata",
        lambda _sid: dict(metadata),
    )
    monkeypatch.setattr(routes, "get_cli_session_messages", lambda _sid, **_kwargs: [])
    monkeypatch.setattr(routes, "get_last_workspace", lambda: str(tmp_path))

    def materialize():
        return routes._get_or_materialize_session(
            sid,
            allow_messaging_viewport=True,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = list(pool.map(lambda _index: materialize(), range(2)))

    assert first is second


def test_pinned_gateway_owner_bypasses_later_runtime_adapter_flip(monkeypatch):
    import api.runtime_adapter as runtime_adapter

    session = SimpleNamespace(session_id="pinned-gateway", profile=None)
    captured = {}

    monkeypatch.setattr(runtime_adapter, "runtime_adapter_enabled", lambda: True)
    monkeypatch.setattr(runtime_adapter, "runtime_adapter_runner_enabled", lambda: False)

    def adapter_must_not_build(**_kwargs):
        raise AssertionError("pinned Gateway start switched to runtime adapter")

    monkeypatch.setattr(runtime_adapter, "build_runtime_adapter", adapter_must_not_build)

    def direct_start(_session, **kwargs):
        captured.update(kwargs)
        return {"_status": 200, "stream_id": "pinned-stream"}

    monkeypatch.setattr(routes, "_start_chat_stream_for_session", direct_start)

    response = routes._start_run(
        session,
        msg="hello",
        attachments=[],
        workspace="/tmp",
        model="test-model",
        model_provider=None,
        normalized_model=False,
        source="webui",
        route="/api/chat/start",
        backend_is_gateway=True,
    )

    assert response["stream_id"] == "pinned-stream"
    assert captured["backend_is_gateway"] is True


def _patch_gateway_worker_common(monkeypatch, response_text="hello"):
    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def __iter__(self):
            payload = json.dumps(
                {"choices": [{"delta": {"content": response_text}}]}
            )
            yield f"data: {payload}\n\n".encode()
            yield b"data: [DONE]\n\n"

    monkeypatch.setenv("HERMES_WEBUI_GATEWAY_BASE_URL", "http://gateway.local")
    monkeypatch.setattr(gateway_chat, "RunJournalWriter", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        gateway_chat,
        "gateway_approval_unavailable_reason",
        lambda *_args: None,
    )
    monkeypatch.setattr(
        gateway_chat.urllib.request,
        "urlopen",
        lambda _req, timeout=0: FakeResponse(),
    )
    monkeypatch.setattr(
        gateway_chat,
        "_cleanup_gateway_pending_mirror",
        lambda _sid: None,
    )
    monkeypatch.setattr(
        streaming,
        "_load_webui_prefill_context",
        lambda _cfg: {
            "status": "not_configured",
            "source": "none",
            "label": "",
            "message_count": 0,
            "messages": [],
        },
    )
    monkeypatch.setattr(
        streaming,
        "_prefill_messages_with_webui_context",
        lambda _ctx, _cfg: [],
    )


def _pending_messaging_session(stream_id, prompt):
    session = models.new_session()
    session.session_source = "messaging"
    session.source_tag = "telegram"
    session.raw_source = "telegram"
    session.source_label = "Telegram"
    session.active_stream_id = stream_id
    session.pending_user_message = prompt
    session.pending_attachments = []
    session.pending_started_at = 123.75
    session.pending_user_source = "webui"
    session.messages = []
    session.context_messages = []
    session.save()
    return session


def test_unconfirmed_canonical_commit_retains_pending_prompt(tmp_path, monkeypatch):
    _isolate_session_store(tmp_path, monkeypatch)
    _patch_gateway_worker_common(monkeypatch)
    prior = [
        {"role": "user", "content": "old", "timestamp": 1.0},
        {"role": "assistant", "content": "old reply", "timestamp": 2.0},
    ]
    monkeypatch.setattr(
        models,
        "get_cli_session_messages",
        lambda _sid, **_kwargs: list(prior),
    )
    monkeypatch.setattr(
        gateway_chat,
        "_wait_for_canonical_gateway_turn",
        lambda *_args, **_kwargs: None,
    )

    stream_id = "stream-canonical-unconfirmed"
    session = _pending_messaging_session(stream_id, "Say hello")
    channel = create_stream_channel()
    subscriber = channel.subscribe()
    STREAMS[stream_id] = channel

    gateway_chat._run_gateway_chat_streaming(
        session.session_id,
        "Say hello",
        "test-model",
        str(tmp_path),
        stream_id,
        [],
        canonical_messaging_session=True,
    )

    saved = models.get_session(session.session_id)
    assert saved.active_stream_id is None
    assert saved.pending_user_message == "Say hello"
    assert saved.messages == []
    assert list(saved.context_messages or []) == []
    events = []
    while not subscriber.empty():
        events.append(subscriber.get_nowait())
    assert any(
        event == "apperror" and payload.get("type") == "gateway_canonical_unconfirmed"
        for event, payload in events
    )
    assert all(event != "done" for event, _payload in events)


def test_runs_api_messaging_completion_uses_same_canonical_contract(
    tmp_path, monkeypatch
):
    _isolate_session_store(tmp_path, monkeypatch)
    _patch_gateway_worker_common(monkeypatch, response_text="runs reply")
    canonical = [
        {"role": "user", "content": "Run it", "timestamp": 10.0},
        {"role": "assistant", "content": "runs reply", "timestamp": 11.0},
    ]
    reads = iter([[], canonical])
    monkeypatch.setattr(
        models,
        "get_cli_session_messages",
        lambda _sid, **_kwargs: list(next(reads, canonical)),
    )
    monkeypatch.setattr(gateway_chat, "_gateway_use_runs_api_enabled", lambda _cfg: True)
    monkeypatch.setattr(
        gateway_chat,
        "gateway_supports_approval",
        lambda _base_url, _api_key: True,
    )
    monkeypatch.setattr(
        gateway_chat,
        "_run_gateway_runs_api_streaming",
        lambda *_args, **_kwargs: (
            "runs reply",
            {"input_tokens": 1, "output_tokens": 2, "estimated_cost": 0},
        ),
    )

    stream_id = "stream-runs-canonical"
    session = _pending_messaging_session(stream_id, "Run it")
    channel = create_stream_channel()
    subscriber = channel.subscribe()
    STREAMS[stream_id] = channel

    gateway_chat._run_gateway_chat_streaming(
        session.session_id,
        "Run it",
        "test-model",
        str(tmp_path),
        stream_id,
        [],
        canonical_messaging_session=True,
    )

    saved = models.get_session(session.session_id)
    assert saved.messages == []
    assert list(saved.context_messages or []) == []
    events = []
    while not subscriber.empty():
        events.append(subscriber.get_nowait())
    done = next(payload for event, payload in events if event == "done")
    assert [(m["role"], m["content"]) for m in done["session"]["messages"]] == [
        ("user", "Run it"),
        ("assistant", "runs reply"),
    ]


def test_only_chat_start_receives_messaging_viewport_capability():
    source = Path(routes.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node

    granted_callers = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if not isinstance(node.func, ast.Name):
            continue
        if node.func.id != "_get_or_materialize_session":
            continue
        if not any(keyword.arg == "allow_messaging_viewport" for keyword in node.keywords):
            continue
        parent = node
        while parent is not None and not isinstance(parent, ast.FunctionDef):
            parent = parents.get(parent)
        granted_callers.append(parent.name if parent is not None else "<module>")

    assert granted_callers == ["_handle_chat_start"]


def test_parallel_first_starts_accept_one_and_conflict_one(tmp_path, monkeypatch):
    _isolate_session_store(tmp_path, monkeypatch)
    config.STREAMS.clear()
    config.SESSION_AGENT_LOCKS.clear()
    config.ACTIVE_RUNS.clear()
    sid = "telegram_parallel_start"
    metadata = _messaging_metadata(sid)
    monkeypatch.setattr(
        routes,
        "_lookup_cli_session_metadata",
        lambda _sid: dict(metadata),
    )
    monkeypatch.setattr(routes, "get_cli_session_messages", lambda _sid, **_kwargs: [])
    monkeypatch.setattr(routes, "get_last_workspace", lambda: str(tmp_path))
    monkeypatch.setattr(routes, "set_last_workspace", lambda _workspace: None)
    monkeypatch.setattr(routes, "publish_session_list_changed", lambda *_a, **_k: None)

    import api.turn_journal as turn_journal

    monkeypatch.setattr(
        turn_journal,
        "append_turn_journal_event",
        lambda *_args, **_kwargs: {"turn_id": "parallel-turn"},
    )

    class NoopThread:
        def __init__(self, *args, **kwargs):
            self.target = kwargs.get("target")

        def start(self):
            return None

    monkeypatch.setattr(routes, "threading", SimpleNamespace(Thread=NoopThread))
    barrier = Barrier(2)

    def start():
        session = routes._get_or_materialize_session(
            sid,
            allow_messaging_viewport=True,
        )
        barrier.wait()
        return routes._start_chat_stream_for_session(
            session,
            msg="only once",
            attachments=[],
            workspace=str(tmp_path),
            model="test-model",
            backend_is_gateway=True,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        responses = list(pool.map(lambda _index: start(), range(2)))

    assert sorted(response.get("_status", 200) for response in responses) == [200, 409]
    config.STREAMS.clear()
    config.SESSION_AGENT_LOCKS.clear()
