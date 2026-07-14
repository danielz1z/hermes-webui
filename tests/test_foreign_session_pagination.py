from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import urlparse

import api.routes as routes


def _foreign_messages():
    messages = [
        {
            "role": "tool",
            "content": (
                '{"todos":[{"id":"history","content":"keep old todo",'
                '"status":"pending"}],"summary":{"total":1,"pending":1,'
                '"in_progress":0,"completed":0,"cancelled":0}}'
            ),
            "timestamp": 0.5,
        }
    ]
    for idx in range(100):
        messages.extend(
            [
                {"role": "user", "content": f"question {idx}", "timestamp": idx * 2 + 1},
                {"role": "assistant", "content": f"answer {idx}", "timestamp": idx * 2 + 2},
            ]
        )
    messages.extend(
        [
            {
                "role": "assistant",
                "content": "",
                "timestamp": 201,
                "tool_calls": [
                    {
                        "id": "call_tail",
                        "function": {"name": "terminal", "arguments": "{}"},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_tail",
                "content": "x" * 20_000,
                "timestamp": 202,
            },
            {"role": "assistant", "content": "final answer", "timestamp": 203},
        ]
    )
    messages.extend(
        {"role": "tool", "content": f"orphan result {idx}", "timestamp": 204 + idx}
        for idx in range(20)
    )
    return messages


def _foreign_session(messages):
    return SimpleNamespace(
        session_id="telegram_foreign_history",
        title="Imported Telegram history",
        workspace="/tmp",
        model="openai/gpt-test",
        messages=list(messages),
        created_at=1.0,
        updated_at=2.0,
        pinned=False,
        archived=False,
        project_id=None,
        profile="default",
        is_cli_session=True,
        source_tag="telegram",
        raw_source="telegram",
        session_source="messaging",
        source_label="Telegram",
        read_only=True,
    )


def _invoke(messages, query):
    captured = {}
    redacted_payloads = []
    session = _foreign_session(messages)
    raw_transport_count = len(messages) + 777
    metadata = {
        "session_id": session.session_id,
        "profile": "default",
        "source": "telegram",
        "source_tag": "telegram",
        "raw_source": "telegram",
        "session_source": "messaging",
        "source_label": "Telegram",
        "message_count": raw_transport_count,
        "actual_message_count": raw_transport_count,
        "updated_at": 2.0,
    }

    def fake_j(_handler, data, status=200, extra_headers=None):
        captured["data"] = data
        captured["status"] = status
        return data

    def fake_redact(payload):
        redacted_payloads.append(payload)
        return payload

    with patch("api.routes.get_session", side_effect=KeyError(session.session_id)), patch(
        "api.routes._lookup_cli_session_metadata", return_value=metadata
    ), patch(
        "api.routes._claim_or_synthesize_cli_session", return_value=(session, None)
    ), patch(
        "api.routes.redact_session_data", side_effect=fake_redact
    ), patch(
        "api.routes.j", side_effect=fake_j
    ):
        routes.handle_get(
            SimpleNamespace(headers={}),
            urlparse(f"/api/session?session_id={session.session_id}&{query}"),
        )

    return captured["data"]["session"], redacted_payloads[-1]


def test_foreign_session_tail_honors_visible_limit_before_redaction():
    messages = _foreign_messages()

    payload, redaction_input = _invoke(
        messages,
        "messages=1&resolve_model=0&msg_limit=2&expand_renderable=1",
    )

    assert [message["role"] for message in payload["messages"]] == [
        "assistant",
        "tool",
        "assistant",
    ]
    assert payload["messages"][0]["tool_calls"][0]["id"] == "call_tail"
    assert payload["messages"][1]["tool_call_id"] == "call_tail"
    assert payload["messages"][1]["_content_truncated"] is True
    assert payload["messages"][2]["content"] == "final answer"
    assert payload["message_count"] == len(messages)
    assert int(payload["actual_message_count"]) == len(messages) + 777
    assert payload["_messages_offset"] == 201
    assert payload["_messages_truncated"] is True
    assert payload["todo_state"]["todos"][0]["id"] == "history"
    assert len(redaction_input["messages"]) == 3


def test_foreign_session_msg_before_returns_the_previous_page():
    messages = _foreign_messages()

    payload, _ = _invoke(
        messages,
        "messages=1&resolve_model=0&msg_limit=2&msg_before=201",
    )

    assert [message["content"] for message in payload["messages"]] == [
        "question 99",
        "answer 99",
    ]
    assert payload["message_count"] == len(messages)
    assert payload["_messages_offset"] == 199
    assert payload["_messages_truncated"] is True


def test_foreign_session_metadata_only_omits_transcript_payload():
    messages = _foreign_messages()

    payload, redaction_input = _invoke(
        messages,
        "messages=0&resolve_model=0&msg_limit=50",
    )

    assert payload["messages"] == []
    assert payload["message_count"] == len(messages)
    assert int(payload["actual_message_count"]) == len(messages) + 777
    assert payload["todo_state"]["todos"][0]["id"] == "history"
    assert payload["_messages_offset"] == 0
    assert payload["_messages_truncated"] is False
    assert redaction_input["messages"] == []
