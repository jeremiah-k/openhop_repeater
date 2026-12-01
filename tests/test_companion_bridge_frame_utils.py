import asyncio
from dataclasses import dataclass
from enum import Enum
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from openhop_core.companion.constants import PUSH_CODE_MSG_WAITING, RESP_CODE_NO_MORE_MESSAGES
from openhop_core.companion.models import MessageEvent

from repeater.companion.bridge import RepeaterCompanionBridge, _to_json_safe
from repeater.companion.frame_server import CompanionFrameServer
from repeater.companion.utils import normalize_companion_identity_key, validate_companion_node_name


class _Mode(Enum):
    A = "a"


@dataclass
class _Dc:
    n: int
    b: bytes


def test_to_json_safe_handles_enums_bytes_collections_and_dataclass():
    payload = {
        "enum": _Mode.A,
        "bytes": b"\x01\x02",
        "tuple": (1, _Mode.A, b"x"),
        "dc": _Dc(3, b"\xff"),
        "nested": {"k": _Mode.A},
    }

    out = _to_json_safe(payload)
    assert out["enum"] == "a"
    assert out["bytes"] == "0102"
    assert out["tuple"] == [1, "a", "78"]
    assert out["dc"] == {"n": 3, "b": "ff"}
    assert out["nested"]["k"] == "a"


def test_bridge_save_prefs_persists_and_calls_callback():
    @dataclass
    class _Prefs:
        node_name: str
        retry: int

    sqlite = SimpleNamespace(companion_save_prefs=MagicMock())
    callback = MagicMock()

    bridge = object.__new__(RepeaterCompanionBridge)
    bridge._sqlite_handler = sqlite
    bridge._companion_hash = "abc123"
    bridge._on_prefs_saved = callback
    bridge.prefs = cast(Any, _Prefs(node_name="node-1", retry=2))

    bridge._save_prefs()

    sqlite.companion_save_prefs.assert_called_once()
    args = sqlite.companion_save_prefs.call_args[0]
    assert args[0] == "abc123"
    assert args[1]["node_name"] == "node-1"
    callback.assert_called_once_with("node-1")


def test_bridge_load_prefs_merges_known_fields_with_type_conversion():
    @dataclass
    class _Prefs:
        node_name: str = "orig"
        retries: int = 1
        enabled: bool = False
        ratio: float = 0.5

    stored = {
        "node_name": "new-name",
        "retries": "7",
        "enabled": 1,
        "ratio": "1.25",
        "unknown": "ignore",
        "retries_bad": "NaN",
    }
    sqlite = SimpleNamespace(companion_load_prefs=lambda _h: stored)

    bridge = object.__new__(RepeaterCompanionBridge)
    bridge._sqlite_handler = sqlite
    bridge._companion_hash = "hash"
    bridge.prefs = cast(Any, _Prefs())

    bridge._load_prefs()

    assert bridge.prefs.node_name == "new-name"
    assert cast(Any, bridge.prefs).retries == 7
    assert cast(Any, bridge.prefs).enabled is True
    assert cast(Any, bridge.prefs).ratio == 1.25


def test_bridge_load_prefs_ignores_invalid_or_missing_backend():
    @dataclass
    class _Prefs:
        node_name: str = "orig"

    bridge = object.__new__(RepeaterCompanionBridge)
    bridge._sqlite_handler = None
    bridge._companion_hash = ""
    bridge.prefs = cast(Any, _Prefs())
    bridge._load_prefs()
    assert bridge.prefs.node_name == "orig"


@pytest.mark.asyncio
async def test_frame_server_persistence_paths_and_stop():
    sqlite = SimpleNamespace(
        companion_push_message=MagicMock(),
        companion_max_arrival_seq=MagicMock(return_value=0),
        companion_recover_retirements=MagicMock(),
        companion_peek_message=MagicMock(
            return_value=(
                11,
                {
                    "sender_key": b"k",
                    "txt_type": 1,
                    "timestamp": 2,
                    "text": "hello",
                    "is_channel": True,
                    "channel_idx": 3,
                    "path_len": 1,
                },
            )
        ),
        companion_stage_retirement=MagicMock(return_value=True),
        companion_finalize_retirement=MagicMock(return_value=True),
        companion_save_contacts=MagicMock(),
        companion_save_channels=MagicMock(),
        companion_upsert_contact=MagicMock(),
    )
    bridge = SimpleNamespace(
        message_queue=SimpleNamespace(
            remove=MagicMock(), pop_last=MagicMock(), peek=MagicMock(return_value=None)
        ),
        sync_next_message=lambda: None,
        get_contacts=lambda: [],
        channels=SimpleNamespace(max_channels=2),
        get_channel=lambda idx: None,
    )

    with (
        patch(
            "repeater.companion.frame_server._BaseFrameServer.__init__", lambda self, **kwargs: None
        ),
        patch("repeater.companion.frame_server._BaseFrameServer.stop", AsyncMock()) as base_stop,
    ):
        srv = CompanionFrameServer(bridge=bridge, companion_hash="h", sqlite_handler=sqlite)
        srv.bridge = bridge
        srv.companion_hash = "h"
        srv._message_lock = asyncio.Lock()
        srv._client_attach_lock = asyncio.Lock()
        srv._write_queue = asyncio.Queue()
        srv._client_writer = _OpenWriter()
        srv._write_frame = MagicMock(return_value=True)
        srv._build_message_frame = MagicMock(return_value=b"frame")

        entry = SimpleNamespace()  # bears __dict__, like a real QueuedMessage
        await srv._persist_companion_message({"text": "x"}, entry)
        # The entry bears no admission number (a bare namespace), so the row
        # is written without one and falls back to its row order at read time.
        sqlite.companion_push_message.assert_called_once_with(
            "h",
            {"text": "x"},
            None,
            None,
            busy_timeout_ms=CompanionFrameServer._STORE_BUSY_TIMEOUT_MS,
            duplicate_is_retained=True,
        )
        bridge.message_queue.remove.assert_called_once_with(entry)

        peeked = srv._sync_next_from_persistence()
        assert peeked is not None
        row_id, msg = peeked
        assert row_id == 11
        assert msg.text == "hello"

        def delete_after_admission(*args):
            srv._write_frame.assert_called_once_with(b"frame")
            return True

        sqlite.companion_stage_retirement.side_effect = delete_after_admission
        await srv._cmd_sync_next_message(b"")
        srv._write_frame.assert_called_once_with(b"frame")
        # The row is only deleted once the frame has been queued.
        sqlite.companion_stage_retirement.assert_called_once_with(
            "h", 11, CompanionFrameServer._STORE_BUSY_TIMEOUT_MS
        )

        contact = SimpleNamespace(
            public_key=b"\x01\x02",
            name="n",
            adv_type=1,
            flags=0,
            out_path_len=1,
            out_path=b"\x03",
            last_advert_timestamp=4,
            lastmod=5,
            gps_lat=1.1,
            gps_lon=2.2,
            sync_since=6,
        )
        await srv._persist_contact(contact)
        sqlite.companion_upsert_contact.assert_called_once()

        bridge.get_contacts = lambda: [contact]
        bridge.get_channel = lambda idx: (
            SimpleNamespace(name="c1", secret="s") if idx == 1 else None
        )
        await srv.stop()

        sqlite.companion_save_contacts.assert_called_once()
        sqlite.companion_save_channels.assert_called_once_with(
            "h", [{"channel_idx": 1, "name": "c1", "secret": "s"}]
        )
        base_stop.assert_awaited_once()


@pytest.mark.asyncio
async def test_frame_server_no_more_messages_response_when_empty():
    bridge = SimpleNamespace(sync_next_message=lambda: None)

    with patch(
        "repeater.companion.frame_server._BaseFrameServer.__init__", lambda self, **kwargs: None
    ):
        srv = CompanionFrameServer(bridge=bridge, companion_hash="h", sqlite_handler=None)
        srv.bridge = bridge
        srv._message_lock = asyncio.Lock()
        srv._client_attach_lock = asyncio.Lock()
        srv._write_queue = asyncio.Queue()
        srv._client_writer = _OpenWriter()
        srv._write_frame = MagicMock(return_value=True)
        await srv._cmd_sync_next_message(b"")
        # RESP_CODE_NO_MORE_MESSAGES is encoded as a single-byte frame.
        assert srv._write_frame.call_args[0][0] == bytes([RESP_CODE_NO_MORE_MESSAGES])


@pytest.mark.asyncio
async def test_restart_queue_rows_are_delivered_once_from_sqlite():
    class _FakeStore:
        """A queued-message store that only drops a row once it is deleted."""

        def __init__(self, rows):
            self.rows = list(rows)
            self.peeks = 0
            self.deleted = []
            self.staged = {}

        def companion_peek_message(self, companion_hash, busy_timeout_ms=None):
            self.peeks += 1
            if not self.rows:
                return None
            row_id, msg = self.rows[0]
            return row_id, dict(msg)

        def companion_finalize_retirement(self, companion_hash, row_id, busy_timeout_ms=None):
            return self.staged.pop(row_id, None) is not None

        def companion_stage_retirement(self, companion_hash, row_id, busy_timeout_ms=None):
            for index, (rid, message) in enumerate(self.rows):
                if rid == row_id:
                    assert srv._write_frame.call_args.args == (message["text"].encode(),)
                    self.rows.pop(index)
                    self.staged[row_id] = message
                    self.deleted.append(row_id)
                    return True
            return False

    sqlite = _FakeStore(
        [
            (1, {"sender_key": b"a", "timestamp": 1, "text": "first"}),
            (2, {"sender_key": b"b", "timestamp": 2, "text": "second"}),
        ]
    )
    bridge = SimpleNamespace(
        sync_next_message=lambda: None,
        message_queue=SimpleNamespace(peek=lambda: None),
    )

    with patch(
        "repeater.companion.frame_server._BaseFrameServer.__init__", lambda self, **kwargs: None
    ):
        srv = CompanionFrameServer(bridge=bridge, companion_hash="h", sqlite_handler=sqlite)
        srv.bridge = bridge
        srv.companion_hash = "h"
        srv._message_lock = asyncio.Lock()
        srv._client_attach_lock = asyncio.Lock()
        srv._write_queue = asyncio.Queue()
        srv._client_writer = _OpenWriter()
        srv._write_frame = MagicMock(return_value=True)
        srv._build_message_frame = lambda message: message.text.encode()

        await srv._cmd_sync_next_message(b"")
        await srv._cmd_sync_next_message(b"")
        await srv._cmd_sync_next_message(b"")

    assert [call.args[0] for call in srv._write_frame.call_args_list] == [
        b"first",
        b"second",
        bytes([RESP_CODE_NO_MORE_MESSAGES]),
    ]
    # Each row is deleted exactly once, after it has been queued.
    assert sqlite.deleted == [1, 2]
    assert sqlite.rows == []
    assert sqlite.staged == {}


@pytest.mark.asyncio
async def test_rejected_queue_callback_skips_sqlite_persistence_but_notifies_client():
    server = object.__new__(CompanionFrameServer)
    server._persist_companion_message = AsyncMock()
    server._enqueue_frame = MagicMock()

    await server._on_message_event(
        MessageEvent(
            sender_key=b"\x01" * 32,
            text="rejected",
            timestamp=1,
            txt_type=0,
            queued=False,
        )
    )

    server._persist_companion_message.assert_not_awaited()
    server._enqueue_frame.assert_called_once_with(bytes([PUSH_CODE_MSG_WAITING]))


def test_companion_utils_validation_and_normalization():
    assert normalize_companion_identity_key(" 0xAABB ") == "AABB"
    assert validate_companion_node_name("  node-1  ") == "node-1"

    with pytest.raises(ValueError):
        validate_companion_node_name(cast(Any, 123))
    with pytest.raises(ValueError):
        validate_companion_node_name("   ")
    with pytest.raises(ValueError):
        validate_companion_node_name("x" * 32)
    with pytest.raises(ValueError):
        validate_companion_node_name("bad\nname")


class _OpenWriter:
    """A live attached-transport double for tests that stub the write queue."""

    def write(self, _data):
        return None

    async def drain(self):
        return None

    def close(self):
        return None

    async def wait_closed(self):
        return None

    def is_closing(self):
        return False
