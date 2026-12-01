"""Serialize memory-to-SQLite transfer and client handoff without compensation."""

from __future__ import annotations

import asyncio
from unittest.mock import patch

import pytest
from openhop_core.companion.constants import (
    FRAME_OUTBOUND_PREFIX,
    RESP_CODE_NO_MORE_MESSAGES,
)
from openhop_core.companion.message_queue import MessageQueue
from openhop_core.companion.models import QueuedMessage
from openhop_core.protocol.constants import TXT_TYPE_PLAIN

from repeater.companion.frame_server import CompanionFrameServer
from repeater.companion.persistence_queue import PersistenceMessageQueue
from repeater.data_acquisition.sqlite_handler import SQLiteHandler

_HASH = "0x01"
_TO_THREAD = "repeater.companion.frame_server.asyncio.to_thread"


class _Bridge:
    """Bridge double exposing a real in-memory offline queue."""

    def __init__(self, max_size: int = 100):
        self.message_queue = MessageQueue(max_size=max_size)

    def sync_next_message(self):
        """Pop the next message, exactly like the real bridge does."""
        return self.message_queue.pop()


def _server(handler: SQLiteHandler, bridge: _Bridge) -> CompanionFrameServer:
    """A frame server wired to ``handler`` with a client write queue attached."""
    fs = CompanionFrameServer.__new__(CompanionFrameServer)
    fs._message_lock = asyncio.Lock()
    fs._client_attach_lock = asyncio.Lock()
    fs._app_target_ver = 3
    fs.sqlite_handler = handler
    fs.companion_hash = _HASH
    fs.bridge = bridge
    fs._write_queue = asyncio.Queue(maxsize=16)
    fs._client_writer = _OpenWriter()
    return fs


def _msg(text: str, key_byte: bytes, packet_hash: str, *, is_channel: bool = False):
    """A queue entry and the matching persistence dict for one message."""
    entry = QueuedMessage(
        sender_key=b"" if is_channel else key_byte * 32,
        txt_type=TXT_TYPE_PLAIN,
        timestamp=1000,
        text=text,
        is_channel=is_channel,
        path_len=0xFF,
    )
    msg_dict = {
        "sender_key": entry.sender_key,
        "text": text,
        "timestamp": entry.timestamp,
        "txt_type": entry.txt_type,
        "is_channel": is_channel,
        "channel_idx": 0,
        "path_len": entry.path_len,
        "packet_hash": packet_hash,
        "snr": 0.0,
        "rssi": 0,
        "sender_prefix": b"",
    }
    return entry, msg_dict


def _client_payloads(queue: asyncio.Queue) -> list[bytes]:
    """The payloads the client received (NO_MORE_MESSAGES is not a message)."""
    payloads = []
    while not queue.empty():
        raw = queue.get_nowait()
        assert raw[0] == FRAME_OUTBOUND_PREFIX
        payload = raw[3:]
        if payload and payload[0] == RESP_CODE_NO_MORE_MESSAGES:
            continue
        payloads.append(payload)
    return payloads


def _delivered(queue: asyncio.Queue, text: str) -> bool:
    """True when exactly one message frame carrying ``text`` reached the client."""
    payloads = _client_payloads(queue)
    return len(payloads) == 1 and payloads[0].endswith(text.encode())


class _Gate:
    """Deterministic stand-in for ``asyncio.to_thread``.

    The first call registers a release event and suspends until the test
    releases it, then runs the wrapped function inline.  This lets the test
    hold the SQLite write open while the client asks for the next message.
    Later calls run straight through: only the write of the message under test
    has to be held open, the follow-up calls have to be able to finish.
    """

    def __init__(self):
        self.releases: list[asyncio.Event] = []
        self.started = asyncio.Event()

    async def to_thread(self, func, /, *args, **kwargs):
        if self.releases:
            return func(*args, **kwargs)
        rel = asyncio.Event()
        self.releases.append(rel)
        self.started.set()
        await rel.wait()
        return func(*args, **kwargs)

    async def release(self, idx: int = 0) -> None:
        self.releases[idx].set()
        # Let the resumed coroutine run its synchronous tail.
        for _ in range(3):
            await asyncio.sleep(0)


async def _settle() -> None:
    """Yield enough for a freshly created task to reach its ``to_thread`` gate."""
    for _ in range(4):
        await asyncio.sleep(0)


# ---------------------------------------------------------------------------
# The duplicate delivery race
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sync_inside_the_persist_window_delivers_the_message_once(tmp_path):
    """Sync waits for the ownership transfer instead of taking the memory copy."""
    handler = SQLiteHandler(tmp_path)
    bridge = _Bridge()
    fs = _server(handler, bridge)
    entry, msg_dict = _msg("only once", b"\x11", "HASH-RACE")

    gate = _Gate()
    with patch(_TO_THREAD, gate.to_thread):
        # The receive task pushed the message and started the SQLite write.
        bridge.message_queue.push(entry)
        persist = asyncio.create_task(fs._persist_companion_message(msg_dict, entry))
        await asyncio.wait_for(gate.started.wait(), 5)

        # The client asks for the next message inside the persist window.
        sync = asyncio.create_task(fs._cmd_sync_next_message(b""))
        try:
            await _settle()
            assert not sync.done() and fs._write_queue.empty()
        finally:
            await gate.release(0)
            await asyncio.wait_for(asyncio.gather(persist, sync), 5)
        assert _delivered(fs._write_queue, "only once")

    # Exactly one delivery ...
    assert not _client_payloads(fs._write_queue)
    # ... and no leftover row that could deliver it a second time.
    assert handler.companion_count_messages(_HASH) == 0

    # A later sync finds nothing: the message is not delivered twice.
    await fs._cmd_sync_next_message(b"")
    assert not _client_payloads(fs._write_queue)
    assert handler.companion_count_messages(_HASH) == 0


@pytest.mark.asyncio
async def test_inflight_persist_reserves_entry_against_eviction(tmp_path):
    """An ownership transfer and eviction cannot both succeed for one entry."""
    handler = SQLiteHandler(tmp_path)
    bridge = _Bridge(max_size=1)
    bridge.message_queue = PersistenceMessageQueue(max_size=1)
    fs = _server(handler, bridge)
    entry, msg_dict = _msg("reserved", b"\x11", "HASH-EVICT", is_channel=True)

    gate = _Gate()
    with patch(_TO_THREAD, gate.to_thread):
        bridge.message_queue.push(entry)
        persist = asyncio.create_task(fs._persist_companion_message(msg_dict, entry))
        await asyncio.wait_for(gate.started.wait(), 5)

        try:
            newer = QueuedMessage(sender_key=b"", is_channel=True, text="newer")
            assert not bridge.message_queue.push(newer)
            assert bridge.message_queue.peek() is entry
        finally:
            await gate.release(0)
            await persist
        assert bridge.message_queue.push(newer)

    assert entry.frame_enqueued is False
    # The completed transfer is the sole copy of the reserved message.
    assert handler.companion_count_messages(_HASH) == 1

    # Drop the unpersisted neighbour so the sync serves the persisted message.
    while bridge.message_queue.pop() is not None:
        pass

    await fs._cmd_sync_next_message(b"")
    assert _delivered(fs._write_queue, "reserved")
    assert handler.companion_count_messages(_HASH) == 0


@pytest.mark.asyncio
async def test_handoff_before_persistence_callback_needs_no_packet_hash(tmp_path):
    handler = SQLiteHandler(tmp_path)
    bridge = _Bridge()
    fs = _server(handler, bridge)
    entry, msg_dict = _msg("no hash", b"\x11", "HASH-NONE")
    msg_dict["packet_hash"] = None
    bridge.message_queue.push(entry)
    await fs._cmd_sync_next_message(b"")
    assert _delivered(fs._write_queue, "no hash")
    await fs._persist_companion_message(msg_dict, entry)
    assert handler.companion_count_messages(_HASH) == 0


@pytest.mark.asyncio
async def test_cancelled_persist_finishes_transfer_before_sync(tmp_path):
    handler = SQLiteHandler(tmp_path)
    bridge = _Bridge()
    fs = _server(handler, bridge)
    entry, msg_dict = _msg("cancelled write", b"\x11", "HASH-CANCEL")
    bridge.message_queue.push(entry)
    gate = _Gate()
    with patch(_TO_THREAD, gate.to_thread):
        persist = asyncio.create_task(fs._persist_companion_message(msg_dict, entry))
        await asyncio.wait_for(gate.started.wait(), 5)
        persist.cancel()
        sync = asyncio.create_task(fs._cmd_sync_next_message(b""))
        try:
            await _settle()
            assert not sync.done() and not persist.done()
        finally:
            await gate.release()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(persist, 5)
            await asyncio.wait_for(sync, 5)
    assert _delivered(fs._write_queue, "cancelled write")
    assert handler.companion_count_messages(_HASH) == 0


@pytest.mark.asyncio
async def test_replaced_client_does_not_consume_persisted_row(tmp_path):
    handler = SQLiteHandler(tmp_path)
    fs = _server(handler, _Bridge())
    _, msg_dict = _msg("old client", b"\x11", "HASH-OLD")
    assert handler.companion_push_message(_HASH, msg_dict)
    old_queue = fs._write_queue
    gate = _Gate()
    with patch(_TO_THREAD, gate.to_thread):
        sync = asyncio.create_task(fs._cmd_sync_next_message(b""))
        await asyncio.wait_for(gate.started.wait(), 5)
        fs._write_queue = asyncio.Queue()
        fs._client_writer = _OpenWriter()
        await gate.release()
        await sync
    assert old_queue.empty() and fs._write_queue.empty()
    assert handler.companion_count_messages(_HASH) == 1
    await fs._cmd_sync_next_message(b"")
    assert _delivered(fs._write_queue, "old client")


# ---------------------------------------------------------------------------
# A frame that never reached the client
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_message_whose_frame_could_not_be_queued_stays_deliverable(tmp_path):
    """A message popped for a client that never received the frame is kept.

    The entry was taken out of the queue but the frame could not be queued
    for the client, so the message was not delivered.  It goes back into the
    queue instead of being dropped.
    """
    handler = SQLiteHandler(tmp_path)
    bridge = _Bridge()
    fs = _server(handler, bridge)
    entry, msg_dict = _msg("keep me", b"\x11", "HASH-KEEP")

    bridge.message_queue.push(entry)
    # No client attached: the frame cannot be queued for anyone.
    fs._write_queue = None
    await fs._cmd_sync_next_message(b"")

    assert bridge.message_queue.count == 1
    assert entry.frame_enqueued is False

    # A client connects: the message is queued for it once and its persisted
    # row is retired.
    fs._write_queue = asyncio.Queue(maxsize=16)
    fs._client_writer = _OpenWriter()
    await fs._cmd_sync_next_message(b"")
    assert _delivered(fs._write_queue, "keep me")
    assert bridge.message_queue.count == 0


@pytest.mark.asyncio
async def test_committed_sqlite_row_is_not_visible_to_sync_before_transfer_finishes(tmp_path):
    handler = SQLiteHandler(tmp_path)
    bridge = _Bridge()
    fs = _server(handler, bridge)
    entry, msg = _msg("committed", b"\x11", "HASH-COMMITTED")
    bridge.message_queue.push(entry)
    committed, release = asyncio.Event(), asyncio.Event()
    real_to_thread = asyncio.to_thread

    async def held_write(func, /, *args, **kwargs):
        result = await real_to_thread(func, *args, **kwargs)
        if getattr(func, "__name__", "") == "_stamp_and_push":
            committed.set()
            await release.wait()
        return result

    with patch(_TO_THREAD, held_write):
        persist = asyncio.create_task(fs._persist_companion_message(msg, entry))
        sync = None
        try:
            await asyncio.wait_for(committed.wait(), 5)
            assert handler.companion_count_messages(_HASH) == 1
            assert bridge.message_queue.peek() is entry
            waiting = asyncio.Event()
            acquire = fs._message_lock.acquire

            async def observe_acquire():
                assert fs._message_lock.locked()
                waiting.set()
                return await acquire()

            with patch.object(fs._message_lock, "acquire", observe_acquire):
                sync = asyncio.create_task(fs._cmd_sync_next_message(b""))
                await asyncio.wait_for(waiting.wait(), 5)
                assert not sync.done() and fs._write_queue.empty()
        finally:
            release.set()
            tasks = (persist, sync) if sync is not None else (persist,)
            await asyncio.wait_for(asyncio.gather(*tasks), 5)
    assert _delivered(fs._write_queue, "committed")
    assert handler.companion_count_messages(_HASH) == 0
    assert bridge.message_queue.is_empty()


class _OpenWriter:
    """A live attached-transport double for tests that stub the write queue."""

    def __init__(self):
        self._closed = False

    def write(self, _data):
        return None

    async def drain(self):
        return None

    def close(self):
        self._closed = True

    async def wait_closed(self):
        return None

    def is_closing(self):
        return self._closed


@pytest.mark.asyncio
async def test_persisted_duplicate_transfers_memory_ownership_without_replay(tmp_path):
    handler = SQLiteHandler(tmp_path)
    bridge = _Bridge()
    fs = _server(handler, bridge)
    entry, msg = _msg("already durable", b"\x11", "HASH-DURABLE")
    assert handler.companion_push_message(_HASH, msg)
    bridge.message_queue.push(entry)
    assert await fs._persist_companion_message(msg, entry)
    assert bridge.message_queue.count == 0
    assert handler.companion_count_messages(_HASH) == 1
    await fs._cmd_sync_next_message(b"")
    assert _delivered(fs._write_queue, "already durable")
    assert handler.companion_count_messages(_HASH) == 0


def test_distinct_message_sharing_a_packet_hash_is_not_reported_retained(tmp_path):
    """A retained row with the same key but different content is not this
    message: the ownership transfer must not fire, or the second message's
    memory entry is retired while its content exists nowhere."""
    handler = SQLiteHandler(tmp_path)
    _, first = _msg("first body", b"\x11", "HASH-SHARED")
    assert handler.companion_push_message(_HASH, first)
    _, second = _msg("second body", b"\x22", "HASH-SHARED")
    assert not handler.companion_push_message(_HASH, second, duplicate_is_retained=True)
    assert not handler.companion_push_message(_HASH, second)
    # Exactly one row: the first message. The second stays a plain duplicate
    # result (False) in both contracts, so its memory entry survives.
    assert handler.companion_count_messages(_HASH) == 1


def test_redelivery_confirms_across_changed_radio_metadata(tmp_path):
    """A true redelivery of the same message confirms even when it was heard
    on a different link: snr/rssi are per-reception metadata, not identity."""
    handler = SQLiteHandler(tmp_path)
    _, msg = _msg("same body", b"\x11", "HASH-RADIO")
    assert handler.companion_push_message(_HASH, msg)
    redelivered = dict(msg)
    redelivered["snr"] = 9.5
    redelivered["rssi"] = -40
    assert handler.companion_push_message(_HASH, redelivered, duplicate_is_retained=True)
    assert handler.companion_count_messages(_HASH) == 1


@pytest.mark.asyncio
async def test_transport_close_after_retirement_decision_does_not_reopen_rollback(tmp_path):
    handler = SQLiteHandler(tmp_path)
    bridge = _Bridge()
    fs = _server(handler, bridge)
    entry, message = _msg("recover", b"\x11", "HASH-FINALIZE")
    bridge.message_queue.push(entry)
    assert await fs._persist_companion_message(message, entry)
    original = handler.companion_peek_message(_HASH)
    old_writer = fs._client_writer
    entered = asyncio.Event()
    release = asyncio.Event()
    to_thread = asyncio.to_thread

    async def gated(func, /, *args, **kwargs):
        if func == handler.companion_finalize_retirement:
            assert not fs._client_attach_lock.locked()
            entered.set()
            await release.wait()
        return await to_thread(func, *args, **kwargs)

    with patch(_TO_THREAD, gated):
        sync = asyncio.create_task(fs._cmd_sync_next_message(b""))
        try:
            await asyncio.wait_for(entered.wait(), 5)
            old_writer.close()
        finally:
            release.set()
            await asyncio.wait_for(sync, 5)
    assert original is not None
    assert handler.companion_peek_message(_HASH) is None
    assert fs._pending_restore is None
    reopened = SQLiteHandler(tmp_path)
    reopened.companion_recover_retirements(_HASH, 250)
    assert reopened.companion_count_messages(_HASH) == 0


@pytest.mark.asyncio
async def test_cancelled_failed_persist_still_registers_retry(tmp_path, monkeypatch):
    handler = SQLiteHandler(tmp_path)
    bridge = _Bridge()
    fs = _server(handler, bridge)
    entry, message = _msg("retained", b"\x11", "HASH-CANCEL-RETRY")
    bridge.message_queue.push(entry)
    monkeypatch.setattr(handler, "companion_push_message", lambda *args, **kwargs: False)
    retry = []
    monkeypatch.setattr(fs, "_schedule_persist_retry", lambda msg, item: retry.append((msg, item)))
    gate = _Gate()
    with patch(_TO_THREAD, gate.to_thread):
        persist = asyncio.create_task(fs._persist_companion_message(message, entry))
        try:
            await asyncio.wait_for(gate.started.wait(), 5)
            persist.cancel()
        finally:
            await gate.release()
            with pytest.raises(asyncio.CancelledError):
                await persist
    assert retry == [(message, entry)]
    assert bridge.message_queue.peek() is entry


@pytest.mark.asyncio
async def test_failed_probe_does_not_serially_delay_other_persists(tmp_path, monkeypatch):
    handler = SQLiteHandler(tmp_path)
    bridge = _Bridge()
    fs = _server(handler, bridge)
    calls = []

    def reject(*args, **kwargs):
        calls.append(args)
        return False

    monkeypatch.setattr(handler, "companion_push_message", reject)
    monkeypatch.setattr(fs, "_schedule_persist_retry", lambda *args: None)
    for i in range(12):
        entry, message = _msg(f"message {i}", b"k", f"HASH-{i}")
        bridge.message_queue.push(entry)
        assert not await fs._persist_companion_message(message, entry)
    assert len(calls) == 1
    await fs._cmd_sync_next_message(b"")
    assert _delivered(fs._write_queue, "message 0")
    assert bridge.message_queue.count == 11


@pytest.mark.asyncio
async def test_shutdown_flushes_retained_payload_without_waiting_for_retry(tmp_path):
    handler = SQLiteHandler(tmp_path)
    bridge = _Bridge()
    fs = _server(handler, bridge)
    entry, payload = _msg("flush on stop", b"\x11", "HASH-FLUSH")
    bridge.message_queue.push(entry)
    with patch.object(handler, "companion_push_message", return_value=False):
        assert not await fs._persist_companion_message(payload, entry)
    fs._closing = True
    tasks = set(fs._persist_retry_tasks)
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    await fs._message_operation(fs._flush_pending_persists)
    assert bridge.message_queue.is_empty()
    assert handler.companion_peek_message(_HASH)[1]["packet_hash"] == "HASH-FLUSH"
    assert not fs._pending_persists


@pytest.mark.asyncio
async def test_failed_retirement_and_restore_keep_durable_recovery_copy(tmp_path):
    handler = SQLiteHandler(tmp_path)
    bridge = _Bridge()
    fs = _server(handler, bridge)
    entry, message = _msg("recover after restart", b"\x11", "HASH-RECOVER")
    bridge.message_queue.push(entry)
    assert await fs._persist_companion_message(message, entry)
    original = handler.companion_peek_message(_HASH)
    with (
        patch.object(handler, "companion_finalize_retirement", return_value=False),
        patch.object(handler, "companion_restore_message", return_value=False),
    ):
        try:
            await fs._cmd_sync_next_message(b"")
            assert fs._pending_restore == original
            assert handler.companion_count_messages(_HASH) == 0
        finally:
            if fs._restore_task is not None:
                fs._restore_task.cancel()
                await asyncio.gather(fs._restore_task, return_exceptions=True)
    reopened = SQLiteHandler(tmp_path)
    reopened.companion_recover_retirements(_HASH, 250)
    assert reopened.companion_peek_message(_HASH) == original
