"""Persistence must remove exactly the entry it persisted, not the queue tail.

Offline-queue pushes happen synchronously in sibling receive tasks while
``_persist_companion_message`` is suspended inside its ``asyncio.to_thread``
SQLite write. Removing the persisted entry with ``pop_last`` therefore races: a
newer entry pushed during the await becomes the tail and gets evicted instead,
duplicating the persisted message and losing the newer one. These tests pin the
identity-based removal that closes that window.
"""

from __future__ import annotations

import asyncio
from unittest.mock import patch

import pytest
from openhop_core.companion.constants import (
    RESP_CODE_CONTACT_MSG_RECV_V3,
    RESP_CODE_NO_MORE_MESSAGES,
)
from openhop_core.companion.message_queue import MessageQueue
from openhop_core.companion.models import QueuedMessage
from openhop_core.protocol.constants import TXT_TYPE_PLAIN

from repeater.companion.frame_server import CompanionFrameServer
from repeater.data_acquisition.sqlite_handler import SQLiteHandler

_HASH = "0x01"
_TO_THREAD = "repeater.companion.frame_server.asyncio.to_thread"


class _Bridge:
    """Minimal bridge exposing a real in-memory offline queue."""

    def __init__(self, max_size: int = 100):
        self.message_queue = MessageQueue(max_size=max_size)

    def sync_next_message(self):
        return self.message_queue.pop()


def _server(handler: SQLiteHandler, bridge: _Bridge) -> CompanionFrameServer:
    fs = CompanionFrameServer.__new__(CompanionFrameServer)
    fs._message_lock = asyncio.Lock()
    fs._client_attach_lock = asyncio.Lock()
    fs.sqlite_handler = handler
    fs.companion_hash = _HASH
    fs.bridge = bridge
    return fs


def _msg(text: str, key_byte: bytes, packet_hash: str):
    """A queue entry and the matching persistence dict for one direct message."""
    entry = QueuedMessage(
        sender_key=key_byte * 32,
        txt_type=TXT_TYPE_PLAIN,
        timestamp=1000,
        text=text,
        is_channel=False,
        path_len=0xFF,
    )
    msg_dict = {
        "sender_key": entry.sender_key,
        "text": text,
        "timestamp": entry.timestamp,
        "txt_type": entry.txt_type,
        "is_channel": False,
        "channel_idx": 0,
        "path_len": entry.path_len,
        "packet_hash": packet_hash,
        "snr": 0.0,
        "rssi": 0,
        "sender_prefix": b"",
    }
    return entry, msg_dict


def _memory_texts(queue: MessageQueue) -> set[str]:
    """Drain the queue and return the set of retained message texts."""
    texts = set()
    while True:
        msg = queue.pop()
        if msg is None:
            break
        texts.add(msg.text)
    return texts


def _persisted_texts(handler: SQLiteHandler) -> set[str]:
    return {m["text"] for m in handler.companion_load_messages(_HASH)}


class _Gate:
    """Deterministic stand-in for ``asyncio.to_thread``.

    Each call registers a release event and suspends until the test releases it,
    then runs the wrapped function inline. This lets the test interleave two
    persistence coroutines and control which completes first.
    """

    def __init__(self):
        self.entered: asyncio.Queue[int] = asyncio.Queue()
        self.releases = (asyncio.Event(), asyncio.Event())
        self.calls = 0

    async def to_thread(self, func, /, *args, **kwargs):
        index = self.calls
        self.calls += 1
        self.entered.put_nowait(index)
        await self.releases[index].wait()
        return func(*args, **kwargs)

    def release_all(self) -> None:
        for event in self.releases:
            event.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("blocked_first", ["older_first", "newer_first"])
async def test_interleaved_persist_no_dup_no_loss(tmp_path, blocked_first):
    """Two receive tasks persist concurrently and writes serialize: the second
    cannot overtake the blocked first, whichever message is blocked, and the
    outcome is exactly one message in SQLite with the other only in memory."""
    handler = SQLiteHandler(tmp_path)
    bridge = _Bridge()
    fs = _server(handler, bridge)
    # Same packet_hash: the newer push is rejected as a SQLite duplicate, the
    # damage case where pop_last would duplicate the older and drop the newer.
    entry_old, dict_old = _msg("older", b"\x11", "DUP-HASH")
    entry_new, dict_new = _msg("newer", b"\x22", "DUP-HASH")
    blocked_old = blocked_first == "older_first"
    entry_a, dict_a = (entry_old, dict_old) if blocked_old else (entry_new, dict_new)
    entry_b, dict_b = (entry_new, dict_new) if blocked_old else (entry_old, dict_old)
    blocked_text = "older" if blocked_old else "newer"
    waiting_text = "newer" if blocked_old else "older"

    gate = _Gate()
    sibling_started = asyncio.Event()

    async def persist_sibling():
        sibling_started.set()
        return await fs._persist_companion_message(dict_b, entry_b)

    with patch(_TO_THREAD, gate.to_thread):
        # Task A is blocked inside its SQLite write under the message lock.
        bridge.message_queue.push(entry_a)
        task_a = asyncio.create_task(fs._persist_companion_message(dict_a, entry_a))
        tasks = [task_a]
        try:
            assert await asyncio.wait_for(gate.entered.get(), 5) == 0
            # The sibling's message is pushed during A's SQLite write.
            bridge.message_queue.push(entry_b)
            tasks.append(asyncio.create_task(persist_sibling()))
            await asyncio.wait_for(sibling_started.wait(), 5)
            # Strict serialization: the waiting sibling has not reached its
            # write and cannot overtake the blocked one.
            assert gate.calls == 1
            gate.releases[0].set()
            assert await asyncio.wait_for(gate.entered.get(), 5) == 1
            gate.releases[1].set()
            await asyncio.gather(*tasks)
        finally:
            gate.release_all()
            await asyncio.gather(*tasks, return_exceptions=True)

    memory = _memory_texts(bridge.message_queue)
    persisted = _persisted_texts(handler)
    # Exactly one message persisted, the other retained: no message in both
    # stores (no duplication) and none dropped (no loss). The blocked write
    # lands first, so its message is the persisted one in either order.
    assert persisted == {blocked_text}
    assert memory == {waiting_text}
    assert memory & persisted == set()
    assert memory | persisted == {"older", "newer"}


@pytest.mark.asyncio
async def test_asymmetric_rejection_removes_persisted_not_newer(tmp_path):
    """msg1 persists, msg2 is rejected: msg1 is removed by identity and msg2 stays,
    even though msg2 is the queue tail pop_last would have taken."""
    handler = SQLiteHandler(tmp_path)
    bridge = _Bridge()
    fs = _server(handler, bridge)
    entry1, dict1 = _msg("msg1", b"\x11", "SAME-HASH")
    entry2, dict2 = _msg("msg2", b"\x22", "SAME-HASH")  # duplicate hash -> rejected

    bridge.message_queue.push(entry1)
    bridge.message_queue.push(entry2)

    await fs._persist_companion_message(dict1, entry1)  # accepted
    await fs._persist_companion_message(dict2, entry2)  # rejected (duplicate)

    memory = _memory_texts(bridge.message_queue)
    assert memory == {"msg2"}  # newer retained, msg1 removed exactly
    assert _persisted_texts(handler) == {"msg1"}  # msg1 persisted once, not duplicated


@pytest.mark.asyncio
async def test_cancelled_sibling_entry_survives_other_persist(tmp_path):
    """A sibling task cancelled after its push must keep its queue entry when
    another task's persist completes."""
    handler = SQLiteHandler(tmp_path)
    bridge = _Bridge()
    fs = _server(handler, bridge)
    entry1, dict1 = _msg("msg1", b"\x11", "HASH-1")
    entry2, dict2 = _msg("msg2", b"\x22", "HASH-2")

    gate = _Gate()
    sibling_started = asyncio.Event()

    async def persist_sibling():
        sibling_started.set()
        return await fs._persist_companion_message(dict2, entry2)

    with patch(_TO_THREAD, gate.to_thread):
        bridge.message_queue.push(entry1)
        task_a = asyncio.create_task(fs._persist_companion_message(dict1, entry1))
        tasks = [task_a]
        try:
            assert await asyncio.wait_for(gate.entered.get(), 5) == 0
            # Cancel the sibling while its pushed entry waits for the lock.
            bridge.message_queue.push(entry2)
            task_b = asyncio.create_task(persist_sibling())
            tasks.append(task_b)
            await asyncio.wait_for(sibling_started.wait(), 5)
            assert gate.calls == 1
            task_b.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task_b
            gate.releases[0].set()
            await task_a
        finally:
            gate.release_all()
            await asyncio.gather(*tasks, return_exceptions=True)

    memory = _memory_texts(bridge.message_queue)
    assert "msg2" in memory  # cancelled sibling's message retained
    assert "msg1" not in memory  # A removed only its own entry
    assert _persisted_texts(handler) == {"msg1"}


class _AttachedWriter:
    """A live attached transport double for the sync delivery path."""

    def is_closing(self):
        return False

    def close(self):
        return None


def _sync_server(handler: SQLiteHandler, bridge: _Bridge) -> CompanionFrameServer:
    """A frame server stubbed for sync: frames captured, admission succeeds."""
    fs = _server(handler, bridge)
    fs._app_target_ver = 3
    fs._write_queue = asyncio.Queue()
    fs._client_writer = _AttachedWriter()
    fs._closing = False
    fs._pending_restore = None
    fs._store_unreadable_episode = False
    fs._persist_backoff_until = 0.0
    fs.frames = []

    def _capture(data):
        fs.frames.append(bytes(data))
        return True  # admission succeeds; None would roll the entry back

    fs._write_frame = _capture
    return fs


@pytest.mark.asyncio
@pytest.mark.parametrize("late_message", [False, True])
async def test_sync_during_persistence_delivers_each_message_once(tmp_path, late_message):
    """A sync racing a blocked persistence write delivers every message exactly
    once, in arrival order including a message pushed during the write, and
    drains both stores."""
    handler = SQLiteHandler(tmp_path)
    bridge = _Bridge()
    fs = _sync_server(handler, bridge)
    entry, msg = _msg("first", b"\x11", "HASH-1")

    gate = _Gate()
    sibling_started = asyncio.Event()

    async def persist_sibling(entry_new, dict_new):
        sibling_started.set()
        return await fs._persist_companion_message(dict_new, entry_new)

    # Gate only the persistence write; the sync's store peek and retirement
    # run inline so the blocked write is the sole controlled interleaving.
    async def gated_to_thread(func, /, *args, **kwargs):
        if func == fs._stamp_and_push:
            return await gate.to_thread(func, *args, **kwargs)
        return func(*args, **kwargs)

    with patch(_TO_THREAD, gated_to_thread):
        bridge.message_queue.push(entry)
        writer = asyncio.create_task(fs._persist_companion_message(msg, entry))
        await asyncio.wait_for(gate.entered.get(), 5)

        reader = asyncio.create_task(fs._cmd_sync_next_message(b""))
        await asyncio.sleep(0)
        # The blocked write holds the lock: nothing is delivered and a later
        # persist cannot overtake it.
        assert fs.frames == []
        if late_message:
            entry2, msg2 = _msg("second", b"\x22", "HASH-2")
            bridge.message_queue.push(entry2)
            writer2 = asyncio.create_task(persist_sibling(entry2, msg2))
            await asyncio.wait_for(sibling_started.wait(), 5)
            assert gate.calls == 1
            assert fs.frames == []

        gate.releases[0].set()
        await asyncio.wait_for(reader, 5)
        if late_message:
            await asyncio.wait_for(gate.entered.get(), 5)
            gate.releases[1].set()
            await asyncio.wait_for(writer2, 5)
        await asyncio.wait_for(writer, 5)

        await fs._cmd_sync_next_message(b"")
        await fs._cmd_sync_next_message(b"")

    assert [frame[0] for frame in fs.frames] == [
        RESP_CODE_CONTACT_MSG_RECV_V3,
        RESP_CODE_CONTACT_MSG_RECV_V3 if late_message else RESP_CODE_NO_MORE_MESSAGES,
        RESP_CODE_NO_MORE_MESSAGES,
    ]
    assert fs.frames[0].endswith(b"first")
    if late_message:
        assert fs.frames[1].endswith(b"second")
    assert _memory_texts(bridge.message_queue) == set()
    assert _persisted_texts(handler) == set()
