"""Sync order follows the arrival number, not the row insert order.

A message whose persist is retried after a
locked store lands its row when the lock lifts, so its row id reflects the
retry's insert time rather than its arrival. Ordering the queue by row id
then serves that message behind its own successors. The queue must order
by ``COALESCE(arrival_seq, id)``: the arrival number where one exists, the
row order (the pre-migration fallback) where not.
"""

from __future__ import annotations

import sqlite3

from repeater.data_acquisition.sqlite_handler import SQLiteHandler

_HASH = "0x01"


def _row(handler: SQLiteHandler, text: str, arrival_seq) -> int:
    conn = sqlite3.connect(handler.sqlite_path)
    cursor = conn.execute(
        """
        INSERT INTO companion_messages
        (companion_hash, sender_key, txt_type, timestamp, text, is_channel,
         channel_idx, path_len, created_at, arrival_seq)
        VALUES (?, X'11', 0, 1000, ?, 0, 0, 255, 1.0, ?)
    """,
        (_HASH, text, arrival_seq),
    )
    conn.commit()
    conn.close()
    return cursor.lastrowid


def test_peek_orders_by_arrival_number_not_insert_order(tmp_path):
    """A retried insert with a later row id still serves at its arrival."""
    handler = SQLiteHandler(tmp_path)
    # The message that arrived FIRST (lower arrival number) lands its row
    # LAST (higher row id): exactly the locked-store retry outcome.
    early_row = _row(handler, "arrived-second", 8)  # inserted first
    late_row = _row(handler, "arrived-first", 7)  # retried insert lands last
    assert late_row > early_row  # insert order contradicts arrival order

    row_id, msg = handler.companion_peek_message(_HASH)
    assert row_id == late_row and msg["text"] == "arrived-first"
    assert msg["arrival_seq"] == 7


def test_rows_without_a_number_still_keep_row_order(tmp_path):
    """Pre-migration rows (arrival_seq = id) keep serving in row order."""
    handler = SQLiteHandler(tmp_path)
    first = _row(handler, "old-1", None)  # pre-migration style
    second = _row(handler, "old-2", None)

    row_id, msg = handler.companion_peek_message(_HASH)
    assert row_id == first and msg["text"] == "old-1"
    assert msg["arrival_seq"] == first
    assert msg["stored_arrival_seq"] is None

    handler.companion_delete_message(_HASH, first)
    row_id, msg = handler.companion_peek_message(_HASH)
    assert row_id == second and msg["text"] == "old-2"


def test_unnumbered_insert_follows_numbered_backlog(tmp_path):
    handler = SQLiteHandler(tmp_path)
    _row(handler, "second", 8)
    _row(handler, "first", 7)
    assert handler.companion_push_message(_HASH, {"text": "third"})
    for text, seq in (("first", 7), ("second", 8), ("third", 9)):
        row_id, msg = handler.companion_peek_message(_HASH)
        assert (msg["text"], msg["arrival_seq"]) == (text, seq)
        assert handler.companion_delete_message(_HASH, row_id)


def test_effective_order_index_avoids_sort(tmp_path):
    handler = SQLiteHandler(tmp_path)
    with handler._connect() as conn:
        plan = conn.execute(
            "EXPLAIN QUERY PLAN SELECT id FROM companion_messages WHERE companion_hash = ? "
            "ORDER BY COALESCE(arrival_seq, id) LIMIT 1",
            (_HASH,),
        ).fetchall()
    details = " ".join(row[3] for row in plan)
    assert "idx_companion_messages_effective_arrival" in details
    assert "TEMP B-TREE" not in details


def test_legacy_null_fields_confirm_duplicate_ownership(tmp_path):
    handler = SQLiteHandler(tmp_path)
    message = {"text": "old", "packet_hash": "legacy", "sender_key": b"\x11"}
    assert handler.companion_push_message(_HASH, message, arrival_seq=7)
    with handler._connect() as conn:
        conn.execute(
            "UPDATE companion_messages SET channel_data_type=NULL, "
            "channel_data_payload=NULL WHERE companion_hash=?",
            (_HASH,),
        )
    assert handler.companion_push_message(_HASH, message, duplicate_is_retained=True)
    assert handler.companion_count_messages(_HASH) == 1


def test_restore_requires_exact_original_ordering_position(tmp_path):
    handler = SQLiteHandler(tmp_path)
    message = {"text": "old", "packet_hash": "restore", "sender_key": b"\x11"}
    assert handler.companion_push_message(_HASH, message, arrival_seq=7)
    row_id, original = handler.companion_peek_message(_HASH)
    assert handler.companion_delete_message(_HASH, row_id)
    assert handler.companion_push_message(_HASH, message, arrival_seq=8)
    assert not handler.companion_restore_message(_HASH, row_id, original, 250)
    assert handler.companion_peek_message(_HASH)[1]["arrival_seq"] == 8
    other_id, _ = handler.companion_peek_message(_HASH)
    assert handler.companion_delete_message(_HASH, other_id)
    assert handler.companion_restore_message(_HASH, row_id, original, 250)
    assert handler.companion_peek_message(_HASH) == (row_id, original)


def test_staged_retirement_survives_restart_and_preserves_order(tmp_path):
    handler = SQLiteHandler(tmp_path)
    _row(handler, "first", 7)
    _row(handler, "second", 8)
    original = handler.companion_peek_message(_HASH)
    assert handler.companion_stage_retirement(_HASH, original[0], 250)
    assert handler.companion_peek_message(_HASH)[1]["text"] == "second"
    reopened = SQLiteHandler(tmp_path)
    reopened.companion_recover_retirements(_HASH, 250)
    assert reopened.companion_peek_message(_HASH) == original
    assert reopened.companion_stage_retirement(_HASH, original[0], 250)
    assert reopened.companion_finalize_retirement(_HASH, original[0], 250)
    assert not reopened.companion_finalize_retirement(_HASH, original[0], 250)
    reopened.companion_recover_retirements(_HASH, 250)
    assert reopened.companion_peek_message(_HASH)[1]["text"] == "second"


def test_empty_retirement_recovery_does_not_require_write_lock(tmp_path):
    handler = SQLiteHandler(tmp_path)
    _row(handler, "backlog", 7)
    with sqlite3.connect(handler.sqlite_path) as writer:
        writer.execute("BEGIN IMMEDIATE")
        handler.companion_recover_retirements(_HASH, 250)
        assert handler.companion_max_arrival_seq(_HASH, 250) == 7
        writer.rollback()


def test_schema_startup_retries_transient_contention(tmp_path, monkeypatch):
    original = SQLiteHandler._init_database
    calls = []

    def initialize(self):
        calls.append(self)
        if len(calls) == 1:
            try:
                raise sqlite3.OperationalError("database is locked")
            except sqlite3.OperationalError as exc:
                raise RuntimeError("Database initialization did not complete") from exc
        original(self)

    monkeypatch.setattr(SQLiteHandler, "_init_database", initialize)
    handler = SQLiteHandler(tmp_path)
    assert len(calls) == 2
    assert handler.companion_max_arrival_seq(_HASH, 250) == 0


def test_restore_recognizes_original_hex_spelling_after_startup_recovery(tmp_path):
    handler = SQLiteHandler(tmp_path)
    assert handler.companion_push_message(
        _HASH, {"text": "old", "packet_hash": "prefix", "sender_prefix": "AABB"}
    )
    row_id, original = handler.companion_peek_message(_HASH)
    assert original["sender_prefix"] == bytes.fromhex("aabb")
    assert handler.companion_stage_retirement(_HASH, row_id, 250)
    handler.companion_recover_retirements(_HASH, 250)
    assert handler.companion_restore_message(_HASH, row_id, original, 250)
    assert handler.companion_peek_message(_HASH) == (row_id, original)


def test_durable_eviction_uses_admission_order_after_delayed_persist(tmp_path):
    handler = SQLiteHandler(tmp_path)
    for text, position in (("newer", 8), ("older", 7), ("latest", 9)):
        assert handler.companion_push_message(
            _HASH, {"text": text, "is_channel": True}, max_messages=2, arrival_seq=position
        )
    assert handler.companion_count_messages(_HASH) == 2
    assert handler.companion_peek_message(_HASH)[1]["text"] == "newer"


def test_staged_hash_cannot_be_claimed_by_another_writer(tmp_path):
    handler = SQLiteHandler(tmp_path)
    message = {"text": "original", "packet_hash": "staged"}
    assert handler.companion_push_message(_HASH, message)
    original = handler.companion_peek_message(_HASH)
    assert handler.companion_stage_retirement(_HASH, original[0], 250)
    other = SQLiteHandler(tmp_path)
    assert not other.companion_push_message(_HASH, message, duplicate_is_retained=True)
    handler.companion_recover_retirements(_HASH, 250)
    assert handler.companion_peek_message(_HASH) == original


def test_older_channel_retry_cannot_displace_newer_channel(tmp_path):
    handler = SQLiteHandler(tmp_path)
    assert handler.companion_push_message(_HASH, {"text": "direct"}, 2, 1)
    assert handler.companion_push_message(_HASH, {"text": "newer", "is_channel": True}, 2, 3)
    assert not handler.companion_push_message(_HASH, {"text": "older", "is_channel": True}, 2, 2)
    row_id, msg = handler.companion_peek_message(_HASH)
    assert msg["text"] == "direct"
    assert handler.companion_delete_message(_HASH, row_id)
    assert handler.companion_peek_message(_HASH)[1]["text"] == "newer"


def test_channel_duplicate_confirms_across_changed_flood_path(tmp_path):
    handler = SQLiteHandler(tmp_path)
    message = {"text": "same", "packet_hash": "path", "is_channel": True, "path_len": 1}
    assert handler.companion_push_message(_HASH, message)
    assert handler.companion_push_message(
        _HASH, dict(message, path_len=2), duplicate_is_retained=True
    )
    assert handler.companion_count_messages(_HASH) == 1
    assert handler.companion_peek_message(_HASH)[1]["path_len"] == 1


def test_rollback_preserves_legacy_null_radio_fields(tmp_path):
    handler = SQLiteHandler(tmp_path)
    row_id = _row(handler, "legacy", None)
    with handler._connect() as conn:
        conn.execute(
            "UPDATE companion_messages SET snr=NULL, rssi=NULL, channel_data_type=NULL, "
            "channel_data_payload=NULL WHERE id=?",
            (row_id,),
        )
    _, original = handler.companion_peek_message(_HASH)
    assert handler.companion_stage_retirement(_HASH, row_id, 250)
    assert handler.companion_restore_message(_HASH, row_id, original, 250)
    assert handler.companion_peek_message(_HASH) == (row_id, original)
    with handler._connect() as conn:
        row = conn.execute(
            "SELECT snr, rssi, channel_data_type, channel_data_payload "
            "FROM companion_messages WHERE id=?",
            (row_id,),
        ).fetchone()
    assert tuple(row) == (None, None, None, None)
