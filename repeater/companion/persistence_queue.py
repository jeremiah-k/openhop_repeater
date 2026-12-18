"""Reserve queue entries while a SQLite ownership transfer is in flight."""

from openhop_core.companion.message_queue import MessageQueue
from openhop_core.companion.models import QueuedMessage


class PersistenceMessageQueue(MessageQueue):
    """Protect the one entry being transferred without blocking RF admission.

    All queue operations run on the event loop. The frame server serializes
    transfers and syncs, but incoming packets can push during a worker await.
    A reserved channel entry is temporarily non-evictable, like a direct
    message. Other channel entries remain eligible for normal eviction.
    """

    def __init__(self, max_size: int):
        super().__init__(max_size)
        self._persistence_entry: QueuedMessage | None = None

    def reserve_persistence(self, entry: QueuedMessage) -> bool:
        if self._persistence_entry is not None:
            raise RuntimeError("Companion persistence already owns an entry")
        if not any(item is entry for item in self._queue):
            return False
        self._persistence_entry = entry
        return True

    def release_persistence(self, entry: QueuedMessage) -> None:
        if self._persistence_entry is entry:
            self._persistence_entry = None

    def push(self, msg: QueuedMessage) -> bool:
        reserved = self._persistence_entry
        if reserved is not None and self.is_full():
            for index, queued in enumerate(self._queue):
                if queued is not reserved and queued.is_channel:
                    del self._queue[index]
                    break
            else:
                return False
        return super().push(msg)
