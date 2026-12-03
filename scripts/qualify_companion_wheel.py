"""Exercise a real installed companion, not an editable candidate override.

Run this from outside the source checkout with the installed wheel's Python.
A compatible Core release is required; a failed check blocks publication.
"""

import asyncio
import struct
from pathlib import Path
from tempfile import TemporaryDirectory

from openhop_core import LocalIdentity
from openhop_core.companion.constants import (
    CMD_SYNC_NEXT_MESSAGE,
    FRAME_INBOUND_PREFIX,
    FRAME_OUTBOUND_PREFIX,
    RESP_CODE_NO_MORE_MESSAGES,
    RESP_CODE_CONTACT_MSG_RECV,
)

from openhop_core.protocol.constants import TXT_TYPE_PLAIN

from repeater.companion.bridge import RepeaterCompanionBridge
from repeater.companion.frame_server import CompanionFrameServer
from repeater.data_acquisition.sqlite_handler import SQLiteHandler


async def qualify() -> None:
    async def inject(*args, **kwargs):
        raise AssertionError("Qualification must not transmit packets")

    with TemporaryDirectory() as directory:
        store = SQLiteHandler(Path(directory))
        identity = LocalIdentity()
        companion_hash = f"0x{identity.get_public_key()[0]:02x}"
        bridge = RepeaterCompanionBridge(
            identity=identity,
            packet_injector=inject,
            sqlite_handler=store,
            companion_hash=companion_hash,
        )
        server = CompanionFrameServer(
            bridge, companion_hash, port=0, bind_address="127.0.0.1", sqlite_handler=store
        )
        marker = "installed companion qualification"

        async def sync(reader, writer):
            writer.write(bytes([FRAME_INBOUND_PREFIX, 1, 0, CMD_SYNC_NEXT_MESSAGE]))
            await writer.drain()
            header = await asyncio.wait_for(reader.readexactly(3), 5)
            if header[0] != FRAME_OUTBOUND_PREFIX:
                raise RuntimeError("Invalid companion response prefix")
            return await asyncio.wait_for(reader.readexactly(struct.unpack("<H", header[1:])[0]), 5)

        for attempt in range(2):
            if not store.companion_push_message(
                companion_hash,
                {
                    "sender_key": b"\x11" * 32,
                    "txt_type": TXT_TYPE_PLAIN,
                    "text": marker,
                    "packet_hash": f"qualification-{attempt}",
                },
            ):
                raise RuntimeError("Could not seed the qualification queue")
            await server.start()
            try:
                port = server._server.sockets[0].getsockname()[1]
                reader, writer = await asyncio.open_connection("127.0.0.1", port)
                try:
                    payload = await sync(reader, writer)
                    if payload[0] != RESP_CODE_CONTACT_MSG_RECV or not payload.endswith(
                        marker.encode()
                    ):
                        raise RuntimeError("Unexpected persisted-message response")
                    if await sync(reader, writer) != bytes([RESP_CODE_NO_MORE_MESSAGES]):
                        raise RuntimeError("Unexpected empty-queue response")
                    if store.companion_count_messages(companion_hash):
                        raise RuntimeError("Delivered row remained in the persisted queue")
                finally:
                    writer.close()
                    await writer.wait_closed()
            finally:
                await server.stop()


if __name__ == "__main__":
    asyncio.run(qualify())
