#!/usr/bin/env python3
"""Minimal byte relay used by callcap_run.sh when socat is unavailable.

    callcap_relay.py tcp2unix HOST PORT SOCKET   listen on TCP, connect each client to SOCKET
    callcap_relay.py unix2tcp SOCKET HOST PORT   listen on SOCKET (mode 0600), connect to TCP

Pure stdlib; it only moves bytes and never interprets them.
"""
import asyncio
import os
import sys


async def _pipe(reader, writer):
    try:
        while True:
            data = await reader.read(65536)
            if not data:
                break
            writer.write(data)
            await writer.drain()
    except (ConnectionError, OSError):
        pass
    finally:
        try:
            if writer.can_write_eof():
                writer.write_eof()
            else:
                writer.close()
        except (ConnectionError, OSError, RuntimeError):
            pass


def _handler(connect):
    async def handle(r1, w1):
        try:
            r2, w2 = await connect()
        except OSError:
            w1.close()
            return
        await asyncio.gather(_pipe(r1, w2), _pipe(r2, w1))
        for w in (w1, w2):
            try:
                w.close()
            except Exception:
                pass

    return handle


async def main(argv):
    mode = argv[0]
    if mode == "tcp2unix":
        host, port, sock = argv[1], int(argv[2]), argv[3]
        server = await asyncio.start_server(
            _handler(lambda: asyncio.open_unix_connection(sock)), host, port, reuse_address=True)
    elif mode == "unix2tcp":
        sock, host, port = argv[1], argv[2], int(argv[3])
        if os.path.exists(sock):
            os.unlink(sock)
        old = os.umask(0o177)
        try:
            server = await asyncio.start_unix_server(
                _handler(lambda: asyncio.open_connection(host, port)), path=sock)
        finally:
            os.umask(old)
    else:
        raise SystemExit(f"unknown mode {mode!r}")
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    if len(sys.argv) < 5:
        raise SystemExit(__doc__)
    try:
        asyncio.run(main(sys.argv[1:]))
    except KeyboardInterrupt:
        pass
