"""OpenPI ndarray markers used by RoboLab and stock FLUX (not msgpack-numpy's nd markers)."""
from __future__ import annotations

import msgpack
import numpy as np


def _encode(value):
    if isinstance(value, (np.ndarray, np.generic)):
        if value.dtype.kind in "VOc":
            raise ValueError(f"unsupported dtype {value.dtype}")
        if isinstance(value, np.ndarray):
            return {b"__ndarray__": True, b"data": value.tobytes(),
                    b"dtype": value.dtype.str, b"shape": value.shape}
        return {b"__npgeneric__": True, b"data": value.item(), b"dtype": value.dtype.str}
    raise TypeError(f"cannot encode {type(value).__name__}")


def _decode(value):
    if b"__ndarray__" in value:
        dtype = np.dtype(value[b"dtype"])
        if dtype.kind in "VOc":
            raise ValueError("unsupported array dtype")
        return np.frombuffer(value[b"data"], dtype=dtype).reshape(value[b"shape"]).copy()
    if b"__npgeneric__" in value:
        return np.dtype(value[b"dtype"]).type(value[b"data"])
    return value


def pack(value):
    return msgpack.packb(value, default=_encode)


def unpack(value):
    if not isinstance(value, bytes):
        raise ValueError("expected a binary msgpack frame")
    return msgpack.unpackb(value, object_hook=_decode, strict_map_key=False)


class VLAClient:
    """One upstream connection per planner session; no retries of uncertain inference."""

    def __init__(self, url, timeout=180):
        from websockets.sync.client import connect
        self.timeout = timeout
        self.connection = connect(url, compression=None, max_size=64 * 1024 * 1024,
                                  open_timeout=15, close_timeout=5)
        self.ws = self.connection.__enter__()
        try:
            self.metadata = unpack(self.ws.recv(timeout=timeout))
            if not isinstance(self.metadata, dict) or self.metadata.get("type") == "error":
                raise ValueError("VLA metadata handshake failed")
        except Exception:
            self.close()
            raise

    def infer(self, request):
        self.ws.send(pack(request))
        reply = unpack(self.ws.recv(timeout=self.timeout))
        if not isinstance(reply, dict) or reply.get("type") == "error":
            raise RuntimeError("VLA returned an error or invalid reply")
        return reply.get("action", reply.get("actions"))

    def close(self):
        self.connection.__exit__(None, None, None)
