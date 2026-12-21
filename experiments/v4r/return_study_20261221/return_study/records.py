"""Canonical receipts and no-clobber writes. A partial is never a result."""
from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path
import tempfile


def require(ok, why):
    if not ok:
        raise ValueError(why)


def encode(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode()


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def digest(x):
    return sha(encode(x))


def strict(obj):
    out = {}
    for k, v in obj:
        require(k not in out, "duplicate key: " + str(k))
        out[k] = v
    return out


def unpack(payload):
    x = json.loads(payload, object_pairs_hook=strict)
    require(encode(x) == payload, "noncanonical or nonfinite record")
    return x


def put(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(path.read_bytes() == payload, f"existing artifact differs: {path}")
        return
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".pending-")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(name, path)
        except FileExistsError:
            require(path.read_bytes() == payload, f"concurrent artifact differs: {path}")
    finally:
        os.unlink(name)


def store(path, identity, key, value):
    doc = {"identity": identity, "key": key, "value": value}
    buf = encode({"content": doc, "sha256": digest(doc)})
    if path.suffix == ".gz":
        buf = gzip.compress(buf, compresslevel=3, mtime=0)
    put(path, buf)
    return sha(buf)


def load(path, identity, key):
    buf = path.read_bytes()
    data = unpack(gzip.decompress(buf) if path.suffix == ".gz" else buf)
    doc = data["content"]
    require(set(data) == {"content", "sha256"} and set(doc) == {"identity", "key", "value"}
            and doc["identity"] == identity and encode(doc["key"]) == encode(key)
            and data["sha256"] == digest(doc), f"invalid binding: {path}")
    return doc["value"], sha(buf)
