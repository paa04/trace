
import hashlib
import sys

import numpy as np


class Logger(object):
    def __init__ (self, fileN="Default.log"):
        self.terminal = sys.stdout
        self.log = open(fileN, "a")

    def write (self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush (self):
        # self.log.flush()
        pass


_USER_EMBEDDING_CACHE: dict = {}


def deterministic_embedding(user_id, dim):
    """MD5-seeded unit-norm normal vector for a user_id; cached per (user_id, dim)."""
    key = (str(user_id), int(dim))
    cached = _USER_EMBEDDING_CACHE.get(key)
    if cached is not None:
        return cached
    seed = int(hashlib.md5(str(user_id).encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    vec = rng.standard_normal(int(dim)).astype(np.float32)
    norm = float(np.linalg.norm(vec)) + 1e-8
    out = (vec / norm).astype(np.float32)
    _USER_EMBEDDING_CACHE[key] = out
    return out