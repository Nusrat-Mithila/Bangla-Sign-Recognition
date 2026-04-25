import hashlib
from typing import Literal

Split = Literal["train", "val", "test"]


def assign_split(filename: str, seed: int, ratios: dict) -> Split:
    """Deterministic bucket assignment.

    Uses md5(filename + seed) % 100 so adding new images does not reshuffle
    existing ones across runs.
    """
    key = f"{filename}|{seed}".encode()
    bucket = int(hashlib.md5(key).hexdigest(), 16) % 100
    train_cutoff = int(ratios["train"] * 100)
    val_cutoff = train_cutoff + int(ratios["val"] * 100)
    if bucket < train_cutoff:
        return "train"
    if bucket < val_cutoff:
        return "val"
    return "test"
