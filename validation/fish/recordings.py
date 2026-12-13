"""Convert checksum-pinned OSF recordings without unpickling any model."""

import argparse
import hashlib
import io
import pickletools
import zipfile
from pathlib import Path

import numpy as np

RAW = {
    4: ("6vtqb", "24690470cd52bcb00c65ca6ae9947ae889c3e8579696709031710fee3e2e9d10"),
    7: (
        "66033e5afe44ca000f2b7473",
        "5227a8ade6d15f406f173678fa203d16b0138b7e4bf6574e4c7111bf956affae",
    ),
}
ARCHIVE = "467d0f11bfa19d525041561fc7e786e5e5261a37cfcb08e67e2bf7fd7b6d541f"
TRAIN = (0, 2, 3, 4, 7, 8)
TEST = (1, 5, 6)


def blocks(x, length=10):
    if len(x) % (10 * length):
        raise ValueError("windows must divide segments")
    parts = x.reshape(10, -1, x.shape[-1])
    return tuple(parts[list(ids)].reshape(-1, length, x.shape[-1]) for ids in (TRAIN, (9,), TEST))


def channels(train, count=6):
    # Rank by the variance numerator so complementary counts tie exactly.
    frames = train.shape[0] * train.shape[1]
    counts = train.sum(axis=(0, 1), dtype=np.int64)
    return np.argsort(-(counts * (frames - counts)), kind="stable")[:count]


def verify_membership(raw, archived):
    def signatures(data):
        return {hashlib.sha256(np.packbits(row)).digest() for row in data}

    if len(raw) % 10 or raw.shape[1] != archived.shape[1] or len(signatures(raw)) != len(raw):
        raise ValueError("recording shape or duplicate frames")
    train, valid, _ = blocks(raw, 1)
    expected = np.concatenate([train, valid])[:, 0]
    if expected.shape != archived.shape or signatures(archived) != signatures(expected):
        raise ValueError("incomplete training match or test overlap")


def verify(path, digest):
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            hasher.update(chunk)
    if hasher.hexdigest() != digest:
        raise ValueError(f"wrong checksum: {path.name}")


def checkpoint(z, fish):
    # The only accepted input is the pinned Figure 3 archive. Read bytes, not objects.
    (name,) = [k for k in z.namelist() if f"fish {fish}/rtrbm_" in k]
    h, v, t, n = {4: (200, 43439, 35, 100), 7: (100, 25259, 15, 350)}[fish]
    expected = {"V": (v, t, n), "W": (h, v), "U": (h, h), "b_h": (h,), "b_v": (v,), "b_init": (h,)}
    out = {}
    with zipfile.ZipFile(io.BytesIO(z.read(name))) as model:
        (meta,) = [k for k in model.namelist() if k.endswith("/data.pkl")]
        prefix = meta.rsplit("/", 1)[0] + "/data/"
        ops = [(k.name, x) for k, x, _ in pickletools.genops(model.read(meta))]
        for i, (key, shape) in enumerate(expected.items()):
            a = ops.index(("BINUNICODE", key))
            b = ops.index(("BINPERSID", None), a)
            ids = [x for k, x in ops[a:b] if k == "BINUNICODE" and x.isdigit()]
            if ids != [str(i)] or (i == 0 and ("GLOBAL", "torch FloatStorage") not in ops[a:b]):
                raise ValueError("storage layout changed")
            arr = np.frombuffer(model.read(prefix + str(i)), "<f4").reshape(shape)
            dims = [x for _, x in ops[b + 1 : b + 2 + len(shape)]]
            stride = [x for _, x in ops[b + 4 + len(shape) : b + 4 + 2 * len(shape)]]
            if (
                dims != [0, *shape]
                or stride != [s // 4 for s in arr.strides]
                or not np.isfinite(arr).all()
            ):
                raise ValueError("unexpected offset, dimensions, stride or values")
            out[key] = arr
    frames = out.pop("V").transpose(2, 1, 0).reshape(-1, v)
    if not ((frames == 0) | (frames == 1)).all():
        raise ValueError("nonbinary archive")
    return frames.astype(bool), out


def prepare(root, dest):
    import h5py
    import zipfile_deflate64 as deflate

    verify(root / "fish.zip", ARCHIVE)
    dest.mkdir(parents=True, exist_ok=True)
    for i, (_, digest) in RAW.items():
        path = root / f"validation{i}.zip"
        verify(path, digest)
        with deflate.ZipFile(path) as z:
            (name,) = [k for k in z.namelist() if k.endswith(".h5")]
            with h5py.File(io.BytesIO(z.read(name)), "r") as f:
                brain = f["Data/Brain"]
                mask = brain["Labels"][:].T.astype(bool).any(-1)
                raw = brain["Analysis/ThresholdedSpikes"][:].astype(bool)[:, mask]
        with zipfile.ZipFile(root / "fish.zip") as ar:
            archived, params = checkpoint(ar, i)
        verify_membership(raw, archived)
        tr, va, te = blocks(raw)
        ids = channels(tr)
        with (dest / f"fish{i}.npz").open("xb") as f:
            np.savez(
                f,
                train=tr[:, :, ids],
                valid=va[:, :, ids],
                test=te[:, :, ids],
                ids=ids,
                full=te,
                **params,
            )
        print(i, raw.shape, len(archived), "unique matched frames; selected", ids, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("archives", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    prepare(args.archives, args.out)
