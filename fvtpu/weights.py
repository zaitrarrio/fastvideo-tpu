"""Weights from the Hugging Face Hub (or a local root).

A recipe names `{"repo": ..., "revision": ..., "allow": [...], "subfolder": ...}`
sources; they land in the Hub cache (`HF_HOME`, a persistent disk on the TPU
VM) and only the listed globs are fetched. `FVTPU_WEIGHTS=/path` points at a
directory of already-downloaded trees named `<org>--<repo>` instead (an
offline VM, or a disk image), and is never written to.

The bf16 trees are always used: the Studio's MXFP8 / NVFP4 / INT8 files are
GPU formats with no TPU kernel.
"""

from __future__ import annotations

import dataclasses
import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Source:
    repo: str
    allow: tuple[str, ...] = ()
    revision: str | None = None
    url: str | None = None  # a single raw file (TAEHV decoders on GitHub)
    sha256: str | None = None

    @staticmethod
    def parse(spec: dict | str) -> "Source":
        if isinstance(spec, str):
            return Source(spec)
        return Source(spec.get("repo", ""), tuple(spec.get("allow", ())), spec.get("revision"), spec.get("url"), spec.get("sha256"))


def local_root() -> Path | None:
    v = os.environ.get("FVTPU_WEIGHTS")
    return Path(v) if v else None


def resolve(src: Source | dict | str, *, download: bool = True) -> Path:
    """Directory (or file, for `url` sources) holding the source's files."""
    src = src if isinstance(src, Source) else Source.parse(src)
    root = local_root()
    if src.url:
        name = src.url.rsplit("/", 1)[-1]
        if root and (root / "files" / name).is_file():
            return root / "files" / name
        return _rank0_first(lambda: _fetch_url(src, name))
    if root:
        p = root / src.repo.replace("/", "--")
        if p.is_dir():
            return p
    if not download:
        raise FileNotFoundError(f"{src.repo} is not on this machine (FVTPU_WEIGHTS={root})")
    from huggingface_hub import snapshot_download

    def fetch() -> Path:
        p = Path(snapshot_download(src.repo, revision=src.revision, allow_patterns=list(src.allow) or None))
        if not p.is_dir():  # the globs matched nothing at this revision
            raise FileNotFoundError(f"{src.repo}@{src.revision}: no file matches {list(src.allow)}")
        return p

    return _rank0_first(fetch)


def _rank0_first(fetch):
    """Under torchrun, rank 0 downloads while the others wait, then they read
    its cache (eight ranks fetching at once drew 429s from the Hub)."""
    from . import runtime

    if runtime.world_size() <= 1:
        return fetch()
    from . import spmd

    if runtime.is_main():
        try:
            return fetch()
        finally:
            spmd.barrier()
    spmd.barrier()
    return fetch()


# The small files of a diffusers repo: every config and index (any depth),
# tokenizer and processor files. With `resolve_parts` a pipeline repo is
# fetched component by component (MiniMax-H3: 355 GB in all, ~144 GB for T2VA).
META = ("*.json", "*.txt", "*.model", "tokenizer/*", "processor/*")


def resolve_parts(src: Source | dict | str, parts: Iterable[str] = ()) -> Path:
    """A diffusers repo's small files plus the named component folders only."""
    src = src if isinstance(src, Source) else Source.parse(src)
    return resolve(dataclasses.replace(src, allow=META + tuple(f"{p}/*" for p in parts)))


def _fetch_url(src: Source, name: str) -> Path:
    import hashlib
    import urllib.request

    cache = Path(os.environ.get("FVTPU_FILE_CACHE", Path.home() / ".cache" / "fvtpu" / "files"))
    cache.mkdir(parents=True, exist_ok=True)
    dest = cache / name
    if dest.is_file():
        return dest
    tmp = dest.with_suffix(f"{dest.suffix}.{os.getpid()}.part")
    h = hashlib.sha256()
    with urllib.request.urlopen(src.url, timeout=300) as r, open(tmp, "wb") as f:  # noqa: S310 - recipe URLs are https
        while chunk := r.read(1 << 20):
            h.update(chunk)
            f.write(chunk)
    if src.sha256 and h.hexdigest() != src.sha256:
        tmp.unlink()
        raise RuntimeError(f"{name}: sha256 {h.hexdigest()} != {src.sha256}")
    tmp.rename(dest)
    return dest


def present(src: Source | dict | str) -> bool:
    try:
        resolve(src, download=False)
        return True
    except Exception:  # noqa: BLE001
        if isinstance(src, (dict, str)):
            src = Source.parse(src)
        if src.url:
            return False
        try:
            from huggingface_hub import snapshot_download

            snapshot_download(src.repo, revision=src.revision, allow_patterns=list(src.allow) or None, local_files_only=True)
            return True
        except Exception:  # noqa: BLE001
            return False
