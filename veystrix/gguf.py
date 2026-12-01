"""GGUF v2/v3 metadata parser, HF config synthesizer, and embedded tokenizer extractor.

Pure Python standard library (zero MLX/numpy/transformers dependencies) so probing,
inspecting, recipe generation, and memory planning work in milliseconds without reading
any tensor payload.

Matches ``cpp/engine/src/generic/gguf_dequant.{hpp,cpp}`` and upstream
``llama.cpp`` ``inkling2_loop`` conversion metadata.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

GGUF_MAGIC = b"GGUF"
GGUF_VERSIONS = (2, 3)

# GGML type ID -> (name, block_elements, block_bytes, is_quantized)
GGML_TYPES: dict[int, tuple[str, int, int, bool]] = {
    0: ("F32", 1, 4, False),
    1: ("F16", 1, 2, False),
    2: ("Q4_0", 32, 18, True),
    3: ("Q4_1", 32, 20, True),
    6: ("Q5_0", 32, 22, True),
    7: ("Q5_1", 32, 24, True),
    8: ("Q8_0", 32, 34, True),
    9: ("Q8_1", 32, 36, True),
    10: ("Q2_K", 256, 84, True),
    11: ("Q3_K", 256, 110, True),
    12: ("Q4_K", 256, 144, True),
    13: ("Q5_K", 256, 176, True),
    14: ("Q6_K", 256, 210, True),
    15: ("Q8_K", 256, 292, True),
    16: ("IQ2_XXS", 256, 66, True),
    17: ("IQ2_XS", 256, 74, True),
    18: ("IQ3_XXS", 256, 98, True),
    19: ("IQ1_S", 256, 50, True),
    20: ("IQ4_NL", 32, 18, True),
    21: ("IQ3_S", 256, 110, True),
    22: ("IQ2_S", 256, 82, True),
    23: ("IQ4_XS", 256, 136, True),
    24: ("I8", 1, 1, False),
    25: ("I16", 1, 2, False),
    26: ("I32", 1, 4, False),
    27: ("I64", 1, 8, False),
    28: ("F64", 1, 8, False),
    29: ("IQ1_M", 256, 56, True),
    30: ("BF16", 1, 2, False),
    39: ("MXFP4", 32, 17, True),
    40: ("NVFP4", 64, 36, True),
    41: ("Q1_0", 128, 18, True),
    42: ("Q2_0", 64, 18, True),
    43: ("F8_E4M3", 1, 1, False),
}

# GGML type IDs implemented in cpp/engine/src/generic/gguf_dequant.cpp.
SUPPORTED_DEQUANT_TYPES: frozenset[int] = frozenset({
    0, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14,
    16, 17, 18, 20, 21, 22, 23, 30, 39, 40, 42, 43,
})

# GGUF general.file_type -> human-readable label (matches llama_ftype).
FILE_TYPE_NAMES: dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    7: "Q8_0",
    8: "Q5_0",
    9: "Q5_1",
    10: "Q2_K",
    11: "Q3_K_S",
    12: "Q3_K_M",
    13: "Q3_K_L",
    14: "Q4_K_S",
    15: "Q4_K_M",
    16: "Q5_K_S",
    17: "Q5_K_M",
    18: "Q6_K",
    19: "IQ2_XXS",
    20: "IQ2_XS",
    21: "Q2_K_S",
    22: "IQ3_XS",
    23: "IQ3_XXS",
    24: "IQ1_S",
    25: "IQ4_NL",
    26: "IQ3_S",
    27: "IQ3_M",
    28: "IQ2_S",
    29: "IQ2_M",
    30: "IQ4_XS",
    31: "IQ1_M",
    32: "BF16",
    36: "TQ1_0",
    37: "TQ2_0",
    38: "MXFP4",
    39: "NVFP4",
}

# Scalar GGUF metadata value types -> (struct format, byte size).
_SCALAR_FMT: dict[int, tuple[str, int]] = {
    0: ("<B", 1),   # UINT8
    1: ("<b", 1),   # INT8
    2: ("<H", 2),   # UINT16
    3: ("<h", 2),   # INT16
    4: ("<I", 4),   # UINT32
    5: ("<i", 4),   # INT32
    6: ("<f", 4),   # FLOAT32
    7: ("<?", 1),   # BOOL
    10: ("<Q", 8),  # UINT64
    11: ("<q", 8),  # INT64
    12: ("<d", 8),  # FLOAT64
}
_GGUF_TYPE_STRING = 8
_GGUF_TYPE_ARRAY = 9

# Match split shard naming: <prefix>-00001-of-00003.gguf
_SPLIT_SHARD_RE = re.compile(r"^(?P<stem>.+)-(?P<index>\d{5})-of-(?P<total>\d{5})\.gguf$", re.IGNORECASE)

# GPT-4o / o200k_base pre-tokenization regex used by Inkling-2 (tokenizer.ggml.pre = "inkling2").
_O200K_REGEX = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


class GgufError(ValueError):
    """Raised when a GGUF file or checkpoint cannot be parsed."""


@dataclass(frozen=True)
class GgufTensorInfo:
    name: str
    shape: tuple[int, ...]      # row-major shape (reversed from GGML ne[])
    ne: tuple[int, ...]         # raw GGML column-major ne[]
    ggml_type: int
    dtype: str
    nbytes: int
    offset: int                 # absolute file offset in shard
    shard: Path


@dataclass(frozen=True)
class GgufHeader:
    path: Path
    version: int
    tensor_count: int
    kv_count: int
    metadata: dict[str, Any]
    tensors: tuple[GgufTensorInfo, ...]
    data_offset: int
    alignment: int


def is_auxiliary_gguf_name(name: str) -> bool:
    """True for non-primary GGUF artifacts (mmproj, LoRA adapters, imatrix, DSpark draft)."""
    low = name.lower()
    return (
        low.startswith(".")
        or low.startswith("mmproj")
        or ".mmproj" in low
        or "-mmproj" in low
        or "lora" in low
        or "imatrix" in low
        or low.startswith("dspark-")
    )


def _split_siblings(file: Path) -> tuple[list[Path], list[str]]:
    """Return (present_shards, missing_names) for a GGUF file (handles split shards)."""
    m = _SPLIT_SHARD_RE.match(file.name)
    if not m:
        return ([file] if file.is_file() else [], [] if file.is_file() else [file.name])
    stem = m.group("stem")
    total = int(m.group("total"))
    present: list[Path] = []
    missing: list[str] = []
    for idx in range(1, total + 1):
        cand = file.parent / f"{stem}-{idx:05d}-of-{total:05d}.gguf"
        if cand.is_file():
            present.append(cand)
        else:
            missing.append(cand.name)
    return present, missing


def primary_gguf_shards(path: str | os.PathLike[str]) -> list[Path]:
    """Return the primary GGUF shard path(s) for a `.gguf` file or directory, or `[]` if none.

    Matches ``GgufIndex::resolve_shards`` in ``cpp/engine/src/generic/gguf_dequant.cpp``.
    """
    p = Path(path).expanduser()
    if p.is_file():
        if p.suffix.lower() != ".gguf":
            return []
        present, _missing = _split_siblings(p)
        return present
    if not p.is_dir():
        return []
    primaries: list[Path] = []
    try:
        entries = sorted(p.iterdir(), key=lambda x: x.name)
    except OSError:
        return []
    for entry in entries:
        if not entry.is_file():
            continue
        if entry.suffix.lower() != ".gguf":
            continue
        if is_auxiliary_gguf_name(entry.name):
            continue
        primaries.append(entry)
    if not primaries:
        return []
    if _SPLIT_SHARD_RE.match(primaries[0].name):
        present, _missing = _split_siblings(primaries[0])
        return present
    if len(primaries) == 1:
        return [primaries[0]]
    for cand in primaries:
        if "q4_k" in cand.name.lower():
            return [cand]
    return [primaries[0]]


def missing_gguf_shards(path: str | os.PathLike[str]) -> list[str]:
    """Return missing split-shard filenames if `path` is an incomplete split GGUF set."""
    p = Path(path).expanduser()
    target: Path | None = None
    if p.is_file() and p.suffix.lower() == ".gguf":
        target = p
    elif p.is_dir():
        shards = primary_gguf_shards(p)
        if shards:
            target = shards[0]
    if target is None:
        return []
    _present, missing = _split_siblings(target)
    return missing


def is_gguf_checkpoint(path: str | os.PathLike[str]) -> bool:
    """True if `path` is a `.gguf` file or a directory containing primary `.gguf` weights
    (and no primary safetensors checkpoint weights)."""
    p = Path(path).expanduser()
    if p.is_file():
        return p.suffix.lower() == ".gguf" and not is_auxiliary_gguf_name(p.name)
    if not p.is_dir():
        return False
    # If the directory already contains primary safetensors + config.json, treat it as safetensors.
    # Ignore mtp.safetensors so a GGUF folder with a DSpark sidecar stays GGUF.
    if (p / "config.json").is_file() and any(
        s.name != "mtp.safetensors" and not s.name.startswith(".") for s in p.glob("*.safetensors")
    ):
        return False
    return bool(primary_gguf_shards(p))


def find_dspark_sidecar(
    path: str | os.PathLike[str],
    *,
    model_root: str | os.PathLike[str] | None = None,
    environ: dict[str, str] | None = None,
) -> Path | None:
    """Locate an optional DSpark ``mtp.safetensors`` sidecar for an Inkling 2 GGUF checkpoint.

    Discovery order:
      1. ``VEYSTRIX_INKLING_DSPARK_PATH`` env var (direct file or directory containing ``mtp.safetensors``).
      2. ``mtp.safetensors`` placed directly alongside the GGUF file or inside the GGUF folder.
      3. Sibling installed MLX ``inkling2_loop`` directory under ``model_root`` (e.g. ``~/models``),
         allowing GGUF users who already have an MLX Inkling 2 Mini checkpoint to reuse its DSpark
         drafter automatically without duplicating the file.
    """
    env = os.environ if environ is None else environ
    override = (env.get("VEYSTRIX_INKLING_DSPARK_PATH") or "").strip()
    if override:
        cand = Path(override).expanduser()
        if cand.is_dir():
            cand = cand / "mtp.safetensors"
        if cand.is_file():
            return cand.resolve()

    p = Path(path).expanduser()
    local_dir = p if p.is_dir() else p.parent
    local_sidecar = local_dir / "mtp.safetensors"
    if local_sidecar.is_file():
        return local_sidecar.resolve()

    if model_root is not None:
        roots = [Path(model_root).expanduser()]
    else:
        try:
            from veystrix.model_registry import model_root as _default_model_root
            roots = [_default_model_root()]
        except Exception:
            roots = []
    # Also scan parent directory of the checkpoint if different from model_root.
    parent_root = local_dir.parent
    if parent_root.is_dir() and parent_root not in roots:
        roots.append(parent_root)

    seen: set[Path] = set()
    for root in roots:
        try:
            if not root.is_dir():
                continue
            entries = sorted(root.iterdir(), key=lambda x: x.name)
        except OSError:
            continue
        for entry in entries:
            try:
                if not entry.is_dir() or entry in seen:
                    continue
                seen.add(entry)
                sidecar = entry / "mtp.safetensors"
                cfg_path = entry / "config.json"
                if not (sidecar.is_file() and cfg_path.is_file()):
                    continue
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(cfg, dict):
                continue
            mtype = str(cfg.get("model_type") or (cfg.get("text_config") or {}).get("model_type") or "")
            if mtype in ("inkling2_loop", "inkling2_loop_text"):
                return sidecar.resolve()
    return None


def _read_exact(handle, n: int) -> bytes:
    data = handle.read(n)
    if len(data) != n:
        raise GgufError(f"unexpected EOF reading {n} bytes (got {len(data)})")
    return data


def _read_string(handle) -> str:
    (length,) = struct.unpack("<Q", _read_exact(handle, 8))
    if length > 256 * 1024 * 1024:
        raise GgufError(f"unreasonable GGUF string length: {length}")
    raw = _read_exact(handle, length)
    return raw.decode("utf-8", errors="replace")


def _skip_string(handle) -> None:
    (length,) = struct.unpack("<Q", _read_exact(handle, 8))
    if length > 256 * 1024 * 1024:
        raise GgufError(f"unreasonable GGUF string length: {length}")
    handle.seek(length, os.SEEK_CUR)


def _read_value(handle, vtype: int, key: str, *, include_arrays: bool, array_keys: set[str] | None) -> Any:
    if vtype in _SCALAR_FMT:
        fmt, size = _SCALAR_FMT[vtype]
        return struct.unpack(fmt, _read_exact(handle, size))[0]
    if vtype == _GGUF_TYPE_STRING:
        return _read_string(handle)
    if vtype == _GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(handle, 12))
        if count > 50_000_000:
            raise GgufError(f"unreasonable GGUF array length {count} for key {key!r}")
        # Always read small metadata arrays (<= 256 items: head counts, sliding_window_pattern, etc.).
        want = include_arrays or (count <= 256) or (array_keys is not None and key in array_keys)
        if not want:
            if elem_type in _SCALAR_FMT:
                _, size = _SCALAR_FMT[elem_type]
                handle.seek(count * size, os.SEEK_CUR)
                return None
            if elem_type == _GGUF_TYPE_STRING:
                for _ in range(count):
                    _skip_string(handle)
                return None
            if elem_type == _GGUF_TYPE_ARRAY:
                for _ in range(count):
                    _read_value(handle, _GGUF_TYPE_ARRAY, key, include_arrays=False, array_keys=None)
                return None
            raise GgufError(f"unknown GGUF array element type {elem_type} for key {key!r}")
        if elem_type in _SCALAR_FMT:
            fmt, size = _SCALAR_FMT[elem_type]
            raw = _read_exact(handle, count * size)
            return list(struct.unpack(f"<{count}{fmt[1]}", raw))
        if elem_type == _GGUF_TYPE_STRING:
            return [_read_string(handle) for _ in range(count)]
        return [_read_value(handle, elem_type, key, include_arrays=True, array_keys=array_keys)
                for _ in range(count)]
    raise GgufError(f"unknown GGUF metadata type {vtype} for key {key!r}")


def ggml_tensor_nbytes(ggml_type: int, ne: tuple[int, ...]) -> int:
    info = GGML_TYPES.get(ggml_type)
    if info is None:
        raise GgufError(f"unknown GGML tensor type id {ggml_type}")
    _name, blk_elems, blk_bytes, _is_q = info
    if not ne:
        return 0
    ne0 = int(ne[0])
    if ne0 % blk_elems != 0:
        raise GgufError(f"GGML type {_name} block size {blk_elems} does not divide ne0={ne0}")
    nrows = math.prod(int(d) for d in ne[1:]) if len(ne) > 1 else 1
    return (ne0 // blk_elems) * blk_bytes * nrows


def read_gguf_header(
    path: str | os.PathLike[str],
    *,
    include_arrays: bool = False,
    array_keys: set[str] | frozenset[str] | None = None,
) -> GgufHeader:
    """Parse a single GGUF v2/v3 file header (KV metadata + tensor table; no tensor payload)."""
    file = Path(path).expanduser()
    want_keys = set(array_keys) if array_keys is not None else None
    try:
        with open(file, "rb") as handle:
            magic = _read_exact(handle, 4)
            if magic != GGUF_MAGIC:
                raise GgufError(f"{file}: invalid GGUF magic {magic!r}")
            version, tensor_count, kv_count = struct.unpack("<IQQ", _read_exact(handle, 20))
            if version not in GGUF_VERSIONS:
                raise GgufError(f"{file}: unsupported GGUF version {version}")
            metadata: dict[str, Any] = {}
            for _ in range(kv_count):
                key = _read_string(handle)
                (vtype,) = struct.unpack("<I", _read_exact(handle, 4))
                val = _read_value(handle, vtype, key, include_arrays=include_arrays, array_keys=want_keys)
                if val is not None:
                    metadata[key] = val
            raw_tensors: list[tuple[str, tuple[int, ...], int, int]] = []
            for _ in range(tensor_count):
                name = _read_string(handle)
                (n_dims,) = struct.unpack("<I", _read_exact(handle, 4))
                if n_dims > 8:
                    raise GgufError(f"{file}: invalid n_dims={n_dims} for tensor {name!r}")
                ne = struct.unpack(f"<{n_dims}Q", _read_exact(handle, 8 * n_dims))
                ggml_type, rel_offset = struct.unpack("<IQ", _read_exact(handle, 12))
                raw_tensors.append((name, ne, ggml_type, rel_offset))
            alignment = int(metadata.get("general.alignment") or 32)
            pos = handle.tell()
            data_offset = ((pos + alignment - 1) // alignment) * alignment
    except (OSError, struct.error) as exc:
        raise GgufError(f"cannot read GGUF header {file}: {exc}") from exc

    tensors: list[GgufTensorInfo] = []
    for name, ne, ggml_type, rel_offset in raw_tensors:
        tinfo = GGML_TYPES.get(ggml_type)
        dtype = tinfo[0] if tinfo else f"GGML_{ggml_type}"
        nbytes = ggml_tensor_nbytes(ggml_type, ne) if tinfo else 0
        shape = tuple(int(d) for d in reversed(ne))
        tensors.append(GgufTensorInfo(
            name=name,
            shape=shape,
            ne=tuple(int(d) for d in ne),
            ggml_type=ggml_type,
            dtype=dtype,
            nbytes=nbytes,
            offset=data_offset + rel_offset,
            shard=file,
        ))
    return GgufHeader(
        path=file,
        version=version,
        tensor_count=tensor_count,
        kv_count=kv_count,
        metadata=metadata,
        tensors=tuple(tensors),
        data_offset=data_offset,
        alignment=alignment,
    )


def read_gguf_headers(
    path: str | os.PathLike[str],
    *,
    include_arrays: bool = False,
    array_keys: set[str] | frozenset[str] | None = None,
) -> list[GgufHeader]:
    """Parse headers for all primary GGUF shards of `path`."""
    shards = primary_gguf_shards(path)
    if not shards:
        raise GgufError(f"no primary GGUF file found at {path}")
    headers = []
    for idx, shard in enumerate(shards):
        # Only shard 0 carries full model/tokenizer metadata in split GGUF sets.
        headers.append(read_gguf_header(
            shard,
            include_arrays=include_arrays if idx == 0 else False,
            array_keys=array_keys if idx == 0 else None,
        ))
    return headers


def gguf_architecture(path: str | os.PathLike[str]) -> str:
    """Return `general.architecture` from the primary GGUF shard, or '' if unreadable."""
    try:
        shards = primary_gguf_shards(path)
        if not shards:
            return ""
        header = read_gguf_header(shards[0])
        return str(header.metadata.get("general.architecture") or "")
    except GgufError:
        return ""


def gguf_tensors(path: str | os.PathLike[str]) -> dict[str, dict[str, Any]]:
    """Return `name -> {dtype, shape, nbytes, ggml_type}` across all primary GGUF shards."""
    out: dict[str, dict[str, Any]] = {}
    for header in read_gguf_headers(path):
        for t in header.tensors:
            out[t.name] = {
                "dtype": t.dtype,
                "shape": list(t.shape),
                "nbytes": t.nbytes,
                "ggml_type": t.ggml_type,
            }
    return out


def gguf_fingerprint(path: str | os.PathLike[str]) -> str:
    """Deterministic SHA-256 fingerprint of a GGUF checkpoint's shard layout and header metadata."""
    shards = primary_gguf_shards(path)
    if not shards:
        raise GgufError(f"no primary GGUF file found at {path}")
    digest = hashlib.sha256(b"veystrix-gguf-v1")
    for shard in shards:
        st = shard.stat()
        digest.update(shard.name.encode("utf-8"))
        digest.update(struct.pack("<QQ", st.st_size, int(st.st_mtime)))
    hdr = read_gguf_header(shards[0])
    digest.update(struct.pack("<IQQ", hdr.version, hdr.tensor_count, hdr.kv_count))
    for k in sorted(hdr.metadata):
        digest.update(k.encode("utf-8"))
        digest.update(repr(hdr.metadata[k]).encode("utf-8"))
    return digest.hexdigest()


def gguf_quant_summary(headers: list[GgufHeader]) -> dict[str, Any]:
    """Summarize quantization types present in a GGUF checkpoint."""
    meta = headers[0].metadata
    file_type = meta.get("general.file_type")
    type_bytes: dict[str, int] = {}
    unsupported: list[str] = []
    for hdr in headers:
        for t in hdr.tensors:
            type_bytes[t.dtype] = type_bytes.get(t.dtype, 0) + t.nbytes
            if t.ggml_type not in SUPPORTED_DEQUANT_TYPES and t.dtype not in unsupported:
                unsupported.append(t.dtype)
    quant_types = [
        name for name, _bytes in sorted(type_bytes.items(), key=lambda kv: -kv[1])
        if name not in ("F32", "F16", "BF16", "I8", "I16", "I32", "I64", "F64")
    ]
    file_type_label = FILE_TYPE_NAMES.get(int(file_type), f"ftype_{file_type}") if file_type is not None else None
    summary: dict[str, Any] = {
        "format": "gguf",
        "mode": "gguf",
        "types": sorted(type_bytes.keys()),
    }
    if file_type_label:
        summary["file_type"] = file_type_label
    if quant_types:
        summary["primary_type"] = quant_types[0]
    if unsupported:
        summary["unsupported_types"] = sorted(unsupported)
    return summary


def _scalar_or_first(val: Any, default: Any) -> Any:
    if isinstance(val, (list, tuple)):
        return val[0] if val else default
    return default if val is None else val


def read_gguf_config(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Synthesize a HuggingFace-compatible config dict from a GGUF checkpoint's metadata."""
    headers = read_gguf_headers(path)
    meta = headers[0].metadata
    arch = str(meta.get("general.architecture") or "").strip()
    if not arch:
        raise GgufError(f"{path}: GGUF metadata missing general.architecture")

    quant = gguf_quant_summary(headers)
    prefix = f"{arch}."

    def g(suffix: str, default: Any = None) -> Any:
        return meta.get(prefix + suffix, default)

    context_length = int(g("context_length", 1048576 if arch == "inkling2_loop" else 32768))
    hidden_size = int(g("embedding_length", 0))
    num_layers = int(g("block_count", 0))
    heads = int(_scalar_or_first(g("attention.head_count"), 0))
    kv_heads = int(_scalar_or_first(g("attention.head_count_kv"), heads))
    head_dim = int(g("attention.key_length", (hidden_size // heads) if heads else 128))
    rms_eps = float(g("attention.layer_norm_rms_epsilon", 1e-6))

    # Infer vocab size from metadata or token_embd.weight tensor shape.
    vocab_size = int(g("vocab_size") or 0)
    if not vocab_size:
        for hdr in headers:
            for t in hdr.tensors:
                if t.name in ("token_embd.weight", "output.weight") and len(t.shape) == 2:
                    vocab_size = int(t.shape[0])
                    break
            if vocab_size:
                break
    unpadded_vocab = int(g("vocab_size_unpadded") or vocab_size)

    eos_ids: list[int] = []
    for key in ("tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id"):
        val = meta.get(key)
        if isinstance(val, int) and val not in eos_ids:
            eos_ids.append(val)
    eos_token_id: int | list[int] | None = eos_ids[0] if len(eos_ids) == 1 else (eos_ids if eos_ids else None)

    cfg: dict[str, Any] = {
        "model_type": arch,
        "source_format": "gguf",
        "general_name": str(meta.get("general.name") or Path(path).stem),
        "hidden_size": hidden_size,
        "num_hidden_layers": num_layers,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "rms_norm_eps": rms_eps,
        "vocab_size": vocab_size,
        "max_position_embeddings": context_length,
        "model_max_length": context_length,
        "quantization": quant,
    }
    if eos_token_id is not None:
        cfg["eos_token_id"] = eos_token_id
    if isinstance(meta.get("tokenizer.ggml.padding_token_id"), int):
        cfg["pad_token_id"] = int(meta["tokenizer.ggml.padding_token_id"])
    if isinstance(meta.get("tokenizer.ggml.bos_token_id"), int):
        cfg["bos_token_id"] = int(meta["tokenizer.ggml.bos_token_id"])

    # Determine whether output embeddings are tied (no separate output.weight tensor).
    has_output = any(t.name == "output.weight" for hdr in headers for t in hdr.tensors)
    cfg["tie_word_embeddings"] = not has_output

    if arch == "inkling2_loop":
        sw_pattern = g("attention.sliding_window_pattern")
        if isinstance(sw_pattern, list) and len(sw_pattern) == num_layers:
            local_ids = [i for i, is_local in enumerate(sw_pattern) if bool(is_local)]
        else:
            # Default Inkling-2-Mini 5:1 local/full pattern (layers 5, 11, 17, 23 are full).
            local_ids = [i for i in range(num_layers) if (i + 1) % 6 != 0]

        expert_ffn = int(g("expert_feed_forward_length") or g("feed_forward_length") or 1152)
        cfg.update({
            "unpadded_vocab_size": unpadded_vocab,
            "intermediate_size": expert_ffn,
            "n_routed_experts": int(g("expert_count", 128)),
            "num_experts_per_tok": int(g("expert_used_count", 8)),
            "local_layer_ids": local_ids,
            "sliding_window_size": int(g("attention.sliding_window", 1024)),
            "loop_config": {
                "core_start": int(g("loop.start", 6)),
                "core_end": int(g("loop.end", 18)),
                "num_passes": int(g("loop.count", 3)),
                "gate_rank": int(g("loop.gate_rank", 64)),
            },
            "d_rel": int(g("attention.relative_length", 16)),
            "rel_extent": int(g("attention.relative_extent", 1024)),
            "sconv_kernel_size": int(g("shortconv.l_cache", 4)),
            "route_scale": float(g("expert_weights_scale", 8.0)),
            "use_gate_bias": True,
            "mlp_gate_softcap": float(g("activation.situ_beta", 4.0)),
            "mlp_up_softcap": float(g("activation.situ_linear_beta", 25.0)),
            "final_logit_softcapping": float(g("final_logit_softcapping", 30.0)),
            "n_layers_per_attn_res_block": int(g("attn_res.block_size", 6)),
            "attn_res_normalize_values": True,
            "use_value_norm_no_gamma": True,
            "qk_l2_clip_threshold": float(g("attention.qk_clip", 22.627416997969522)),
            "rel_l2_clip_threshold": float(g("attention.relative_clip", 8.0)),
            "log_scaling_n_floor": int(g("attention.log_scale_floor", 8192)),
            "log_scaling_alpha": float(g("attention.log_scale_alpha", 0.1)),
        })
    return cfg


def gguf_has_embedded_tokenizer(path: str | os.PathLike[str]) -> bool:
    """True when a GGUF checkpoint either has sibling tokenizer files or embedded GGUF vocab."""
    p = Path(path).expanduser()
    tok_dir = p if p.is_dir() else p.parent
    if (tok_dir / "tokenizer.json").is_file() and (tok_dir / "tokenizer_config.json").is_file():
        return True
    try:
        shards = primary_gguf_shards(p)
        if not shards:
            return False
        hdr = read_gguf_header(shards[0])
        return bool(hdr.metadata.get("tokenizer.ggml.model"))
    except GgufError:
        return False


def _build_hf_tokenizer_files(meta: dict[str, Any]) -> dict[str, str]:
    """Convert GGUF ``tokenizer.ggml.*`` metadata into HuggingFace fast-tokenizer files."""
    model_kind = str(meta.get("tokenizer.ggml.model") or "").lower()
    if model_kind not in ("gpt2", "bpe"):
        raise GgufError(f"embedded GGUF tokenizer model {model_kind!r} is not supported (expected 'gpt2' BPE)")
    tokens = meta.get("tokenizer.ggml.tokens")
    if not isinstance(tokens, list) or not tokens:
        raise GgufError("GGUF file has no tokenizer.ggml.tokens array")
    merges = meta.get("tokenizer.ggml.merges") or []
    token_types = meta.get("tokenizer.ggml.token_type") or []
    pre = str(meta.get("tokenizer.ggml.pre") or "").lower()

    vocab = {str(tok): idx for idx, tok in enumerate(tokens)}

    eos_id = meta.get("tokenizer.ggml.eos_token_id")
    eot_id = meta.get("tokenizer.ggml.eot_token_id")
    bos_id = meta.get("tokenizer.ggml.bos_token_id")
    pad_id = meta.get("tokenizer.ggml.padding_token_id")
    unk_id = meta.get("tokenizer.ggml.unknown_token_id")
    special_ids = {i for i in (eos_id, eot_id, bos_id, pad_id, unk_id) if isinstance(i, int)}

    added_tokens: list[dict[str, Any]] = []
    added_tokens_decoder: dict[str, dict[str, Any]] = {}
    for idx, tok in enumerate(tokens):
        ttype = int(token_types[idx]) if idx < len(token_types) else 1
        # GGML token_type: 1=NORMAL, 2=UNKNOWN, 3=CONTROL, 4=USER_DEFINED, 5=UNUSED, 6=BYTE
        is_added = (ttype in (3, 4)) or (idx in special_ids)
        if not is_added:
            continue
        is_special = (ttype == 3) or (idx in special_ids)
        entry = {
            "id": idx,
            "content": str(tok),
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": is_special,
        }
        added_tokens.append(entry)
        added_tokens_decoder[str(idx)] = {
            "content": str(tok),
            "lstrip": False,
            "normalized": False,
            "rstrip": False,
            "single_word": False,
            "special": is_special,
        }

    if pre in ("inkling2", "gpt-4o", "o200k"):
        pre_tokenizer: dict[str, Any] = {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": _O200K_REGEX},
                    "behavior": "Isolated",
                    "invert": False,
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": False,
                    "trim_offsets": False,
                    "use_regex": False,
                },
            ],
        }
        ignore_merges = True
    else:
        pre_tokenizer = {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": False,
            "use_regex": True,
        }
        ignore_merges = False

    def _tok_str(tid: Any) -> str | None:
        if isinstance(tid, int) and 0 <= tid < len(tokens):
            return str(tokens[tid])
        return None

    tokenizer_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added_tokens,
        "normalizer": None,
        "pre_tokenizer": pre_tokenizer,
        "post_processor": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": False,
            "use_regex": False,
        },
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": False,
            "use_regex": False,
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": _tok_str(unk_id),
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": ignore_merges,
            "vocab": vocab,
            "merges": [str(m) for m in merges],
        },
    }

    arch = str(meta.get("general.architecture") or "")
    context_length = int(meta.get(f"{arch}.context_length") or 1048576)
    eos_tok = _tok_str(eos_id)
    bos_tok = _tok_str(bos_id)
    pad_tok = _tok_str(pad_id)
    unk_tok = _tok_str(unk_id)

    tokenizer_config: dict[str, Any] = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "model_max_length": context_length,
        "add_bos_token": bool(meta.get("tokenizer.ggml.add_bos_token", False)),
        "add_eos_token": bool(meta.get("tokenizer.ggml.add_eos_token", False)),
        "clean_up_tokenization_spaces": False,
        "added_tokens_decoder": added_tokens_decoder,
    }
    if bos_tok is not None:
        tokenizer_config["bos_token"] = bos_tok
    if eos_tok is not None:
        tokenizer_config["eos_token"] = eos_tok
    if pad_tok is not None:
        tokenizer_config["pad_token"] = pad_tok
    if unk_tok is not None:
        tokenizer_config["unk_token"] = unk_tok
    chat_template = meta.get("tokenizer.chat_template")
    if isinstance(chat_template, str) and chat_template:
        tokenizer_config["chat_template"] = chat_template

    special_map: dict[str, str] = {}
    if bos_tok is not None:
        special_map["bos_token"] = bos_tok
    if eos_tok is not None:
        special_map["eos_token"] = eos_tok
    if pad_tok is not None:
        special_map["pad_token"] = pad_tok
    if unk_tok is not None:
        special_map["unk_token"] = unk_tok

    out = {
        "tokenizer.json": json.dumps(tokenizer_json, ensure_ascii=False),
        "tokenizer_config.json": json.dumps(tokenizer_config, indent=2, ensure_ascii=False),
        "special_tokens_map.json": json.dumps(special_map, indent=2, ensure_ascii=False),
    }
    if isinstance(chat_template, str) and chat_template:
        out["chat_template.jinja"] = chat_template
    return out


def ensure_gguf_tokenizer(
    path: str | os.PathLike[str],
    cache_root: str | os.PathLike[str] | None = None,
) -> Path:
    """Return a directory containing HuggingFace tokenizer files for a GGUF checkpoint.

    Uses sibling ``tokenizer.json`` + ``tokenizer_config.json`` if already present alongside
    the GGUF file; otherwise extracts the embedded GGUF tokenizer once into a deterministic
    cache directory under ``~/.cache/veystrix/gguf-tokenizers/<fingerprint>/``.
    """
    p = Path(path).expanduser()
    local_dir = p if p.is_dir() else p.parent
    if (local_dir / "tokenizer.json").is_file() and (local_dir / "tokenizer_config.json").is_file():
        return local_dir

    shards = primary_gguf_shards(p)
    if not shards:
        raise GgufError(f"no primary GGUF file found at {path}")

    fp = gguf_fingerprint(p)[:20]
    base = Path(
        cache_root
        or os.environ.get("VEYSTRIX_GGUF_TOKENIZER_CACHE")
        or Path("~/.cache/veystrix/gguf-tokenizers")
    ).expanduser()
    out_dir = base / f"{shards[0].stem}-{fp}"
    marker = out_dir / ".complete"
    if marker.is_file() and (out_dir / "tokenizer.json").is_file() and (out_dir / "tokenizer_config.json").is_file():
        return out_dir

    hdr = read_gguf_header(
        shards[0],
        array_keys={
            "tokenizer.ggml.tokens",
            "tokenizer.ggml.merges",
            "tokenizer.ggml.token_type",
        },
    )
    files = _build_hf_tokenizer_files(hdr.metadata)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        tmp = out_dir / f".{name}.{os.getpid()}.tmp"
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, out_dir / name)
    marker.write_text("ok\n", encoding="utf-8")
    return out_dir
