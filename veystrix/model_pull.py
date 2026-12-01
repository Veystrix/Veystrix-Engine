"""``veystrix models pull <model>``: download a supported checkpoint, safely.

* Only known families (``model_identity.IDENTITIES`` with a ``download_repo``) or an explicit
  ``owner/repo`` are accepted; the destination is ``<model root>/<checkpoint directory>``.
* Disk space is checked before anything is fetched (remaining bytes + a safety margin).
* Resumable: files already present and verified are skipped; partial downloads resume
  (huggingface_hub keeps ``.incomplete`` files under ``<dest>/.cache``).
* Integrity: every LFS file is checked against the SHA-256 the Hub publishes, small files by
  size. A file that exists with the WRONG content is never overwritten: the pull stops and
  says which file, so nothing the user already has is destroyed.
* After the download the inspect report and the family's structural check run (headers only).

The network/client and disk probes are injectable so the unit tests never download.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

from veystrix import model_identity
from veystrix.gguf import (
    GgufError,
    _SPLIT_SHARD_RE,
    ensure_gguf_tokenizer,
    is_auxiliary_gguf_name,
    is_gguf_checkpoint,
)

MARGIN_BYTES = 2 * 1024**3
VERIFIED_NAME = ".veystrix-verified.json"

# Curated GGUF repositories mapped to (repo, default_folder, default_quant, family).
GGUF_CURATED: dict[str, tuple[str, str, str, str]] = {
    "inkling2-mini-unbound": (
        "nokeepai/Inkling-2-Mini-Unbound-GGUF",
        "Inkling-2-Mini-Unbound-GGUF",
        "Q4_K_M",
        "inkling2-mini",
    ),
    "inkling2-mini-unbound-gguf": (
        "nokeepai/Inkling-2-Mini-Unbound-GGUF",
        "Inkling-2-Mini-Unbound-GGUF",
        "Q4_K_M",
        "inkling2-mini",
    ),
    "nokeepai/inkling-2-mini-unbound": (
        "nokeepai/Inkling-2-Mini-Unbound-GGUF",
        "Inkling-2-Mini-Unbound-GGUF",
        "Q4_K_M",
        "inkling2-mini",
    ),
    "nokeepai/inkling-2-mini-unbound-gguf": (
        "nokeepai/Inkling-2-Mini-Unbound-GGUF",
        "Inkling-2-Mini-Unbound-GGUF",
        "Q4_K_M",
        "inkling2-mini",
    ),
    "inkling2-mini-uncensored-gguf": (
        "AtomicChat/Inkling-2-Mini-Uncensored-GGUF",
        "Inkling-2-Mini-Uncensored-GGUF",
        "Q4_K",
        "inkling2-mini",
    ),
    "inkling2-mini-uncensored": (
        "AtomicChat/Inkling-2-Mini-Uncensored-GGUF",
        "Inkling-2-Mini-Uncensored-GGUF",
        "Q4_K",
        "inkling2-mini",
    ),
    "atomicchat/inkling-2-mini-uncensored-gguf": (
        "AtomicChat/Inkling-2-Mini-Uncensored-GGUF",
        "Inkling-2-Mini-Uncensored-GGUF",
        "Q4_K",
        "inkling2-mini",
    ),
}

# Companion repositories that host DSpark mtp.safetensors for curated GGUF releases.
GGUF_DSPARK_COMPANION: dict[str, str] = {
    "nokeepai/inkling-2-mini-unbound-gguf": "nokeepai/Inkling-2-Mini-Unbound",
}

_VERSION_TAG_RE = re.compile(r"(?:^|[-_.])v(\d+(?:\.\d+)*)(?=[-_.]|$)", re.IGNORECASE)

_QUANT_ALIASES: dict[str, tuple[str, ...]] = {
    "Q4_K": ("Q4_K_M", "Q4_K_S"),
    "Q5_K": ("Q5_K_M", "Q5_K_S"),
    "Q3_K": ("Q3_K_M", "Q3_K_L", "Q3_K_S"),
    "Q2_K": ("Q2_K_S",),
    "IQ3": ("IQ3_M", "IQ3_S", "IQ3_XS", "IQ3_XXS"),
    "IQ2": ("IQ2_M", "IQ2_S", "IQ2_XS", "IQ2_XXS"),
}

# Ordered longest-first so e.g. Q4_K_M matches before Q4_K, IQ3_XXS before IQ3_S.
_QUANT_LABEL_RE = re.compile(
    r"(?:^|[-_.])("
    r"IQ2_XXS|IQ3_XXS|IQ2_XS|IQ3_XS|IQ4_XS|IQ4_NL|IQ1_S|IQ1_M|IQ2_S|IQ2_M|IQ3_S|IQ3_M|"
    r"Q2_K_S|Q3_K_S|Q3_K_M|Q3_K_L|Q4_K_S|Q4_K_M|Q5_K_S|Q5_K_M|"
    r"Q2_K|Q3_K|Q4_K|Q5_K|Q6_K|Q8_K|"
    r"Q4_0|Q4_1|Q5_0|Q5_1|Q8_0|Q2_0|Q1_0|TQ1_0|TQ2_0|"
    r"MXFP4|NVFP4|BF16|F16|F32"
    r")(?:[-_.]|$)",
    re.IGNORECASE,
)

_PREFERRED_QUANT_ORDER = (
    "Q4_K_M", "Q4_K", "Q4_K_S", "IQ4_XS", "IQ4_NL",
    "Q5_K_M", "Q5_K", "Q5_K_S", "Q6_K", "Q8_0",
    "IQ3_M", "IQ3_S", "Q3_K_M", "Q3_K_L", "IQ2_M",
)

_GGUF_EXTRA_FILES = {
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "added_tokens.json",
}


@dataclass(frozen=True)
class RemoteFile:
    name: str
    size: int
    sha256: str | None          # LFS files only


class PullError(RuntimeError):
    pass


def _split_quant_spec(name: str, explicit_quant: str | None = None) -> tuple[str, str | None]:
    """Split optional ``<target>:<QUANT>`` syntax without mangling paths."""
    raw = name.strip()
    if ":" in raw and not raw.startswith("/"):
        base, suffix = raw.rsplit(":", 1)
        if base and suffix and "/" not in suffix:
            return base.strip(), (explicit_quant or suffix.strip())
    return raw, (explicit_quant.strip() if explicit_quant else None)


def resolve_target(name: str, root: Path, allow_locked: bool = False) -> tuple[str, Path, model_identity.ModelIdentity | None]:
    """(repo, destination, identity) for an unlocked family name, alias or explicit owner/repo."""
    base_name, _quant = _split_quant_spec(name)
    key = base_name.lower()
    if key in GGUF_CURATED:
        repo, folder, _default_q, family = GGUF_CURATED[key]
        ident = model_identity.IDENTITIES.get(family)
        if ident is not None and ident.locked and not allow_locked:
            raise PullError(f"{ident.display_name} ({ident.family}) is locked and unavailable in this build")
        return repo, root / folder, ident
    for identity in model_identity.IDENTITIES.values():
        matched = key in (identity.family, identity.checkpoint_alias, identity.served_id,
                          identity.download_repo.lower())
        if matched and identity.download_repo:
            if identity.locked and not allow_locked:
                raise PullError(f"{identity.display_name} ({identity.family}) is locked and unavailable in this build")
            folder = identity.checkpoint_directory or identity.download_repo.split("/")[-1]
            return identity.download_repo, root / folder, identity
    if "/" in base_name and not base_name.startswith("/") and ".." not in base_name:
        return base_name, root / base_name.split("/")[-1], None
    known = [i.family for i in model_identity.IDENTITIES.values() if i.download_repo and not i.locked]
    known.extend(["inkling2-mini-unbound", "inkling2-mini-uncensored-gguf"])
    raise PullError(f"unknown model {name!r}; use one of: {', '.join(known)}, or an explicit owner/repo")


def _quant_label_from_stem(stem: str) -> str:
    matches = list(_QUANT_LABEL_RE.finditer(stem))
    if matches:
        return matches[-1].group(1).upper()
    return stem


def _version_key_from_stem(stem: str) -> tuple[int, ...]:
    matches = list(_VERSION_TAG_RE.finditer(stem))
    if not matches:
        return ()
    return tuple(int(part) for part in matches[-1].group(1).split("."))


def _select_gguf_files(
    repo: str,
    files: list[RemoteFile],
    requested_quant: str | None,
    default_quant: str | None = None,
) -> tuple[list[RemoteFile], str | None]:
    """If ``files`` is a GGUF repo (has ``.gguf`` and no ``.safetensors``), select one quant set.

    Returns ``(selected_files, selected_quant_label)``; for non-GGUF repos returns ``(files, None)``.
    """
    has_safetensors = any(f.name.lower().endswith(".safetensors") for f in files)
    gguf_files = [f for f in files if f.name.lower().endswith(".gguf")]
    if has_safetensors or not gguf_files:
        return files, None

    # Group primary GGUF files (skipping mmproj / LoRA / imatrix / dspark auxiliary GGUFs).
    groups: dict[str, list[RemoteFile]] = {}
    for remote in gguf_files:
        fname = Path(remote.name).name
        if is_auxiliary_gguf_name(fname):
            continue
        m = _SPLIT_SHARD_RE.match(fname)
        stem = m.group("stem") if m else Path(fname).stem
        # Preserve subdirectory grouping if split shards live inside a subfolder.
        parent = str(Path(remote.name).parent)
        group_key = f"{parent}/{stem}" if parent not in ("", ".") else stem
        groups.setdefault(group_key, []).append(remote)

    if not groups:
        raise PullError(f"{repo} contains only auxiliary GGUF files (mmproj/LoRA) and no primary model weights")

    entries: list[tuple[str, str, tuple[int, ...], list[RemoteFile]]] = []
    for group_key, members in sorted(groups.items()):
        stem = group_key.split("/")[-1]
        label = _quant_label_from_stem(stem)
        ver = _version_key_from_stem(stem)
        entries.append((label, stem, ver, sorted(members, key=lambda r: r.name)))
    # Prefer the highest version tag (e.g. v3.1 > v3 > v2.1 > v2 > unversioned) when quants match.
    entries.sort(key=lambda item: item[2], reverse=True)

    def _match_quant(query: str) -> tuple[str, str, tuple[int, ...], list[RemoteFile]] | None:
        q = query.strip().upper()
        # 1. Exact quant label match (e.g. "Q4_K_M", "Q4_K", "IQ3_S", "IQ2_M")
        for item in entries:
            if item[0].upper() == q:
                return item
        # 2. Exact stem or filename match (e.g. "Inkling-2-Mini-Unbound-v2-Q4_K_M")
        for item in entries:
            if item[1].upper() == q or any(Path(r.name).name.upper() == q for r in item[3]):
                return item
        # 3. Substring match on stem (e.g. "AD-Q4_K" or "v2-Q4_K_M")
        hits = [item for item in entries if q in item[1].upper()]
        if len(hits) == 1:
            return hits[0]
        # 4. Quant family alias fallback (e.g. Q4_K -> Q4_K_M when repo only provides sized variants)
        for alias in _QUANT_ALIASES.get(q, ()):
            for item in entries:
                if item[0].upper() == alias:
                    return item
        return None

    chosen: tuple[str, str, tuple[int, ...], list[RemoteFile]] | None = None
    if requested_quant:
        chosen = _match_quant(requested_quant)
        if chosen is None:
            avail_list: list[str] = []
            for item in entries:
                if item[0] not in avail_list:
                    avail_list.append(item[0])
            raise PullError(f"quant {requested_quant!r} not found in {repo}; available: {', '.join(avail_list)}")
    else:
        if default_quant:
            chosen = _match_quant(default_quant)
        if chosen is None:
            for pref in _PREFERRED_QUANT_ORDER:
                chosen = _match_quant(pref)
                if chosen is not None:
                    break
        if chosen is None:
            chosen = entries[0]

    label, _stem, _ver, selected = chosen
    extras = [f for f in files if Path(f.name).name in _GGUF_EXTRA_FILES and "/" not in f.name]
    return selected + extras, label


class HubClient:
    """Thin wrapper over huggingface_hub (imported lazily)."""

    def list_files(self, repo: str) -> list[RemoteFile]:
        from huggingface_hub import HfApi
        info = HfApi().model_info(repo, files_metadata=True)
        files = []
        for sibling in info.siblings or []:
            lfs = getattr(sibling, "lfs", None)
            sha = getattr(lfs, "sha256", None) if lfs is not None else None
            if sha is None and isinstance(lfs, dict):
                sha = lfs.get("sha256")
            files.append(RemoteFile(sibling.rfilename, int(sibling.size or 0), sha))
        return files

    def download(self, repo: str, filename: str, dest: Path) -> Path:
        from huggingface_hub import hf_hub_download
        return Path(hf_hub_download(repo, filename, local_dir=str(dest)))


def sha256_file(path: Path, chunk: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_verified(dest: Path) -> dict:
    try:
        data = json.loads((dest / VERIFIED_NAME).read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _verified(dest: Path, record: dict, remote: RemoteFile, hasher) -> bool | None:
    """True verified, False present-but-wrong, None absent."""
    path = dest / remote.name
    if not path.is_file():
        return None
    stat = path.stat()
    if stat.st_size != remote.size and remote.size:
        return False
    if remote.sha256 is None:
        return True
    cached = record.get(remote.name)
    if isinstance(cached, dict) and cached.get("size") == stat.st_size and \
            cached.get("mtime") == int(stat.st_mtime) and cached.get("sha256") == remote.sha256:
        return True
    ok = hasher(path) == remote.sha256
    if ok:
        record[remote.name] = {"size": stat.st_size, "mtime": int(stat.st_mtime), "sha256": remote.sha256}
    return ok


def pull(name: str, root: Path, *, quant: str | None = None, client=None, free_bytes=None, hasher=None, echo=None,
         dry_run: bool = False, inspect_after: bool = True) -> dict:
    echo = echo or (lambda _m: None)
    client = client or HubClient()
    hasher = hasher or sha256_file
    base_name, requested_quant = _split_quant_spec(name, quant)
    default_quant = GGUF_CURATED.get(base_name.lower(), (None, None, None, None))[2]
    repo, dest, identity = resolve_target(base_name, Path(root).expanduser())
    all_files = [f for f in client.list_files(repo) if not f.name.startswith(".")]
    if not all_files:
        raise PullError(f"{repo} lists no files")
    files, selected_quant = _select_gguf_files(repo, all_files, requested_quant, default_quant)
    if selected_quant:
        # Keep each GGUF quant in its own model folder under ~/models so multiple quants coexist cleanly.
        suffix = f"-{selected_quant}"
        if not dest.name.upper().endswith(suffix.upper()):
            dest = dest.parent / f"{dest.name}{suffix}"
    dest.mkdir(parents=True, exist_ok=True)
    record = _load_verified(dest)
    todo, done, wrong = [], [], []
    for remote in files:
        state = _verified(dest, record, remote, hasher)
        (done if state else wrong if state is False else todo).append(remote)
    if wrong:
        raise PullError("these files already exist in " + str(dest) + " with different content and were "
                        "left untouched: " + ", ".join(f.name for f in wrong)
                        + ". Move them aside yourself if you want a fresh download.")
    need = sum(f.size for f in todo)
    free = free_bytes(dest) if free_bytes else shutil.disk_usage(dest).free
    report = {"repo": repo, "destination": str(dest), "files": len(files), "already_verified": len(done),
              "to_download": len(todo), "bytes_to_download": need, "free_bytes": free}
    if selected_quant:
        report["quant"] = selected_quant
    if todo and need + MARGIN_BYTES > free:
        raise PullError(f"not enough disk space: {need / 1024**3:.1f} GiB to download + "
                        f"{MARGIN_BYTES / 1024**3:.0f} GiB margin, {free / 1024**3:.1f} GiB free on {dest}")
    if dry_run:
        report["dry_run"] = True
        return report
    started = time.monotonic()
    # Small files first (config, tokenizer) so an interrupted pull is still inspectable.
    for remote in sorted(todo, key=lambda f: f.size):
        echo(f"downloading {remote.name} ({remote.size / 1024**2:,.0f} MiB)")
        client.download(repo, remote.name, dest)
        state = _verified(dest, record, remote, hasher)
        if not state:
            raise PullError(f"integrity check failed for {remote.name} (size or SHA-256 differs); "
                            "run the pull again to resume")
    (dest / VERIFIED_NAME).write_text(json.dumps(record, indent=1, sort_keys=True))
    companion_repo = GGUF_DSPARK_COMPANION.get(repo.lower()) if selected_quant else None
    if companion_repo and not (dest / "mtp.safetensors").is_file():
        try:
            comp_files = client.list_files(companion_repo)
            mtp = next((f for f in comp_files if Path(f.name).name == "mtp.safetensors"), None)
            if mtp is not None:
                mtp_state = _verified(dest, record, mtp, hasher)
                free_now = free_bytes(dest) if free_bytes else shutil.disk_usage(dest).free
                if mtp_state is None and mtp.size + MARGIN_BYTES <= free_now:
                    echo(f"downloading companion DSpark {mtp.name} from {companion_repo} ({mtp.size / 1024**2:,.0f} MiB)")
                    client.download(companion_repo, mtp.name, dest)
                    if _verified(dest, record, mtp, hasher):
                        (dest / VERIFIED_NAME).write_text(json.dumps(record, indent=1, sort_keys=True))
                        report["dspark_companion"] = companion_repo
        except Exception as exc:
            echo(f"note: optional DSpark companion {companion_repo} skipped: {exc}")
    report["seconds"] = round(time.monotonic() - started, 1)
    report["verified"] = True
    if is_gguf_checkpoint(dest):
        try:
            tok_dir = ensure_gguf_tokenizer(dest)
            report["tokenizer_cache"] = str(tok_dir)
        except GgufError as exc:
            echo(f"note: could not pre-extract embedded GGUF tokenizer: {exc}")
    if inspect_after:
        from veystrix import model_inspect
        report["inspect"] = model_inspect.render(model_inspect.inspect(dest))
        if identity is not None and identity.family == "inkling2-mini":
            from veystrix.checkpoints import inkling2_mini_problems
            report["problems"] = inkling2_mini_problems(dest)
    return report
