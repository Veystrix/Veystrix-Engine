"""End-to-end tests for GGUF checkpoint support (inkling2_loop & AtomicChat/Inkling-2-Mini-Uncensored-GGUF)."""
from __future__ import annotations

import hashlib
import json
import os
import struct
import tempfile
import unittest
from pathlib import Path

from veystrix import (
    checkpoints,
    context_budget,
    gguf,
    kv_policy,
    model_identity,
    model_inspect,
    model_memory,
    model_pull,
    model_registry,
    recipe,
)
from veystrix.backends import cpp_generic
from veystrix.tool import swap


# --------------------------------------------------------------------------- #
# Minimal GGUF v3 binary writer for tests                                     #
# --------------------------------------------------------------------------- #

_GGUF_T_UINT32 = 4
_GGUF_T_INT32 = 5
_GGUF_T_FLOAT32 = 6
_GGUF_T_BOOL = 7
_GGUF_T_STRING = 8
_GGUF_T_ARRAY = 9


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_kv(key: str, vtype: int, val) -> bytes:
    out = bytearray(_pack_str(key))
    out += struct.pack("<I", vtype)
    if vtype == _GGUF_T_UINT32:
        out += struct.pack("<I", int(val))
    elif vtype == _GGUF_T_INT32:
        out += struct.pack("<i", int(val))
    elif vtype == _GGUF_T_FLOAT32:
        out += struct.pack("<f", float(val))
    elif vtype == _GGUF_T_BOOL:
        out += struct.pack("<?", bool(val))
    elif vtype == _GGUF_T_STRING:
        out += _pack_str(str(val))
    elif vtype == _GGUF_T_ARRAY:
        elem_type, items = val
        out += struct.pack("<IQ", elem_type, len(items))
        for item in items:
            if elem_type == _GGUF_T_UINT32:
                out += struct.pack("<I", int(item))
            elif elem_type == _GGUF_T_INT32:
                out += struct.pack("<i", int(item))
            elif elem_type == _GGUF_T_BOOL:
                out += struct.pack("<?", bool(item))
            elif elem_type == _GGUF_T_STRING:
                out += _pack_str(str(item))
            else:
                raise AssertionError(f"unhandled array elem type {elem_type}")
    else:
        raise AssertionError(f"unhandled kv type {vtype}")
    return bytes(out)


def _write_gguf(path: Path, kvs: list[tuple[str, int, object]], tensors: list[tuple[str, tuple[int, ...], int]]) -> None:
    """Write a valid GGUF v3 file with zero-filled tensor payloads."""
    out = bytearray(b"GGUF")
    out += struct.pack("<IQQ", 3, len(tensors), len(kvs))
    for k, vt, v in kvs:
        out += _pack_kv(k, vt, v)

    align = 32
    rel_offset = 0
    tensor_blobs: list[int] = []
    for name, ne, ggml_type in tensors:
        nbytes = gguf.ggml_tensor_nbytes(ggml_type, ne)
        out += _pack_str(name)
        out += struct.pack("<I", len(ne))
        for d in ne:
            out += struct.pack("<Q", int(d))
        out += struct.pack("<IQ", ggml_type, rel_offset)
        tensor_blobs.append(nbytes)
        rel_offset = ((rel_offset + nbytes + align - 1) // align) * align

    # Pad header to alignment
    pad = (align - (len(out) % align)) % align
    out += b"\x00" * pad
    # Append zero payload (aligned per tensor)
    payload_start = len(out)
    out += b"\x00" * rel_offset
    assert len(out) == payload_start + rel_offset
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(out))


def _inkling2_kvs(
    *,
    num_layers: int = 24,
    file_type: int = 15,
    include_tokenizer: bool = True,
) -> list[tuple[str, int, object]]:
    sw_pattern = [(i + 1) % 6 != 0 for i in range(num_layers)]
    kvs: list[tuple[str, int, object]] = [
        ("general.architecture", _GGUF_T_STRING, "inkling2_loop"),
        ("general.name", _GGUF_T_STRING, "Inkling-2-Mini-Uncensored"),
        ("general.file_type", _GGUF_T_UINT32, file_type),
        ("inkling2_loop.block_count", _GGUF_T_UINT32, num_layers),
        ("inkling2_loop.context_length", _GGUF_T_UINT32, 1048576),
        ("inkling2_loop.embedding_length", _GGUF_T_UINT32, 2304),
        ("inkling2_loop.feed_forward_length", _GGUF_T_UINT32, 1152),
        ("inkling2_loop.expert_feed_forward_length", _GGUF_T_UINT32, 1152),
        ("inkling2_loop.expert_count", _GGUF_T_UINT32, 128),
        ("inkling2_loop.expert_used_count", _GGUF_T_UINT32, 8),
        ("inkling2_loop.attention.head_count", _GGUF_T_ARRAY, (_GGUF_T_UINT32, [24] * num_layers)),
        ("inkling2_loop.attention.head_count_kv", _GGUF_T_ARRAY, (_GGUF_T_UINT32, [8] * num_layers)),
        ("inkling2_loop.attention.key_length", _GGUF_T_UINT32, 128),
        ("inkling2_loop.attention.value_length", _GGUF_T_UINT32, 128),
        ("inkling2_loop.attention.layer_norm_rms_epsilon", _GGUF_T_FLOAT32, 1e-6),
        ("inkling2_loop.attention.sliding_window", _GGUF_T_UINT32, 1024),
        ("inkling2_loop.attention.sliding_window_pattern", _GGUF_T_ARRAY, (_GGUF_T_BOOL, sw_pattern)),
        ("inkling2_loop.loop.count", _GGUF_T_UINT32, 3),
        ("inkling2_loop.loop.start", _GGUF_T_UINT32, 6),
        ("inkling2_loop.loop.end", _GGUF_T_UINT32, 18),
        ("inkling2_loop.loop.gate_rank", _GGUF_T_UINT32, 64),
        ("inkling2_loop.vocab_size", _GGUF_T_UINT32, 201024),
        ("inkling2_loop.vocab_size_unpadded", _GGUF_T_UINT32, 200058),
        ("inkling2_loop.shortconv.l_cache", _GGUF_T_UINT32, 4),
        ("inkling2_loop.expert_weights_scale", _GGUF_T_FLOAT32, 8.0),
        ("inkling2_loop.activation.situ_beta", _GGUF_T_FLOAT32, 4.0),
        ("inkling2_loop.activation.situ_linear_beta", _GGUF_T_FLOAT32, 25.0),
        ("inkling2_loop.attn_res.block_size", _GGUF_T_UINT32, 6),
        ("inkling2_loop.final_logit_softcapping", _GGUF_T_FLOAT32, 30.0),
        ("inkling2_loop.attention.relative_length", _GGUF_T_UINT32, 16),
        ("inkling2_loop.attention.relative_extent", _GGUF_T_UINT32, 1024),
        ("inkling2_loop.attention.qk_clip", _GGUF_T_FLOAT32, 22.6274166),
        ("inkling2_loop.attention.relative_clip", _GGUF_T_FLOAT32, 8.0),
        ("inkling2_loop.attention.log_scale_floor", _GGUF_T_UINT32, 8192),
        ("inkling2_loop.attention.log_scale_alpha", _GGUF_T_FLOAT32, 0.1),
    ]
    if include_tokenizer:
        tokens = ["a", "b", "ab", "<|endoftext|>", "<|im_end|>", "<|pad|>"]
        token_types = [1, 1, 1, 3, 3, 3]
        merges = ["a b"]
        kvs.extend([
            ("tokenizer.ggml.model", _GGUF_T_STRING, "gpt2"),
            ("tokenizer.ggml.pre", _GGUF_T_STRING, "inkling2"),
            ("tokenizer.ggml.tokens", _GGUF_T_ARRAY, (_GGUF_T_STRING, tokens)),
            ("tokenizer.ggml.token_type", _GGUF_T_ARRAY, (_GGUF_T_INT32, token_types)),
            ("tokenizer.ggml.merges", _GGUF_T_ARRAY, (_GGUF_T_STRING, merges)),
            ("tokenizer.ggml.eos_token_id", _GGUF_T_UINT32, 4),
            ("tokenizer.ggml.eot_token_id", _GGUF_T_UINT32, 4),
            ("tokenizer.ggml.padding_token_id", _GGUF_T_UINT32, 5),
            ("tokenizer.ggml.add_bos_token", _GGUF_T_BOOL, False),
            ("tokenizer.ggml.add_eos_token", _GGUF_T_BOOL, False),
            ("tokenizer.chat_template", _GGUF_T_STRING, "{% for m in messages %}{{ m.content }}{% endfor %}"),
        ])
    return kvs


def _inkling2_tiny_tensors(*, expert_type: int = 12) -> list[tuple[str, tuple[int, ...], int]]:
    """Small valid-shaped tensors (tiny dims to keep synthetic files <100 KB)."""
    # Note: ne[] is GGML column-major (ne[0] innermost, must be multiple of block size 256 for Q4_K/IQ3_S).
    return [
        ("token_embd.weight", (256, 32), 6),        # Q5_0
        ("token_embd_norm.weight", (256,), 0),      # F32
        ("output_norm.weight", (256,), 0),          # F32
        ("output.weight", (256, 32), 8),            # Q8_0
        ("blk.0.attn_q.weight", (256, 64), 8),      # Q8_0
        ("blk.0.ffn_gate_inp.weight", (256, 4), 0), # F32 router (dense, not routed)
        ("blk.0.ffn_gate_up_exps.weight", (256, 32, 4), expert_type),  # 4 experts
        ("blk.0.ffn_down_exps.weight", (256, 16, 4), expert_type),     # 4 experts
        ("blk.1.ffn_gate_up_exps.weight", (256, 32, 4), expert_type),
        ("blk.1.ffn_down_exps.weight", (256, 16, 4), expert_type),
    ]


class TestGgufEndToEnd(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _make_single_gguf_dir(self, name: str = "Inkling-2-Mini-Uncensored-GGUF-Q4_K", *,
                              expert_type: int = 12, file_type: int = 15,
                              include_tokenizer: bool = True) -> Path:
        ckpt = self.root / name
        ckpt.mkdir(parents=True, exist_ok=True)
        _write_gguf(
            ckpt / "Inkling-2-Mini-Uncensored-AD-Q4_K.gguf",
            _inkling2_kvs(file_type=file_type, include_tokenizer=include_tokenizer),
            _inkling2_tiny_tensors(expert_type=expert_type),
        )
        # Drop auxiliary GGUFs next to primary to ensure they are ignored everywhere.
        (ckpt / "mmproj-Inkling-2-Mini-Uncensored-BF16.gguf").write_bytes(b"NOT_USED")
        (ckpt / "Inkling-2-Mini-Uncensored-LoRA.gguf").write_bytes(b"NOT_USED")
        return ckpt

    def test_header_config_and_tokenizer_extraction(self) -> None:
        ckpt = self._make_single_gguf_dir()
        self.assertTrue(gguf.is_gguf_checkpoint(ckpt))
        shards = gguf.primary_gguf_shards(ckpt)
        self.assertEqual(len(shards), 1)
        self.assertEqual(shards[0].name, "Inkling-2-Mini-Uncensored-AD-Q4_K.gguf")
        self.assertEqual(gguf.gguf_architecture(ckpt), "inkling2_loop")

        cfg = gguf.read_gguf_config(ckpt)
        self.assertEqual(cfg["model_type"], "inkling2_loop")
        self.assertEqual(cfg["source_format"], "gguf")
        self.assertEqual(cfg["hidden_size"], 2304)
        self.assertEqual(cfg["num_hidden_layers"], 24)
        self.assertEqual(cfg["num_attention_heads"], 24)
        self.assertEqual(cfg["num_key_value_heads"], 8)
        self.assertEqual(cfg["max_position_embeddings"], 1048576)
        self.assertEqual(cfg["n_routed_experts"], 128)
        self.assertEqual(cfg["num_experts_per_tok"], 8)
        self.assertEqual(cfg["loop_config"], {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64})
        self.assertEqual(cfg["local_layer_ids"], [i for i in range(24) if (i + 1) % 6 != 0])
        self.assertEqual(cfg["eos_token_id"], 4)
        self.assertEqual(cfg["quantization"]["format"], "gguf")
        self.assertEqual(cfg["quantization"]["file_type"], "Q4_K_M")
        self.assertIn("Q4_K", cfg["quantization"]["types"])

        tok_cache = self.root / "tok-cache"
        tok_dir = gguf.ensure_gguf_tokenizer(ckpt, cache_root=tok_cache)
        self.assertTrue((tok_dir / "tokenizer.json").is_file())
        self.assertTrue((tok_dir / "tokenizer_config.json").is_file())
        self.assertTrue((tok_dir / "chat_template.jinja").is_file())
        self.assertTrue((tok_dir / "special_tokens_map.json").is_file())
        tok_json = json.loads((tok_dir / "tokenizer.json").read_text())
        self.assertEqual(tok_json["version"], "1.0")
        self.assertEqual(tok_json["model"]["type"], "BPE")
        self.assertTrue(tok_json["model"]["ignore_merges"])
        self.assertEqual(tok_json["model"]["merges"], ["a b"])
        self.assertEqual(tok_json["pre_tokenizer"]["type"], "Sequence")
        self.assertEqual(len(tok_json["added_tokens"]), 3)
        # Second call returns cached dir cleanly
        self.assertEqual(gguf.ensure_gguf_tokenizer(ckpt, cache_root=tok_cache), tok_dir)

    def test_recipe_memory_kv_inspect_and_registry(self) -> None:
        ckpt = self._make_single_gguf_dir()
        rec = recipe.emit_recipe(ckpt)
        self.assertEqual(rec["format"], recipe.FORMAT)
        self.assertEqual(rec["model_type"], "inkling2_loop")
        self.assertEqual(rec["source"]["format"], "gguf")
        self.assertEqual(rec["quant"]["default"]["mode"], "gguf")
        self.assertEqual(rec["blocks"]["moe"]["w13_layout"], "split")
        self.assertEqual(rec["embed"], "model.embed")
        self.assertEqual(rec["head"], "model.lm_head")

        rec_path = recipe.ensure_recipe(ckpt, cache_root=self.root / "recipes")
        self.assertTrue(rec_path.is_file())

        mem = model_memory.probe_checkpoint(ckpt)
        self.assertIsNotNone(mem)
        assert mem is not None
        self.assertEqual(mem.moe_layers, 2)
        self.assertEqual(mem.experts_per_layer, 4)
        self.assertGreater(mem.routed_expert_bytes, 0)
        self.assertGreater(mem.resident_dense_bytes, 0)
        self.assertEqual(mem.total_weight_bytes, mem.total_bytes - mem.ignored_bytes)

        # Exercise kv_policy on 16 GiB, 24 GiB, and 64 GiB (checks total_weight_bytes path).
        for gib in (16, 24, 64):
            plan = kv_policy.plan_for_checkpoint(ckpt, rec, 32768, ram=gib * (1 << 30))
            self.assertIn(plan.mode, kv_policy.MODES)

        self.assertEqual(checkpoints.inkling2_mini_problems(ckpt), [])
        self.assertTrue(checkpoints.inkling2_mini_compatible(ckpt))
        self.assertIsNotNone(checkpoints.tokenizer_fingerprint(ckpt))

        # Discovery via checkpoints & model_registry
        installed = checkpoints.installed_for_family("inkling2-mini", root=self.root)
        self.assertEqual(installed, [ckpt])
        models = model_registry.discover(root=self.root)
        self.assertEqual(len(models), 1)
        self.assertEqual(models[0].family, "inkling2-mini")
        self.assertEqual(models[0].architecture, "inkling2_loop")
        self.assertEqual(models[0].native_context, 1048576)
        self.assertEqual(models[0].quantization["format"], "gguf")

        # Inspection & rendering
        insp = model_inspect.inspect(ckpt)
        self.assertEqual(insp.known_family, "inkling2-mini")
        self.assertIn("gguf-quant", insp.needs)
        self.assertEqual(insp.generic["recipe"], "ok")
        rendered = model_inspect.render(insp)
        self.assertIn("inkling2-mini", rendered)
        self.assertIn("gguf-quant", rendered)

        # Context budget & cpp_generic profile
        self.assertEqual(context_budget.native_context_window(ckpt), 1048576)
        profile, _kvp, _rp = cpp_generic.generic_profile(str(ckpt), "inkling2-mini", environ={})
        self.assertEqual(profile["engine"], "generic")
        self.assertEqual(profile["model"], "inkling2-mini")
        self.assertEqual(cpp_generic._stop_tokens(object(), str(ckpt)), {4})

    def test_single_gguf_file_and_split_shards(self) -> None:
        # 1. Single top-level .gguf file directly inside model root
        single = self.root / "my-inkling2-iq3_s.gguf"
        _write_gguf(single, _inkling2_kvs(file_type=26), _inkling2_tiny_tensors(expert_type=21))
        self.assertTrue(gguf.is_gguf_checkpoint(single))
        self.assertEqual(checkpoints.inkling2_mini_problems(single), [])
        self.assertEqual(checkpoints.installed_for_family("inkling2-mini", root=self.root), [single])
        fam, resolved = swap.resolve_model_and_checkpoint("inkling2-mini", checkpoint=str(single))
        self.assertEqual(fam, "inkling2-mini")
        self.assertEqual(Path(resolved), single.resolve())

        # 2. Split GGUF shards in a subfolder
        split_dir = self.root / "Inkling-Split"
        split_dir.mkdir()
        tensors = _inkling2_tiny_tensors(expert_type=12)
        _write_gguf(split_dir / "model-Q4_K-00001-of-00002.gguf", _inkling2_kvs(), tensors[:5])
        # Missing shard 2 must be reported!
        self.assertEqual(gguf.missing_gguf_shards(split_dir), ["model-Q4_K-00002-of-00002.gguf"])
        self.assertIn("model-Q4_K-00002-of-00002.gguf", checkpoints.inkling2_mini_problems(split_dir))
        # Add shard 2 -> valid!
        _write_gguf(split_dir / "model-Q4_K-00002-of-00002.gguf", [], tensors[5:])
        self.assertEqual(gguf.missing_gguf_shards(split_dir), [])
        self.assertEqual(len(gguf.primary_gguf_shards(split_dir)), 2)
        self.assertEqual(checkpoints.inkling2_mini_problems(split_dir), [])

    def test_unsupported_ggml_type_and_q2_0_support(self) -> None:
        # Q2_0 (type 42) is supported (used in Inkling-2-Mini-Uncensored-AD-IQ2_M.gguf)
        q2_dir = self._make_single_gguf_dir("Inkling-Q2_0", expert_type=42, file_type=29)
        self.assertEqual(checkpoints.inkling2_mini_problems(q2_dir), [])

        # IQ1_S (type 19) is NOT supported and must be flagged cleanly
        bad_dir = self._make_single_gguf_dir("Inkling-IQ1_S", expert_type=19, file_type=24)
        problems = checkpoints.inkling2_mini_problems(bad_dir)
        self.assertTrue(any("IQ1_S" in p for p in problems), problems)

    def test_pull_atomicchat_gguf_selection(self) -> None:
        # Pre-generate synthetic GGUF payloads to serve from a mock HubClient
        payloads: dict[str, bytes] = {}
        for fname, etype, ftype in (
            ("Inkling-2-Mini-Uncensored-AD-Q4_K.gguf", 12, 15),
            ("Inkling-2-Mini-Uncensored-AD-IQ3_S.gguf", 21, 26),
            ("Inkling-2-Mini-Uncensored-AD-IQ2_M.gguf", 42, 29),
        ):
            tmpf = self.root / f"_src_{fname}"
            _write_gguf(tmpf, _inkling2_kvs(file_type=ftype), _inkling2_tiny_tensors(expert_type=etype))
            payloads[fname] = tmpf.read_bytes()

        remote_files = [
            model_pull.RemoteFile("README.md", 100, None),
            model_pull.RemoteFile("Inkling-2-Mini-Uncensored-LoRA.gguf", 500, None),
            model_pull.RemoteFile("mmproj-Inkling-2-Mini-Uncensored-F16.gguf", 600, None),
            model_pull.RemoteFile("mmproj-Inkling-2-Mini-Uncensored-BF16.gguf", 600, None),
        ]
        for fname, blob in payloads.items():
            remote_files.append(
                model_pull.RemoteFile(fname, len(blob), hashlib.sha256(blob).hexdigest())
            )

        downloaded: list[str] = []

        class MockHub:
            def list_files(self, repo: str):
                assert repo == "AtomicChat/Inkling-2-Mini-Uncensored-GGUF"
                return list(remote_files)

            def download(self, repo: str, filename: str, dest: Path) -> Path:
                downloaded.append(filename)
                out = dest / filename
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(payloads[filename])
                return out

        models_root = self.root / "models"
        tok_cache = self.root / "pull-tok-cache"
        old_env = os.environ.get("VEYSTRIX_GGUF_TOKENIZER_CACHE")
        os.environ["VEYSTRIX_GGUF_TOKENIZER_CACHE"] = str(tok_cache)
        try:
            # 1. Default curated alias pulls Q4_K only (skips mmproj, LoRA, IQ3_S, IQ2_M)
            report = model_pull.pull(
                "inkling2-mini-uncensored-gguf",
                models_root,
                client=MockHub(),
                free_bytes=lambda _p: 500 * (1 << 30),
            )
            self.assertEqual(report["quant"], "Q4_K")
            self.assertEqual(downloaded, ["Inkling-2-Mini-Uncensored-AD-Q4_K.gguf"])
            self.assertEqual(report["problems"], [])
            self.assertTrue(Path(report["destination"]).name.endswith("-Q4_K"))
            self.assertIn("tokenizer_cache", report)

            # 2. Explicit repo:QUANT syntax pulls IQ2_M into separate folder
            downloaded.clear()
            report2 = model_pull.pull(
                "AtomicChat/Inkling-2-Mini-Uncensored-GGUF:IQ2_M",
                models_root,
                client=MockHub(),
                free_bytes=lambda _p: 500 * (1 << 30),
            )
            self.assertEqual(report2["quant"], "IQ2_M")
            self.assertEqual(downloaded, ["Inkling-2-Mini-Uncensored-AD-IQ2_M.gguf"])
            self.assertTrue(Path(report2["destination"]).name.endswith("-IQ2_M"))

            # 3. Explicit --quant IQ3_S pulls IQ3_S
            downloaded.clear()
            report3 = model_pull.pull(
                "inkling2-mini-uncensored",
                models_root,
                quant="IQ3_S",
                client=MockHub(),
                free_bytes=lambda _p: 500 * (1 << 30),
            )
            self.assertEqual(report3["quant"], "IQ3_S")
            self.assertEqual(downloaded, ["Inkling-2-Mini-Uncensored-AD-IQ3_S.gguf"])

            # 4. All three quants coexist and are discoverable in model_registry!
            discovered = model_registry.discover(root=models_root)
            self.assertEqual(len(discovered), 3)

            # 5. Unknown quant raises PullError listing available quants
            with self.assertRaises(model_pull.PullError) as ctx:
                model_pull.pull(
                    "inkling2-mini-uncensored-gguf",
                    models_root,
                    quant="Q9_K",
                    client=MockHub(),
                    free_bytes=lambda _p: 500 * (1 << 30),
                )
            msg = str(ctx.exception)
            self.assertIn("Q4_K", msg)
            self.assertIn("IQ3_S", msg)
            self.assertIn("IQ2_M", msg)
        finally:
            if old_env is None:
                os.environ.pop("VEYSTRIX_GGUF_TOKENIZER_CACHE", None)
            else:
                os.environ["VEYSTRIX_GGUF_TOKENIZER_CACHE"] = old_env

    def test_dspark_sidecar_discovery_and_recipe(self) -> None:
        ckpt = self._make_single_gguf_dir("Inkling-DSpark-GGUF")
        # 1. Without any sidecar, mtp.present is False.
        self.assertIsNone(gguf.find_dspark_sidecar(ckpt, model_root=self.root, environ={}))
        rec_no_ds = recipe.emit_recipe(ckpt)
        self.assertFalse(rec_no_ds["mtp"]["present"])
        key_no_ds = recipe.recipe_cache_path(ckpt, cache_root=self.root / "recipes")

        # 2. Sibling MLX Inkling 2 dir with mtp.safetensors is auto-reused.
        mlx_sib = self.root / "Inkling-2-Mini-oQ4e-mtp"
        mlx_sib.mkdir()
        (mlx_sib / "config.json").write_text(json.dumps({
            "model_type": "inkling2_loop",
            "mtp_config": {"target_layer_ids": [5, 23, 41, 48], "num_hidden_layers": 3},
        }))
        sib_mtp = mlx_sib / "mtp.safetensors"
        sib_mtp.write_bytes(b"DSPARK_SIDECAR")

        found_sib = gguf.find_dspark_sidecar(ckpt, model_root=self.root, environ={})
        self.assertEqual(found_sib, sib_mtp.resolve())
        rec_sib = recipe.emit_recipe(ckpt)
        self.assertTrue(rec_sib["mtp"]["present"])
        self.assertEqual(rec_sib["mtp"]["weights_path"], str(sib_mtp.resolve()))
        self.assertEqual(rec_sib["mtp"]["target_layer_ids"], [5, 23, 41, 48])
        key_sib = recipe.recipe_cache_path(ckpt, cache_root=self.root / "recipes")
        self.assertNotEqual(key_no_ds, key_sib)

        # 3. Direct mtp.safetensors inside GGUF dir takes precedence over sibling,
        #    and does NOT break is_gguf_checkpoint (even if a config.json is present).
        local_mtp = ckpt / "mtp.safetensors"
        local_mtp.write_bytes(b"LOCAL_DSPARK")
        (ckpt / "config.json").write_text(json.dumps({"model_type": "inkling2_loop"}))
        self.assertTrue(gguf.is_gguf_checkpoint(ckpt))
        self.assertEqual(gguf.find_dspark_sidecar(ckpt, model_root=self.root, environ={}), local_mtp.resolve())

        # 4. VEYSTRIX_INKLING_DSPARK_PATH env var overrides everything.
        env_mtp = self.root / "custom-mtp.safetensors"
        env_mtp.write_bytes(b"ENV_DSPARK")
        self.assertEqual(
            gguf.find_dspark_sidecar(ckpt, model_root=self.root, environ={"VEYSTRIX_INKLING_DSPARK_PATH": str(env_mtp)}),
            env_mtp.resolve(),
        )

    def test_dspark_cli_supervisor_profile_and_tui(self) -> None:
        import io
        from contextlib import redirect_stdout
        from veystrix.tool import cli, config as cfg_mod, renderer, supervisor, tui

        ckpt = self._make_single_gguf_dir("Inkling-DSpark-Toggle")
        # 1. Config schema accepts auto/on/off and rejects invalid values.
        home = self.root / "home"
        conf = cfg_mod.Config(home)
        self.assertEqual(conf.get("dspark"), "auto")
        conf.set("dspark", "off")
        self.assertEqual(cfg_mod.Config(home).get("dspark"), "off")
        conf.set("dspark", "on")
        self.assertEqual(cfg_mod.Config(home).get("dspark"), "on")
        with self.assertRaises(ValueError):
            conf.set("dspark", "maybe")

        # 2. generic_profile honors VEYSTRIX_INKLING_DSPARK.
        p_off, _, _ = cpp_generic.generic_profile(str(ckpt), "inkling2-mini", environ={"VEYSTRIX_INKLING_DSPARK": "0"})
        self.assertIs(p_off.get("dspark"), False)
        p_on, _, _ = cpp_generic.generic_profile(str(ckpt), "inkling2-mini", environ={"VEYSTRIX_INKLING_DSPARK": "on"})
        self.assertIs(p_on.get("dspark"), True)
        p_auto, _, _ = cpp_generic.generic_profile(str(ckpt), "inkling2-mini", environ={})
        self.assertNotIn("dspark", p_auto)

        # 3. supervisor.engine_env_for forwards DSpark env vars for cpp engine.
        env = supervisor.engine_env_for("cpp", {
            "VEYSTRIX_INKLING_DSPARK": "0",
            "VEYSTRIX_INKLING_DSPARK_PATH": "/tmp/mtp.safetensors",
        })
        self.assertEqual(env["VEYSTRIX_INKLING_DSPARK"], "0")
        self.assertEqual(env["VEYSTRIX_INKLING_DSPARK_PATH"], "/tmp/mtp.safetensors")

        # 4. CLI `veystrix dspark off` and `veystrix start --no-dspark` / `--dspark on`.
        old_home = os.environ.get("VEYSTRIX_HOME")
        os.environ["VEYSTRIX_HOME"] = str(home)
        try:
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.dispatch_tool(["dspark", "off", "--json"])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["dspark"], "off")
            self.assertEqual(cfg_mod.Config(home).get("dspark"), "off")

            start_parser = cli._parser("start")
            parsed_no = start_parser.parse_args(["--no-dspark"])
            self.assertTrue(parsed_no.no_dspark)
            parsed_on = start_parser.parse_args(["--dspark", "on"])
            self.assertEqual(parsed_on.dspark, "on")

            # 5. Offline TUI slash command `/dspark` saves config cleanly.
            lines = tui.slash("/dspark on", home=home, port=8080)
            self.assertTrue(any("DSpark saved: on" in ln for ln in lines), lines)
            self.assertEqual(cfg_mod.Config(home).get("dspark"), "on")

            # 6. TUI D6 picker overlay renders and selects DSpark mode cleanly.
            state = renderer.UIState(cols=100, rows=30)
            state.overlay = "dspark"
            state.picker = [
                {"key": "auto", "label": "auto", "desc": tui.DSPARK_DESCRIPTIONS["auto"], "active": False},
                {"key": "on", "label": "on", "desc": tui.DSPARK_DESCRIPTIONS["on"], "active": True},
                {"key": "off", "label": "off", "desc": tui.DSPARK_DESCRIPTIONS["off"], "active": False},
            ]
            frame = renderer.compose_frame(state, renderer.Theme.detect(tty=False))
            joined = "\n".join(frame)
            self.assertIn("DSpark speculative drafter", joined)
            self.assertIn("auto", joined)
            self.assertIn("off", joined)
        finally:
            if old_home is None:
                os.environ.pop("VEYSTRIX_HOME", None)
            else:
                os.environ["VEYSTRIX_HOME"] = old_home


if __name__ == "__main__":
    unittest.main()
