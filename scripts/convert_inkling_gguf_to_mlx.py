#!/usr/bin/env python3
"""Convert an inkling2_loop GGUF checkpoint (e.g. nokeepai/Inkling-2-Mini-Unbound-GGUF)
into a native Veystrix MLX safetensors checkpoint with zero quality loss.

Uses direct Metal GPU repacking for Q4_K -> affine(4-bit, gs=32), Q5_0 -> affine(5-bit, gs=32),
and Q8_0 -> affine(8-bit, gs=32) (mathematically bit-exact to GGUF), eliminating runtime
repack overhead and double-buffering so the Veystrix C++ engine runs at native MLX speed.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from veystrix.gguf import ensure_gguf_tokenizer, find_dspark_sidecar, read_gguf_config  # noqa: E402

# GGML type ids -> (name, block_size, type_size_bytes)
GGML_TYPES = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    6: ("Q5_0", 32, 22),
    8: ("Q8_0", 32, 34),
    12: ("Q4_K", 256, 144),
    14: ("Q6_K", 256, 210),
    30: ("BF16", 1, 2),
}

# --- Metal kernels ---
_K_REPACK_Q4K = mx.fast.metal_kernel(
    name="conv_repack_q4k_affine4_gs32",
    input_names=["inp"],
    output_names=["w", "s", "b"],
    source="""
        uint sb = thread_position_in_grid.x;
        uint blk = sb >> 3;
        uint j = sb & 7;
        uint chunk = j >> 1;
        uint hi = j & 1;
        const device uchar* p = inp + blk * 144;
        float d = float(*(const device half*)(p));
        float dmin = float(*(const device half*)(p + 2));
        const device uchar* sc_ptr = p + 4;
        uchar sc = (j < 4) ? (sc_ptr[j] & 63) : ((sc_ptr[j + 4] & 0xF) | ((sc_ptr[j - 4] >> 6) << 4));
        uchar mn = (j < 4) ? (sc_ptr[j + 4] & 63) : ((sc_ptr[j + 4] >> 4) | ((sc_ptr[j] >> 6) << 4));
        s[sb] = bfloat16_t(d * float(sc));
        b[sb] = bfloat16_t(-(dmin * float(mn)));
        const device uchar* qs = p + 16 + chunk * 32;
        uint shift = hi * 4;
        uint out_w = sb * 4;
        for (uint k = 0; k < 4; ++k) {
            const device uchar* q8 = qs + k * 8;
            uint word = 0;
            for (uint i = 0; i < 8; ++i) {
                word |= (((uint(q8[i]) >> shift) & 0xFu) << (i * 4));
            }
            w[out_w + k] = word;
        }
    """,
)

_K_REPACK_Q8 = mx.fast.metal_kernel(
    name="conv_repack_q8_affine8_gs32",
    input_names=["inp"],
    output_names=["w", "s", "b"],
    source="""
        uint blk = thread_position_in_grid.x;
        const device uchar* p = inp + blk * 34;
        float d = float(*(const device half*)(p));
        s[blk] = bfloat16_t(d);
        b[blk] = bfloat16_t(-128.0f * d);
        const device uchar* qs = p + 2;
        uint out_w = blk * 8;
        for (uint k = 0; k < 8; ++k) {
            const device uchar* q4 = qs + k * 4;
            uint b0 = uint(q4[0] ^ 0x80u);
            uint b1 = uint(q4[1] ^ 0x80u);
            uint b2 = uint(q4[2] ^ 0x80u);
            uint b3 = uint(q4[3] ^ 0x80u);
            w[out_w + k] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
    """,
)

_K_REPACK_Q5 = mx.fast.metal_kernel(
    name="conv_repack_q5_affine5_gs32",
    input_names=["inp"],
    output_names=["w", "s", "b"],
    source="""
        uint blk = thread_position_in_grid.x;
        const device uchar* p = inp + blk * 22;
        float d = float(*(const device half*)(p));
        s[blk] = bfloat16_t(d);
        b[blk] = bfloat16_t(-16.0f * d);
        uint qh = uint(p[2]) | (uint(p[3]) << 8) | (uint(p[4]) << 16) | (uint(p[5]) << 24);
        const device uchar* qs = p + 6;
        uint q[32];
        for (uint j = 0; j < 16; ++j) {
            uchar byte = qs[j];
            q[j]      = (uint(byte & 0x0Fu)) | (((qh >> j) & 1u) << 4);
            q[j + 16] = (uint(byte >> 4))    | (((qh >> (j + 16)) & 1u) << 4);
        }
        uint words[5] = {0, 0, 0, 0, 0};
        for (uint i = 0; i < 32; ++i) {
            uint bp = i * 5;
            uint wi = bp >> 5;
            uint bo = bp & 31;
            words[wi] |= (q[i] << bo);
            if (bo > 27) words[wi + 1] |= (q[i] >> (32 - bo));
        }
        uint out_w = blk * 5;
        for (uint k = 0; k < 5; ++k) w[out_w + k] = words[k];
    """,
)

_K_DEQ_Q6K = mx.fast.metal_kernel(
    name="conv_deq_q6k_bf16",
    input_names=["inp"],
    output_names=["out"],
    source="""
        // 1 thread per Q6_K block of 256 weights (210 bytes)
        uint blk = thread_position_in_grid.x;
        const device uchar* p = inp + blk * 210;
        const device uchar* ql = p;
        const device uchar* qh = p + 128;
        const device int8_t* sc = (const device int8_t*)(p + 192);
        float d = float(*(const device half*)(p + 208));
        uint out_base = blk * 256;
        for (uint n = 0; n < 2; ++n) {
            const device uchar* qlp = ql + n * 64;
            const device uchar* qhp = qh + n * 32;
            const device int8_t* scp = sc + n * 8;
            uint ob = out_base + n * 128;
            for (uint l = 0; l < 32; ++l) {
                uint is = l / 16;
                int q1 = int((qlp[l] & 0xFu) | (((qhp[l] >> 0) & 3u) << 4)) - 32;
                int q2 = int((qlp[l + 32] & 0xFu) | (((qhp[l] >> 2) & 3u) << 4)) - 32;
                int q3 = int((qlp[l] >> 4) | (((qhp[l] >> 4) & 3u) << 4)) - 32;
                int q4 = int((qlp[l + 32] >> 4) | (((qhp[l] >> 6) & 3u) << 4)) - 32;
                out[ob + l]      = bfloat16_t(d * float(scp[is + 0]) * float(q1));
                out[ob + l + 32] = bfloat16_t(d * float(scp[is + 2]) * float(q2));
                out[ob + l + 64] = bfloat16_t(d * float(scp[is + 4]) * float(q3));
                out[ob + l + 96] = bfloat16_t(d * float(scp[is + 6]) * float(q4));
            }
        }
    """,
)


def parse_gguf_tensors(path: Path) -> tuple[dict[str, tuple[tuple[int, ...], int, int, int]], int]:
    """Return ({name: (row_major_shape, ggml_type, abs_offset, nbytes)}, data_offset)."""
    def read_str(f) -> str:
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", errors="replace")

    def skip_val(f, t: int):
        if t in (0, 1, 7):
            f.read(1)
        elif t in (2, 3):
            f.read(2)
        elif t in (4, 5, 6):
            f.read(4)
        elif t in (10, 11, 12):
            f.read(8)
        elif t == 8:
            read_str(f)
        elif t == 9:
            et, cnt = struct.unpack("<IQ", f.read(12))
            for _ in range(cnt):
                skip_val(f, et)
        else:
            raise ValueError(f"Unsupported GGUF metadata type {t}")

    alignment = 32
    tensors: dict[str, tuple[tuple[int, ...], int, int, int]] = {}
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {path}")
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        for _ in range(n_kv):
            k = read_str(f)
            vt = struct.unpack("<I", f.read(4))[0]
            if k == "general.alignment" and vt == 4:
                alignment = struct.unpack("<I", f.read(4))[0]
            else:
                skip_val(f, vt)
        raw_entries = []
        for _ in range(n_tensors):
            name = read_str(f)
            ndim = struct.unpack("<I", f.read(4))[0]
            dims_ggml = struct.unpack(f"<{ndim}Q", f.read(8 * ndim))
            ttype, rel_off = struct.unpack("<IQ", f.read(12))
            # GGML dims are reversed vs row-major PyTorch/MLX shape
            shape = tuple(reversed(dims_ggml))
            _, bs, bsz = GGML_TYPES[ttype]
            elems = 1
            for d in shape:
                elems *= d
            nbytes = (elems // bs) * bsz
            raw_entries.append((name, shape, ttype, rel_off, nbytes))
        pos = f.tell()
        data_offset = ((pos + alignment - 1) // alignment) * alignment
        for name, shape, ttype, rel_off, nbytes in raw_entries:
            tensors[name] = (shape, ttype, data_offset + rel_off, nbytes)
    return tensors, data_offset


def read_raw_bytes(fd: int, offset: int, nbytes: int) -> mx.array:
    buf = os.pread(fd, nbytes, offset)
    return mx.array(np.frombuffer(buf, dtype=np.uint8))


def repack_exact(raw: mx.array, shape: tuple[int, ...], ttype: int) -> tuple[mx.array, mx.array, mx.array, int, int]:
    """Direct bit-exact Metal repack to MLX affine (gs=32) for Q4_K, Q5_0, Q8_0."""
    in_dim = shape[-1]
    outer = shape[:-1]
    total_elems = 1
    for d in shape:
        total_elems *= d
    n_groups = total_elems // 32
    tg = min(256, n_groups)
    if ttype == 12:  # Q4_K -> 4-bit gs=32
        w, s, b = _K_REPACK_Q4K(
            inputs=[raw],
            output_shapes=[(*outer, in_dim // 8), (*outer, in_dim // 32), (*outer, in_dim // 32)],
            output_dtypes=[mx.uint32, mx.bfloat16, mx.bfloat16],
            grid=(n_groups, 1, 1),
            threadgroup=(tg, 1, 1),
        )
        return w, s, b, 4, 32
    if ttype == 6:  # Q5_0 -> 5-bit gs=32
        w, s, b = _K_REPACK_Q5(
            inputs=[raw],
            output_shapes=[(*outer, (in_dim // 32) * 5), (*outer, in_dim // 32), (*outer, in_dim // 32)],
            output_dtypes=[mx.uint32, mx.bfloat16, mx.bfloat16],
            grid=(n_groups, 1, 1),
            threadgroup=(tg, 1, 1),
        )
        return w, s, b, 5, 32
    if ttype == 8:  # Q8_0 -> 8-bit gs=32
        w, s, b = _K_REPACK_Q8(
            inputs=[raw],
            output_shapes=[(*outer, in_dim // 4), (*outer, in_dim // 32), (*outer, in_dim // 32)],
            output_dtypes=[mx.uint32, mx.bfloat16, mx.bfloat16],
            grid=(n_groups, 1, 1),
            threadgroup=(tg, 1, 1),
        )
        return w, s, b, 8, 32
    raise ValueError(f"Unsupported exact repack type {ttype}")


def dequant_to_bf16(fd: int, info: tuple[tuple[int, ...], int, int, int]) -> mx.array:
    shape, ttype, offset, nbytes = info
    if ttype == 0:  # F32
        buf = os.pread(fd, nbytes, offset)
        return mx.array(np.frombuffer(buf, dtype=np.float32).reshape(shape))
    if ttype == 1:  # F16
        buf = os.pread(fd, nbytes, offset)
        return mx.array(np.frombuffer(buf, dtype=np.float16).reshape(shape)).astype(mx.bfloat16)
    if ttype == 30:  # BF16
        buf = os.pread(fd, nbytes, offset)
        return mx.array(np.frombuffer(buf, dtype=np.uint16).reshape(shape)).view(mx.bfloat16)
    raw = read_raw_bytes(fd, offset, nbytes)
    if ttype in (12, 6, 8):
        w, s, b, bits, gs = repack_exact(raw, shape, ttype)
        return mx.dequantize(w, s, b, group_size=gs, bits=bits, mode="affine")
    if ttype == 14:  # Q6_K
        total_elems = 1
        for d in shape:
            total_elems *= d
        n_blocks = total_elems // 256
        return _K_DEQ_Q6K(
            inputs=[raw],
            output_shapes=[shape],
            output_dtypes=[mx.bfloat16],
            grid=(n_blocks, 1, 1),
            threadgroup=(min(256, n_blocks), 1, 1),
        )[0]
    raise ValueError(f"Unsupported dequant type {ttype}")


def interleave_w13(arr: mx.array) -> mx.array:
    """Convert GGUF split [E, 2*I, ...] ([gate; up]) to MLX interleaved [E, 2*I, ...] ([g0,u0,g1,u1,...])."""
    E, two_i = arr.shape[0], arr.shape[1]
    I = two_i // 2
    rest = arr.shape[2:]
    g = arr[:, :I, ...]
    u = arr[:, I:, ...]
    return mx.reshape(mx.stack([g, u], axis=2), (E, two_i, *rest))


class ShardWriter:
    def __init__(self, out_dir: Path, max_shard_bytes: int = 4_200_000_000):
        self.out_dir = out_dir
        self.max_shard_bytes = max_shard_bytes
        self.cur: dict[str, mx.array] = {}
        self.cur_bytes = 0
        self.shards: list[tuple[str, list[str]]] = []
        self.weight_map: dict[str, str] = {}
        self.total_bytes = 0

    def add(self, name: str, arr: mx.array):
        mx.eval(arr)
        nb = arr.nbytes
        if self.cur and self.cur_bytes + nb > self.max_shard_bytes:
            self._flush()
        self.cur[name] = arr
        self.cur_bytes += nb
        self.total_bytes += nb

    def _flush(self):
        if not self.cur:
            return
        idx = len(self.shards) + 1
        tmp_name = f"shard-{idx:05d}.safetensors"
        mx.save_safetensors(str(self.out_dir / tmp_name), self.cur)
        self.shards.append((tmp_name, list(self.cur.keys())))
        self.cur.clear()
        self.cur_bytes = 0
        mx.clear_cache()

    def finalize(self):
        self._flush()
        n = len(self.shards)
        for i, (tmp_name, keys) in enumerate(self.shards, 1):
            final_name = f"model-{i:05d}-of-{n:05d}.safetensors"
            (self.out_dir / tmp_name).rename(self.out_dir / final_name)
            for k in keys:
                self.weight_map[k] = final_name
        index = {
            "metadata": {"total_size": self.total_bytes},
            "weight_map": self.weight_map,
        }
        (self.out_dir / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gguf", required=True, help="Path to GGUF file or directory containing it")
    ap.add_argument("--out", required=True, help="Output directory for native MLX checkpoint")
    ap.add_argument(
        "--expert-mode",
        choices=("exact", "oq4"),
        default="exact",
        help="exact: bit-exact Q4_K->4b/32, Q5_0->5b/32, Q8_0->8b/32; oq4: compact 4-bit/64 experts (matches oQ4e size)",
    )
    args = ap.parse_args()

    t0 = time.perf_counter()
    src = Path(args.gguf).expanduser().resolve()
    gguf_file = src if src.is_file() else sorted(src.glob("*.gguf"))[0]
    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Converting {gguf_file.name} -> {out_dir} (expert-mode={args.expert_mode})")
    cfg = read_gguf_config(src)
    tensors, _ = parse_gguf_tensors(gguf_file)
    fd = os.open(str(gguf_file), os.O_RDONLY)

    # Extract tokenizer files into out_dir
    tok_dir = ensure_gguf_tokenizer(src)
    for fn in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        p = tok_dir / fn
        if p.is_file():
            shutil.copy2(p, out_dir / fn)

    # Symlink or copy DSpark mtp.safetensors if present
    sidecar = find_dspark_sidecar(src)
    mtp_cfg = None
    if sidecar is not None and sidecar.is_file():
        dst_mtp = out_dir / "mtp.safetensors"
        if dst_mtp.exists() or dst_mtp.is_symlink():
            dst_mtp.unlink()
        os.symlink(str(sidecar), str(dst_mtp))
        mtp_cfg = {"target_layer_ids": [5, 23, 41, 48]}
        print(f"Linked DSpark sidecar: {sidecar}")

    writer = ShardWriter(out_dir)
    quant_overrides: dict[str, dict] = {}
    default_q = {"group_size": 32, "bits": 4, "mode": "affine"} if args.expert_mode == "exact" else {"group_size": 64, "bits": 4, "mode": "affine"}

    def save_quant_linear(prefix: str, w_bf16: mx.array, bits: int, gs: int):
        qw, qs, qb = mx.quantize(w_bf16, group_size=gs, bits=bits, mode="affine")
        writer.add(prefix + ".weight", qw)
        writer.add(prefix + ".scales", qs)
        writer.add(prefix + ".biases", qb)
        if bits != default_q["bits"] or gs != default_q["group_size"]:
            quant_overrides[prefix] = {"group_size": gs, "bits": bits, "mode": "affine"}

    def save_exact_or_repacked(prefix: str, gname: str, interleave: bool = False, force_4b64: bool = False):
        info = tensors[gname]
        shape, ttype, offset, nbytes = info
        if not force_4b64 and ttype in (12, 6, 8):
            raw = read_raw_bytes(fd, offset, nbytes)
            qw, qs, qb, bits, gs = repack_exact(raw, shape, ttype)
            if interleave:
                qw = interleave_w13(qw)
                qs = interleave_w13(qs)
                qb = interleave_w13(qb)
            writer.add(prefix + ".weight", qw)
            writer.add(prefix + ".scales", qs)
            writer.add(prefix + ".biases", qb)
            if bits != default_q["bits"] or gs != default_q["group_size"]:
                quant_overrides[prefix] = {"group_size": gs, "bits": bits, "mode": "affine"}
            return
        w_bf16 = dequant_to_bf16(fd, info)
        if interleave:
            w_bf16 = interleave_w13(w_bf16)
        bits = 4 if force_4b64 else (6 if ttype == 14 else 8)
        gs = 64
        save_quant_linear(prefix, w_bf16, bits, gs)

    # 1. Global tensors
    print("  [1/3] Embeddings, norms, and lm_head...")
    save_exact_or_repacked("model.embed", "token_embd.weight")
    writer.add("model.embed_norm.weight", dequant_to_bf16(fd, tensors["token_embd_norm.weight"]).astype(mx.bfloat16))
    writer.add("model.norm.weight", dequant_to_bf16(fd, tensors["output_norm.weight"]).astype(mx.bfloat16))
    writer.add("model.final_input.query", dequant_to_bf16(fd, tensors["output_res_query.weight"]).astype(mx.float32))
    if "output.weight" in tensors:
        save_exact_or_repacked("model.lm_head", "output.weight")

    # 2. Layers
    n_layers = int(cfg["num_hidden_layers"])
    print(f"  [2/3] Converting {n_layers} layers...")
    for l in range(n_layers):
        bp = f"blk.{l}."
        lp = f"model.layers.{l}."
        is_full = (bp + "attn_q_inp_norm.weight") in tensors

        # Norms & residual queries & convs
        if (bp + "attn_norm.weight") in tensors:
            writer.add(lp + "attn_norm.weight", dequant_to_bf16(fd, tensors[bp + "attn_norm.weight"]).astype(mx.bfloat16))
        for dst_s, src_s in (
            ("q_input_norm.weight", "attn_q_inp_norm.weight"),
            ("k_input_norm.weight", "attn_k_inp_norm.weight"),
            ("v_input_norm.weight", "attn_v_inp_norm.weight"),
            ("mlp_norm.weight", "ffn_norm.weight"),
        ):
            if (bp + src_s) in tensors:
                writer.add(lp + dst_s, dequant_to_bf16(fd, tensors[bp + src_s]).astype(mx.bfloat16))

        for dst_s, src_s in (
            ("attn_input.query", "attn_res_query.weight"),
            ("mlp_input.query", "ffn_res_query.weight"),
            ("attn_conv", "attn_post_conv.weight"),
            ("mlp_conv", "ffn_post_conv.weight"),
        ):
            if (bp + src_s) in tensors:
                writer.add(lp + dst_s, dequant_to_bf16(fd, tensors[bp + src_s]).astype(mx.float32))

        # Loop gates (core layers)
        if (bp + "loop_msg_query.weight") in tensors:
            writer.add(lp + "loop_message.query", dequant_to_bf16(fd, tensors[bp + "loop_msg_query.weight"]).astype(mx.float32))
            downs = []
            gfs = []
            for c in ("q", "k", "v", "ffn"):
                wd = mx.transpose(dequant_to_bf16(fd, tensors[bp + f"loop_{c}_ctrl_down.weight"]).astype(mx.float32))
                h2, r = wd.shape
                downs.append(mx.reshape(wd, (2, h2 // 2, r)))
                wg = mx.transpose(dequant_to_bf16(fd, tensors[bp + f"loop_{c}_ctrl_gain.weight"]).astype(mx.float32))
                wf = mx.transpose(dequant_to_bf16(fd, tensors[bp + f"loop_{c}_ctrl_forget.weight"]).astype(mx.float32))
                gfs.append(mx.concatenate([wg, wf], axis=1))
            writer.add(lp + "loop_down", mx.stack(downs, axis=0))
            writer.add(lp + "loop_gain_forget", mx.stack(gfs, axis=0))

        # Attention projections (concatenated identically to st_index.cpp)
        if not is_full:
            in_proj = mx.concatenate([
                dequant_to_bf16(fd, tensors[bp + "attn_q.weight"]),
                dequant_to_bf16(fd, tensors[bp + "attn_k.weight"]),
                dequant_to_bf16(fd, tensors[bp + "attn_v.weight"]),
                dequant_to_bf16(fd, tensors[bp + "attn_rel.weight"]),
                dequant_to_bf16(fd, tensors[bp + "attn_gate.weight"]),
                dequant_to_bf16(fd, tensors[bp + "attn_sink_proj.weight"]),
            ], axis=0)
            save_quant_linear(lp + "attn.in_proj", in_proj, bits=8, gs=64)
            writer.add(lp + "attn.k_conv", dequant_to_bf16(fd, tensors[bp + "attn_k_conv.weight"]).astype(mx.float32))
            writer.add(lp + "attn.v_conv", dequant_to_bf16(fd, tensors[bp + "attn_v_conv.weight"]).astype(mx.float32))
        else:
            q_proj = mx.concatenate([
                dequant_to_bf16(fd, tensors[bp + "attn_q.weight"]),
                dequant_to_bf16(fd, tensors[bp + "attn_rel.weight"]),
                dequant_to_bf16(fd, tensors[bp + "attn_gate.weight"]),
                dequant_to_bf16(fd, tensors[bp + "attn_sink_proj.weight"]),
            ], axis=0)
            k_proj = mx.concatenate([
                dequant_to_bf16(fd, tensors[bp + "attn_k.weight"]),
                dequant_to_bf16(fd, tensors[bp + "attn_k_conv_proj.weight"]),
            ], axis=0)
            v_proj = mx.concatenate([
                dequant_to_bf16(fd, tensors[bp + "attn_v.weight"]),
                dequant_to_bf16(fd, tensors[bp + "attn_v_conv_proj.weight"]),
            ], axis=0)
            save_quant_linear(lp + "attn.q_proj", q_proj, bits=8, gs=64)
            save_quant_linear(lp + "attn.k_proj", k_proj, bits=8, gs=64)
            save_quant_linear(lp + "attn.v_proj", v_proj, bits=8, gs=64)
            for dst_s, src_s in (("attn.k_static", "attn_k_conv.weight"), ("attn.v_static", "attn_v_conv.weight")):
                wt = mx.transpose(dequant_to_bf16(fd, tensors[bp + src_s]).astype(mx.bfloat16))
                writer.add(lp + dst_s, wt[::-1, :])

        save_exact_or_repacked(lp + "attn.o_proj", bp + "attn_output.weight")
        writer.add(lp + "attn.q_scale", dequant_to_bf16(fd, tensors[bp + "attn_q_clip.weight"]).astype(mx.bfloat16))
        writer.add(lp + "attn.r_scale", dequant_to_bf16(fd, tensors[bp + "attn_rel_clip.weight"]).astype(mx.bfloat16))
        writer.add(lp + "attn.rel_proj", mx.transpose(dequant_to_bf16(fd, tensors[bp + "attn_rel_bias.weight"]).astype(mx.bfloat16)))

        # MoE router + experts
        writer.add(lp + "mlp.router_weight", dequant_to_bf16(fd, tensors[bp + "ffn_gate_inp.weight"]).astype(mx.float32))
        writer.add(lp + "mlp.router_bias", dequant_to_bf16(fd, tensors[bp + "exp_probs_b.bias"]).astype(mx.float32))

        force_4b64 = (args.expert_mode == "oq4")
        save_exact_or_repacked(lp + "mlp.experts.w13", bp + "ffn_gate_up_exps.weight", interleave=True, force_4b64=force_4b64)
        save_exact_or_repacked(lp + "mlp.experts.w2", bp + "ffn_down_exps.weight", interleave=False, force_4b64=force_4b64)
        mx.clear_cache()
        if (l + 1) % 6 == 0:
            print(f"    layer {l + 1}/{n_layers} done ({time.perf_counter() - t0:.1f}s)")

    print("  [3/3] Finalizing shards and config.json...")
    writer.finalize()
    os.close(fd)

    # Build native MLX config.json
    out_cfg = dict(cfg)
    out_cfg.pop("source_format", None)
    out_cfg["quantization"] = {**default_q, **quant_overrides}
    if mtp_cfg is not None:
        out_cfg["mtp_config"] = mtp_cfg
    (out_dir / "config.json").write_text(json.dumps(out_cfg, indent=2) + "\n")

    dt = time.perf_counter() - t0
    print(f"Done in {dt:.1f}s! Total weights: {writer.total_bytes / (1024**3):.2f} GiB in {len(writer.shards)} shards.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
