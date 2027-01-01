# SPDX-License-Identifier: MIT

import hashlib
import importlib.util
import io
import json
import os
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
from mlx_lm.layers.rope import ProportionalRoPE
from mlx_lm.models import gemma4_text, nemotron_h, qwen4_exp
from mlx_lm.models.cache import (
    ArraysCache,
    CacheList,
    KVCache,
    LRUPromptCache,
    RotatingKVCache,
    make_prompt_cache,
)
from mlx_lm.server import (
    CompletionRequest,
    LogitsProcessorArguments,
    ModelDescription,
    SamplingArguments,
)
from mlx_lm.tokenizer_utils import TokenizerWrapper

from mongrelkv_mlx import (
    BASE_FINGERPRINT_FILENAME,
    BASE_FINGERPRINT_SCHEMA_V2,
    CHSP_MAGIC,
    HYBRID_ENVELOPE_BYTES,
    HYBRID_FLAG_ENABLE_THINKING,
    MAX_DECODED_BYTES,
    MAX_HYBRID_PAGE_BYTES,
    MHSP_INDEXER_RING_ENTRIES,
    MHSP_MAGIC,
    MHSP_PRESENCE_CONV,
    MHSP_PRESENCE_GDN,
    MHSP_PRESENCE_INDEXER,
    MHSP_PRESENCE_KV,
    MKKV_HEADER_BYTES,
    MLA_B512_HEAD_DIM,
    MLA_B512_ROT_DIM,
    SCOPE_LAYERS,
    SCOPE_TO_WIRE_ID,
    WIRE_ID_TO_SCOPE,
    CascadeAttnLayer,
    CascadeHeader,
    CascadeKvType,
    CascadeMambaLayer,
    CascadeStatePage,
    HybridEnvelope,
    HybridRecurrentQuant,
    KvQuantKind,
    MongrelKVCapabilities,
    MongrelKVCompatibilityError,
    MongrelKVIntegrityError,
    MongrelKVPageCache,
    MongrelKVSecurityError,
    MongrelKVValidationError,
    Qwen4GdnState,
    Qwen4Header,
    Qwen4IndexerState,
    Qwen4KvType,
    Qwen4LayerRow,
    Qwen4LayerState,
    Qwen4StatePage,
    block_fwht_512_f32_last_dim,
    canonical_manifest_signing_bytes,
    compute_base_vo_fingerprint,
    compute_combined_page_checksum,
    compute_crc32,
    compute_mongrelkv_cache_key,
    compute_prefix_cache_isolation_salt,
    compute_sha256_hex,
    compute_system_prompt_sha256,
    decode_hybrid_kv_tensor,
    dequantize_mkkv_layer_kv,
    dequantize_mkkv_tensor,
    dequantize_recurrent_state,
    describe_mongrelkv_capabilities,
    encode_chsp,
    encode_hybrid_kv_tensor,
    encode_mhsp,
    encode_mkkv_v1,
    encode_mkkv_v2,
    enforce_mongrel_kv_thinking_disabled,
    escape_standard_cache_salt,
    estimate_parsed_page_expanded_bytes,
    expected_mkkv_layer_kv_lengths,
    extract_chat_system_prompt,
    extract_chsp_page,
    extract_mhsp_page,
    extract_mkkv_page,
    extract_mongrelkv_page,
    fwht_f32_last_dim,
    hydrate_prompt_cache,
    is_global_layer,
    is_mla_scope,
    load_mongrelkv_page,
    match_tok_hist_prefix_le32,
    pack_tok_hist_le32,
    parse_chsp,
    parse_mhsp,
    parse_mkkv,
    parse_mongrelkv_page,
    parse_mongrelkv_page_metadata,
    parse_strict_json_object,
    prepare_and_hydrate_prompt_cache,
    quantize_mkkv_layer_kv,
    quantize_mkkv_tensor,
    quantize_recurrent_state,
    read_base_fingerprint,
    rebase_partial_rope_keys,
    resolve_mongrelkv_page_path,
    scope_has_local_layers,
    sign_manifest_hmac,
    validate_recurrent_state_bytes,
    verify_blob_digests,
    verify_crc32,
    verify_effective_system_prompt,
    verify_local_model_base_fingerprint,
    verify_manifest_hmac,
    verify_page_security,
    warmup_mongrelkv_mlx,
)
import mongrelkv_mlx.codec as _codec_mod
from mongrelkv_mlx.cli import (
    generate_with_mongrelkv,
)
from mongrelkv_mlx.cli import setup_arg_parser as setup_generate_arg_parser
from mongrelkv_mlx.server import (
    MongrelKVAPIHandler,
    MongrelKVArguments,
    MongrelKVGenerationArguments,
    MongrelKVResponseGenerator,
)
from mongrelkv_mlx.server import setup_arg_parser as setup_server_arg_parser


def _fp(seed: int) -> bytes:
    return bytes([seed & 0xFF]) * 32


def _canon_manifest(**overrides):
    """Build a canonical 25-field MemoryPageManifest dict matching spec/SECURITY.md."""
    m = {
        "memory_id": 1,
        "revision_id": 1,
        "parent_id": None,
        "lineage_id": 1,
        "principal_scope": [1, 1],
        "policy_generation": 1,
        "transaction_generation": 1,
        "valid_from_ts": 0,
        "valid_to_ts": 0,
        "content_hash": "",
        "source_byte_ranges": [],
        "tokenizer_fingerprint": "",
        "token_ids": [],
        "byte_token_map": [],
        "embedder_fingerprint": "",
        "representation_kind": "",
        "model_fingerprint": "",
        "adapter_fingerprint": None,
        "layer_set": [],
        "shape": [],
        "dtype": "",
        "quantization": "",
        "position_contract": "",
        "payload_reference": "",
        "checksum": "",
    }
    m.update(overrides)
    return m


def _dyadic(i: int, bias: int, scale_pow2: float) -> np.float32:
    return np.float32(((i % 17) - bias) * scale_pow2)


def _build_rust_parity_mhsp(n_pos: int = 8) -> Qwen4StatePage:
    """Deterministic dyadic MHSP fixture matching compiled Mindfall Rust golden bytes."""
    qh = Qwen4Header(
        hidden=16,
        n_layers=2,
        n_qsa=1,
        n_gdn=1,
        n_kv_heads=2,
        head_dim=64,
        idx_hd=8,
        idx_kpool=4,
        ple_index=1,
        hc=2,
        gdn_nk=2,
        gdn_nv=2,
        gdn_dk=8,
        gdn_dv=8,
        gdn_dconv=4,
        ple_conv_k=3,
        ple_ngram=3,
        vocab=128,
        kv_type=Qwen4KvType.Q8_0,
        has_mtp=1,
        enable_thinking=0,
        reserved=0,
    )
    kv_b = qh.kv_tensor_bytes(n_pos)
    k_q8 = bytearray()
    v_q8 = bytearray()
    for blk in range(kv_b // 34):
        k_q8.extend(struct.pack("<H", 0x3C00))
        k_q8.extend(((blk + j) & 0xFF) % 10 for j in range(32))
        v_q8.extend(struct.pack("<H", 0x3800))
        v_q8.extend((-(j % 7)) & 0xFF for j in range(32))
    k_bytes = bytes(k_q8)
    v_bytes = bytes(v_q8)

    ring = np.array(
        [_dyadic(i, 8, 0.0625) for i in range(64 * 8)],
        dtype=np.float32,
    ).reshape(64, 8)
    pooled = np.array(
        [_dyadic(i, 4, 0.125) for i in range(2 * 8)], dtype=np.float32
    ).reshape(2, 8)
    conv = np.array(
        [_dyadic(i, 8, 0.03125) for i in range(qh.gdn_conv_elements())],
        dtype=np.float32,
    ).reshape(qh.gdn_dconv - 1, qh.gdn_c())
    state = np.array(
        [
            np.float32(1.0e-6) if i < 32 else _dyadic(i, 8, 0.25)
            for i in range(qh.gdn_state_elements())
        ],
        dtype=np.float32,
    ).reshape(qh.gdn_nv, qh.gdn_dv, qh.gdn_dk)
    ple = np.array(
        [_dyadic(i, 6, 0.0625) for i in range(qh.ple_conv_elements())],
        dtype=np.float32,
    ).reshape(qh.ple_conv_k - 1, qh.ple_ngram, qh.hc, qh.hidden)
    tok_hist = np.arange(1, n_pos + 1, dtype=np.int32)
    nextn = np.array(
        [_dyadic(i, 8, 0.25) for i in range(qh.nextn_elements())],
        dtype=np.float32,
    ).reshape(qh.hc, qh.hidden)
    env = HybridEnvelope(
        magic=MHSP_MAGIC,
        version=1,
        flags=0,
        header_bytes=HYBRID_ENVELOPE_BYTES + 76,
        payload_bytes=0,
        n_pos=n_pos,
        tmax=128,
        model_fingerprint=_fp(0x11),
        tokenizer_fingerprint=_fp(0x22),
        adapter_fingerprint=_fp(0x33),
        prefix_token_sha256=hashlib.sha256(tok_hist.astype("<i4").tobytes()).digest(),
    )
    return Qwen4StatePage(
        envelope=env,
        header=qh,
        layers=(
            Qwen4LayerState(
                row=Qwen4LayerRow(
                    layer_id=0,
                    layer_type=2,
                    presence=MHSP_PRESENCE_KV | MHSP_PRESENCE_INDEXER,
                    pool_stride=4,
                    n_pool=n_pos // 4,
                    reserved=0,
                ),
                k_bytes=k_bytes,
                v_bytes=v_bytes,
                indexer=Qwen4IndexerState(ring=ring, pooled_keys=pooled),
            ),
            Qwen4LayerState(
                row=Qwen4LayerRow(
                    layer_id=1,
                    layer_type=1,
                    presence=MHSP_PRESENCE_CONV | MHSP_PRESENCE_GDN,
                    pool_stride=1,
                    n_pool=n_pos,
                    reserved=0,
                ),
                gdn=Qwen4GdnState(conv_state=conv, state=state),
            ),
            Qwen4LayerState(
                row=Qwen4LayerRow(
                    layer_id=2,
                    layer_type=3,
                    presence=MHSP_PRESENCE_KV,
                    pool_stride=1,
                    n_pool=n_pos,
                    reserved=0,
                ),
                k_bytes=k_bytes,
                v_bytes=v_bytes,
            ),
        ),
        ple_conv=ple,
        tok_hist=tok_hist,
        last_h_nextn=nextn,
    )


def _build_rust_parity_chsp(n_pos: int = 8) -> CascadeStatePage:
    """Deterministic dyadic CHSP fixture matching compiled Mindfall Rust golden bytes."""
    ch = CascadeHeader(
        hidden=16,
        n_mamba=2,
        n_attn=1,
        n_heads=4,
        n_kv_heads=2,
        head_dim=32,
        rope_dim=0,
        ssm_conv_kernel=4,
        ssm_inner_size=16,
        ssm_n_groups=2,
        ssm_state_size=8,
        ssm_n_heads=2,
        ssm_head_dim=8,
        kv_type=CascadeKvType.F16,
        last_hidden_valid=1,
        position_contract=b"engine_post_rope",
        layer_pattern=b"MM*",
    )
    kv_el = n_pos * ch.n_kv_heads * ch.head_dim
    c_k = np.array([_dyadic(i, 8, 0.125) for i in range(kv_el)], dtype="<f2").tobytes()
    c_v = np.array(
        [_dyadic(i + 3, 8, 0.0625) for i in range(kv_el)], dtype="<f2"
    ).tobytes()
    mamba_layers = []
    for m in range(2):
        conv = np.array(
            [_dyadic(i + m, 8, 0.0625) for i in range(ch.conv_elements())],
            dtype=np.float32,
        ).reshape(ch.ssm_conv_kernel - 1, ch.conv_dim())
        ssm = np.array(
            [
                (
                    np.float32(-7.5e-7)
                    if (m == 0 and i < 32)
                    else _dyadic(i + m * 5, 8, 0.25)
                )
                for i in range(ch.ssm_elements())
            ],
            dtype=np.float32,
        ).reshape(ch.ssm_n_heads, ch.ssm_head_dim, ch.ssm_state_size)
        mamba_layers.append(CascadeMambaLayer(conv_state=conv, ssm_state=ssm))
    last_hidden = np.array(
        [_dyadic(i, 8, 0.125) for i in range(ch.hidden)],
        dtype=np.float32,
    )
    env = HybridEnvelope(
        magic=CHSP_MAGIC,
        version=1,
        flags=0,
        header_bytes=HYBRID_ENVELOPE_BYTES
        + 58
        + len(ch.position_contract)
        + len(ch.layer_pattern),
        payload_bytes=0,
        n_pos=n_pos,
        tmax=64,
        model_fingerprint=_fp(0xAA),
        tokenizer_fingerprint=_fp(0xBB),
        adapter_fingerprint=_fp(0xCC),
        prefix_token_sha256=_fp(0xDD),
    )
    return CascadeStatePage(
        envelope=env,
        header=ch,
        mamba_layers=tuple(mamba_layers),
        attn_layers=(CascadeAttnLayer(k_bytes=c_k, v_bytes=c_v),),
        last_hidden=last_hidden,
    )


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).reshape(-1)
    bf = b.astype(np.float64).reshape(-1)
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf)))


class TestMongrelKVCodecs(unittest.TestCase):
    """Byte-exact wire codec roundtrip and Mindfall Rust parity tests."""

    def test_mkkv_v1_and_v2_mixed_roundtrip(self):
        rng = np.random.default_rng(123)
        n_tok = 6
        layers_kv = {
            lid: (
                rng.normal(0.0, 0.7, size=(n_tok, 2, 512)).astype(np.float32),
                rng.normal(0.0, 0.7, size=(n_tok, 2, 512)).astype(np.float32),
            )
            for lid in (5, 11, 17, 23)
        }

        sizes = {}
        for quant in (KvQuantKind.BF16, KvQuantKind.INT8_G32, KvQuantKind.INT4_G32):
            blob = encode_mkkv_v1(
                scope="fa_5_11_17_23",
                quant=quant,
                n_tokens=n_tok,
                layers_kv=layers_kv,
                strict_bolt_geometry=True,
            )
            sizes[quant] = len(blob)
            page = parse_mongrelkv_page(blob, strict_bolt_geometry=True)
            self.assertEqual(page.version, 1)
            self.assertFalse(page.is_mixed_v2)
            self.assertEqual(page.scope, "fa_5_11_17_23")
            self.assertEqual(page.layer_ids, (5, 11, 17, 23))
            self.assertFalse(page.has_local_layers)
            for lv in page.layers:
                k0, v0 = layers_kv[lv.layer_id]
                self.assertEqual(lv.k.shape, (n_tok, 2, 512))
                min_cos = 0.999 if quant != KvQuantKind.INT4_G32 else 0.985
                self.assertGreater(_cosine(k0, lv.k), min_cos)
                self.assertGreater(_cosine(v0, lv.v), min_cos)

        # Mixed v2 l23q8_restq4: layer 23 INT8_G32, layers 5/11/17 INT4_G32.
        lquants = {
            5: KvQuantKind.INT4_G32,
            11: KvQuantKind.INT4_G32,
            17: KvQuantKind.INT4_G32,
            23: KvQuantKind.INT8_G32,
        }
        v2_blob = encode_mkkv_v2(
            scope="fa_5_11_17_23",
            n_tokens=n_tok,
            layers_kv=layers_kv,
            layer_quants=lquants,
            strict_bolt_geometry=True,
        )
        self.assertGreater(sizes[KvQuantKind.BF16], len(v2_blob))
        self.assertGreater(sizes[KvQuantKind.INT8_G32], len(v2_blob))
        self.assertLess(sizes[KvQuantKind.INT4_G32], len(v2_blob))
        page_v2 = parse_mkkv(v2_blob, strict_bolt_geometry=True)
        self.assertEqual(page_v2.version, 2)
        self.assertTrue(page_v2.is_mixed_v2)
        self.assertEqual({lv.layer_id: lv.quant for lv in page_v2.layers}, lquants)
        # Re-encoding decoded mixed tensors produces valid v2 wire bytes.
        re_v2 = encode_mkkv_v2(
            scope="fa_5_11_17_23",
            n_tokens=n_tok,
            layers_kv={lv.layer_id: (lv.k, lv.v) for lv in page_v2.layers},
            layer_quants=lquants,
            strict_bolt_geometry=True,
        )
        self.assertEqual(len(re_v2), len(v2_blob))

    def test_mhsp_v1_v2_rust_golden_parity_and_compression_ratio(self):
        page = _build_rust_parity_mhsp(n_pos=8)
        v1 = encode_mhsp(page, HybridRecurrentQuant.FP32)
        v2_i8 = encode_mhsp(page, HybridRecurrentQuant.INT8_G32)
        v2_bf = encode_mhsp(page, HybridRecurrentQuant.BF16)

        # Exact byte lengths, CRC32, and SHA-256 verified against canonical mongrelkv R4 codec.
        self.assertEqual(len(v1), 8756)
        self.assertEqual(len(v2_i8), 8380)
        self.assertEqual(len(v2_bf), 8500)
        self.assertEqual(compute_crc32(v1), 0xC270D1B0)
        self.assertEqual(compute_crc32(v2_i8), 0xF570BD93)
        self.assertEqual(compute_crc32(v2_bf), 0x77E4D65A)
        self.assertEqual(
            compute_sha256_hex(v1),
            "44bbe0fa0ebae23b20737645097317e4e006b23504860178ebb9956e7603e8d7",
        )
        self.assertEqual(
            compute_sha256_hex(v2_i8),
            "a89ed785eedfb31b9e13f6a624679a159fb817eedb3cdb5760a54483802fe185",
        )
        self.assertEqual(
            compute_sha256_hex(v2_bf),
            "06c8ce62d7df4762d86395001feecdd9d0d8721655228a798b0c5da5ee615c6d",
        )

        dec_v1 = parse_mongrelkv_page(v1)
        self.assertIsInstance(dec_v1, Qwen4StatePage)
        self.assertEqual(encode_mhsp(dec_v1, HybridRecurrentQuant.FP32), v1)

        for blob, q in (
            (v2_i8, HybridRecurrentQuant.INT8_G32),
            (v2_bf, HybridRecurrentQuant.BF16),
        ):
            dec = parse_mhsp(blob)
            self.assertEqual(dec.envelope.version, 2)
            self.assertEqual(dec.recurrent_quant, q)
            self.assertEqual(encode_mhsp(dec, q), blob)
            # Non-GDN-state tensors stay bit-identical across v2 compression.
            self.assertTrue(np.array_equal(dec.ple_conv, page.ple_conv))
            self.assertTrue(np.array_equal(dec.tok_hist, page.tok_hist))
            self.assertTrue(np.array_equal(dec.last_h_nextn, page.last_h_nextn))
            self.assertEqual(dec.layers[0].k_bytes, page.layers[0].k_bytes)
            self.assertEqual(dec.layers[2].v_bytes, page.layers[2].v_bytes)
            self.assertTrue(
                np.array_equal(
                    dec.layers[1].gdn.conv_state, page.layers[1].gdn.conv_state
                )
            )
            orig_s = page.layers[1].gdn.state
            got_s = dec.layers[1].gdn.state
            self.assertEqual(got_s.dtype, np.float32)
            self.assertGreater(_cosine(orig_s, got_s), 0.9999)
            # Verify subnormal clamp preserved weak 1e-6 entries instead of zeroing.
            self.assertTrue(np.all(got_s.reshape(-1)[:32] > 0.0))

        # Production Qwen4-35B-A3B 3.22x whole-page compression ratio check.
        gdn_el = 32 * 128 * 128
        gdn_v1 = 30 * HybridRecurrentQuant.FP32.encoded_byte_len(gdn_el, "v1")
        gdn_v2 = 30 * HybridRecurrentQuant.INT8_G32.encoded_byte_len(gdn_el, "v2")
        self.assertEqual(gdn_v1, 62_914_560)
        self.assertEqual(gdn_v2, 16_711_680)
        mhsp_v1_38 = 67_058_316
        mhsp_v2_38 = mhsp_v1_38 - gdn_v1 + gdn_v2
        self.assertEqual(mhsp_v2_38, 20_855_436)
        self.assertAlmostEqual(mhsp_v1_38 / mhsp_v2_38, 3.2154, places=3)

    def test_chsp_v1_v2_rust_golden_parity_and_compression_ratio(self):
        page = _build_rust_parity_chsp(n_pos=8)
        v1 = encode_chsp(page, HybridRecurrentQuant.FP32)
        v2_i8 = encode_chsp(page, HybridRecurrentQuant.INT8_G32)
        v2_bf = encode_chsp(page, HybridRecurrentQuant.BF16)

        self.assertEqual(len(v1), 4517)
        self.assertEqual(len(v2_i8), 3765)
        self.assertEqual(len(v2_bf), 4005)
        self.assertEqual(compute_crc32(v1), 0x42A54654)
        self.assertEqual(compute_crc32(v2_i8), 0x13931A82)
        self.assertEqual(compute_crc32(v2_bf), 0xBCC388ED)
        self.assertEqual(
            compute_sha256_hex(v1),
            "5445ba218ad42e886ca440b1746d1542b2cfdabd71932116175a1b2229f90807",
        )
        self.assertEqual(
            compute_sha256_hex(v2_i8),
            "a51a1e3b8ddcce57086d6e3014250ba628c1a8ee50e62811f07d816bcb55f763",
        )
        self.assertEqual(
            compute_sha256_hex(v2_bf),
            "03f1fe5ff666da32fdfcb8b114b1c64321d1a5f4733d6745b9582f65e24d9558",
        )

        dec_v1 = parse_mongrelkv_page(v1)
        self.assertIsInstance(dec_v1, CascadeStatePage)
        self.assertEqual(encode_chsp(dec_v1, HybridRecurrentQuant.FP32), v1)

        for blob, q in (
            (v2_i8, HybridRecurrentQuant.INT8_G32),
            (v2_bf, HybridRecurrentQuant.BF16),
        ):
            dec = parse_chsp(blob)
            self.assertEqual(dec.envelope.version, 2)
            self.assertEqual(dec.recurrent_quant, q)
            self.assertEqual(encode_chsp(dec, q), blob)
            self.assertTrue(np.array_equal(dec.last_hidden, page.last_hidden))
            self.assertEqual(dec.attn_layers, page.attn_layers)
            for orig_m, got_m in zip(page.mamba_layers, dec.mamba_layers):
                self.assertTrue(np.array_equal(got_m.conv_state, orig_m.conv_state))
                self.assertEqual(got_m.ssm_state.dtype, np.float32)
                self.assertGreater(_cosine(orig_m.ssm_state, got_m.ssm_state), 0.9999)

        # Production Cascade 3-30B-A3B 3.42x whole-page compression ratio check.
        ssm_el = 64 * 64 * 128
        ssm_v1 = 23 * HybridRecurrentQuant.FP32.encoded_byte_len(ssm_el, "v1")
        ssm_v2 = 23 * HybridRecurrentQuant.INT8_G32.encoded_byte_len(ssm_el, "v2")
        self.assertEqual(ssm_v1, 48_234_496)
        self.assertEqual(ssm_v2, 12_812_288)
        chsp_v1_37 = 50_061_996
        chsp_v2_37 = chsp_v1_37 - ssm_v1 + ssm_v2
        self.assertAlmostEqual(chsp_v1_37 / chsp_v2_37, 3.4196, places=3)

    def test_recurrent_quant_tail_subnormal_and_canonical_zero(self):
        # Partial tail group (37 elements) roundtrip.
        vals = np.array(
            [((i - 18) * 0.137) + (2.5 if i % 5 == 0 else -0.4) for i in range(37)],
            dtype=np.float32,
        )
        for q in (
            HybridRecurrentQuant.FP32,
            HybridRecurrentQuant.INT8_G32,
            HybridRecurrentQuant.BF16,
        ):
            raw = quantize_recurrent_state(vals, q)
            dec = dequantize_recurrent_state(raw, 37, q)
            self.assertGreater(_cosine(vals, dec), 0.9999)

        # Subnormal scale clamp (1e-6 -> s_bits == 0x0001).
        small = np.array(
            [1.0e-6 if i % 2 == 0 else -7.5e-7 for i in range(32)], dtype=np.float32
        )
        raw_small = quantize_recurrent_state(small, HybridRecurrentQuant.INT8_G32)
        self.assertEqual(struct.unpack_from("<H", raw_small, 0)[0], 0x0001)
        dec_small = dequantize_recurrent_state(
            raw_small, 32, HybridRecurrentQuant.INT8_G32
        )
        self.assertTrue(np.all(np.abs(dec_small - small) / np.abs(small) < 0.05))

        # Sub-ULP (< 2^-25) canonicalizes cleanly to all-zero block.
        raw_tiny = quantize_recurrent_state(
            np.full(32, 1.0e-12, dtype=np.float32), HybridRecurrentQuant.INT8_G32
        )
        self.assertEqual(raw_tiny, b"\x00" * 34)


class TestMongrelKVNativeHydration(unittest.TestCase):
    """Native mlx_lm cache hydration, RoPE rebasing, and real MLX CPU forward passes."""

    def _make_bolt_gemma4_model(self, num_layers: int = 24, num_shared: int = 0):
        layer_types = [
            "full_attention" if is_global_layer(i) else "sliding_attention"
            for i in range(num_layers)
        ]
        args = gemma4_text.ModelArgs(
            hidden_size=32,
            num_hidden_layers=num_layers,
            intermediate_size=64,
            num_attention_heads=2,
            head_dim=256,
            global_head_dim=512,
            global_partial_rotary_factor=0.25,
            vocab_size=64,
            vocab_size_per_layer_input=64,
            num_key_value_heads=2,
            num_kv_shared_layers=num_shared,
            hidden_size_per_layer_input=16,
            sliding_window=512,
            sliding_window_pattern=6,
            layer_types=layer_types,
            use_double_wide_mlp=False,
        )
        return gemma4_text.Model(args)

    def test_proportional_rope_rebase_matches_mlx_fast_rope(self):
        rng = np.random.default_rng(9)
        head_dim = 512
        rope_dim = 128
        rope_base = 1_000_000.0
        delta_pos = 37
        rope = ProportionalRoPE(
            dims=head_dim, rotated_dims=rope_dim, traditional=False, base=rope_base
        )
        raw_k = mx.array(
            rng.normal(0.0, 1.0, size=(1, 2, 5, head_dim)), dtype=mx.float32
        )
        k_at_0 = rope(raw_k, offset=0)
        k_at_delta = rope(raw_k, offset=delta_pos)
        mx.eval(k_at_0, k_at_delta)

        rebased = rebase_partial_rope_keys(
            np.asarray(k_at_0),
            delta_pos=delta_pos,
            rope_dim=rope_dim,
            rope_base=rope_base,
            rope_type="proportional",
        )
        diff = np.max(np.abs(rebased - np.asarray(k_at_delta)))
        self.assertLess(diff, 1e-5)
        # Non-rotary slices [64..256) and [320..512) are untouched bit-for-bit.
        k0_np = np.asarray(k_at_0)
        self.assertTrue(
            np.array_equal(
                rebased[..., 64:256].view(np.uint32), k0_np[..., 64:256].view(np.uint32)
            )
        )
        self.assertTrue(
            np.array_equal(
                rebased[..., 320:512].view(np.uint32),
                k0_np[..., 320:512].view(np.uint32),
            )
        )

    def test_bolt_sparse_4layer_hydration_leaves_swa_untouched_and_runs_forward(self):
        mx.random.seed(7)
        # 30 layers with 6 KV-shared layers -> 24 owning layers (0..23), global at 5,11,17,23.
        model = self._make_bolt_gemma4_model(num_layers=30, num_shared=6)
        cache = make_prompt_cache(model)
        self.assertEqual(len(cache), 24)

        rng = np.random.default_rng(21)
        n_tok = 6
        layers_kv = {
            lid: (
                rng.normal(0.0, 0.3, size=(n_tok, 2, 512)).astype(np.float32),
                rng.normal(0.0, 0.3, size=(n_tok, 2, 512)).astype(np.float32),
            )
            for lid in (5, 11, 17, 23)
        }
        blob = encode_mkkv_v2(
            scope="fa_5_11_17_23",
            n_tokens=n_tok,
            layers_kv=layers_kv,
            layer_quants={
                5: KvQuantKind.INT4_G32,
                11: KvQuantKind.INT4_G32,
                17: KvQuantKind.INT4_G32,
                23: KvQuantKind.INT8_G32,
            },
            strict_bolt_geometry=True,
        )
        page = parse_mkkv(blob, strict_bolt_geometry=True)
        res = hydrate_prompt_cache(model, cache, page, pos_offset=0)
        self.assertEqual(res.format, "mkkv_v2")
        self.assertEqual(res.populated_layers, (5, 11, 17, 23))
        self.assertEqual(len(res.untouched_swa_layers), 20)

        for lid in range(24):
            if lid in (5, 11, 17, 23):
                self.assertIsInstance(cache[lid], KVCache)
                self.assertEqual(cache[lid].offset, n_tok)
                k, v = cache[lid].keys_and_values()
                self.assertEqual(k.shape, (1, 2, n_tok, 512))
                self.assertEqual(v.shape, (1, 2, n_tok, 512))
            else:
                self.assertIsInstance(cache[lid], RotatingKVCache)
                self.assertTrue(cache[lid].empty())
                self.assertEqual(cache[lid].offset, 0)
                self.assertEqual(cache[lid].nbytes, 0)

        # Real MLX forward pass: 3-token continuation prefill + 2 single-token decode steps.
        cont = mx.array([[4, 9, 12]], dtype=mx.int32)
        logits = model(cont, cache=cache)
        mx.eval(logits)
        self.assertEqual(logits.shape, (1, 3, 64))
        self.assertTrue(bool(mx.all(mx.isfinite(logits)).item()))
        for lid in (5, 11, 17, 23):
            self.assertEqual(cache[lid].offset, n_tok + 3)
        for lid in res.untouched_swa_layers:
            self.assertEqual(cache[lid].offset, 3)

        for step in range(2):
            nxt = mx.argmax(logits[:, -1:, :], axis=-1)
            logits = model(nxt, cache=cache)
            mx.eval(logits)
            self.assertTrue(bool(mx.all(mx.isfinite(logits)).item()))
            for lid in (5, 11, 17, 23):
                self.assertEqual(cache[lid].offset, n_tok + 4 + step)
            for lid in res.untouched_swa_layers:
                self.assertEqual(cache[lid].offset, 4 + step)

    def test_bolt_pos_offset_rebasing_after_system_prompt(self):
        mx.random.seed(11)
        model = self._make_bolt_gemma4_model(num_layers=24, num_shared=0)
        cache = make_prompt_cache(model)

        # Prefill a 5-token system prompt first.
        sys_tokens = mx.array([[1, 2, 3, 4, 5]], dtype=mx.int32)
        _ = model(sys_tokens, cache=cache)
        mx.eval([c.state for c in cache])
        self.assertEqual(cache[5].offset, 5)
        self.assertEqual(cache[0].offset, 5)
        swa_l0_before = np.asarray(cache[0].keys_and_values()[0]).copy()

        # Hydrate a pos_base=0 sparse page at pos_offset=5.
        rng = np.random.default_rng(55)
        n_tok = 4
        layers_kv = {
            lid: (
                rng.normal(0.0, 0.25, size=(n_tok, 2, 512)).astype(np.float32),
                rng.normal(0.0, 0.25, size=(n_tok, 2, 512)).astype(np.float32),
            )
            for lid in (5, 11, 17, 23)
        }
        blob = encode_mkkv_v1(
            scope="fa_5_11_17_23",
            quant=KvQuantKind.BF16,
            n_tokens=n_tok,
            layers_kv=layers_kv,
            strict_bolt_geometry=True,
        )
        page = parse_mkkv(blob, strict_bolt_geometry=True)
        res = hydrate_prompt_cache(model, cache, page, pos_offset=5)
        self.assertEqual(res.pos_offset, 5)

        # Global layers now have 5 + 4 = 9 tokens with RoPE-rebased keys at [5..9).
        expected_k5 = rebase_partial_rope_keys(
            page.layers[0].k, delta_pos=5, rope_dim=128, rope_base=1_000_000.0
        )
        for lid in (5, 11, 17, 23):
            self.assertEqual(cache[lid].offset, 9)
        got_k5_tail = np.transpose(
            np.asarray(cache[5].keys_and_values()[0])[0, :, 5:9, :], (1, 0, 2)
        )
        self.assertLess(np.max(np.abs(got_k5_tail - expected_k5)), 1e-5)

        # SWA layers remained completely untouched at offset 5.
        self.assertEqual(cache[0].offset, 5)
        self.assertTrue(
            np.array_equal(np.asarray(cache[0].keys_and_values()[0]), swa_l0_before)
        )

        # Continuation runs cleanly after rebased injection.
        logits = model(mx.array([[7, 8]], dtype=mx.int32), cache=cache)
        mx.eval(logits)
        self.assertTrue(bool(mx.all(mx.isfinite(logits)).item()))
        self.assertEqual(cache[5].offset, 11)
        self.assertEqual(cache[0].offset, 7)

    def test_qwen4_mhsp_v1_v2_hydration_exact_continuation_parity(self):
        mx.random.seed(19)
        text_cfg = {
            "hidden_size": 16,
            "num_hidden_layers": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "vocab_size": 64,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {"rope_theta": 10000.0, "partial_rotary_factor": 0.25},
            "eos_token_id": 63,
            "num_experts": 2,
            "num_experts_per_tok": 1,
            "moe_intermediate_size": 16,
            "shared_expert_intermediate_size": 16,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 2,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "linear_conv_kernel_dim": 4,
            "hc_count": 2,
            "hc_lowrank": 4,
            "indexer_n_heads": 2,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 16,
            "indexer_budget": 8,
            "indexer_compress_ratio": 4,
            "ngram_size": 3,
            "heads_per_ngram": 1,
            "ngram_vocab_size_base": 17,
            "ple_embed_dim": 8,
            "ple_layer_ids": [2],  # 1-indexed -> 0-indexed layer 1
            "ple_conv_kernel_size": 3,
            "full_attention_interval": 4,  # layer 3 is full_attention (QSA)
            "sparse_attention": True,
            "sparse_prefill_fused": False,
        }
        model = qwen4_exp.Model(
            qwen4_exp.ModelArgs(model_type="qwen4_exp", text_config=text_cfg)
        )
        ref_cache = model.make_cache()
        # 12 prefix tokens (> indexer_budget=8) exercises live QSA sparse block selection!
        prefix_ids = [1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45]
        cont_ids = [3, 7, 11]
        _ = model(mx.array([prefix_ids], dtype=mx.int32), cache=ref_cache)
        mx.eval([c.state for c in ref_cache])

        # Capture live MLX cache into a real MHSP page.
        n_pos = len(prefix_ids)
        hdr = Qwen4Header(
            hidden=16,
            n_layers=4,
            n_qsa=1,
            n_gdn=3,
            n_kv_heads=2,
            head_dim=32,
            idx_hd=16,
            idx_kpool=4,
            ple_index=1,
            hc=2,
            gdn_nk=2,
            gdn_nv=2,
            gdn_dk=8,
            gdn_dv=8,
            gdn_dconv=4,
            ple_conv_k=3,
            ple_ngram=3,
            vocab=64,
            kv_type=Qwen4KvType.F16,
            has_mtp=0,
        )
        layer_states = []
        ple_conv_np = None
        for lid, c in enumerate(ref_cache):
            if isinstance(c, CacheList):
                k_mx, v_mx = c[0].keys_and_values()
                k_t = np.transpose(np.asarray(k_mx, dtype=np.float32)[0], (1, 0, 2))
                v_t = np.transpose(np.asarray(v_mx, dtype=np.float32)[0], (1, 0, 2))
                idx_k, idx_v = c[1].keys_and_values()
                idx_k_np = np.asarray(idx_k, dtype=np.float32)[0, 0]
                idx_v_np = np.asarray(idx_v, dtype=np.float32)[0, 0]
                ring = np.zeros((MHSP_INDEXER_RING_ENTRIES, 16), dtype=np.float32)
                for p in range(n_pos):
                    ring[p & 63] = idx_k_np[p]
                pooled = idx_v_np[3 : (n_pos // 4) * 4 : 4].copy()
                layer_states.append(
                    Qwen4LayerState(
                        row=Qwen4LayerRow(
                            layer_id=lid,
                            layer_type=2,
                            presence=MHSP_PRESENCE_KV | MHSP_PRESENCE_INDEXER,
                            pool_stride=4,
                            n_pool=n_pos // 4,
                        ),
                        k_bytes=encode_hybrid_kv_tensor(k_t, Qwen4KvType.F16),
                        v_bytes=encode_hybrid_kv_tensor(v_t, Qwen4KvType.F16),
                        indexer=Qwen4IndexerState(ring=ring, pooled_keys=pooled),
                    )
                )
            else:
                conv_np = np.asarray(c[0], dtype=np.float32)[0]
                state_np = np.asarray(c[1], dtype=np.float32)[0]
                if lid == 1:
                    ple_conv_np = np.asarray(c[2], dtype=np.float32)[0].reshape(
                        hdr.ple_conv_k - 1, hdr.ple_ngram, hdr.hc, hdr.hidden
                    )
                layer_states.append(
                    Qwen4LayerState(
                        row=Qwen4LayerRow(
                            layer_id=lid,
                            layer_type=1,
                            presence=MHSP_PRESENCE_CONV | MHSP_PRESENCE_GDN,
                            pool_stride=1,
                            n_pool=n_pos,
                        ),
                        gdn=Qwen4GdnState(conv_state=conv_np, state=state_np),
                    )
                )

        page = Qwen4StatePage(
            envelope=HybridEnvelope(
                magic=MHSP_MAGIC,
                version=1,
                flags=0,
                header_bytes=HYBRID_ENVELOPE_BYTES + 76,
                payload_bytes=0,
                n_pos=n_pos,
                tmax=64,
                model_fingerprint=_fp(1),
                tokenizer_fingerprint=_fp(2),
                adapter_fingerprint=_fp(3),
                prefix_token_sha256=hashlib.sha256(
                    np.array(prefix_ids, dtype="<i4").tobytes()
                ).digest(),
            ),
            header=hdr,
            layers=tuple(layer_states),
            ple_conv=ple_conv_np,
            tok_hist=np.array(prefix_ids, dtype=np.int32),
            last_h_nextn=np.zeros((hdr.hc, hdr.hidden), dtype=np.float32),
        )

        # Reference continuation from live MLX cache.
        ref_logits = model(mx.array([cont_ids], dtype=mx.int32), cache=ref_cache)
        mx.eval(ref_logits)
        ref_np = np.asarray(ref_logits, dtype=np.float32)

        for q in (HybridRecurrentQuant.FP32, HybridRecurrentQuant.INT8_G32):
            blob = encode_mhsp(page, q)
            parsed = parse_mhsp(blob)
            fresh_cache = model.make_cache()
            res = hydrate_prompt_cache(model, fresh_cache, parsed)
            self.assertEqual(res.populated_layers, (3,))
            self.assertEqual(res.recurrent_layers, (0, 1, 2))
            # GDN recurrent state must ALWAYS restore to FP32!
            for lid in (0, 1, 2):
                self.assertEqual(fresh_cache[lid][1].dtype, mx.float32)
            # PLE slot 3 holds trailing tokens XOR'd with eos_token_id=63.
            self.assertEqual((fresh_cache[1][3] ^ 63).tolist(), [[41, 45]])
            got_logits = model(mx.array([cont_ids], dtype=mx.int32), cache=fresh_cache)
            mx.eval(got_logits)
            got_np = np.asarray(got_logits, dtype=np.float32)
            self.assertGreater(_cosine(ref_np, got_np), 0.9999)
            self.assertEqual(
                np.argmax(ref_np, axis=-1).tolist(),
                np.argmax(got_np, axis=-1).tolist(),
            )

    def test_cascade3_chsp_v1_v2_hydration_exact_continuation_parity(self):
        mx.random.seed(23)
        args = nemotron_h.ModelArgs(
            model_type="nemotron_h",
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            max_position_embeddings=128,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=32,
            attention_bias=False,
            mamba_num_heads=2,
            mamba_head_dim=16,
            mamba_proj_bias=False,
            ssm_state_size=8,
            conv_kernel=4,
            n_groups=2,
            mlp_bias=False,
            layer_norm_epsilon=1e-5,
            use_bias=False,
            use_conv_bias=True,
            hybrid_override_pattern=["M", "-", "M", "*", "-"],
        )
        model = nemotron_h.Model(args)
        ref_cache = model.make_cache()
        self.assertEqual(len(ref_cache), 3)  # M, M, *
        prefix_ids = [2, 4, 6, 8, 10, 12]
        cont_ids = [14, 16, 18]
        _ = model(mx.array([prefix_ids], dtype=mx.int32), cache=ref_cache)
        mx.eval([c.state for c in ref_cache])

        n_pos = len(prefix_ids)
        hdr = CascadeHeader(
            hidden=32,
            n_mamba=2,
            n_attn=1,
            n_heads=2,
            n_kv_heads=2,
            head_dim=32,
            rope_dim=0,
            ssm_conv_kernel=4,
            ssm_inner_size=32,
            ssm_n_groups=2,
            ssm_state_size=8,
            ssm_n_heads=2,
            ssm_head_dim=16,
            kv_type=CascadeKvType.Q8_0,
            last_hidden_valid=1,
            position_contract=b"engine_post_rope",
            layer_pattern=b"M-M*-",
        )
        mamba_layers = tuple(
            CascadeMambaLayer(
                conv_state=np.asarray(ref_cache[i][0], dtype=np.float32)[0],
                ssm_state=np.asarray(ref_cache[i][1], dtype=np.float32)[0],
            )
            for i in (0, 1)
        )
        k_mx, v_mx = ref_cache[2].keys_and_values()
        k_t = np.transpose(np.asarray(k_mx, dtype=np.float32)[0], (1, 0, 2))
        v_t = np.transpose(np.asarray(v_mx, dtype=np.float32)[0], (1, 0, 2))
        page = CascadeStatePage(
            envelope=HybridEnvelope(
                magic=CHSP_MAGIC,
                version=1,
                flags=0,
                header_bytes=HYBRID_ENVELOPE_BYTES
                + 58
                + len(hdr.position_contract)
                + len(hdr.layer_pattern),
                payload_bytes=0,
                n_pos=n_pos,
                tmax=128,
                model_fingerprint=_fp(5),
                tokenizer_fingerprint=_fp(6),
                adapter_fingerprint=_fp(7),
                prefix_token_sha256=_fp(8),
            ),
            header=hdr,
            mamba_layers=mamba_layers,
            attn_layers=(
                CascadeAttnLayer(
                    k_bytes=encode_hybrid_kv_tensor(k_t, CascadeKvType.Q8_0),
                    v_bytes=encode_hybrid_kv_tensor(v_t, CascadeKvType.Q8_0),
                ),
            ),
            last_hidden=np.zeros((32,), dtype=np.float32),
        )

        ref_logits = model(mx.array([cont_ids], dtype=mx.int32), cache=ref_cache)
        mx.eval(ref_logits)
        ref_np = np.asarray(ref_logits, dtype=np.float32)

        for q in (HybridRecurrentQuant.FP32, HybridRecurrentQuant.INT8_G32):
            blob = encode_chsp(page, q)
            parsed = parse_chsp(blob)
            fresh_cache = model.make_cache()
            res = hydrate_prompt_cache(model, fresh_cache, parsed)
            self.assertEqual(res.recurrent_layers, (0, 1))
            self.assertEqual(res.populated_layers, (2,))
            for i in (0, 1):
                self.assertEqual(fresh_cache[i][1].dtype, mx.float32)
            self.assertEqual(fresh_cache[2].offset, n_pos)
            got_logits = model(mx.array([cont_ids], dtype=mx.int32), cache=fresh_cache)
            mx.eval(got_logits)
            got_np = np.asarray(got_logits, dtype=np.float32)
            self.assertGreater(_cosine(ref_np, got_np), 0.9999)
            self.assertEqual(
                np.argmax(ref_np, axis=-1).tolist(),
                np.argmax(got_np, axis=-1).tolist(),
            )


class TestMongrelKVFailClosedSecurity(unittest.TestCase):
    """Fail-closed negative, corruption, fingerprint, path, and isolation tests."""

    def _sample_mkkv_v2(self) -> bytes:
        rng = np.random.default_rng(3)
        layers_kv = {
            lid: (
                rng.normal(0.0, 0.5, size=(2, 2, 512)).astype(np.float32),
                rng.normal(0.0, 0.5, size=(2, 2, 512)).astype(np.float32),
            )
            for lid in (5, 11, 17, 23)
        }
        return encode_mkkv_v2(
            scope="fa_5_11_17_23",
            n_tokens=2,
            layers_kv=layers_kv,
            layer_quants={
                5: KvQuantKind.INT4_G32,
                11: KvQuantKind.INT4_G32,
                17: KvQuantKind.INT4_G32,
                23: KvQuantKind.INT8_G32,
            },
            strict_bolt_geometry=True,
        )

    def test_corrupt_crc_truncated_trailing_magic_version(self):
        blob = self._sample_mkkv_v2()
        good_crc = compute_crc32(blob)
        self.assertEqual(verify_crc32(blob, good_crc), good_crc)
        with self.assertRaises(MongrelKVIntegrityError):
            verify_crc32(blob, good_crc ^ 1)

        # Truncation & trailing bytes fail closed.
        for cut in (0, 3, 19, MKKV_HEADER_BYTES + 10, len(blob) - 1):
            with self.assertRaises(MongrelKVValidationError):
                parse_mongrelkv_page(blob[:cut])
        with self.assertRaises(MongrelKVValidationError):
            parse_mongrelkv_page(blob + b"\x00")

        # Wrong magic / version / v2 quant sentinel / v2 layer_quant_id == 0 / non-zero flags.
        bad_magic = b"NOPE" + blob[4:]
        with self.assertRaises(MongrelKVValidationError):
            parse_mongrelkv_page(bad_magic)
        bad_ver = blob[:4] + struct.pack("<H", 3) + blob[6:]
        with self.assertRaises(MongrelKVValidationError):
            parse_mkkv(bad_ver)
        bad_v2_q = blob[:7] + b"\x01" + blob[8:]
        with self.assertRaises(MongrelKVValidationError):
            parse_mkkv(bad_v2_q)
        bad_v2_lq0 = bytearray(blob)
        bad_v2_lq0[MKKV_HEADER_BYTES + 4] = 0
        with self.assertRaises(MongrelKVValidationError):
            parse_mkkv(bytes(bad_v2_lq0))
        bad_flags = blob[:18] + struct.pack("<H", 1) + blob[20:]
        with self.assertRaises(MongrelKVValidationError):
            parse_mkkv(bad_flags)

        # Cross-family magic dispatch fails closed.
        mhsp_b = encode_mhsp(_build_rust_parity_mhsp(), HybridRecurrentQuant.FP32)
        chsp_b = encode_chsp(_build_rust_parity_chsp(), HybridRecurrentQuant.FP32)
        with self.assertRaises(MongrelKVValidationError):
            parse_chsp(mhsp_b)
        with self.assertRaises(MongrelKVValidationError):
            parse_mhsp(chsp_b)
        with self.assertRaises(MongrelKVValidationError):
            parse_mhsp(blob)

    def test_nan_inf_and_adversarial_int8_g32_rejected(self):
        # MKKV BF16 NaN (0x7FC0) and FP16 scale Inf (0x7C00) rejected.
        layers_kv = {
            lid: (
                np.zeros((1, 2, 64), dtype=np.float32),
                np.zeros((1, 2, 64), dtype=np.float32),
            )
            for lid in (5, 11, 17, 23)
        }
        bf16_blob = bytearray(
            encode_mkkv_v1(
                scope="fa_5_11_17_23",
                quant=KvQuantKind.BF16,
                n_tokens=1,
                layers_kv=layers_kv,
            )
        )
        bf16_blob[MKKV_HEADER_BYTES + 22 : MKKV_HEADER_BYTES + 24] = struct.pack(
            "<H", 0x7FC0
        )
        with self.assertRaises(MongrelKVValidationError):
            parse_mkkv(bytes(bf16_blob))

        q8_blob = bytearray(
            encode_mkkv_v1(
                scope="fa_5_11_17_23",
                quant=KvQuantKind.INT8_G32,
                n_tokens=1,
                layers_kv=layers_kv,
            )
        )
        # First layer scales start at header(20) + desc(22) + k_data(128) + v_data(128).
        sc_off = MKKV_HEADER_BYTES + 22 + 128 + 128
        q8_blob[sc_off : sc_off + 2] = struct.pack("<H", 0x7C00)
        with self.assertRaises(MongrelKVValidationError):
            parse_mkkv(bytes(q8_blob))

        # Adversarial Int8Group32 recurrent state decode bytes all fail closed.
        for bad_raw in (
            bytes([0x00, 0x80, 0x00, 0x00]),  # -0.0 negative scale
            bytes([0x01, 0x80, 0x01, 0x00]),  # negative subnormal scale
            bytes([0x00, 0x7C, 0x01, 0x00]),  # +Inf scale
            bytes([0x00, 0x7E, 0x01, 0x00]),  # NaN scale
            bytes([0x00, 0x00, 0x01, 0x00]),  # zero scale with non-zero q
            bytes([0x00, 0x3C, 0x80, 0x00]),  # non-canonical q == -128
        ):
            with self.assertRaises(MongrelKVValidationError):
                dequantize_recurrent_state(bad_raw, 2, HybridRecurrentQuant.INT8_G32)

        # Non-finite BF16 (+Inf = 0x7F80) and RNE BF16 overflow rejected.
        with self.assertRaises(MongrelKVValidationError):
            dequantize_recurrent_state(b"\x80\x7f", 1, HybridRecurrentQuant.BF16)
        f32_bf16_ov = struct.unpack("<f", struct.pack("<I", 0x7F7F8000))[0]
        with self.assertRaises(MongrelKVValidationError):
            quantize_recurrent_state([f32_bf16_ov], HybridRecurrentQuant.BF16)

        # CHSP kv_type 2 (F32) and MHSP enable_thinking=1 rejected.
        chsp_b = bytearray(
            encode_chsp(_build_rust_parity_chsp(), HybridRecurrentQuant.FP32)
        )
        chsp_b[HYBRID_ENVELOPE_BYTES + 52] = 2  # kv_type = 2 (F32)
        with self.assertRaises(MongrelKVValidationError):
            parse_chsp(bytes(chsp_b))
        mhsp_b = bytearray(
            encode_mhsp(_build_rust_parity_mhsp(), HybridRecurrentQuant.FP32)
        )
        mhsp_b[6:8] = struct.pack("<H", HYBRID_FLAG_ENABLE_THINKING)
        with self.assertRaises(MongrelKVValidationError):
            parse_mhsp(bytes(mhsp_b))

    def test_crafted_huge_layer_counts_rejected_before_alloc(self):
        mhsp_b = bytearray(
            encode_mhsp(_build_rust_parity_mhsp(), HybridRecurrentQuant.FP32)
        )
        mhsp_b[HYBRID_ENVELOPE_BYTES + 4 : HYBRID_ENVELOPE_BYTES + 8] = struct.pack(
            "<I", 0xFFFFFFFF
        )
        with self.assertRaises(MongrelKVValidationError):
            parse_mhsp(bytes(mhsp_b))

        chsp_b = bytearray(
            encode_chsp(_build_rust_parity_chsp(), HybridRecurrentQuant.FP32)
        )
        chsp_b[HYBRID_ENVELOPE_BYTES + 4 : HYBRID_ENVELOPE_BYTES + 8] = struct.pack(
            "<I", 100_000
        )
        with self.assertRaises(MongrelKVValidationError):
            parse_chsp(bytes(chsp_b))

    def test_mhsp_chsp_join_buffers_parity_and_mutable_view_safety(self):
        from dataclasses import replace
        from unittest.mock import patch
        import mongrelkv_mlx.codec as codec_mod

        mhsp_seed = _build_rust_parity_mhsp()
        chsp_seed = _build_rust_parity_chsp()

        # 1. Offset-sliced memoryview(bytes), bytearray, read-only memoryview over
        #    mutable bytearray, post-encode mutation isolation, and all 9
        #    (src_quant -> dst_quant) lazy re-encode conversions.
        for src_q in HybridRecurrentQuant:
            ref_m_src = encode_mhsp(mhsp_seed, src_q)
            ref_c_src = encode_chsp(chsp_seed, src_q)
            lazy_m = parse_mhsp(ref_m_src, decode_recurrent_states=False)
            lazy_c = parse_chsp(ref_c_src, decode_recurrent_states=False)

            backed_mutables = []
            mut_layers = []
            for layer in lazy_m.layers:
                k = None
                v = None
                if layer.k_bytes is not None:
                    k_buf = bytearray(layer.k_bytes)
                    backed_mutables.append(k_buf)
                    k = k_buf
                if layer.v_bytes is not None:
                    v_buf = bytearray(layer.v_bytes)
                    backed_mutables.append(v_buf)
                    v = memoryview(v_buf).toreadonly()
                gdn = layer.gdn
                if gdn is not None and gdn.raw_state_bytes is not None:
                    raw_b = bytes(gdn.raw_state_bytes)
                    padded = b"\xaa\xbb\xcc" + raw_b + b"\xdd\xee"
                    raw_mv = memoryview(padded)[3 : 3 + len(raw_b)]
                    gdn = replace(gdn, raw_state_bytes=raw_mv)
                mut_layers.append(replace(layer, k_bytes=k, v_bytes=v, gdn=gdn))
            mut_m = replace(lazy_m, layers=tuple(mut_layers))

            mut_mamba = []
            for ml in lazy_c.mamba_layers:
                if ml.raw_state_bytes is not None:
                    raw_b = bytes(ml.raw_state_bytes)
                    padded = b"\x11\x22" + raw_b + b"\x33"
                    mv = memoryview(padded)[2 : 2 + len(raw_b)]
                    mut_mamba.append(replace(ml, raw_state_bytes=mv))
                else:
                    mut_mamba.append(ml)
            mut_attn = []
            for al in lazy_c.attn_layers:
                kb = bytearray(al.k_bytes)
                vb = bytearray(al.v_bytes)
                backed_mutables.extend([kb, vb])
                mut_attn.append(
                    replace(al, k_bytes=kb, v_bytes=memoryview(vb).toreadonly())
                )
            mut_c = replace(
                lazy_c, mamba_layers=tuple(mut_mamba), attn_layers=tuple(mut_attn)
            )

            encoded_outputs = []
            for dst_q in HybridRecurrentQuant:
                exp_m = (
                    encode_mhsp(mhsp_seed, dst_q)
                    if dst_q == src_q
                    else encode_mhsp(
                        parse_mhsp(ref_m_src, decode_recurrent_states=True), dst_q
                    )
                )
                got_m = encode_mhsp(mut_m, dst_q)
                self.assertEqual(got_m, exp_m)
                encoded_outputs.append((got_m, hashlib.sha256(got_m).hexdigest()))

                exp_c = (
                    encode_chsp(chsp_seed, dst_q)
                    if dst_q == src_q
                    else encode_chsp(
                        parse_chsp(ref_c_src, decode_recurrent_states=True), dst_q
                    )
                )
                got_c = encode_chsp(mut_c, dst_q)
                self.assertEqual(got_c, exp_c)
                encoded_outputs.append((got_c, hashlib.sha256(got_c).hexdigest()))

            # Post-encode mutation of caller-owned bytearrays must not alter returned bytes.
            for buf in backed_mutables:
                for i in range(len(buf)):
                    buf[i] ^= 0xFF
            for blob_bytes, before_sha in encoded_outputs:
                self.assertEqual(hashlib.sha256(blob_bytes).hexdigest(), before_sha)

        # 2. bytes subclass overriding __len__ must never bypass payload-length or cap checks.
        class HalfLenBytes(bytes):
            def __len__(self) -> int:
                return super().__len__() // 2

        base_c = parse_chsp(encode_chsp(chsp_seed, HybridRecurrentQuant.FP32))
        orig_k = bytes(base_c.attn_layers[0].k_bytes)
        bad_double_k = HalfLenBytes(orig_k + orig_k)
        bad_c_double = replace(
            base_c,
            attn_layers=(
                replace(base_c.attn_layers[0], k_bytes=bad_double_k),
                *base_c.attn_layers[1:],
            ),
        )
        with self.assertRaises(MongrelKVValidationError):
            encode_chsp(bad_c_double, HybridRecurrentQuant.FP32)

        class LyingLenBytes(bytes):
            def __len__(self) -> int:
                return 1

        lying_k = LyingLenBytes(orig_k)
        lying_c = replace(
            base_c,
            attn_layers=(
                replace(base_c.attn_layers[0], k_bytes=lying_k),
                *base_c.attn_layers[1:],
            ),
        )
        expected_c_fp32 = encode_chsp(chsp_seed, HybridRecurrentQuant.FP32)
        self.assertEqual(
            encode_chsp(lying_c, HybridRecurrentQuant.FP32), expected_c_fp32
        )
        with patch.object(codec_mod, "MAX_HYBRID_PAGE_BYTES", len(expected_c_fp32) - 1):
            with self.assertRaises(MongrelKVValidationError):
                encode_chsp(lying_c, HybridRecurrentQuant.FP32)

        # 3. bytearray subclass overriding __bytes__ must emit raw C buffer bytes.
        class CustomBytesBytearray(bytearray):
            def __bytes__(self) -> bytes:
                return b"X" * len(self)

        custom_c = replace(
            base_c,
            attn_layers=(
                replace(base_c.attn_layers[0], k_bytes=CustomBytesBytearray(orig_k)),
                *base_c.attn_layers[1:],
            ),
        )
        self.assertEqual(
            encode_chsp(custom_c, HybridRecurrentQuant.FP32), expected_c_fp32
        )

        base_m = parse_mhsp(encode_mhsp(mhsp_seed, HybridRecurrentQuant.FP32))
        expected_m_fp32 = encode_mhsp(mhsp_seed, HybridRecurrentQuant.FP32)
        m_layers = list(base_m.layers)
        for idx, layer in enumerate(m_layers):
            if layer.k_bytes is not None:
                m_layers[idx] = replace(
                    layer, k_bytes=CustomBytesBytearray(bytes(layer.k_bytes))
                )
                break
        custom_m = replace(base_m, layers=tuple(m_layers))
        self.assertEqual(
            encode_mhsp(custom_m, HybridRecurrentQuant.FP32), expected_m_fp32
        )
        with patch.object(codec_mod, "MAX_HYBRID_PAGE_BYTES", len(expected_m_fp32) - 1):
            with self.assertRaises(MongrelKVValidationError):
                encode_mhsp(custom_m, HybridRecurrentQuant.FP32)

        lazy_c_fp32 = parse_chsp(expected_c_fp32, decode_recurrent_states=False)
        lying_c_fp32 = replace(
            lazy_c_fp32,
            mamba_layers=tuple(
                replace(ml, raw_state_bytes=LyingLenBytes(bytes(ml.raw_state_bytes)))
                for ml in lazy_c_fp32.mamba_layers
            ),
        )
        self.assertEqual(
            encode_chsp(lying_c_fp32, HybridRecurrentQuant.FP32), expected_c_fp32
        )
        expected_c_bf16 = encode_chsp(chsp_seed, HybridRecurrentQuant.BF16)
        lazy_c_bf16 = parse_chsp(expected_c_bf16, decode_recurrent_states=False)
        lying_c_bf16 = replace(
            lazy_c_bf16,
            mamba_layers=tuple(
                replace(ml, raw_state_bytes=LyingLenBytes(bytes(ml.raw_state_bytes)))
                for ml in lazy_c_bf16.mamba_layers
            ),
        )
        expected_bf16_to_fp32 = encode_chsp(
            parse_chsp(expected_c_bf16, decode_recurrent_states=True),
            HybridRecurrentQuant.FP32,
        )
        self.assertEqual(
            encode_chsp(lying_c_bf16, HybridRecurrentQuant.FP32), expected_bf16_to_fp32
        )

        # 4. Wider-itemsize, 2D, strided, and released memoryviews must fail closed.
        n_k = len(orig_k)
        released_mv = memoryview(bytes(n_k))
        released_mv.release()
        bad_views = [
            memoryview(bytes(n_k * 2)).cast("H"),
            memoryview(bytes(n_k * 2)).cast("B", (n_k, 2)),
            memoryview(bytes(n_k * 2))[::2],
            released_mv,
        ]
        for bad_mv in bad_views:
            bad_c = replace(
                base_c,
                attn_layers=(
                    replace(base_c.attn_layers[0], k_bytes=bad_mv),
                    *base_c.attn_layers[1:],
                ),
            )
            with self.assertRaises(MongrelKVValidationError):
                encode_chsp(bad_c, HybridRecurrentQuant.FP32)

        kv_idx = next(
            i for i, layer in enumerate(base_m.layers) if layer.k_bytes is not None
        )
        n_mk = len(base_m.layers[kv_idx].k_bytes)
        released_mk = memoryview(bytes(n_mk))
        released_mk.release()
        bad_mhsp_views = [
            memoryview(bytes(n_mk * 2)).cast("H"),
            memoryview(bytes(n_mk * 2)).cast("B", (n_mk, 2)),
            memoryview(bytes(n_mk * 2))[::2],
            released_mk,
        ]
        for mv_m in bad_mhsp_views:
            ml_bad = list(base_m.layers)
            ml_bad[kv_idx] = replace(ml_bad[kv_idx], k_bytes=mv_m)
            with self.assertRaises(MongrelKVValidationError):
                encode_mhsp(
                    replace(base_m, layers=tuple(ml_bad)), HybridRecurrentQuant.FP32
                )

    def test_manifest_crc32_system_prompt_and_base_fingerprint_enforcement(self):
        blob = self._sample_mkkv_v2()
        raw_text = b"synthetic memory page evidence\n"
        sys_sha = compute_system_prompt_sha256("You are a concise assistant.")
        base_fp = hashlib.sha256(b"bolt-e4b-base-v2").hexdigest()

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            page_path = root / "doc1.mkkv"
            raw_path = root / "doc1.raw"
            man_path = root / "doc1.manifest.json"
            page_path.write_bytes(blob)
            raw_path.write_bytes(raw_text)
            manifest = _canon_manifest(
                content_hash=compute_sha256_hex(raw_text),
                checksum=compute_combined_page_checksum(raw_text, blob),
                representation_kind="mongrel_kv",
                layer_set=[5, 11, 17, 23],
                dtype="mixed_v2",
                quantization="mixed_v2",
                system_prompt_sha256=sys_sha,
                base_fingerprint={
                    "schema": BASE_FINGERPRINT_SCHEMA_V2,
                    "vo_basis_sha256": base_fp,
                },
                enable_thinking=False,
            )
            man_path.write_text(json.dumps(manifest), encoding="utf-8")

            loaded = load_mongrelkv_page(
                "doc1.mkkv",
                allowed_dir=root,
                expected_crc32=compute_crc32(blob),
                expected_sha256=compute_sha256_hex(blob),
                expected_system_prompt_sha256=sys_sha,
                expected_base_fingerprint=base_fp,
                strict_bolt_geometry=True,
            )
            self.assertEqual(loaded.crc32, compute_crc32(blob))
            self.assertEqual(loaded.system_prompt_sha256, sys_sha)
            self.assertEqual(loaded.base_fingerprint, base_fp)

            # Wrong system_prompt_sha256 fails closed.
            with self.assertRaises(MongrelKVSecurityError):
                load_mongrelkv_page(
                    "doc1.mkkv",
                    allowed_dir=root,
                    expected_system_prompt_sha256=compute_system_prompt_sha256("wrong"),
                )
            # Wrong base_fingerprint fails closed.
            with self.assertRaises(MongrelKVSecurityError):
                load_mongrelkv_page(
                    "doc1.mkkv",
                    allowed_dir=root,
                    expected_base_fingerprint=hashlib.sha256(b"other").hexdigest(),
                )
            # Corrupt combined checksum fails closed.
            bad_man = dict(manifest, checksum="0" * 64)
            man_path.write_text(json.dumps(bad_man), encoding="utf-8")
            with self.assertRaises(MongrelKVIntegrityError):
                load_mongrelkv_page("doc1.mkkv", allowed_dir=root)
            # Unsigned alias fields (payload_crc32 / payload_sha256 / vo_basis_sha256) fail closed!
            for alias_k, alias_v in (
                ("payload_crc32", f"{compute_crc32(blob):08x}"),
                ("payload_sha256", compute_sha256_hex(blob)),
                ("vo_basis_sha256", base_fp),
                ("scope", "fa_5_11_17_23"),
            ):
                alias_man = dict(manifest, **{alias_k: alias_v})
                man_path.write_text(json.dumps(alias_man), encoding="utf-8")
                with self.assertRaises(MongrelKVSecurityError):
                    load_mongrelkv_page("doc1.mkkv", allowed_dir=root)

            # Missing manifest fails closed when system_prompt_sha256 or base_fingerprint required.
            man_path.unlink()
            with self.assertRaises(MongrelKVSecurityError):
                load_mongrelkv_page(
                    "doc1.mkkv", allowed_dir=root, expected_system_prompt_sha256=sys_sha
                )
            with self.assertRaises(MongrelKVSecurityError):
                load_mongrelkv_page(
                    "doc1.mkkv", allowed_dir=root, expected_base_fingerprint=base_fp
                )

    def test_path_traversal_and_symlink_escape_rejected(self):
        blob = self._sample_mkkv_v2()
        with tempfile.TemporaryDirectory() as outer:
            allowed = Path(outer) / "pages"
            allowed.mkdir()
            secret = Path(outer) / "secret.mkkv"
            secret.write_bytes(blob)
            link = allowed / "escape.mkkv"
            link.symlink_to(secret)

            for bad in (
                "../secret.mkkv",
                str(secret),
                "escape.mkkv",
                "a\\b.mkkv",
                "x\x00.mkkv",
                "",
            ):
                with self.assertRaises(MongrelKVSecurityError):
                    resolve_mongrelkv_page_path(bad, allowed)

    def test_out_of_range_and_layer_type_mismatch_fail_closed(self):
        blob = self._sample_mkkv_v2()
        page = parse_mkkv(blob, strict_bolt_geometry=True)

        # Out-of-range layer index (only 12 cache slots, page has layer 23).
        short_cache = [KVCache() for _ in range(12)]
        with self.assertRaises(MongrelKVCompatibilityError):
            hydrate_prompt_cache(None, short_cache, page)

        # Layer-type mismatch: global layer 5 aimed at RotatingKVCache or ArraysCache.
        wrong_cache = [RotatingKVCache(512) for _ in range(24)]
        with self.assertRaises(MongrelKVCompatibilityError):
            hydrate_prompt_cache(None, wrong_cache, page)
        wrong_cache2 = [ArraysCache(2) for _ in range(24)]
        with self.assertRaises(MongrelKVCompatibilityError):
            hydrate_prompt_cache(None, wrong_cache2, page)

        # Non-zero pos_offset rejected for scopes with local SWA layers.
        rng = np.random.default_rng(7)
        local_blob = encode_mkkv_v1(
            scope="fa_plus_22",
            quant=KvQuantKind.BF16,
            n_tokens=2,
            layers_kv={
                lid: (
                    rng.normal(
                        0.0, 0.2, size=(2, 2, 512 if is_global_layer(lid) else 256)
                    ).astype(np.float32),
                    rng.normal(
                        0.0, 0.2, size=(2, 2, 512 if is_global_layer(lid) else 256)
                    ).astype(np.float32),
                )
                for lid in SCOPE_LAYERS["fa_plus_22"]
            },
        )
        local_page = parse_mkkv(local_blob)
        full_cache = [
            KVCache() if is_global_layer(i) else RotatingKVCache(512) for i in range(24)
        ]
        with self.assertRaises(MongrelKVCompatibilityError):
            hydrate_prompt_cache(None, full_cache, local_page, pos_offset=4)

        # Non-zero pos_offset rejected for MHSP and CHSP.
        mhsp_page = parse_mhsp(encode_mhsp(_build_rust_parity_mhsp()))
        with self.assertRaises(MongrelKVCompatibilityError):
            hydrate_prompt_cache(
                None,
                [CacheList(KVCache(), KVCache()), ArraysCache(4)],
                mhsp_page,
                pos_offset=2,
            )
        chsp_page = parse_chsp(encode_chsp(_build_rust_parity_chsp()))
        with self.assertRaises(MongrelKVCompatibilityError):
            hydrate_prompt_cache(
                None,
                [ArraysCache(2), ArraysCache(2), KVCache()],
                chsp_page,
                pos_offset=2,
            )

        # Cache-key isolation helper produces strictly distinct keys across tenants/prompts/pages.
        h1 = compute_sha256_hex(b"page-a")
        h2 = compute_sha256_hex(b"page-b")
        s1 = compute_system_prompt_sha256("sys-1")
        s2 = compute_system_prompt_sha256("sys-2")
        k_a1 = compute_mongrelkv_cache_key(
            model_key="m", page_sha256=h1, system_prompt_sha256=s1, tenant_id="t1"
        )
        k_a2 = compute_mongrelkv_cache_key(
            model_key="m", page_sha256=h1, system_prompt_sha256=s1, tenant_id="t2"
        )
        k_s2 = compute_mongrelkv_cache_key(
            model_key="m", page_sha256=h1, system_prompt_sha256=s2, tenant_id="t1"
        )
        k_b1 = compute_mongrelkv_cache_key(
            model_key="m", page_sha256=h2, system_prompt_sha256=s1, tenant_id="t1"
        )
        self.assertEqual(len({k_a1, k_a2, k_s2, k_b1}), 4)


class TestStandaloneMongrelKVMlxPackaging(unittest.TestCase):
    """Verify standalone CLI, server wrapper, and stock unmodified mlx-lm operation."""

    def test_stock_mlx_lm_environment_when_requested(self):
        if os.environ.get("MONGRELKV_EXPECT_STOCK_MLX_LM") == "1":
            self.assertIsNone(importlib.util.find_spec("mlx_lm.models.mongrelkv"))
        # Public package exports work cleanly without any mlx_lm modifications.
        import mongrelkv_mlx

        self.assertEqual(mongrelkv_mlx.__version__, "0.2.0")

    def test_standalone_cli_parser_and_generate_with_mongrelkv(self):
        parser = setup_generate_arg_parser()
        defaults = parser.parse_args([])
        self.assertIsNone(defaults.mongrel_kv_page)
        self.assertEqual(defaults.mongrel_kv_pos_offset, 0)
        self.assertIsNone(defaults.mongrel_kv_system_prompt_sha256)
        self.assertIsNone(defaults.mongrel_kv_base_fingerprint)

        parsed = parser.parse_args(
            [
                "--mongrel-kv-page",
                "/tmp/doc.mkkv",
                "--mongrel-kv-pos-offset",
                "16",
                "--mongrel-kv-system-prompt-sha256",
                "a" * 64,
                "--mongrel-kv-base-fingerprint",
                "b" * 64,
            ]
        )
        self.assertEqual(parsed.mongrel_kv_page, "/tmp/doc.mkkv")
        self.assertEqual(parsed.mongrel_kv_pos_offset, 16)
        self.assertEqual(parsed.mongrel_kv_system_prompt_sha256, "a" * 64)
        self.assertEqual(parsed.mongrel_kv_base_fingerprint, "b" * 64)

        # End-to-end real MLX execution through generate_with_mongrelkv on nemotron_h.
        mx.random.seed(41)
        args_cfg = nemotron_h.ModelArgs(
            model_type="nemotron_h",
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            max_position_embeddings=128,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=32,
            attention_bias=False,
            mamba_num_heads=2,
            mamba_head_dim=16,
            mamba_proj_bias=False,
            ssm_state_size=8,
            conv_kernel=4,
            n_groups=2,
            mlp_bias=False,
            layer_norm_epsilon=1e-5,
            use_bias=False,
            use_conv_bias=True,
            hybrid_override_pattern=["M", "-", "M", "*", "-"],
        )
        model = nemotron_h.Model(args_cfg)
        pref_cache = model.make_cache()
        _ = model(mx.array([[5, 6, 7, 8]], dtype=mx.int32), cache=pref_cache)
        mx.eval([c.state for c in pref_cache])
        hdr = CascadeHeader(
            hidden=32,
            n_mamba=2,
            n_attn=1,
            n_heads=2,
            n_kv_heads=2,
            head_dim=32,
            rope_dim=0,
            ssm_conv_kernel=4,
            ssm_inner_size=32,
            ssm_n_groups=2,
            ssm_state_size=8,
            ssm_n_heads=2,
            ssm_head_dim=16,
            kv_type=CascadeKvType.F16,
            last_hidden_valid=1,
            position_contract=b"engine_post_rope",
            layer_pattern=b"M-M*-",
        )
        k_mx, v_mx = pref_cache[2].keys_and_values()
        chsp_blob = encode_chsp(
            CascadeStatePage(
                envelope=HybridEnvelope(
                    magic=CHSP_MAGIC,
                    version=1,
                    flags=0,
                    header_bytes=HYBRID_ENVELOPE_BYTES
                    + 58
                    + len(hdr.position_contract)
                    + len(hdr.layer_pattern),
                    payload_bytes=0,
                    n_pos=4,
                    tmax=128,
                    model_fingerprint=_fp(1),
                    tokenizer_fingerprint=_fp(2),
                    adapter_fingerprint=_fp(3),
                    prefix_token_sha256=_fp(4),
                ),
                header=hdr,
                mamba_layers=tuple(
                    CascadeMambaLayer(
                        conv_state=np.asarray(pref_cache[i][0], dtype=np.float32)[0],
                        ssm_state=np.asarray(pref_cache[i][1], dtype=np.float32)[0],
                    )
                    for i in (0, 1)
                ),
                attn_layers=(
                    CascadeAttnLayer(
                        k_bytes=encode_hybrid_kv_tensor(
                            np.transpose(
                                np.asarray(k_mx, dtype=np.float32)[0], (1, 0, 2)
                            ),
                            CascadeKvType.F16,
                        ),
                        v_bytes=encode_hybrid_kv_tensor(
                            np.transpose(
                                np.asarray(v_mx, dtype=np.float32)[0], (1, 0, 2)
                            ),
                            CascadeKvType.F16,
                        ),
                    ),
                ),
                last_hidden=np.zeros((32,), dtype=np.float32),
            ),
            HybridRecurrentQuant.INT8_G32,
        )

        class _FakeDetokenizer:
            def __init__(self):
                self.last_segment = ""

            def reset(self):
                self.last_segment = ""

            def add_token(self, tok):
                self.last_segment = f"t{tok}"

            def finalize(self):
                self.last_segment = ""

        class _FakeTokenizer(TokenizerWrapper):
            def __init__(self):
                self._detokenizer = _FakeDetokenizer()

            has_chat_template = False
            has_thinking = False
            has_tool_calling = False
            tool_parser = None
            eos_token_ids = {63}
            bos_token = None
            structural_markers = ()
            response_transitions = {}
            response_initial_state = None

            @property
            def detokenizer(self):
                return _FakeDetokenizer()

            def encode(self, text, add_special_tokens=True):
                return [1, 2, 3]

        with tempfile.TemporaryDirectory() as td:
            page_path = Path(td) / "cascade.chsp"
            page_path.write_bytes(chsp_blob)
            text, hydration = generate_with_mongrelkv(
                model,
                _FakeTokenizer(),
                "hello",
                page_path,
                max_tokens=2,
                return_hydration=True,
            )
            self.assertIsInstance(text, str)
            self.assertEqual(hydration.format, "chsp_v2")
            self.assertEqual(hydration.n_tokens, 4)

    def _make_handler(self, *, mongrel_kv_dir=None, mongrel_kv_page=None, body=None):
        handler = MongrelKVAPIHandler.__new__(MongrelKVAPIHandler)
        cli_args = SimpleNamespace(
            mongrel_kv_dir=mongrel_kv_dir,
            mongrel_kv_page=mongrel_kv_page,
            mongrel_kv_system_prompt_sha256=None,
            mongrel_kv_base_fingerprint=None,
            kv_bits=None,
            num_draft_tokens=0,
            max_tokens=16,
            temp=0.0,
            top_p=1.0,
            top_k=0,
            min_p=0.0,
            allowed_origins=["*"],
        )
        handler.response_generator = SimpleNamespace(cli_args=cli_args)
        handler.headers = {}
        handler.body = dict(body or {})
        handler.stream = False
        handler.max_tokens = 16
        handler.temperature = 0.0
        handler.top_p = 1.0
        handler.top_k = 0
        handler.min_p = 0.0
        handler.num_draft_tokens = 0
        handler.repetition_penalty = 0.0
        handler.repetition_context_size = 20
        handler.presence_penalty = 0.0
        handler.presence_context_size = 20
        handler.frequency_penalty = 0.0
        handler.frequency_context_size = 20
        handler.logprobs = False
        handler.top_logprobs = -1
        handler.xtc_probability = 0.0
        handler.xtc_threshold = 0.1
        handler.requested_model = "default_model"
        handler.requested_draft_model = "default_model"
        handler.adapter = None
        handler.seed = None
        handler.logit_bias = None
        handler.stop = None
        handler.chat_template_kwargs = None
        handler.stream_options = None
        handler.mongrel_kv_args = None
        return handler

    def test_standalone_server_allowlist_do_post_and_http_400_rewrite(self):
        srv_parser = setup_server_arg_parser()
        defaults = srv_parser.parse_args([])
        self.assertIsNone(defaults.mongrel_kv_page)
        self.assertIsNone(defaults.mongrel_kv_dir)

        # No-op when unset.
        h_noop = self._make_handler()
        h_noop.validate_model_parameters()
        self.assertIsNone(h_noop.mongrel_kv_args)

        # Disabled when --mongrel-kv-dir unset.
        h_disabled = self._make_handler(body={"mongrel_kv_page": "doc.mkkv"})
        with self.assertRaises(ValueError):
            h_disabled.validate_model_parameters()

        # Real do_POST traversal returns HTTP 400 (never 500) on stock APIHandler.do_POST.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "ok.mkkv").write_bytes(b"MKKV" + b"\x00" * 32)
            h_ok = self._make_handler(
                mongrel_kv_dir=str(root),
                body={"mongrel_kv_page": "ok.mkkv", "mongrel_kv_pos_offset": 0},
            )
            h_ok.validate_model_parameters()
            self.assertEqual(h_ok.mongrel_kv_args.page, "ok.mkkv")

            h_post = self._make_handler(mongrel_kv_dir=str(root))
            h_post.path = "/v1/completions"
            raw = json.dumps(
                {"prompt": "hi", "mongrel_kv_page": "../escape.mkkv"}
            ).encode()
            h_post.headers = {"Content-Length": str(len(raw))}
            h_post.rfile = io.BytesIO(raw)
            h_post.wfile = io.BytesIO()
            statuses = []
            h_post.send_response = lambda code: statuses.append(code)
            h_post.send_header = lambda *_a: None
            h_post.end_headers = lambda: None
            h_post.do_POST()
            self.assertEqual(statuses, [400])
            self.assertIn(b"safe relative path", h_post.wfile.getvalue())

        # Real _set_completion_headers rewrites MongrelKVError to HTTP 400 while preserving 404 otherwise.
        for exc, expected_code in (
            (MongrelKVSecurityError("bad fp"), 400),
            (RuntimeError("missing model"), 404),
        ):
            h = self._make_handler()
            h.request_id = "cmpl-standalone"
            h.object_type = "text_completion"
            h.mongrel_kv_args = MongrelKVArguments(page="ok.mkkv", from_request=True)
            h.wfile = io.BytesIO()
            codes = []
            h.send_response = lambda code: codes.append(code)
            h.send_header = lambda *_a: None
            h.end_headers = lambda: None

            def _raise_fn(*_a, _exc=exc, **_kw):
                raise _exc

            h.response_generator = SimpleNamespace(
                cli_args=h.response_generator.cli_args,
                generate=_raise_fn,
            )
            req = CompletionRequest("text", "hi", [], None, None)
            h.handle_completion(req, [])
            self.assertEqual(codes, [expected_code])

    def test_standalone_response_generator_isolates_lru_prompt_cache(self):
        mx.random.seed(31)
        args_cfg = nemotron_h.ModelArgs(
            model_type="nemotron_h",
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            max_position_embeddings=128,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=32,
            attention_bias=False,
            mamba_num_heads=2,
            mamba_head_dim=16,
            mamba_proj_bias=False,
            ssm_state_size=8,
            conv_kernel=4,
            n_groups=2,
            mlp_bias=False,
            layer_norm_epsilon=1e-5,
            use_bias=False,
            use_conv_bias=True,
            hybrid_override_pattern=["M", "-", "M", "*", "-"],
        )
        model = nemotron_h.Model(args_cfg)

        class _FakeDetokenizer:
            def __init__(self):
                self.last_segment = ""

            def add_token(self, tok):
                self.last_segment = f"t{tok}"

            def finalize(self):
                self.last_segment = ""

        class _FakeTokenizer(TokenizerWrapper):
            def __init__(self):
                self._detokenizer = _FakeDetokenizer()

            has_chat_template = False
            has_thinking = False
            has_tool_calling = False
            tool_parser = None
            eos_token_ids = {63}
            bos_token = None
            structural_markers = ()
            response_transitions = {}
            response_initial_state = None

            @property
            def detokenizer(self):
                return _FakeDetokenizer()

            def encode(self, text, add_special_tokens=True):
                return [1, 2, 3]

        pref_cache = model.make_cache()
        _ = model(mx.array([[5, 6, 7, 8]], dtype=mx.int32), cache=pref_cache)
        mx.eval([c.state for c in pref_cache])
        hdr = CascadeHeader(
            hidden=32,
            n_mamba=2,
            n_attn=1,
            n_heads=2,
            n_kv_heads=2,
            head_dim=32,
            rope_dim=0,
            ssm_conv_kernel=4,
            ssm_inner_size=32,
            ssm_n_groups=2,
            ssm_state_size=8,
            ssm_n_heads=2,
            ssm_head_dim=16,
            kv_type=CascadeKvType.F16,
            last_hidden_valid=1,
            position_contract=b"engine_post_rope",
            layer_pattern=b"M-M*-",
        )
        k_mx, v_mx = pref_cache[2].keys_and_values()
        chsp_blob = encode_chsp(
            CascadeStatePage(
                envelope=HybridEnvelope(
                    magic=CHSP_MAGIC,
                    version=1,
                    flags=0,
                    header_bytes=HYBRID_ENVELOPE_BYTES
                    + 58
                    + len(hdr.position_contract)
                    + len(hdr.layer_pattern),
                    payload_bytes=0,
                    n_pos=4,
                    tmax=128,
                    model_fingerprint=_fp(1),
                    tokenizer_fingerprint=_fp(2),
                    adapter_fingerprint=_fp(3),
                    prefix_token_sha256=_fp(4),
                ),
                header=hdr,
                mamba_layers=tuple(
                    CascadeMambaLayer(
                        conv_state=np.asarray(pref_cache[i][0], dtype=np.float32)[0],
                        ssm_state=np.asarray(pref_cache[i][1], dtype=np.float32)[0],
                    )
                    for i in (0, 1)
                ),
                attn_layers=(
                    CascadeAttnLayer(
                        k_bytes=encode_hybrid_kv_tensor(
                            np.transpose(
                                np.asarray(k_mx, dtype=np.float32)[0], (1, 0, 2)
                            ),
                            CascadeKvType.F16,
                        ),
                        v_bytes=encode_hybrid_kv_tensor(
                            np.transpose(
                                np.asarray(v_mx, dtype=np.float32)[0], (1, 0, 2)
                            ),
                            CascadeKvType.F16,
                        ),
                    ),
                ),
                last_hidden=np.zeros((32,), dtype=np.float32),
            ),
            HybridRecurrentQuant.INT8_G32,
        )

        with tempfile.TemporaryDirectory() as td:
            page_dir = Path(td)
            (page_dir / "state.chsp").write_bytes(chsp_blob)

            provider = SimpleNamespace(
                model=model,
                tokenizer=_FakeTokenizer(),
                draft_model=None,
                processor=None,
                model_key=("fake-nemotron", None, None),
                is_batchable=True,
                cli_args=SimpleNamespace(
                    prefill_step_size=64,
                    kv_bits=None,
                    kv_group_size=64,
                    quantized_kv_start=5000,
                    mongrel_kv_dir=str(page_dir),
                    mongrel_kv_page=None,
                ),
            )
            lru = LRUPromptCache(max_size=10)
            sentinel_cache = model.make_cache()
            lru.insert_cache(provider.model_key, [1, 2, 3], sentinel_cache)
            self.assertEqual(len(lru), 1)

            rg = MongrelKVResponseGenerator.__new__(MongrelKVResponseGenerator)
            rg.model_provider = provider
            rg.prompt_cache = lru
            rg._is_distributed = False

            gen_args = MongrelKVGenerationArguments(
                model=ModelDescription("default_model", "default_model", None),
                sampling=SamplingArguments(0.0, 1.0, 0, 0.0, 0.0, 0.1),
                logits=LogitsProcessorArguments(None, 0.0, 20, 0.0, 20, 0.0, 20),
                stop_words=[],
                max_tokens=2,
                num_draft_tokens=0,
                logprobs=False,
                top_logprobs=-1,
                seed=None,
                chat_template_kwargs=None,
                mongrel_kv=MongrelKVArguments(page="state.chsp", from_request=True),
            )
            legacy_args = type("args", (object,), {"seed": None})
            self.assertTrue(rg._is_batchable(legacy_args))
            self.assertFalse(rg._is_batchable(gen_args))

            from queue import Queue

            rq = Queue()
            req = CompletionRequest("text", "hello", [], None, None)
            rg._serve_single(
                (rq, req, gen_args), mx.default_stream(mx.default_device())
            )
            items = []
            while not rq.empty():
                items.append(rq.get())
            self.assertFalse(any(isinstance(x, Exception) for x in items), items)
            self.assertEqual(items[0].prompt_cache_count, 0)
            self.assertEqual(len(lru), 1)
            cached, rest = lru.fetch_nearest_cache(provider.model_key, [1, 2, 3])
            self.assertEqual(rest, [])
            self.assertTrue(cached[2].empty())

    def test_base_vo_fingerprint_safetensors(self):
        with tempfile.TemporaryDirectory() as td:
            model_dir = Path(td)
            (model_dir / "config.json").write_text(
                '{"model_type":"gemma4_text"}', encoding="utf-8"
            )
            w = mx.ones((64, 64), dtype=mx.float32)
            mx.save_safetensors(
                str(model_dir / "model.safetensors"),
                {"model.layers.5.self_attn.v_proj.weight": w},
            )
            fp_v2 = compute_base_vo_fingerprint(model_dir)
            fp_v1 = compute_base_vo_fingerprint(model_dir, max_bytes_per_tensor=4096)
            self.assertIsNotNone(fp_v2)
            self.assertEqual(len(fp_v2), 64)
            self.assertNotEqual(fp_v2, fp_v1)

            (model_dir / BASE_FINGERPRINT_FILENAME).write_text(
                json.dumps(
                    {"schema": BASE_FINGERPRINT_SCHEMA_V2, "vo_basis_sha256": fp_v2}
                ),
                encoding="utf-8",
            )
            self.assertEqual(read_base_fingerprint(model_dir)["vo_basis_sha256"], fp_v2)

    def test_mkkv_v1_v2_rust_golden_parity(self):
        def _dyadic_tensor(seed: int) -> np.ndarray:
            n = 2 * 2 * 512
            idx = np.arange(n, dtype=np.int64)
            vals = (
                (((idx * 13 + seed * 7) % 31) - 15).astype(np.float32)
            ) * np.float32(0.0625)
            return vals.reshape(2, 2, 512)

        layers_kv = {
            lid: (_dyadic_tensor(i * 2 + 1), _dyadic_tensor(i * 2 + 2))
            for i, lid in enumerate((5, 11, 17, 23))
        }
        golden = {
            "mkkv_v1_bf16": (
                encode_mkkv_v1(
                    scope="fa_5_11_17_23",
                    quant=KvQuantKind.BF16,
                    n_tokens=2,
                    layers_kv=layers_kv,
                    strict_bolt_geometry=True,
                ),
                32876,
                0x44C8264F,
                "34fcb904eca751da8cbad85d42e866c0ef79eb35148652fad1cabee325701c78",
            ),
            "mkkv_v1_int8_g32": (
                encode_mkkv_v1(
                    scope="fa_5_11_17_23",
                    quant=KvQuantKind.INT8_G32,
                    n_tokens=2,
                    layers_kv=layers_kv,
                    strict_bolt_geometry=True,
                ),
                17516,
                0x7713B94D,
                "5c78d2e399eb0ecda09a1cffb9712b82a4cd2294c2df8667b84d8973ed4755d0",
            ),
            "mkkv_v1_int4_g32": (
                encode_mkkv_v1(
                    scope="fa_5_11_17_23",
                    quant=KvQuantKind.INT4_G32,
                    n_tokens=2,
                    layers_kv=layers_kv,
                    strict_bolt_geometry=True,
                ),
                9324,
                0xC382CF52,
                "f39aca7e5a6e3b8825630eaa76394f4c3626af0006b366aae93d161c0a063d4b",
            ),
            "mkkv_v2_l23q8_restq4": (
                encode_mkkv_v2(
                    scope="fa_5_11_17_23",
                    n_tokens=2,
                    layers_kv=layers_kv,
                    layer_quants={
                        5: KvQuantKind.INT4_G32,
                        11: KvQuantKind.INT4_G32,
                        17: KvQuantKind.INT4_G32,
                        23: KvQuantKind.INT8_G32,
                    },
                    strict_bolt_geometry=True,
                ),
                11380,
                0x28D119FD,
                "4e6c818f4c344ef92cc52278973f6b0fd115e5c4d5d98120a5729c62eb539da2",
            ),
        }
        for name, (blob, exp_len, exp_crc, exp_sha) in golden.items():
            self.assertEqual(len(blob), exp_len, name)
            self.assertEqual(compute_crc32(blob), exp_crc, name)
            self.assertEqual(compute_sha256_hex(blob), exp_sha, name)

    def test_system_prompt_sha256_strict_enforcement_and_structured_content(self):
        rng = np.random.default_rng(71)
        blob = encode_mkkv_v2(
            scope="fa_5_11_17_23",
            n_tokens=2,
            layers_kv={
                lid: (
                    rng.normal(0.0, 0.25, size=(2, 2, 512)).astype(np.float32),
                    rng.normal(0.0, 0.25, size=(2, 2, 512)).astype(np.float32),
                )
                for lid in (5, 11, 17, 23)
            },
            layer_quants={
                5: KvQuantKind.INT4_G32,
                11: KvQuantKind.INT4_G32,
                17: KvQuantKind.INT4_G32,
                23: KvQuantKind.INT8_G32,
            },
        )
        s1 = "You are a strict verifier."
        s1_sha = compute_system_prompt_sha256(s1)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sys.mkkv"
            p.write_bytes(blob)
            (Path(td) / "sys.manifest.json").write_text(
                json.dumps(_canon_manifest(system_prompt_sha256=s1_sha)),
                encoding="utf-8",
            )
            loaded = load_mongrelkv_page(p)
            verify_effective_system_prompt(loaded, s1)
            with self.assertRaises(MongrelKVSecurityError):
                verify_effective_system_prompt(loaded, None)
            with self.assertRaises(MongrelKVSecurityError):
                verify_effective_system_prompt(
                    loaded, "Conflicting", expected_system_prompt_sha256=s1_sha
                )
            self.assertEqual(
                extract_chat_system_prompt(
                    [
                        {
                            "role": "system",
                            "content": [
                                {"type": "text", "text": "You are "},
                                {"type": "text", "text": "a strict verifier."},
                            ],
                        }
                    ]
                ),
                s1,
            )
            with self.assertRaises(MongrelKVSecurityError):
                extract_chat_system_prompt([{"role": "system", "content": 123}])

    def test_standalone_pos_offset_gt_zero_and_local_base_fp_auto_enforce(self):
        mx.random.seed(61)
        layer_types = [
            "full_attention" if i in (5, 11, 17, 23) else "sliding_attention"
            for i in range(24)
        ]
        args_cfg = gemma4_text.ModelArgs(
            model_type="gemma4_text",
            hidden_size=64,
            num_hidden_layers=24,
            intermediate_size=64,
            num_attention_heads=2,
            head_dim=32,
            global_head_dim=64,
            num_key_value_heads=2,
            num_global_key_value_heads=2,
            sliding_window=16,
            vocab_size=64,
            layer_types=layer_types,
            num_kv_shared_layers=0,
            attention_k_eq_v=False,
            rope_parameters={
                "sliding_attention": {"rope_theta": 10000.0, "type": "default"},
                "full_attention": {
                    "rope_theta": 1_000_000.0,
                    "partial_rotary_factor": 0.25,
                    "type": "proportional",
                },
            },
        )
        model = gemma4_text.Model(args_cfg)
        page_tokens = [10, 11, 12]
        page_cache = model.make_cache()
        _ = model(mx.array([page_tokens], dtype=mx.int32), cache=page_cache)
        mx.eval([c.state for c in page_cache])
        layers_kv = {}
        for lid in (5, 11, 17, 23):
            k_mx, v_mx = page_cache[lid].keys_and_values()
            layers_kv[lid] = (
                np.transpose(np.asarray(k_mx, dtype=np.float32)[0], (1, 0, 2)),
                np.transpose(np.asarray(v_mx, dtype=np.float32)[0], (1, 0, 2)),
            )
        mkkv_blob = encode_mkkv_v2(
            scope="fa_5_11_17_23",
            n_tokens=len(page_tokens),
            layers_kv=layers_kv,
            layer_quants={
                5: KvQuantKind.INT4_G32,
                11: KvQuantKind.INT4_G32,
                17: KvQuantKind.INT4_G32,
                23: KvQuantKind.INT8_G32,
            },
        )

        class _FakeDetok:
            def __init__(self):
                self.last_segment = ""

            def reset(self):
                self.last_segment = ""

            def add_token(self, tok):
                self.last_segment = f"t{tok}"

            def finalize(self):
                self.last_segment = ""

        class _FakeTok(TokenizerWrapper):
            def __init__(self):
                self._detokenizer = _FakeDetok()

            has_chat_template = False
            has_thinking = False
            has_tool_calling = False
            tool_parser = None
            eos_token_ids = {63}
            bos_token = None
            structural_markers = ()
            response_transitions = {}
            response_initial_state = None

            @property
            def detokenizer(self):
                return _FakeDetok()

            def encode(self, text, add_special_tokens=True):
                return [1, 2, 3, 4, 5, 6]

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            model_dir = root / "local_model"
            page_dir = root / "pages"
            model_dir.mkdir()
            page_dir.mkdir()
            good_fp = hashlib.sha256(b"local-bolt-vo").hexdigest()
            bad_fp = hashlib.sha256(b"other-bolt-vo").hexdigest()
            (model_dir / BASE_FINGERPRINT_FILENAME).write_text(
                json.dumps(
                    {"schema": BASE_FINGERPRINT_SCHEMA_V2, "vo_basis_sha256": good_fp}
                ),
                encoding="utf-8",
            )
            (page_dir / "ok.mkkv").write_bytes(mkkv_blob)
            (page_dir / "ok.manifest.json").write_text(
                json.dumps(
                    _canon_manifest(
                        base_fingerprint={
                            "schema": BASE_FINGERPRINT_SCHEMA_V2,
                            "vo_basis_sha256": good_fp,
                        }
                    )
                ),
                encoding="utf-8",
            )
            (page_dir / "bad_fp.mkkv").write_bytes(mkkv_blob)
            (page_dir / "bad_fp.manifest.json").write_text(
                json.dumps(
                    _canon_manifest(
                        base_fingerprint={
                            "schema": BASE_FINGERPRINT_SCHEMA_V2,
                            "vo_basis_sha256": bad_fp,
                        }
                    )
                ),
                encoding="utf-8",
            )

            # Standalone generate_with_mongrelkv with pos_offset > 0 works end-to-end!
            out_txt, hyd = generate_with_mongrelkv(
                model,
                _FakeTok(),
                "sys+user",
                page_dir / "ok.mkkv",
                pos_offset=4,
                max_tokens=2,
                return_hydration=True,
            )
            self.assertIsInstance(out_txt, str)
            self.assertEqual(hyd.pos_offset, 4)

            # Standalone server wrapper enforces pos_offset > 0 + local model base_fingerprint!
            provider = SimpleNamespace(
                model=model,
                tokenizer=_FakeTok(),
                draft_model=None,
                processor=None,
                model_key=(str(model_dir), None, None),
                is_batchable=True,
                cli_args=SimpleNamespace(
                    model=str(model_dir),
                    prefill_step_size=64,
                    kv_bits=None,
                    kv_group_size=64,
                    quantized_kv_start=5000,
                    mongrel_kv_dir=str(page_dir),
                    mongrel_kv_page=None,
                ),
            )
            rg = MongrelKVResponseGenerator.__new__(MongrelKVResponseGenerator)
            rg.model_provider = provider
            rg.prompt_cache = LRUPromptCache(max_size=10)
            rg._is_distributed = False

            from queue import Queue

            gen_ok = MongrelKVGenerationArguments(
                model=ModelDescription(str(model_dir), "default_model", None),
                sampling=SamplingArguments(0.0, 1.0, 0, 0.0, 0.0, 0.1),
                logits=LogitsProcessorArguments(None, 0.0, 20, 0.0, 20, 0.0, 20),
                stop_words=[],
                max_tokens=2,
                num_draft_tokens=0,
                logprobs=False,
                top_logprobs=-1,
                seed=None,
                chat_template_kwargs=None,
                mongrel_kv=MongrelKVArguments(
                    page="ok.mkkv", pos_offset=4, from_request=True
                ),
            )
            rq_ok = Queue()
            rg._serve_single(
                (rq_ok, CompletionRequest("text", "sys+user", [], None, None), gen_ok),
                mx.default_stream(mx.default_device()),
            )
            items_ok = []
            while not rq_ok.empty():
                items_ok.append(rq_ok.get())
            self.assertFalse(any(isinstance(x, Exception) for x in items_ok), items_ok)

            gen_bad = MongrelKVGenerationArguments(
                model=ModelDescription(str(model_dir), "default_model", None),
                sampling=SamplingArguments(0.0, 1.0, 0, 0.0, 0.0, 0.1),
                logits=LogitsProcessorArguments(None, 0.0, 20, 0.0, 20, 0.0, 20),
                stop_words=[],
                max_tokens=2,
                num_draft_tokens=0,
                logprobs=False,
                top_logprobs=-1,
                seed=None,
                chat_template_kwargs=None,
                mongrel_kv=MongrelKVArguments(
                    page="bad_fp.mkkv", pos_offset=4, from_request=True
                ),
            )
            rq_bad = Queue()
            rg._serve_single(
                (
                    rq_bad,
                    CompletionRequest("text", "sys+user", [], None, None),
                    gen_bad,
                ),
                mx.default_stream(mx.default_device()),
            )
            self.assertIsInstance(rq_bad.get(), MongrelKVSecurityError)

            # Verify helper also enforces directly.
            verify_local_model_base_fingerprint(
                load_mongrelkv_page(page_dir / "ok.mkkv"), model_dir
            )
            with self.assertRaises(MongrelKVValidationError):
                prepare_and_hydrate_prompt_cache(
                    model, [1, 2, 3, 4], parse_mkkv(mkkv_blob), pos_offset=4
                )

    def test_mhsp_strict_ple_indexer_gdn_and_manifest_hardening(self):
        base = _build_rust_parity_mhsp(n_pos=8)
        with self.assertRaisesRegex(MongrelKVCompatibilityError, "ple_index"):
            hydrate_prompt_cache(None, [ArraysCache(4), ArraysCache(2)], base)

        qsa_l = base.layers[0]
        page_no_idx = Qwen4StatePage(
            envelope=base.envelope,
            header=base.header,
            layers=(
                Qwen4LayerState(
                    row=Qwen4LayerRow(
                        layer_id=qsa_l.row.layer_id,
                        layer_type=qsa_l.row.layer_type,
                        presence=MHSP_PRESENCE_KV,
                        pool_stride=qsa_l.row.pool_stride,
                        n_pool=0,
                    ),
                    k_bytes=qsa_l.k_bytes,
                    v_bytes=qsa_l.v_bytes,
                    indexer=None,
                ),
                base.layers[1],
                base.layers[2],
            ),
            ple_conv=base.ple_conv,
            tok_hist=base.tok_hist,
            last_h_nextn=base.last_h_nextn,
        )
        with self.assertRaisesRegex(
            MongrelKVCompatibilityError, "missing indexer state"
        ):
            hydrate_prompt_cache(
                None, [CacheList(KVCache(), KVCache()), ArraysCache(4)], page_no_idx
            )

        gdn_l = base.layers[1]
        page_no_gdn = Qwen4StatePage(
            envelope=base.envelope,
            header=base.header,
            layers=(
                base.layers[0],
                Qwen4LayerState(
                    row=Qwen4LayerRow(
                        layer_id=gdn_l.row.layer_id,
                        layer_type=gdn_l.row.layer_type,
                        presence=MHSP_PRESENCE_CONV,
                        pool_stride=0,
                        n_pool=0,
                    ),
                    gdn=Qwen4GdnState(conv_state=gdn_l.gdn.conv_state, state=None),
                ),
                base.layers[2],
            ),
            ple_conv=base.ple_conv,
            tok_hist=base.tok_hist,
            last_h_nextn=base.last_h_nextn,
        )
        with self.assertRaisesRegex(
            MongrelKVCompatibilityError, "missing conv_state or recurrent state"
        ):
            hydrate_prompt_cache(
                None, [CacheList(KVCache(), KVCache()), ArraysCache(4)], page_no_gdn
            )

        mhsp_blob = encode_mhsp(base, HybridRecurrentQuant.INT8_G32)
        mhsp_page = parse_mhsp(mhsp_blob)
        for bad_et in (True, 1, 0, "false"):
            with self.assertRaises(MongrelKVSecurityError):
                verify_page_security(
                    mhsp_blob,
                    mhsp_page,
                    manifest=_canon_manifest(enable_thinking=bad_et),
                )
        with self.assertRaises(MongrelKVSecurityError):
            verify_page_security(
                mhsp_blob, mhsp_page, manifest=_canon_manifest(family="cascade")
            )
        with self.assertRaises(MongrelKVIntegrityError):
            verify_page_security(
                mhsp_blob,
                mhsp_page,
                manifest=_canon_manifest(content_hash="0" * 64),
                raw_sidecar_bytes=b"raw",
            )

    def test_capabilities_live_extraction_and_r4_security_hardening(self):
        # 1. Dynamic capabilities + live extract -> hydrate -> forward parity across ALL 3 families.
        mx.random.seed(91)
        g4_args = gemma4_text.ModelArgs(
            model_type="gemma4_text",
            hidden_size=32,
            num_hidden_layers=24,
            intermediate_size=32,
            num_attention_heads=2,
            head_dim=32,
            global_head_dim=64,
            num_key_value_heads=2,
            num_global_key_value_heads=2,
            sliding_window=8,
            vocab_size=64,
            layer_types=[
                "full_attention" if i in (5, 11, 17, 23) else "sliding_attention"
                for i in range(24)
            ],
            num_kv_shared_layers=0,
            attention_k_eq_v=False,
            rope_parameters={
                "sliding_attention": {"rope_theta": 10000.0, "type": "default"},
                "full_attention": {
                    "rope_theta": 1_000_000.0,
                    "partial_rotary_factor": 0.25,
                    "type": "proportional",
                },
            },
        )
        g4_model = gemma4_text.Model(g4_args)
        g4_caps = describe_mongrelkv_capabilities(g4_model)
        self.assertIsInstance(g4_caps, MongrelKVCapabilities)
        self.assertTrue(g4_caps.supports_mkkv)
        self.assertEqual(g4_caps.global_layers, (5, 11, 17, 23))
        self.assertEqual(g4_caps.supported_mkkv_scopes[0], "fa_5_11_17_23")

        g4_cache = g4_model.make_cache()
        _ = g4_model(mx.array([[2, 3, 4, 5]], dtype=mx.int32), cache=g4_cache)
        mx.eval([c.state for c in g4_cache])
        mkkv_blob = extract_mongrelkv_page(g4_model, g4_cache, version=2)
        mkkv_parsed = parse_mkkv(mkkv_blob)
        self.assertEqual(mkkv_parsed.scope, "fa_5_11_17_23")
        self.assertEqual(mkkv_parsed.layer_ids, (5, 11, 17, 23))

        # Expired pre-window SWA reset when pos_offset > 0 and n_tokens >= sliding_window (8).
        g4_long_cache = g4_model.make_cache()
        _ = g4_model(
            mx.array([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=mx.int32), cache=g4_long_cache
        )
        mx.eval([c.state for c in g4_long_cache])
        mkkv_long = parse_mkkv(extract_mkkv_page(g4_model, g4_long_cache, version=2))
        hyd_cache, cont_toks, hyd_res = prepare_and_hydrate_prompt_cache(
            g4_model, [10, 11, 12, 13], mkkv_long, pos_offset=2
        )
        self.assertEqual(cont_toks, [12, 13])
        self.assertEqual(hyd_res.pos_offset, 2)
        self.assertEqual(hyd_cache[5].offset, 10)
        self.assertTrue(hyd_cache[0].empty())

        # Real Qwen4 (with active 1-indexed PLELayer at layer 0!) extract -> hydrate -> forward parity.
        q4_text_cfg = {
            "model_type": "qwen4_exp_text",
            "hidden_size": 16,
            "num_hidden_layers": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "vocab_size": 64,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {"rope_theta": 10000.0, "partial_rotary_factor": 0.25},
            "eos_token_id": 63,
            "num_experts": 2,
            "num_experts_per_tok": 1,
            "moe_intermediate_size": 16,
            "shared_expert_intermediate_size": 16,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 2,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "linear_conv_kernel_dim": 4,
            "hc_count": 2,
            "hc_lowrank": 4,
            "indexer_n_heads": 2,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 16,
            "indexer_budget": 8,
            "indexer_compress_ratio": 4,
            "ngram_size": 3,
            "heads_per_ngram": 1,
            "ngram_vocab_size_base": 17,
            "ple_embed_dim": 8,
            "ple_layer_ids": [1],
            "ple_conv_kernel_size": 3,
            "full_attention_interval": 4,
            "sparse_attention": True,
            "sparse_prefill_fused": False,
        }
        q4_model = qwen4_exp.Model(
            qwen4_exp.ModelArgs(model_type="qwen4_exp", text_config=q4_text_cfg)
        )
        q4_caps = describe_mongrelkv_capabilities(q4_model)
        self.assertTrue(q4_caps.supports_mhsp)
        self.assertEqual(q4_caps.global_layers, (3,))
        self.assertEqual(q4_caps.gdn_layers, (0, 1, 2))
        self.assertEqual(q4_caps.ple_layer_index, 0)
        q4_model.is_looped = True
        self.assertFalse(describe_mongrelkv_capabilities(q4_model).supports_mhsp)
        q4_model.is_looped = False

        q4_pref = [5, 6, 7, 8, 9, 10, 11, 12]
        q4_cont = [13, 14]
        q4_ref_cache = q4_model.make_cache()
        _ = q4_model(mx.array([q4_pref], dtype=mx.int32), cache=q4_ref_cache)
        mx.eval([c.state for c in q4_ref_cache])
        mhsp_blob = extract_mhsp_page(
            q4_model,
            q4_ref_cache,
            tok_hist=q4_pref,
            recurrent_quant=HybridRecurrentQuant.INT8_G32,
        )
        self.assertEqual(
            extract_mongrelkv_page(
                q4_model,
                q4_ref_cache,
                tok_hist=q4_pref,
                recurrent_quant=HybridRecurrentQuant.INT8_G32,
            ),
            mhsp_blob,
        )
        q4_ref_logits = q4_model(
            mx.array([q4_cont], dtype=mx.int32), cache=q4_ref_cache
        )
        mx.eval(q4_ref_logits)
        q4_hyd_cache = q4_model.make_cache()
        hydrate_prompt_cache(q4_model, q4_hyd_cache, parse_mhsp(mhsp_blob))
        q4_got_logits = q4_model(
            mx.array([q4_cont], dtype=mx.int32), cache=q4_hyd_cache
        )
        mx.eval(q4_got_logits)
        self.assertGreater(
            _cosine(
                np.asarray(q4_ref_logits, dtype=np.float32),
                np.asarray(q4_got_logits, dtype=np.float32),
            ),
            0.995,
        )

        # Real Cascade 3 / nemotron_h extract -> hydrate -> forward parity.
        nh_args = nemotron_h.ModelArgs(
            model_type="nemotron_h",
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            max_position_embeddings=128,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=32,
            attention_bias=False,
            mamba_num_heads=2,
            mamba_head_dim=16,
            mamba_proj_bias=False,
            ssm_state_size=8,
            conv_kernel=4,
            n_groups=2,
            mlp_bias=False,
            layer_norm_epsilon=1e-5,
            use_bias=False,
            use_conv_bias=True,
            hybrid_override_pattern=["M", "-", "M", "*", "-"],
        )
        nh_model = nemotron_h.Model(nh_args)
        nh_caps = describe_mongrelkv_capabilities(nh_model)
        self.assertTrue(nh_caps.supports_chsp)
        nh_ref_cache = nh_model.make_cache()
        _ = nh_model(mx.array([[3, 4, 5, 6]], dtype=mx.int32), cache=nh_ref_cache)
        mx.eval([c.state for c in nh_ref_cache])
        chsp_blob = extract_chsp_page(
            nh_model, nh_ref_cache, recurrent_quant=HybridRecurrentQuant.INT8_G32
        )
        self.assertEqual(
            extract_mongrelkv_page(
                nh_model, nh_ref_cache, recurrent_quant=HybridRecurrentQuant.INT8_G32
            ),
            chsp_blob,
        )
        chsp_parsed = parse_chsp(chsp_blob)
        self.assertEqual(chsp_parsed.header.layer_pattern, b"M-M*-")
        nh_ref_logits = nh_model(mx.array([[7, 8]], dtype=mx.int32), cache=nh_ref_cache)
        mx.eval(nh_ref_logits)
        nh_hyd_cache = nh_model.make_cache()
        hydrate_prompt_cache(nh_model, nh_hyd_cache, chsp_parsed)
        nh_got_logits = nh_model(mx.array([[7, 8]], dtype=mx.int32), cache=nh_hyd_cache)
        mx.eval(nh_got_logits)
        self.assertGreater(
            _cosine(
                np.asarray(nh_ref_logits, dtype=np.float32),
                np.asarray(nh_got_logits, dtype=np.float32),
            ),
            0.995,
        )

        # 2. Normative R4 codec negative guards + Q8_0 round-ties-to-even + RoPE bounds.
        tie_arr = np.zeros((1, 1, 32), dtype=np.float32)
        tie_arr[0, 0, :5] = [127.0, 0.5, 1.5, 2.5, -1.5]
        q8_vals = np.frombuffer(
            encode_hybrid_kv_tensor(tie_arr, CascadeKvType.Q8_0)[2:], dtype=np.int8
        )
        self.assertEqual(q8_vals[:5].tolist(), [127, 0, 2, 2, -2])

        bad_mhsp_hdr = bytearray(mhsp_blob)
        struct.pack_into("<I", bad_mhsp_hdr, HYBRID_ENVELOPE_BYTES + 24, 0)
        with self.assertRaises(MongrelKVValidationError):
            parse_mhsp(bytes(bad_mhsp_hdr))
        bad_mhsp_sha = bytearray(mhsp_blob)
        bad_mhsp_sha[120] ^= 0xFF
        with self.assertRaises(MongrelKVValidationError):
            parse_mhsp(bytes(bad_mhsp_sha))
        k_sample = np.ones((1, 2, 64), dtype=np.float32)
        with self.assertRaises(MongrelKVValidationError):
            rebase_partial_rope_keys(k_sample, delta_pos=1 << 53, rope_dim=32)
        with self.assertRaises(MongrelKVCompatibilityError):
            rebase_partial_rope_keys(k_sample, delta_pos=4, rope_dim=32, ext_factor=1.0)
        with self.assertRaises(MongrelKVCompatibilityError):
            rebase_partial_rope_keys(
                k_sample, delta_pos=4, rope_dim=32, has_k_norm_after_rope=True
            )

        # 3. Single-dirfd confinement (intermediate symlink + FIFO) & HMAC + mandatory .raw.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            outside = root / "outside"
            outside.mkdir()
            (outside / "secret.mkkv").write_bytes(mkkv_blob)
            pages = root / "pages"
            pages.mkdir()
            (pages / "sublink").symlink_to(outside)
            with self.assertRaises(MongrelKVSecurityError):
                load_mongrelkv_page("sublink/secret.mkkv", allowed_dir=pages)
            os.mkfifo(pages / "pipe.mkkv")
            with self.assertRaises(MongrelKVSecurityError):
                load_mongrelkv_page("pipe.mkkv", allowed_dir=pages)

            hmac_key = b"super-secret-r4-test-key"
            (pages / "signed.mkkv").write_bytes(mkkv_blob)
            raw_evidence = b"verified raw payload"
            (pages / "signed.raw").write_bytes(raw_evidence)
            man = _canon_manifest(
                content_hash=compute_sha256_hex(raw_evidence),
                checksum=compute_combined_page_checksum(raw_evidence, mkkv_blob),
                representation_kind="mongrel_kv",
                layer_set=[5, 11, 17, 23],
                dtype="mixed_v2",
                quantization="mixed_v2",
                enable_thinking=False,
            )
            sig = sign_manifest_hmac(man, hmac_key)
            man["manifest_hmac_hex"] = sig
            self.assertTrue(isinstance(canonical_manifest_signing_bytes(man), bytes))
            verify_manifest_hmac(man, hmac_key)
            (pages / "signed.manifest.json").write_text(
                json.dumps(man), encoding="utf-8"
            )
            loaded_signed = load_mongrelkv_page(
                "signed.mkkv", allowed_dir=pages, hmac_key=hmac_key
            )
            self.assertEqual(loaded_signed.sha256, compute_sha256_hex(mkkv_blob))
            with self.assertRaises(MongrelKVIntegrityError):
                load_mongrelkv_page(
                    "signed.mkkv", allowed_dir=pages, hmac_key=b"wrong-key"
                )
            (pages / "signed.raw").unlink()
            with self.assertRaises(MongrelKVIntegrityError):
                load_mongrelkv_page("signed.mkkv", allowed_dir=pages, hmac_key=hmac_key)

        # 4. Complete R4 thinking/reasoning controls fail-closed + CLI hmac flag + /v1/completions + GET /v1/mongrelkv/capabilities.
        for bad_kw, bad_body in (
            ({"enable_thinking": True}, None),
            ({"enable_thinking": "true"}, None),
            ({"thinking": True}, None),
            ({"reasoning": True}, None),
            ({"reasoning_effort": "high"}, None),
            ({"preserve_thinking": True}, None),
            (None, {"thinking": {}}),
            (None, {"reasoning": {}}),
            ("not-a-dict", None),
            (None, {"thinking": {"type": "enabled", "budget_tokens": 1024}}),
            (None, {"reasoning": {"effort": "low"}}),
            (None, {"reasoning_effort": "medium"}),
            (None, {"output_config": {"effort": "high"}}),
        ):
            with self.assertRaises(MongrelKVCompatibilityError):
                enforce_mongrel_kv_thinking_disabled(
                    chat_template_kwargs=bad_kw, body=bad_body
                )
        self.assertEqual(
            enforce_mongrel_kv_thinking_disabled(chat_template_kwargs={}),
            {"enable_thinking": False},
        )
        self.assertEqual(
            enforce_mongrel_kv_thinking_disabled(), {"enable_thinking": False}
        )
        self.assertEqual(
            setup_generate_arg_parser()
            .parse_args(["--mongrel-kv-hmac-key-file", "/tmp/k.key"])
            .mongrel_kv_hmac_key_file,
            "/tmp/k.key",
        )
        self.assertEqual(
            setup_server_arg_parser()
            .parse_args(["--mongrel-kv-hmac-key-file", "/tmp/k.key"])
            .mongrel_kv_hmac_key_file,
            "/tmp/k.key",
        )

        # GET /v1/mongrelkv/capabilities returns dynamic model capabilities.
        cap_h = self._make_handler(mongrel_kv_dir="/tmp")
        cap_h.path = "/v1/mongrelkv/capabilities"
        cap_h.response_generator.model_provider = SimpleNamespace(model=q4_model)
        cap_h.wfile = io.BytesIO()
        cap_codes = []
        cap_h.send_response = lambda code: cap_codes.append(code)
        cap_h.send_header = lambda *_a: None
        cap_h.end_headers = lambda: None
        cap_h.do_GET()
        self.assertEqual(cap_codes, [200])
        cap_resp = json.loads(cap_h.wfile.getvalue().decode("utf-8"))
        self.assertTrue(cap_resp["enabled"])
        self.assertTrue(cap_resp["model"]["supports_mhsp"])
        self.assertEqual(cap_resp["model"]["ple_layer_index"], 0)

        # /v1/completions unconditionally rejects pages binding system_prompt_sha256 (even sha256("")).
        with tempfile.TemporaryDirectory() as td:
            pdir = Path(td)
            (pdir / "empty_sys.chsp").write_bytes(chsp_blob)
            (pdir / "empty_sys.manifest.json").write_text(
                json.dumps(
                    _canon_manifest(
                        system_prompt_sha256=compute_system_prompt_sha256("")
                    )
                ),
                encoding="utf-8",
            )

            class _MinTok(TokenizerWrapper):
                def __init__(self):
                    pass

                has_chat_template = False
                has_thinking = False
                has_tool_calling = False
                tool_parser = None
                eos_token_ids = {63}
                bos_token = None
                structural_markers = ()
                response_transitions = {}
                response_initial_state = None

                def encode(self, text, add_special_tokens=True):
                    return [1, 2, 3]

            provider = SimpleNamespace(
                model=nh_model,
                tokenizer=_MinTok(),
                draft_model=None,
                processor=None,
                model_key=("fake-nh", None, None),
                is_batchable=True,
                cli_args=SimpleNamespace(
                    prefill_step_size=64,
                    kv_bits=None,
                    kv_group_size=64,
                    quantized_kv_start=5000,
                    mongrel_kv_dir=str(pdir),
                    mongrel_kv_page=None,
                ),
            )
            rg = MongrelKVResponseGenerator.__new__(MongrelKVResponseGenerator)
            rg.model_provider = provider
            rg.prompt_cache = LRUPromptCache(max_size=4)
            rg._is_distributed = False
            from queue import Queue

            rq_c = Queue()
            rg._serve_single(
                (
                    rq_c,
                    CompletionRequest("text", "hi", [], None, None),
                    MongrelKVGenerationArguments(
                        model=ModelDescription("m", "m", None),
                        sampling=SamplingArguments(0.0, 1.0, 0, 0.0, 0.0, 0.1),
                        logits=LogitsProcessorArguments(
                            None, 0.0, 20, 0.0, 20, 0.0, 20
                        ),
                        stop_words=[],
                        max_tokens=2,
                        num_draft_tokens=0,
                        logprobs=False,
                        top_logprobs=-1,
                        seed=None,
                        chat_template_kwargs=None,
                        mongrel_kv=MongrelKVArguments(
                            page="empty_sys.chsp", from_request=True
                        ),
                    ),
                ),
                mx.default_stream(mx.default_device()),
            )
            self.assertIsInstance(rq_c.get(), MongrelKVCompatibilityError)

    def test_lazy_decode_direct_bf16_f16_batched_finiteness_and_vectorized_mhsp(self):
        rng = np.random.default_rng(777)
        layers_kv = {
            lid: (
                rng.normal(0.0, 0.5, size=(6, 2, 64)).astype(np.float32),
                rng.normal(0.0, 0.5, size=(6, 2, 64)).astype(np.float32),
            )
            for lid in (5, 11, 17, 23)
        }
        bf16_blob = encode_mkkv_v1(
            scope="fa_5_11_17_23",
            quant=KvQuantKind.BF16,
            n_tokens=6,
            n_kv_heads=2,
            layers_kv=layers_kv,
            strict_bolt_geometry=False,
        )
        v2_blob = encode_mkkv_v2(
            scope="fa_5_11_17_23",
            n_tokens=6,
            n_kv_heads=2,
            layers_kv=layers_kv,
            layer_quants={
                5: KvQuantKind.INT4_G32,
                11: KvQuantKind.BF16,
                17: KvQuantKind.INT4_G32,
                23: KvQuantKind.INT8_G32,
            },
            strict_bolt_geometry=False,
        )

        # 1. Lazy decode + direct BF16/F16 staging matches eager FP32 bit-for-bit.
        for blob in (bf16_blob, v2_blob):
            eager = parse_mkkv(blob, strict_bolt_geometry=False, decode_tensors=True)
            lazy = parse_mkkv(blob, strict_bolt_geometry=False, decode_tensors=False)
            self.assertTrue(eager.has_decoded_tensors)
            self.assertFalse(lazy.has_decoded_tensors)
            for le, ll in zip(eager.layers, lazy.layers):
                self.assertIsNone(ll.k)
                self.assertIsNone(ll.v)
                self.assertIsInstance(ll.k_data, memoryview)
                kd, vd = ll.dequantize(lazy.n_tokens, lazy.n_kv_heads)
                np.testing.assert_array_equal(kd, le.k)
                np.testing.assert_array_equal(vd, le.v)

            for target_dtype in (mx.bfloat16, mx.float16, mx.float32):
                c_eager = [
                    KVCache() if is_global_layer(lid) else RotatingKVCache(max_size=16)
                    for lid in range(24)
                ]
                c_lazy = [
                    KVCache() if is_global_layer(lid) else RotatingKVCache(max_size=16)
                    for lid in range(24)
                ]
                hydrate_prompt_cache(None, c_eager, eager, dtype=target_dtype)
                hydrate_prompt_cache(None, c_lazy, lazy, dtype=target_dtype)
                for lid in (5, 11, 17, 23):
                    ek, ev = c_eager[lid].keys_and_values()
                    lk, lv = c_lazy[lid].keys_and_values()
                    self.assertEqual(lk.dtype, target_dtype)
                    self.assertEqual(lv.dtype, target_dtype)
                    np.testing.assert_array_equal(
                        np.asarray(lk.astype(mx.float32)),
                        np.asarray(ek.astype(mx.float32)),
                    )
                    np.testing.assert_array_equal(
                        np.asarray(lv.astype(mx.float32)),
                        np.asarray(ev.astype(mx.float32)),
                    )

            # Non-zero delta_pos RoPE rebasing matches eager bit-for-bit.
            c_eager_r = [
                KVCache() if is_global_layer(lid) else RotatingKVCache(max_size=16)
                for lid in range(24)
            ]
            c_lazy_r = [
                KVCache() if is_global_layer(lid) else RotatingKVCache(max_size=16)
                for lid in range(24)
            ]
            hydrate_prompt_cache(
                None,
                c_eager_r,
                eager,
                pos_offset=0,
                captured_token_origin=5,
                dtype=mx.bfloat16,
                rope_dim=16,
                rope_base=1_000_000.0,
                rope_type="proportional",
            )
            hydrate_prompt_cache(
                None,
                c_lazy_r,
                lazy,
                pos_offset=0,
                captured_token_origin=5,
                dtype=mx.bfloat16,
                rope_dim=16,
                rope_base=1_000_000.0,
                rope_type="proportional",
            )
            for lid in (5, 11, 17, 23):
                ek, ev = c_eager_r[lid].keys_and_values()
                lk, lv = c_lazy_r[lid].keys_and_values()
                np.testing.assert_array_equal(
                    np.asarray(lk.astype(mx.float32)),
                    np.asarray(ek.astype(mx.float32)),
                )
                np.testing.assert_array_equal(
                    np.asarray(lv.astype(mx.float32)),
                    np.asarray(ev.astype(mx.float32)),
                )

        # 2. decode_tensors=False remains fail-closed on BF16 NaN.
        bad_bf16 = bytearray(bf16_blob)
        bad_bf16[MKKV_HEADER_BYTES + 22 : MKKV_HEADER_BYTES + 24] = b"\xc0\x7f"
        with self.assertRaises(MongrelKVValidationError):
            parse_mkkv(bytes(bad_bf16), strict_bolt_geometry=False, decode_tensors=False)

        # 3. Batched finiteness check fails closed atomically with ZERO cache mutation on FP16 overflow.
        ov_blob = encode_mkkv_v1(
            scope="fa_5_11_17_23",
            quant=KvQuantKind.BF16,
            n_tokens=2,
            n_kv_heads=2,
            layers_kv={
                lid: (
                    np.full((2, 2, 64), 100000.0 if lid == 23 else 0.5, dtype=np.float32),
                    np.full((2, 2, 64), 0.5, dtype=np.float32),
                )
                for lid in (5, 11, 17, 23)
            },
            strict_bolt_geometry=False,
        )
        ov_page = parse_mkkv(ov_blob, strict_bolt_geometry=False, decode_tensors=False)
        ov_cache = [
            KVCache() if is_global_layer(lid) else RotatingKVCache(max_size=16)
            for lid in range(24)
        ]
        with self.assertRaises(MongrelKVValidationError):
            hydrate_prompt_cache(None, ov_cache, ov_page, dtype=mx.float16)
        for lid in (5, 11, 17, 23):
            self.assertTrue(ov_cache[lid].empty())
            self.assertEqual(ov_cache[lid].offset, 0)

        # 4. Vectorized MHSP indexer hydration matches scalar loop with n_pos > 64 ring wrap.
        n_pos = 76
        stride = 4
        n_pool = n_pos // stride
        idx_hd = 8
        ring = rng.normal(0.0, 1.0, size=(MHSP_INDEXER_RING_ENTRIES, idx_hd)).astype(
            np.float32
        )
        pooled = rng.normal(0.0, 1.0, size=(n_pool, idx_hd)).astype(np.float32)
        k_t = rng.normal(0.0, 0.5, size=(n_pos, 2, 32)).astype(np.float32)
        v_t = rng.normal(0.0, 0.5, size=(n_pos, 2, 32)).astype(np.float32)
        qh = Qwen4Header(
            hidden=16,
            n_layers=1,
            n_qsa=1,
            n_gdn=0,
            n_kv_heads=2,
            head_dim=32,
            idx_hd=idx_hd,
            idx_kpool=stride,
            ple_index=0,
            hc=1,
            gdn_nk=1,
            gdn_nv=1,
            gdn_dk=4,
            gdn_dv=4,
            gdn_dconv=2,
            ple_conv_k=2,
            ple_ngram=1,
            vocab=128,
            kv_type=Qwen4KvType.F16,
            has_mtp=0,
        )
        tok_hist = np.arange(n_pos, dtype=np.int32)
        qpage = Qwen4StatePage(
            envelope=HybridEnvelope(
                magic=MHSP_MAGIC,
                version=1,
                flags=0,
                header_bytes=HYBRID_ENVELOPE_BYTES + 76,
                payload_bytes=0,
                n_pos=n_pos,
                tmax=128,
                model_fingerprint=_fp(1),
                tokenizer_fingerprint=_fp(2),
                adapter_fingerprint=_fp(3),
                prefix_token_sha256=hashlib.sha256(
                    np.ascontiguousarray(tok_hist, dtype="<i4").tobytes()
                ).digest(),
            ),
            header=qh,
            layers=(
                Qwen4LayerState(
                    row=Qwen4LayerRow(
                        layer_id=0,
                        layer_type=2,
                        presence=MHSP_PRESENCE_KV | MHSP_PRESENCE_INDEXER,
                        pool_stride=stride,
                        n_pool=n_pool,
                    ),
                    k_bytes=encode_hybrid_kv_tensor(k_t, Qwen4KvType.F16),
                    v_bytes=encode_hybrid_kv_tensor(v_t, Qwen4KvType.F16),
                    indexer=Qwen4IndexerState(ring=ring, pooled_keys=pooled),
                ),
            ),
            ple_conv=np.zeros((1, 1, 1, 16), dtype=np.float32),
            tok_hist=tok_hist,
            last_h_nextn=np.zeros((1, 16), dtype=np.float32),
        )
        mhsp_cache = [CacheList(KVCache(), KVCache())]
        hydrate_prompt_cache(
            None, mhsp_cache, parse_mhsp(encode_mhsp(qpage)), dtype=mx.float16
        )
        idx_k_mx, idx_v_mx = mhsp_cache[0][1].keys_and_values()
        ref_k = np.zeros((1, 1, n_pos, idx_hd), dtype=np.float32)
        for p in range(n_pos - MHSP_INDEXER_RING_ENTRIES, n_pos):
            ref_k[0, 0, p, :] = ring[p & (MHSP_INDEXER_RING_ENTRIES - 1)]
        ref_v = np.zeros((1, 1, n_pos, idx_hd), dtype=np.float32)
        for blk in range(n_pool):
            ref_v[0, 0, (blk + 1) * stride - 1, :] = pooled[blk]
        np.testing.assert_array_equal(
            np.asarray(idx_k_mx.astype(mx.float32)),
            np.asarray(mx.array(ref_k).astype(mx.float16).astype(mx.float32)),
        )
        np.testing.assert_array_equal(
            np.asarray(idx_v_mx.astype(mx.float32)),
            np.asarray(mx.array(ref_v).astype(mx.float16).astype(mx.float32)),
        )

    def test_generic_global_scope8_gemma4_30l_60l_e2b_pure_gqa_and_coverage_guards(self):
        from mongrelkv_mlx import (
            MKKV_MAX_GENERIC_LAYERS,
            MKKV_V1_LAYER_DESC_BYTES,
            MKKV_V2_LAYER_DESC_BYTES,
            SCOPE_TO_WIRE_ID,
            WIRE_ID_TO_SCOPE,
            scope_has_local_layers,
        )

        self.assertEqual(SCOPE_TO_WIRE_ID["generic_global"], 8)
        self.assertEqual(WIRE_ID_TO_SCOPE[8], "generic_global")
        self.assertEqual(MKKV_MAX_GENERIC_LAYERS, 64)
        self.assertFalse(scope_has_local_layers("generic_global"))

        def _make_gemma4(
            *,
            num_layers: int,
            global_lids: tuple[int, ...],
            n_global_kv: int,
            global_hd: int = 512,
            num_shared: int = 0,
            k_eq_v: bool = True,
        ):
            args = gemma4_text.ModelArgs(
                model_type="gemma4_text",
                hidden_size=16,
                num_hidden_layers=num_layers,
                intermediate_size=32,
                num_attention_heads=4,
                head_dim=32,
                global_head_dim=global_hd,
                num_key_value_heads=4,
                num_global_key_value_heads=n_global_kv,
                attention_k_eq_v=k_eq_v,
                sliding_window=8,
                vocab_size=64,
                layer_types=[
                    "full_attention" if i in global_lids else "sliding_attention"
                    for i in range(num_layers)
                ],
                num_kv_shared_layers=num_shared,
                rope_parameters={
                    "sliding_attention": {"rope_theta": 10000.0, "type": "default"},
                    "full_attention": {
                        "rope_theta": 1_000_000.0,
                        "partial_rotary_factor": 0.25,
                        "type": "proportional",
                    },
                },
            )
            return gemma4_text.Model(args)

        # 1. Gemma 4 30L (gemma-4-26B-A4B): global [5,11,17,23,29], 2 KV heads, 512 dim
        lids30 = (5, 11, 17, 23, 29)
        m30 = _make_gemma4(
            num_layers=30, global_lids=lids30, n_global_kv=2, global_hd=512
        )
        caps30 = describe_mongrelkv_capabilities(m30)
        self.assertTrue(caps30.supports_mkkv)
        self.assertEqual(caps30.arch_family, "gemma4")
        self.assertEqual(caps30.global_layers, lids30)
        self.assertEqual(caps30.supported_mkkv_scopes, ("generic_global",))

        c30_src = m30.make_cache()
        _ = m30(mx.array([[1, 2, 3, 4]], dtype=mx.int32), cache=c30_src)
        mx.eval([c.state for c in c30_src])

        # Extracting incomplete Bolt scope on 30L MUST fail closed.
        with self.assertRaises(MongrelKVCompatibilityError):
            extract_mkkv_page(m30, c30_src, scope="fa_5_11_17_23")
        with self.assertRaises(MongrelKVValidationError):
            extract_mkkv_page(
                m30, c30_src, scope="generic_global", strict_bolt_geometry=True
            )

        blob30_v2 = extract_mongrelkv_page(m30, c30_src, version=2)
        self.assertEqual(blob30_v2[6], 8)
        p30 = parse_mkkv(blob30_v2)
        self.assertEqual(p30.scope, "generic_global")
        self.assertEqual(p30.layer_ids, lids30)
        self.assertEqual(p30.n_kv_heads, 2)
        self.assertFalse(p30.has_local_layers)
        self.assertTrue(all(lv.is_global and lv.head_dim == 512 for lv in p30.layers))
        self.assertEqual(p30.layers[-1].quant, KvQuantKind.INT8_G32)
        self.assertEqual(p30.layers[0].quant, KvQuantKind.INT4_G32)

        # Hydrate at pos_offset=0 AND pos_offset=2 (RoPE rebase) and run real MLX forward pass.
        c30_dst = m30.make_cache()
        res30 = hydrate_prompt_cache(m30, c30_dst, parse_mkkv(blob30_v2, decode_tensors=False))
        self.assertEqual(res30.populated_layers, lids30)
        self.assertEqual(len(res30.untouched_swa_layers), 25)
        logits30 = m30(mx.array([[5, 6]], dtype=mx.int32), cache=c30_dst)
        mx.eval(logits30)
        self.assertTrue(bool(mx.all(mx.isfinite(logits30)).item()))

        c30_off, cont30, res30_off = prepare_and_hydrate_prompt_cache(
            m30, [7, 8, 9, 10], p30, pos_offset=2
        )
        self.assertEqual(cont30, [9, 10])
        self.assertEqual(res30_off.pos_offset, 2)
        self.assertEqual(c30_off[29].offset, 6)
        logits30_off = m30(mx.array([cont30], dtype=mx.int32), cache=c30_off)
        mx.eval(logits30_off)
        self.assertTrue(bool(mx.all(mx.isfinite(logits30_off)).item()))

        # CRITICAL §7: Bolt 24L fa_5_11_17_23 MUST be rejected on Gemma 4 30L (even with allow_partial_layer_type_mismatch=True)!
        rng = np.random.default_rng(108)
        bolt_layers = {
            lid: (
                rng.normal(0.0, 0.2, size=(2, 2, 512)).astype(np.float32),
                rng.normal(0.0, 0.2, size=(2, 2, 512)).astype(np.float32),
            )
            for lid in (5, 11, 17, 23)
        }
        bolt_page = parse_mkkv(
            encode_mkkv_v1(
                scope="fa_5_11_17_23",
                quant=KvQuantKind.BF16,
                n_tokens=2,
                n_kv_heads=2,
                layers_kv=bolt_layers,
                strict_bolt_geometry=True,
            )
        )
        c30_guard = m30.make_cache()
        with self.assertRaises(MongrelKVCompatibilityError):
            hydrate_prompt_cache(m30, c30_guard, bolt_page)
        with self.assertRaises(MongrelKVCompatibilityError):
            hydrate_prompt_cache(
                m30, c30_guard, bolt_page, allow_partial_layer_type_mismatch=True
            )
        for lid in lids30:
            self.assertEqual(c30_guard[lid].offset, 0)

        # 2. Gemma 4 60L (gemma-4-31B): global [5,11,17,23,29,35,41,47,53,59], 4 KV heads, 512 dim
        lids60 = (5, 11, 17, 23, 29, 35, 41, 47, 53, 59)
        m60 = _make_gemma4(
            num_layers=60, global_lids=lids60, n_global_kv=4, global_hd=512
        )
        caps60 = describe_mongrelkv_capabilities(m60)
        self.assertTrue(caps60.supports_mkkv)
        self.assertEqual(caps60.global_layers, lids60)
        self.assertEqual(caps60.supported_mkkv_scopes, ("generic_global",))

        c60_src = m60.make_cache()
        _ = m60(mx.array([[1, 2, 3]], dtype=mx.int32), cache=c60_src)
        mx.eval([c.state for c in c60_src])
        blob60_v2 = extract_mkkv_page(m60, c60_src, version=2)
        self.assertEqual(blob60_v2[6], 8)
        p60 = parse_mkkv(blob60_v2)
        self.assertEqual(p60.scope, "generic_global")
        self.assertEqual(p60.layer_ids, lids60)
        self.assertEqual(p60.n_kv_heads, 4)

        c60_dst = m60.make_cache()
        res60 = hydrate_prompt_cache(m60, c60_dst, p60)
        self.assertEqual(res60.populated_layers, lids60)
        self.assertEqual(len(res60.untouched_swa_layers), 50)
        logits60 = m60(mx.array([[4]], dtype=mx.int32), cache=c60_dst)
        mx.eval(logits60)
        self.assertTrue(bool(mx.all(mx.isfinite(logits60)).item()))

        # CRITICAL §7: Bolt 24L fa_5_11_17_23 (4L) AND partial generic_global (5L) MUST fail closed on 60L!
        c60_guard = m60.make_cache()
        bolt4_4h = parse_mkkv(
            encode_mkkv_v1(
                scope="fa_5_11_17_23",
                quant=KvQuantKind.BF16,
                n_tokens=2,
                n_kv_heads=4,
                layers_kv={
                    lid: (
                        np.zeros((2, 4, 512), dtype=np.float32),
                        np.zeros((2, 4, 512), dtype=np.float32),
                    )
                    for lid in (5, 11, 17, 23)
                },
            )
        )
        with self.assertRaises(MongrelKVCompatibilityError):
            hydrate_prompt_cache(m60, c60_guard, bolt4_4h)
        with self.assertRaises(MongrelKVCompatibilityError):
            hydrate_prompt_cache(
                m60, c60_guard, bolt4_4h, allow_partial_layer_type_mismatch=True
            )
        partial5_4h = parse_mkkv(
            encode_mkkv_v1(
                scope="generic_global",
                quant=KvQuantKind.BF16,
                n_tokens=2,
                n_kv_heads=4,
                layers_kv={
                    lid: (
                        np.zeros((2, 4, 512), dtype=np.float32),
                        np.zeros((2, 4, 512), dtype=np.float32),
                    )
                    for lid in lids30
                },
            )
        )
        with self.assertRaises(MongrelKVCompatibilityError):
            hydrate_prompt_cache(m60, c60_guard, partial5_4h)

        # 3. Gemma 4 E2B: 35L with 20 KV-shared layers -> 15 KV-owning layers, global [4, 9, 14]
        lids_e2b = (4, 9, 14)
        m_e2b = _make_gemma4(
            num_layers=35,
            global_lids=(4, 9, 14, 19, 24, 29, 34),
            n_global_kv=2,
            global_hd=64,
            num_shared=20,
            k_eq_v=False,
        )
        caps_e2b = describe_mongrelkv_capabilities(m_e2b)
        self.assertTrue(caps_e2b.supports_mkkv)
        self.assertEqual(caps_e2b.concrete_layers, 15)
        self.assertEqual(caps_e2b.global_layers, lids_e2b)
        self.assertEqual(caps_e2b.supported_mkkv_scopes, ("generic_global",))
        c_e2b = m_e2b.make_cache()
        _ = m_e2b(mx.array([[1, 2]], dtype=mx.int32), cache=c_e2b)
        mx.eval([c.state for c in c_e2b])
        p_e2b = parse_mkkv(extract_mkkv_page(m_e2b, c_e2b, version=1, quant=KvQuantKind.BF16))
        self.assertEqual(p_e2b.scope, "generic_global")
        self.assertEqual(p_e2b.layer_ids, lids_e2b)
        c_e2b_dst = m_e2b.make_cache()
        res_e2b = hydrate_prompt_cache(m_e2b, c_e2b_dst, p_e2b)
        self.assertEqual(res_e2b.populated_layers, lids_e2b)
        self.assertEqual(len(res_e2b.untouched_swa_layers), 12)

        # 4. Pure-GQA model (4 all-global layers [0, 1, 2, 3], no layer_type attr)
        gqa_layers = [
            SimpleNamespace(
                self_attn=SimpleNamespace(n_kv_heads=2, head_dim=64, is_sliding=False)
            )
            for _ in range(4)
        ]
        gqa_model = SimpleNamespace(model_type="llama", layers=gqa_layers, args=SimpleNamespace())
        caps_gqa = describe_mongrelkv_capabilities(gqa_model)
        self.assertEqual(caps_gqa.arch_family, "standard_transformer")
        self.assertTrue(caps_gqa.supports_mkkv)
        self.assertEqual(caps_gqa.global_layers, (0, 1, 2, 3))
        self.assertEqual(caps_gqa.supported_mkkv_scopes, ("generic_global",))
        gqa_src = [KVCache() for _ in range(4)]
        for lid in range(4):
            k_mx = mx.array(rng.normal(0.0, 0.2, size=(1, 2, 3, 64)), dtype=mx.float32)
            v_mx = mx.array(rng.normal(0.0, 0.2, size=(1, 2, 3, 64)), dtype=mx.float32)
            gqa_src[lid].update_and_fetch(k_mx, v_mx)
        mx.eval([c.state for c in gqa_src])
        p_gqa = parse_mkkv(extract_mkkv_page(gqa_model, gqa_src, version=2))
        self.assertEqual(p_gqa.scope, "generic_global")
        self.assertEqual(p_gqa.layer_ids, (0, 1, 2, 3))
        gqa_dst = [KVCache() for _ in range(4)]
        res_gqa = hydrate_prompt_cache(gqa_model, gqa_dst, p_gqa)
        self.assertEqual(res_gqa.populated_layers, (0, 1, 2, 3))
        # Incomplete pure-GQA (missing layer 3) fails closed
        p_gqa_partial = parse_mkkv(
            encode_mkkv_v1(
                scope="generic_global",
                quant=KvQuantKind.BF16,
                n_tokens=2,
                n_kv_heads=2,
                layers_kv={
                    lid: (
                        np.zeros((2, 2, 64), dtype=np.float32),
                        np.zeros((2, 2, 64), dtype=np.float32),
                    )
                    for lid in (0, 1, 2)
                },
            )
        )
        with self.assertRaises(MongrelKVCompatibilityError):
            hydrate_prompt_cache(gqa_model, [KVCache() for _ in range(4)], p_gqa_partial)

        # 5. Wire negative checks: strict_bolt_geometry, unsorted, duplicate, v1 is_global=0, n_layers=0/65, scope=99/255
        with self.assertRaises(MongrelKVValidationError):
            parse_mkkv(blob30_v2, strict_bolt_geometry=True)
        v1_blob30 = extract_mkkv_page(m30, c30_src, version=1, quant=KvQuantKind.BF16)
        with self.assertRaises(MongrelKVValidationError):
            parse_mkkv(v1_blob30, strict_bolt_geometry=True)
        mut_glob0 = bytearray(v1_blob30)
        mut_glob0[MKKV_HEADER_BYTES + 4] = 0
        with self.assertRaises(MongrelKVValidationError):
            parse_mkkv(bytes(mut_glob0))

        l1_v1_off = MKKV_HEADER_BYTES + MKKV_V1_LAYER_DESC_BYTES + 2 * (4 * 2 * 512 * 2)
        mut_dup = bytearray(v1_blob30)
        struct.pack_into("<H", mut_dup, l1_v1_off, 5)
        with self.assertRaises(MongrelKVValidationError):
            parse_mkkv(bytes(mut_dup))
        mut_unsorted = bytearray(v1_blob30)
        struct.pack_into("<H", mut_unsorted, l1_v1_off, 2)
        with self.assertRaises(MongrelKVValidationError):
            parse_mkkv(bytes(mut_unsorted))

        l1_v2_off = (
            MKKV_HEADER_BYTES
            + MKKV_V2_LAYER_DESC_BYTES
            + 2 * (4 * 2 * 512 // 2)
            + 2 * ((4 * 2 * 512 // 32) * 2)
        )
        mut_v2_dup = bytearray(blob30_v2)
        struct.pack_into("<H", mut_v2_dup, l1_v2_off, 5)
        with self.assertRaises(MongrelKVValidationError):
            parse_mkkv(bytes(mut_v2_dup))

        for bad_n in (0, 65):
            mut_n = bytearray(blob30_v2)
            struct.pack_into("<H", mut_n, 16, bad_n)
            with self.assertRaises(MongrelKVValidationError):
                parse_mkkv(bytes(mut_n))
        for bad_s in (99, 255):
            mut_s = bytearray(blob30_v2)
            mut_s[6] = bad_s
            with self.assertRaises(MongrelKVValidationError):
                parse_mkkv(bytes(mut_s))

    def test_wave1_issue3_decompression_bomb_strict_json_canonical_hmac_and_base_fp_hardening(
        self,
    ):
        # 1. Default ceilings: 1 GiB blob / 4 GiB decoded / 1 GiB hybrid.
        self.assertEqual(MAX_DECODED_BYTES, 4 * 1024 * 1024 * 1024)
        self.assertEqual(MAX_HYBRID_PAGE_BYTES, 1 * 1024 * 1024 * 1024)

        # 2. MHSP & CHSP MATERIALIZED FP32 decompression-bomb ceiling (Issue 3):
        # Construct Q8_0 KV headers whose raw wire payload is < 256 MiB (~75 MiB),
        # while materialized FP32 KV elements exceed 256 MiB (~281 MiB) -> MUST fail closed
        # when MAX_HYBRID_PAGE_BYTES is capped at 256 MiB!
        import mongrelkv_mlx.codec as _codec_mod
        from unittest.mock import patch as _patch

        n_pos_bomb = 9000
        bomb_ceiling = 256 * 1024 * 1024
        # 1 QSA layer, n_kv_heads=16, head_dim=256, Q8_0:
        # wire K+V = 2 * 9000 * 16 * (256//32) * 34 = 78,336,000 B (< 256 MiB)
        # materialized FP32 K+V = 2 * 9000 * 16 * 256 * 4 = 294,912,000 B (> 256 MiB!)
        qh_bomb = Qwen4Header(
            hidden=16,
            n_layers=1,
            n_qsa=1,
            n_gdn=0,
            n_kv_heads=16,
            head_dim=256,
            idx_hd=0,
            idx_kpool=1,
            ple_index=0,
            hc=1,
            gdn_nk=1,
            gdn_nv=1,
            gdn_dk=4,
            gdn_dv=4,
            gdn_dconv=2,
            ple_conv_k=2,
            ple_ngram=1,
            vocab=64,
            kv_type=Qwen4KvType.Q8_0,
            has_mtp=0,
        )
        wire_kv_pair = 2 * qh_bomb.kv_tensor_bytes(n_pos_bomb)
        self.assertLess(wire_kv_pair, bomb_ceiling)
        self.assertGreater(2 * qh_bomb.kv_f32_bytes(n_pos_bomb), bomb_ceiling)
        # Build exact-framed MHSP wire bytes with zeroed body to hit parse_mhsp ceiling check BEFORE decode!
        mhsp_row = Qwen4LayerRow(
            layer_id=0,
            layer_type=2,
            presence=MHSP_PRESENCE_KV,
            pool_stride=1,
            n_pool=n_pos_bomb,
        ).encode()
        ple_b = qh_bomb.ple_conv_elements() * 4
        tok_b = n_pos_bomb * 4
        nextn_b = qh_bomb.nextn_elements() * 4
        mhsp_payload_len = len(mhsp_row) + wire_kv_pair + ple_b + tok_b + nextn_b
        mhsp_fam = qh_bomb.encode()
        mhsp_env = HybridEnvelope(
            magic=MHSP_MAGIC,
            version=1,
            flags=0,
            header_bytes=HYBRID_ENVELOPE_BYTES + len(mhsp_fam),
            payload_bytes=mhsp_payload_len,
            n_pos=n_pos_bomb,
            tmax=n_pos_bomb,
            model_fingerprint=_fp(1),
            tokenizer_fingerprint=_fp(2),
            adapter_fingerprint=_fp(3),
            prefix_token_sha256=hashlib.sha256(b"\x00" * tok_b).digest(),
        ).encode()
        mhsp_bomb = mhsp_env + mhsp_fam + mhsp_row + bytearray(mhsp_payload_len - len(mhsp_row))
        self.assertLess(len(mhsp_bomb), bomb_ceiling)
        with _patch.object(_codec_mod, "MAX_HYBRID_PAGE_BYTES", bomb_ceiling):
            with self.assertRaisesRegex(MongrelKVValidationError, "exceeds"):
                parse_mhsp(mhsp_bomb)
            with self.assertRaisesRegex(MongrelKVValidationError, "exceeds"):
                parse_mhsp(mhsp_bomb, decode_tensors=False)

        # Same materialized FP32 bomb check on CHSP!
        ch_bomb = CascadeHeader(
            hidden=16,
            n_mamba=0,
            n_attn=1,
            n_heads=16,
            n_kv_heads=16,
            head_dim=256,
            rope_dim=0,
            ssm_conv_kernel=2,
            ssm_inner_size=4,
            ssm_n_groups=1,
            ssm_state_size=4,
            ssm_n_heads=1,
            ssm_head_dim=4,
            kv_type=CascadeKvType.Q8_0,
            position_contract=b"cascade_nope_v1",
            layer_pattern=b"*",
        )
        ch_fam = ch_bomb.encode()
        ch_payload_len = 2 * ch_bomb.attn_tensor_bytes(n_pos_bomb) + ch_bomb.hidden * 4
        ch_env = HybridEnvelope(
            magic=CHSP_MAGIC,
            version=1,
            flags=0,
            header_bytes=HYBRID_ENVELOPE_BYTES + len(ch_fam),
            payload_bytes=ch_payload_len,
            n_pos=n_pos_bomb,
            tmax=n_pos_bomb,
            model_fingerprint=_fp(1),
            tokenizer_fingerprint=_fp(2),
            adapter_fingerprint=_fp(3),
            prefix_token_sha256=_fp(4),
        ).encode()
        chsp_bomb = ch_env + ch_fam + bytearray(ch_payload_len)
        self.assertLess(len(chsp_bomb), bomb_ceiling)
        with _patch.object(_codec_mod, "MAX_HYBRID_PAGE_BYTES", bomb_ceiling):
            with self.assertRaisesRegex(MongrelKVValidationError, "exceeds"):
                parse_chsp(chsp_bomb)
            with self.assertRaisesRegex(MongrelKVValidationError, "exceeds"):
                parse_chsp(chsp_bomb, decode_tensors=False)

        # 3. Strict JSON object parsing rejects duplicate keys, NaN, Infinity, non-objects.
        with self.assertRaises(MongrelKVSecurityError):
            parse_strict_json_object(b'{"a": 1, "a": 2}', "dup")
        with self.assertRaises(MongrelKVSecurityError):
            parse_strict_json_object(b'{"x": NaN}', "nan")
        with self.assertRaises(MongrelKVSecurityError):
            parse_strict_json_object(b"[1, 2, 3]", "arr")

        # 4. Canonical Mindfall HMAC-SHA256 golden vector (spec/SECURITY.md exact match!).
        golden_manifest = {
            "memory_id": 42,
            "revision_id": 1,
            "parent_id": None,
            "lineage_id": 7,
            "principal_scope": [100, 200],
            "policy_generation": 3,
            "transaction_generation": 9,
            "valid_from_ts": 1700000000,
            "valid_to_ts": 1800000000,
            "content_hash": "a" * 64,
            "source_byte_ranges": [[0, 12]],
            "tokenizer_fingerprint": "bolt-tok-v1",
            "token_ids": [1, 2, 3, 4],
            "byte_token_map": [[0, 0], [3, 1]],
            "embedder_fingerprint": "none",
            "representation_kind": "mongrel_kv",
            "model_fingerprint": "bolt-e4b-v1",
            "adapter_fingerprint": None,
            "layer_set": [5, 11, 17, 23],
            "shape": [4, 4, 2],
            "dtype": "mixed_v2",
            "quantization": "mixed_v2",
            "position_contract": "rope_delta",
            "payload_reference": "doc1.mkkv",
            "checksum": "b" * 64,
            "manifest_hmac_hex": "4490e62d1234e7f69ac29ee90d171dcf352c6a9051b7de3ba25ccf621174f5d2",
        }
        self.assertEqual(
            sign_manifest_hmac(golden_manifest, b"mindfall-hmac-golden-key"),
            "4490e62d1234e7f69ac29ee90d171dcf352c6a9051b7de3ba25ccf621174f5d2",
        )
        verify_manifest_hmac(golden_manifest, b"mindfall-hmac-golden-key")
        # Adding any unknown/unsigned top-level field MUST fail closed!
        bad_unknown = dict(golden_manifest, vo_basis_sha256="e" * 64)
        with self.assertRaises(MongrelKVSecurityError):
            verify_manifest_hmac(bad_unknown, b"mindfall-hmac-golden-key")

        # 5. Insecure model_fingerprint fallback REMOVED & verify_local_model_base_fingerprint
        # cannot be bypassed by passing expected_base_fingerprint!
        blob = encode_mkkv_v1(
            scope="generic_global",
            quant=KvQuantKind.BF16,
            n_tokens=2,
            n_kv_heads=2,
            layers_kv={
                0: (
                    np.ones((2, 2, 32), dtype=np.float32),
                    np.ones((2, 2, 32), dtype=np.float32),
                )
            },
        )
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            model_dir = root / "model"
            model_dir.mkdir()
            local_vo = hashlib.sha256(b"real-local-model-vo").hexdigest()
            other_vo = hashlib.sha256(b"attacker-vo").hexdigest()
            (model_dir / BASE_FINGERPRINT_FILENAME).write_text(
                json.dumps(
                    {
                        "schema": BASE_FINGERPRINT_SCHEMA_V2,
                        "vo_basis_sha256": local_vo,
                        "is_oscar_rv_folded": True,
                    }
                ),
                encoding="utf-8",
            )
            p_only_mf = root / "only_mf.mkkv"
            p_only_mf.write_bytes(blob)
            (root / "only_mf.manifest.json").write_text(
                json.dumps(_canon_manifest(model_fingerprint=local_vo)),
                encoding="utf-8",
            )
            loaded_mf = load_mongrelkv_page(p_only_mf)
            # base_fingerprint MUST be None (NO fallback to model_fingerprint!)
            self.assertIsNone(loaded_mf.base_fingerprint)
            self.assertEqual(loaded_mf.model_fingerprint, local_vo)
            with self.assertRaises(MongrelKVSecurityError):
                load_mongrelkv_page(p_only_mf, expected_base_fingerprint=local_vo)
            with self.assertRaises(MongrelKVSecurityError):
                verify_local_model_base_fingerprint(loaded_mf, model_dir)

            # Page with matching base_fingerprint but WRONG is_oscar_rv_folded fails closed!
            p_fold = root / "bad_fold.mkkv"
            p_fold.write_bytes(blob)
            (root / "bad_fold.manifest.json").write_text(
                json.dumps(
                    _canon_manifest(
                        base_fingerprint={
                            "schema": BASE_FINGERPRINT_SCHEMA_V2,
                            "vo_basis_sha256": local_vo,
                            "is_oscar_rv_folded": False,
                        }
                    )
                ),
                encoding="utf-8",
            )
            with self.assertRaises(MongrelKVSecurityError):
                verify_local_model_base_fingerprint(
                    load_mongrelkv_page(p_fold), model_dir
                )

            # Passing attacker expected_base_fingerprint CANNOT bypass local model check!
            p_att = root / "att.mkkv"
            p_att.write_bytes(blob)
            (root / "att.manifest.json").write_text(
                json.dumps(
                    _canon_manifest(
                        base_fingerprint={
                            "schema": BASE_FINGERPRINT_SCHEMA_V2,
                            "vo_basis_sha256": other_vo,
                            "is_oscar_rv_folded": True,
                        }
                    )
                ),
                encoding="utf-8",
            )
            with self.assertRaises(MongrelKVSecurityError):
                verify_local_model_base_fingerprint(
                    load_mongrelkv_page(p_att),
                    model_dir,
                    expected_base_fingerprint=other_vo,
                )

        # 6. Canonical §5 prefix-cache isolation salt escaping.
        s_iso = compute_prefix_cache_isolation_salt("t1", ["a" * 64])
        self.assertTrue(s_iso.startswith("mongrelkv:"))
        self.assertEqual(
            escape_standard_cache_salt("mongrelkv:spoof"),
            "standard:mongrelkv:spoof",
        )
        self.assertEqual(escape_standard_cache_salt("plain-salt"), "plain-salt")

    def test_wave1_issue4_pure_gqa_partial_overlap_and_rope_delta_invariant(self):
        import mlx.nn as nn

        rng = np.random.default_rng(404)
        n_layers = 4
        n_tokens = 6
        n_kv_heads = 2
        head_dim = 64
        rope_dim = 32
        rope_base = 10000.0

        gqa_layers = [
            SimpleNamespace(
                layer_type="full_attention",
                self_attn=SimpleNamespace(
                    n_kv_heads=n_kv_heads,
                    head_dim=head_dim,
                    is_sliding=False,
                    rope=nn.RoPE(rope_dim, traditional=False, base=rope_base),
                ),
            )
            for _ in range(n_layers)
        ]
        gqa_model = SimpleNamespace(layers=gqa_layers, args=SimpleNamespace())
        layers_kv = {
            lid: (
                rng.normal(0.0, 0.3, size=(n_tokens, n_kv_heads, head_dim)).astype(
                    np.float32
                ),
                rng.normal(0.0, 0.3, size=(n_tokens, n_kv_heads, head_dim)).astype(
                    np.float32
                ),
            )
            for lid in range(n_layers)
        }
        blob = encode_mkkv_v2(
            scope="generic_global",
            n_tokens=n_tokens,
            n_kv_heads=n_kv_heads,
            layers_kv=layers_kv,
            layer_quants={
                0: KvQuantKind.INT4_G32,
                1: KvQuantKind.INT8_G32,
                2: KvQuantKind.BF16,
                3: KvQuantKind.INT8_G32,
            },
        )
        eager = parse_mkkv(blob, decode_tensors=True)
        lazy = parse_mkkv(blob, decode_tensors=False)

        # A. Partial overlap pos_offset=0, existing_offset=2 -> inject [2:6].
        caches_a = [KVCache() for _ in range(n_layers)]
        pref2_k = mx.array(
            rng.normal(0.0, 0.1, size=(1, n_kv_heads, 2, head_dim)), dtype=mx.float32
        )
        pref2_v = mx.array(
            rng.normal(0.0, 0.1, size=(1, n_kv_heads, 2, head_dim)), dtype=mx.float32
        )
        for c in caches_a:
            c.update_and_fetch(pref2_k, pref2_v)
        res_a = hydrate_prompt_cache(
            gqa_model, caches_a, lazy, pos_offset=0, dtype=mx.float32
        )
        self.assertEqual(res_a.n_tokens, 4)
        self.assertTrue(res_a.extra_metadata["partial_overlap"])
        self.assertEqual(res_a.extra_metadata["source_token_start"], 2)
        for lid in range(n_layers):
            self.assertEqual(caches_a[lid].offset, 6)
            got_k, got_v = caches_a[lid].keys_and_values()
            np.testing.assert_allclose(
                np.asarray(got_k[:, :, 2:6, :], dtype=np.float32),
                np.transpose(eager.layers[lid].k[2:6], (1, 0, 2))[None, ...],
                atol=1e-6,
            )
            np.testing.assert_allclose(
                np.asarray(got_v[:, :, 2:6, :], dtype=np.float32),
                np.transpose(eager.layers[lid].v[2:6], (1, 0, 2))[None, ...],
                atol=1e-6,
            )

        # B. Partial overlap with pos_offset=3, captured_token_origin=1 -> delta_pos=2 (NEVER double-shifted!).
        caches_b = [KVCache() for _ in range(n_layers)]
        pref5_k = mx.array(
            rng.normal(0.0, 0.1, size=(1, n_kv_heads, 5, head_dim)), dtype=mx.float32
        )
        pref5_v = mx.array(
            rng.normal(0.0, 0.1, size=(1, n_kv_heads, 5, head_dim)), dtype=mx.float32
        )
        for c in caches_b:
            c.update_and_fetch(pref5_k, pref5_v)
        res_b = hydrate_prompt_cache(
            gqa_model,
            caches_b,
            lazy,
            pos_offset=3,
            captured_token_origin=1,
            dtype=mx.float32,
        )
        self.assertEqual(res_b.n_tokens, 4)
        self.assertEqual(res_b.extra_metadata["delta_pos"], 2)
        for lid in range(n_layers):
            self.assertEqual(caches_b[lid].offset, 9)
            got_k, _ = caches_b[lid].keys_and_values()
            exp_k_reb = rebase_partial_rope_keys(
                eager.layers[lid].k[2:6],
                delta_pos=2,
                rope_dim=rope_dim,
                rope_base=rope_base,
                rope_type="neox",
            )
            np.testing.assert_allclose(
                np.asarray(got_k[:, :, 5:9, :], dtype=np.float32),
                np.transpose(exp_k_reb, (1, 0, 2))[None, ...],
                atol=1e-5,
            )

        # C. Full overlap -> no-op already_covered.
        res_c = hydrate_prompt_cache(
            gqa_model, caches_b, lazy, pos_offset=3, captured_token_origin=1
        )
        self.assertEqual(res_c.n_tokens, 0)
        self.assertTrue(res_c.extra_metadata["already_covered"])

        # D. Left gap & non-pure-GQA SWA cache fail closed.
        with self.assertRaises(MongrelKVCompatibilityError):
            hydrate_prompt_cache(
                gqa_model, [KVCache() for _ in range(n_layers)], lazy, pos_offset=3
            )
        swa_caches = [
            KVCache() if lid in (5, 11, 17, 23) else RotatingKVCache(max_size=16)
            for lid in range(24)
        ]
        bolt_p = parse_mkkv(
            encode_mkkv_v1(
                scope="fa_5_11_17_23",
                quant=KvQuantKind.BF16,
                n_tokens=4,
                n_kv_heads=2,
                layers_kv={
                    lid: (
                        np.ones((4, 2, 64), dtype=np.float32),
                        np.ones((4, 2, 64), dtype=np.float32),
                    )
                    for lid in (5, 11, 17, 23)
                },
            ),
            decode_tensors=False,
        )
        for lid in (5, 11, 17, 23):
            swa_caches[lid].update_and_fetch(
                mx.zeros((1, 2, 2, 64), dtype=mx.float32),
                mx.zeros((1, 2, 2, 64), dtype=mx.float32),
            )
        with self.assertRaises(MongrelKVCompatibilityError):
            hydrate_prompt_cache(None, swa_caches, bolt_p, pos_offset=0)

    def test_wave1_issue6_7_f2_f5_f7_issue11_caching_mlx_dequant_vocab_and_rollback(
        self,
    ):
        # F7: dead _cast_checked_mx must be removed!
        self.assertFalse(hasattr(_codec_mod, "_cast_checked_mx"))

        # Issue 11: warmup_mongrelkv_mlx() succeeds and is idempotent.
        w1 = warmup_mongrelkv_mlx(force=True)
        self.assertTrue(w1["mlx_available"])
        self.assertTrue(w1["warmed"])
        w2 = warmup_mongrelkv_mlx()
        self.assertTrue(w2["already_warmed"])

        # F5: vocab u32 overflow clamp (vocab = 0xFFFFFFFF clamped to 0x80000000!)
        # + packed le32 tok_hist matching + expanded byte accounting!
        packed = pack_tok_hist_le32([10, 20, 30], vocab=0xFFFFFFFF)
        self.assertEqual(len(packed), 12)
        self.assertTrue(match_tok_hist_prefix_le32(packed, [10, 20, 30, 40]))
        self.assertFalse(match_tok_hist_prefix_le32(packed, [10, 20, 99]))
        with self.assertRaises(MongrelKVValidationError):
            pack_tok_hist_le32([0x80000000], vocab=0xFFFFFFFF)
        with self.assertRaises(MongrelKVValidationError):
            pack_tok_hist_le32(np.array([0x80000000], dtype=np.uint32), vocab=0xFFFFFFFF)

        # MHSP with vocab=0xFFFFFFFF rejects uint32 token >= 0x80000000 cleanly!
        base_mhsp = _build_rust_parity_mhsp(n_pos=8)
        big_vocab_hdr = Qwen4Header(
            hidden=base_mhsp.header.hidden,
            n_layers=base_mhsp.header.n_layers,
            n_qsa=base_mhsp.header.n_qsa,
            n_gdn=base_mhsp.header.n_gdn,
            n_kv_heads=base_mhsp.header.n_kv_heads,
            head_dim=base_mhsp.header.head_dim,
            idx_hd=base_mhsp.header.idx_hd,
            idx_kpool=base_mhsp.header.idx_kpool,
            ple_index=base_mhsp.header.ple_index,
            hc=base_mhsp.header.hc,
            gdn_nk=base_mhsp.header.gdn_nk,
            gdn_nv=base_mhsp.header.gdn_nv,
            gdn_dk=base_mhsp.header.gdn_dk,
            gdn_dv=base_mhsp.header.gdn_dv,
            gdn_dconv=base_mhsp.header.gdn_dconv,
            ple_conv_k=base_mhsp.header.ple_conv_k,
            ple_ngram=base_mhsp.header.ple_ngram,
            vocab=0xFFFFFFFF,
            kv_type=base_mhsp.header.kv_type,
            has_mtp=base_mhsp.header.has_mtp,
        )
        u32_tok = np.array([1, 2, 3, 4, 5, 6, 7, 0x80000000], dtype=np.uint32)
        bad_vocab_page = Qwen4StatePage(
            envelope=HybridEnvelope(
                magic=MHSP_MAGIC,
                version=1,
                flags=0,
                header_bytes=base_mhsp.envelope.header_bytes,
                payload_bytes=0,
                n_pos=8,
                tmax=32,
                model_fingerprint=base_mhsp.envelope.model_fingerprint,
                tokenizer_fingerprint=base_mhsp.envelope.tokenizer_fingerprint,
                adapter_fingerprint=base_mhsp.envelope.adapter_fingerprint,
                prefix_token_sha256=hashlib.sha256(u32_tok.tobytes()).digest(),
            ),
            header=big_vocab_hdr,
            layers=base_mhsp.layers,
            ple_conv=base_mhsp.ple_conv,
            tok_hist=u32_tok,
            last_h_nextn=base_mhsp.last_h_nextn,
        )
        with self.assertRaises(MongrelKVValidationError):
            bad_vocab_page.validate()

        # Issue 6 & 7: metadata-only MHSP/CHSP + raw_state_bytes MLX GPU dequant parity!
        mhsp_blob = encode_mhsp(base_mhsp, HybridRecurrentQuant.INT8_G32)
        m_meta = parse_mongrelkv_page_metadata(mhsp_blob)
        self.assertFalse(m_meta.tensors_decoded)
        self.assertEqual(m_meta.layers[0].k_bytes, None)
        self.assertLess(
            estimate_parsed_page_expanded_bytes(m_meta),
            estimate_parsed_page_expanded_bytes(parse_mhsp(mhsp_blob)),
        )
        m_cpu = parse_mhsp(mhsp_blob, decode_recurrent_states=True)
        m_raw = parse_mhsp(mhsp_blob, decode_recurrent_states=False)
        self.assertIsNone(m_raw.layers[1].gdn.state)
        self.assertIsNotNone(m_raw.layers[1].gdn.raw_state_bytes)
        validate_recurrent_state_bytes(
            m_raw.layers[1].gdn.raw_state_bytes,
            m_raw.header.gdn_state_elements(),
            HybridRecurrentQuant.INT8_G32,
        )
        mc_cpu = [CacheList(KVCache(), KVCache()), ArraysCache(4)]
        mc_raw = [CacheList(KVCache(), KVCache()), ArraysCache(4)]
        hydrate_prompt_cache(None, mc_cpu, m_cpu, dtype=mx.float32)
        hydrate_prompt_cache(None, mc_raw, m_raw, dtype=mx.float32)
        np.testing.assert_array_equal(
            np.asarray(mc_raw[1][1], dtype=np.float32),
            np.asarray(mc_cpu[1][1], dtype=np.float32),
        )

        # CHSP metadata-only + raw_state_bytes MLX GPU dequant parity!
        chsp_blob = encode_chsp(_build_rust_parity_chsp(), HybridRecurrentQuant.INT8_G32)
        c_meta = parse_mongrelkv_page_metadata(chsp_blob)
        self.assertFalse(c_meta.tensors_decoded)
        self.assertEqual(estimate_parsed_page_expanded_bytes(c_meta), 0)
        c_cpu = parse_chsp(chsp_blob, decode_recurrent_states=True)
        c_raw = parse_chsp(chsp_blob, decode_recurrent_states=False)
        self.assertIsNone(c_raw.mamba_layers[0].ssm_state)
        self.assertIsNotNone(c_raw.mamba_layers[0].raw_state_bytes)
        cc_cpu = [ArraysCache(2), ArraysCache(2), KVCache()]
        cc_raw = [ArraysCache(2), ArraysCache(2), KVCache()]
        hydrate_prompt_cache(None, cc_cpu, c_cpu, dtype=mx.float32)
        hydrate_prompt_cache(None, cc_raw, c_raw, dtype=mx.float32)
        np.testing.assert_array_equal(
            np.asarray(cc_raw[0][1], dtype=np.float32),
            np.asarray(cc_cpu[0][1], dtype=np.float32),
        )

        # Single-pass digest verification helper.
        sha_c, crc_c = verify_blob_digests(chsp_blob)
        self.assertEqual(
            verify_blob_digests(
                b"",
                expected_sha256=sha_c,
                expected_crc32=crc_c,
                precomputed_sha256=sha_c,
                precomputed_crc32=crc_c,
            ),
            (sha_c, crc_c),
        )

        # TOCTOU-safe digest cache + opt-in immutable cache (default False!) + tenant-isolated MLX cache + server pins!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p_path = root / "state.chsp"
            p_path.write_bytes(chsp_blob)

            pc_def = MongrelKVPageCache()
            self.assertFalse(pc_def.immutable_page_cache)
            s1, r1, pd1 = pc_def.load_verified_summary("state.chsp", allowed_dir=root)
            self.assertEqual(pc_def.stats["digest_misses"], 1)
            s2, _, _ = pc_def.load_verified_summary("state.chsp", allowed_dir=root)
            self.assertEqual(pc_def.stats["digest_hits"], 1)
            # In-place mutation detected immediately when immutable_page_cache=False!
            chsp_bf16 = encode_chsp(_build_rust_parity_chsp(), HybridRecurrentQuant.BF16)
            p_path.write_bytes(chsp_bf16)
            s3, _, _ = pc_def.load_verified_summary("state.chsp", allowed_dir=root)
            self.assertEqual(s3.sha256, compute_sha256_hex(chsp_bf16))
            self.assertEqual(pc_def.stats["digest_misses"], 2)

            # Opt-in immutable path cache + tenant-isolated hydrated MLX cache + raw_blob_loader fallback!
            pc_imm = MongrelKVPageCache(immutable_page_cache=True)
            si1, ri1, pi1 = pc_imm.load_verified_summary(
                "state.chsp", allowed_dir=root, tenant_id="ta"
            )
            hc1 = [ArraysCache(2), ArraysCache(2), KVCache()]
            hr1 = hydrate_prompt_cache(
                None,
                hc1,
                si1.to_loaded_page(),
                dtype=mx.float32,
                page_cache=pc_imm,
                raw_blob=ri1,
                tenant_id="ta",
                policy_digest=pi1,
            )
            self.assertFalse(hr1.extra_metadata["hydrated_cache_hit"])
            self.assertGreater(pc_imm.hydrated_cache.total_bytes, 0)

            si2, ri2, pi2 = pc_imm.load_verified_summary(
                "state.chsp", allowed_dir=root, tenant_id="ta"
            )
            self.assertIsNone(ri2)
            self.assertEqual(pc_imm.stats["immutable_hits"], 1)
            hc2 = [ArraysCache(2), ArraysCache(2), KVCache()]
            hr2 = hydrate_prompt_cache(
                None,
                hc2,
                si2.to_loaded_page(),
                dtype=mx.float32,
                page_cache=pc_imm,
                raw_blob=ri2,
                raw_blob_loader=lambda: pc_imm.load_pinned_blob(
                    "state.chsp", si2, allowed_dir=root
                ),
                tenant_id="ta",
                policy_digest=pi2,
            )
            self.assertTrue(hr2.extra_metadata["hydrated_cache_hit"])

            # Hydrated cache invalidation seamlessly reloads via raw_blob_loader pinning (sha256, crc32)!
            pc_imm.invalidate_hydrated_cache()
            hc3 = [ArraysCache(2), ArraysCache(2), KVCache()]
            hr3 = hydrate_prompt_cache(
                None,
                hc3,
                si2.to_loaded_page(),
                dtype=mx.float32,
                page_cache=pc_imm,
                raw_blob=None,
                raw_blob_loader=lambda: pc_imm.load_pinned_blob(
                    "state.chsp", si2, allowed_dir=root
                ),
                tenant_id="ta",
                policy_digest=pi2,
            )
            self.assertFalse(hr3.extra_metadata["hydrated_cache_hit"])
            # Cross-tenant isolation: tenant "tb" gets its own cache miss.
            hc4 = [ArraysCache(2), ArraysCache(2), KVCache()]
            hr4 = hydrate_prompt_cache(
                None,
                hc4,
                si2.to_loaded_page(),
                dtype=mx.float32,
                page_cache=pc_imm,
                raw_blob=None,
                raw_blob_loader=lambda: pc_imm.load_pinned_blob(
                    "state.chsp", si2, allowed_dir=root
                ),
                tenant_id="tb",
                policy_digest=pi2,
            )
            self.assertFalse(hr4.extra_metadata["hydrated_cache_hit"])

            # Server CLI flags & request-level expected_crc32 / expected_sha256 pins (Issue 3).
            s_args = setup_server_arg_parser().parse_args([])
            self.assertFalse(s_args.mongrel_kv_immutable_page_cache)
            self.assertIsNone(s_args.mongrel_kv_crc32)
            self.assertIsNone(s_args.mongrel_kv_sha256)
            h_srv = self._make_handler(mongrel_kv_dir=str(root))
            h_srv.response_generator.cli_args.mongrel_kv_crc32 = (
                f"{compute_crc32(chsp_bf16):08x}"
            )
            h_srv.response_generator.cli_args.mongrel_kv_sha256 = compute_sha256_hex(
                chsp_bf16
            )
            h_srv.body = {
                "mongrel_kv_page": "state.chsp",
                "mongrel_kv_crc32": f"{compute_crc32(chsp_bf16):08x}",
                "mongrel_kv_sha256": compute_sha256_hex(chsp_bf16),
                "mongrel_kv_tenant_id": "t1",
            }
            h_srv._validate_mongrel_kv_parameters()
            self.assertEqual(
                h_srv.mongrel_kv_args.expected_crc32, compute_crc32(chsp_bf16)
            )
            self.assertEqual(
                h_srv.mongrel_kv_args.expected_sha256, compute_sha256_hex(chsp_bf16)
            )
            h_srv.body["mongrel_kv_sha256"] = "0" * 64
            with self.assertRaises(ValueError):
                h_srv._validate_mongrel_kv_parameters()

        # F2: per-entry rollback survives a throwing slot and STILL restores subsequent entries!
        class _BadKV(KVCache):
            def __init__(self):
                super().__init__()
                self._arm = False

            @property
            def keys(self):
                return getattr(self, "_k", None)

            @keys.setter
            def keys(self, v):
                if getattr(self, "_arm", False):
                    raise RuntimeError("boom")
                self._k = v

        bad_kv = _BadKV()
        good_kv = KVCache()
        good_kv.update_and_fetch(
            mx.ones((1, 2, 2, 32), dtype=mx.float32),
            mx.ones((1, 2, 2, 32), dtype=mx.float32),
        )
        bad_kv._arm = True
        _codec_mod._rollback_kv_entries(
            [(bad_kv, None, None, 0, None), (good_kv, None, None, 0, None)]
        )
        self.assertIsNone(good_kv.keys)
        self.assertEqual(good_kv.offset, 0)

        class _BadArr(ArraysCache):
            def __setitem__(self, i, v):
                if i == 0:
                    raise RuntimeError("boom")
                super().__setitem__(i, v)

        bad_arr = _BadArr(2)
        bad_arr.cache[1] = mx.ones((1, 4), dtype=mx.float32)
        _codec_mod._rollback_array_entries([(bad_arr, [None, None])])
        self.assertIsNone(bad_arr.cache[1])

    def test_hydrated_cache_2gib_default_and_lru_stats(self):
        from mongrelkv_mlx.codec import (
            DEFAULT_HYDRATED_CACHE_MAX_BYTES,
            DEFAULT_HYDRATED_CACHE_MAX_ENTRIES,
            MAX_DECODED_BYTES,
            MAX_HYBRID_PAGE_BYTES,
            MAX_MONGREL_KV_BLOB_BYTES,
            MongrelKVPageCache,
            _BoundedLruCache,
        )

        two_gib = 2 * 1024 * 1024 * 1024
        self.assertEqual(DEFAULT_HYDRATED_CACHE_MAX_BYTES, two_gib)
        self.assertEqual(DEFAULT_HYDRATED_CACHE_MAX_ENTRIES, 16)
        self.assertEqual(MAX_MONGREL_KV_BLOB_BYTES, 1 * 1024 * 1024 * 1024)
        self.assertEqual(MAX_DECODED_BYTES, 4 * 1024 * 1024 * 1024)
        self.assertEqual(MAX_HYBRID_PAGE_BYTES, 1 * 1024 * 1024 * 1024)

        pc = MongrelKVPageCache()
        self.assertEqual(pc.hydrated_cache.max_bytes, two_gib)
        self.assertEqual(pc.hydrated_cache.max_entries, 16)
        all_stats = pc.get_cache_stats()
        self.assertEqual(all_stats["hydrated_cache"]["max_bytes"], two_gib)
        self.assertEqual(all_stats["hydrated_cache"]["max_entries"], 16)

        cache = _BoundedLruCache(max_entries=2, max_bytes=100)
        self.assertIsNone(cache.get("a"))
        self.assertTrue(cache.put("a", "va", 60))
        self.assertEqual(cache.get("a"), "va")
        self.assertTrue(cache.put("b", "vb", 60))
        self.assertIsNone(cache.get("a"))
        self.assertEqual(cache.get("b"), "vb")
        self.assertEqual(
            cache.stats(),
            {
                "entries": 1,
                "resident_bytes": 60,
                "max_entries": 2,
                "max_bytes": 100,
                "hits": 2,
                "misses": 2,
                "evictions": 1,
            },
        )

    def test_stat_verified_hydrated_first_fast_path(self):
        import time
        from unittest.mock import patch

        from mongrelkv_mlx.codec import (
            DEFAULT_PATH_META_CACHE_MAX_ENTRIES,
            MongrelKVIntegrityError,
            MongrelKVPageCache,
            MongrelKVSecurityError,
            MongrelKVValidationError,
        )

        rng = np.random.default_rng(73)
        lmap1 = {
            0: (
                rng.standard_normal((4, 2, 32)).astype(np.float32) * 0.4,
                rng.standard_normal((4, 2, 32)).astype(np.float32) * 0.4,
            )
        }
        lmap2 = {
            0: (
                rng.standard_normal((4, 2, 32)).astype(np.float32) * 0.7,
                rng.standard_normal((4, 2, 32)).astype(np.float32) * 0.7,
            )
        }
        blob1 = encode_mkkv_v2(
            scope="generic_global",
            n_tokens=4,
            layers_kv=lmap1,
            layer_quants={0: KvQuantKind.INT8_G32},
            n_kv_heads=2,
        )
        blob2 = encode_mkkv_v2(
            scope="generic_global",
            n_tokens=4,
            layers_kv=lmap2,
            layer_quants={0: KvQuantKind.INT8_G32},
            n_kv_heads=2,
        )
        self.assertEqual(len(blob1), len(blob2))
        sha1 = compute_sha256_hex(blob1)
        crc1 = compute_crc32(blob1)
        sha2 = compute_sha256_hex(blob2)
        self.assertNotEqual(sha1, sha2)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p_path = root / "doc1.mkkv"
            p_path.write_bytes(blob1)

            pc = MongrelKVPageCache()
            self.assertFalse(pc.immutable_page_cache)
            self.assertFalse(pc.strict_disk_reverify)
            self.assertEqual(
                pc.path_meta_cache.max_entries, DEFAULT_PATH_META_CACHE_MAX_ENTRIES
            )

            # Cold load reads disk, populates path_meta_cache (blob-free!), then hydrates.
            s1, raw1, pd1 = pc.load_verified_summary(
                "doc1.mkkv",
                allowed_dir=root,
                tenant_id="t1",
                expected_sha256=sha1,
                expected_crc32=crc1,
            )
            self.assertIsNotNone(raw1)
            self.assertEqual(pc.stats["stat_fast_path_hits"], 0)
            self.assertEqual(pc.stats["stat_fast_path_misses"], 1)
            self.assertEqual(len(pc.path_meta_cache), 1)
            # Verify path_meta_cache stores ONLY lightweight metadata (zero raw blob views).
            meta_vals = [v[0] for v in pc.path_meta_cache._entries.values()]
            self.assertTrue(
                all(
                    lv.k is None and lv.k_data is None
                    for lv in meta_vals[0].summary.page_metadata.layers
                )
            )

            c_cold = [KVCache()]
            hr_cold = hydrate_prompt_cache(
                None,
                c_cold,
                s1.to_loaded_page(),
                dtype=mx.float32,
                page_cache=pc,
                raw_blob=raw1,
                tenant_id="t1",
                policy_digest=pd1,
            )
            self.assertFalse(hr_cold.extra_metadata["hydrated_cache_hit"])

            # 1. Warm hydrated hit under default immutable_page_cache=False performs
            #    ZERO blob read and ZERO SHA-256 re-hash, returning exact hydrated state!
            read_calls = 0
            hash_calls = 0
            orig_read = MongrelKVPageCache._read_page_bundle_with_id
            orig_sha = _codec_mod.compute_sha256_hex

            def _counting_read(*a, **kw):
                nonlocal read_calls
                read_calls += 1
                return orig_read(*a, **kw)

            def _counting_sha(data):
                nonlocal hash_calls
                hash_calls += 1
                return orig_sha(data)

            with patch.object(
                MongrelKVPageCache, "_read_page_bundle_with_id", side_effect=_counting_read
            ), patch.object(_codec_mod, "compute_sha256_hex", side_effect=_counting_sha):
                s_warm, raw_warm, pd_warm = pc.load_verified_summary(
                    "doc1.mkkv",
                    allowed_dir=root,
                    tenant_id="t1",
                    expected_sha256=sha1,
                    expected_crc32=crc1,
                )
                self.assertIsNone(raw_warm)
                self.assertEqual(s_warm.sha256, sha1)
                self.assertEqual(s_warm.crc32, crc1)
                self.assertEqual(read_calls, 0)
                self.assertEqual(hash_calls, 0)
                self.assertEqual(pc.stats["stat_fast_path_hits"], 1)

                c_warm = [KVCache()]
                hr_warm = hydrate_prompt_cache(
                    None,
                    c_warm,
                    s_warm.to_loaded_page(),
                    dtype=mx.float32,
                    page_cache=pc,
                    raw_blob=raw_warm,
                    raw_blob_loader=lambda: pc.load_pinned_blob(
                        "doc1.mkkv", s_warm, allowed_dir=root
                    ),
                    tenant_id="t1",
                    policy_digest=pd_warm,
                )
                self.assertTrue(hr_warm.extra_metadata["hydrated_cache_hit"])
                self.assertEqual(read_calls, 0)
                self.assertEqual(hash_calls, 0)

            np.testing.assert_array_equal(
                np.asarray(c_warm[0].keys, dtype=np.float32),
                np.asarray(c_cold[0].keys, dtype=np.float32),
            )
            np.testing.assert_array_equal(
                np.asarray(c_warm[0].values, dtype=np.float32),
                np.asarray(c_cold[0].values, dtype=np.float32),
            )

            # 2. Fail-closed digest-pin mismatch rejection on a warm stat-verified hit!
            with self.assertRaises(MongrelKVIntegrityError):
                pc.load_verified_summary(
                    "doc1.mkkv",
                    allowed_dir=root,
                    tenant_id="t1",
                    expected_sha256="0" * 64,
                )
            with self.assertRaises(MongrelKVIntegrityError):
                pc.load_verified_summary(
                    "doc1.mkkv",
                    allowed_dir=root,
                    tenant_id="t1",
                    expected_crc32=(crc1 ^ 0x1),
                )

            # 3. strict_disk_reverify=True (kwarg and env var) forces full re-read!
            read_calls = 0
            with patch.object(
                MongrelKVPageCache, "_read_page_bundle_with_id", side_effect=_counting_read
            ):
                s_strict, raw_strict, _ = pc.load_verified_summary(
                    "doc1.mkkv",
                    allowed_dir=root,
                    tenant_id="t1",
                    expected_sha256=sha1,
                    strict_disk_reverify=True,
                )
                self.assertIsNotNone(raw_strict)
                self.assertEqual(s_strict.sha256, sha1)
                self.assertEqual(read_calls, 1)

            with patch.dict(os.environ, {"MONGRELKV_STRICT_DISK_REVERIFY": "1"}):
                pc_env = MongrelKVPageCache()
                self.assertTrue(pc_env.strict_disk_reverify)
                read_calls = 0
                with patch.object(
                    MongrelKVPageCache,
                    "_read_page_bundle_with_id",
                    side_effect=_counting_read,
                ):
                    _, raw_env, _ = pc_env.load_verified_summary(
                        "doc1.mkkv", allowed_dir=root, tenant_id="t1"
                    )
                    self.assertIsNotNone(raw_env)
                    self.assertEqual(read_calls, 1)
                    self.assertEqual(len(pc_env.path_meta_cache), 0)

            # Tenant isolation + invalidate_tenant leaves other tenants intact.
            s_t2, raw_t2, pd_t2 = pc.load_verified_summary(
                "doc1.mkkv", allowed_dir=root, tenant_id="t2"
            )
            self.assertIsNotNone(raw_t2)
            hydrate_prompt_cache(
                None,
                [KVCache()],
                s_t2.to_loaded_page(),
                dtype=mx.float32,
                page_cache=pc,
                raw_blob=raw_t2,
                tenant_id="t2",
                policy_digest=pd_t2,
            )
            pc.invalidate_tenant("t2")
            self.assertEqual(len(pc.path_meta_cache), 1)
            # Re-verify t1 is still warm after invalidate_tenant("t2").
            s_t1_still, raw_t1_still, _ = pc.load_verified_summary(
                "doc1.mkkv", allowed_dir=root, tenant_id="t1"
            )
            self.assertIsNone(raw_t1_still)
            self.assertEqual(s_t1_still.sha256, sha1)

            # 4. Symlink rejection (O_NOFOLLOW / follow_symlinks=False) in stat path!
            sym_path = root / "sym_doc.mkkv"
            os.symlink(p_path, sym_path)
            with self.assertRaises(MongrelKVSecurityError):
                pc.load_verified_summary("sym_doc.mkkv", allowed_dir=root, tenant_id="t1")
            with self.assertRaises(MongrelKVSecurityError):
                pc.load_verified_summary(sym_path, tenant_id="t1")

            # 5. Same-size in-place overwrite + mtime restore (os.utime) changing ctime
            #    MUST detect corrupted/mutated bytes fail-closed!
            st_orig = os.stat(p_path)
            time.sleep(0.02)
            # In-place overwrite on EXACT same inode with identical size (corrupt bytes).
            corrupt_blob = bytearray(blob2)
            corrupt_blob[0:4] = b"XXXX"
            self.assertEqual(len(corrupt_blob), len(blob1))
            wfd = os.open(str(p_path), os.O_WRONLY)
            try:
                os.write(wfd, bytes(corrupt_blob))
            finally:
                os.close(wfd)
            os.utime(p_path, ns=(st_orig.st_atime_ns, st_orig.st_mtime_ns))
            st_after = os.stat(p_path)
            self.assertEqual(st_after.st_ino, st_orig.st_ino)
            self.assertEqual(st_after.st_size, st_orig.st_size)
            self.assertEqual(st_after.st_mtime_ns, st_orig.st_mtime_ns)
            self.assertNotEqual(st_after.st_ctime_ns, st_orig.st_ctime_ns)

            # With pinned sha1 -> rejects fail-closed with MongrelKVIntegrityError AND evicts stale meta!
            evictions_before = pc.stats["stat_stale_evictions"]
            with self.assertRaises(MongrelKVIntegrityError):
                pc.load_verified_summary(
                    "doc1.mkkv",
                    allowed_dir=root,
                    tenant_id="t1",
                    expected_sha256=sha1,
                )
            self.assertEqual(pc.stats["stat_stale_evictions"], evictions_before + 1)
            self.assertEqual(len(pc.path_meta_cache), 0)

            # Without digest pin -> corrupted bytes still fail-closed during parse!
            with self.assertRaises(MongrelKVValidationError):
                pc.load_verified_summary("doc1.mkkv", allowed_dir=root, tenant_id="t1")

            # Also verify valid same-size overwrite + mtime restore serves NEW page (never stale!).
            p_path.write_bytes(blob1)
            s_re, raw_re, pd_re = pc.load_verified_summary(
                "doc1.mkkv", allowed_dir=root, tenant_id="t1"
            )
            hydrate_prompt_cache(
                None,
                [KVCache()],
                s_re.to_loaded_page(),
                dtype=mx.float32,
                page_cache=pc,
                raw_blob=raw_re,
                tenant_id="t1",
                policy_digest=pd_re,
            )
            st_re = os.stat(p_path)
            time.sleep(0.02)
            wfd2 = os.open(str(p_path), os.O_WRONLY)
            try:
                os.write(wfd2, blob2)
            finally:
                os.close(wfd2)
            os.utime(p_path, ns=(st_re.st_atime_ns, st_re.st_mtime_ns))
            s_new, raw_new, _ = pc.load_verified_summary(
                "doc1.mkkv", allowed_dir=root, tenant_id="t1"
            )
            self.assertIsNotNone(raw_new)
            self.assertEqual(s_new.sha256, sha2)

            # Telemetry & CLI flag checks.
            stats_all = pc.get_cache_stats()
            self.assertIn("path_meta_cache", stats_all)
            self.assertIn("stat_fast_path", stats_all)
            self.assertGreaterEqual(stats_all["stat_fast_path"]["hits"], 1)
            self.assertGreaterEqual(stats_all["stat_fast_path"]["stale_evictions"], 2)
            s_cli = setup_server_arg_parser().parse_args(
                ["--mongrel-kv-strict-disk-reverify"]
            )
            self.assertTrue(s_cli.mongrel_kv_strict_disk_reverify)

    def test_mkkv_byte_caps_gemma4_31b_and_configurable_overrides(self):
        from unittest.mock import patch

        from mongrelkv_mlx import (
            MAX_DECODED_BYTES,
            MAX_MONGREL_KV_BLOB_BYTES,
            MKKV_MAGIC,
            MKKV_QUANT_MIXED_V2,
            MKKV_VERSION_V2,
            SCOPE_TO_WIRE_ID,
            resolve_max_blob_bytes,
            resolve_max_decoded_bytes,
            resolve_mongrelkv_page_path,
        )
        from mongrelkv_mlx.codec import MKKV_HEADER_FMT, MKKV_V2_LAYER_DESC_FMT

        self.assertEqual(MAX_MONGREL_KV_BLOB_BYTES, 1 * 1024 * 1024 * 1024)
        self.assertEqual(MAX_DECODED_BYTES, 4 * 1024 * 1024 * 1024)
        self.assertEqual(resolve_max_blob_bytes(), 1 * 1024 * 1024 * 1024)
        self.assertEqual(resolve_max_decoded_bytes(), 4 * 1024 * 1024 * 1024)

        def _build_zero_gemma4_31b_v2_blob(n_tokens: int) -> bytes:
            lids = (5, 11, 17, 23, 29, 35, 41, 47, 53, 59)
            n_kv_heads = 4
            hd = 512
            n_el = n_tokens * n_kv_heads * hd
            scales_len = (n_el // 32) * 2
            scales_one = b"\x00\x3c" * (scales_len // 2)
            q4_zeros = bytes(n_el // 2)
            q8_zeros = bytes(n_el)
            buf = bytearray()
            buf.extend(
                struct.pack(
                    MKKV_HEADER_FMT,
                    MKKV_MAGIC,
                    MKKV_VERSION_V2,
                    SCOPE_TO_WIRE_ID["generic_global"],
                    MKKV_QUANT_MIXED_V2,
                    0,
                    n_kv_heads,
                    n_tokens,
                    len(lids),
                    0,
                )
            )
            for lid in lids:
                is_last = lid == lids[-1]
                lq = KvQuantKind.INT8_G32 if is_last else KvQuantKind.INT4_G32
                d_bytes = q8_zeros if is_last else q4_zeros
                buf.extend(
                    struct.pack(
                        MKKV_V2_LAYER_DESC_FMT,
                        lid,
                        hd,
                        lq.as_v2_u8(),
                        lq.group_size,
                        0,
                        0,
                        len(d_bytes),
                        len(d_bytes),
                        scales_len,
                        scales_len,
                    )
                )
                buf.extend(d_bytes)
                buf.extend(d_bytes)
                buf.extend(scales_one)
                buf.extend(scales_one)
            return bytes(buf)

        g4_4k_blob = _build_zero_gemma4_31b_v2_blob(4004)
        expected_4k_fp32 = 10 * 4004 * 4 * 512 * 2 * 4
        self.assertEqual(expected_4k_fp32, 656_015_360)
        parsed_4k = parse_mkkv(g4_4k_blob, decode_tensors=False, validate_numeric=True)
        self.assertEqual(parsed_4k.n_tokens, 4004)

        with tempfile.TemporaryDirectory() as td:
            p4k = Path(td) / "gemma4_31b_4004.mkkv"
            p4k.write_bytes(g4_4k_blob)
            loaded_4k = load_mongrelkv_page(p4k, decode_tensors=False)
            self.assertEqual(loaded_4k.page.n_tokens, 4004)

            import re

            with self.assertRaises(MongrelKVValidationError) as ctx_old:
                load_mongrelkv_page(
                    p4k, decode_tensors=False, max_decoded_bytes=256 * 1024 * 1024
                )
            msg_old = str(ctx_old.exception)
            self.assertNotIn("328007680", msg_old)
            m_dec = re.search(
                r"set MONGRELKV_MAX_DECODED_BYTES to at least (\d+) or pass max_decoded_bytes=(\d+)",
                msg_old,
            )
            self.assertIsNotNone(m_dec, msg_old)
            assert m_dec is not None
            self.assertEqual(int(m_dec.group(1)), expected_4k_fp32)
            self.assertEqual(int(m_dec.group(2)), expected_4k_fp32)
            with patch.dict(
                os.environ, {"MONGRELKV_MAX_DECODED_BYTES": m_dec.group(1)}
            ):
                self.assertEqual(
                    load_mongrelkv_page(p4k, decode_tensors=False).page.n_tokens, 4004
                )

            with patch.dict(
                os.environ, {"MONGRELKV_MAX_DECODED_BYTES": str(256 * 1024 * 1024)}
            ):
                with self.assertRaises(MongrelKVValidationError):
                    load_mongrelkv_page(p4k, decode_tensors=False)
                self.assertEqual(
                    load_mongrelkv_page(
                        p4k, decode_tensors=False, max_decoded_bytes=expected_4k_fp32
                    ).page.n_tokens,
                    4004,
                )

            with self.assertRaises(MongrelKVValidationError) as ctx_blob:
                load_mongrelkv_page(
                    p4k, decode_tensors=False, max_blob_bytes=len(g4_4k_blob) - 1
                )
            m_blob = re.search(
                r"set MONGRELKV_MAX_BLOB_BYTES to at least (\d+) or pass max_blob_bytes=(\d+)",
                str(ctx_blob.exception),
            )
            self.assertIsNotNone(m_blob, str(ctx_blob.exception))
            assert m_blob is not None
            self.assertEqual(int(m_blob.group(1)), len(g4_4k_blob))
            self.assertEqual(int(m_blob.group(2)), len(g4_4k_blob))
            with patch.dict(os.environ, {"MONGRELKV_MAX_BLOB_BYTES": m_blob.group(1)}):
                self.assertEqual(
                    load_mongrelkv_page(p4k, decode_tensors=False).page.n_tokens, 4004
                )

            with patch.dict(
                os.environ, {"MONGRELKV_MAX_BLOB_BYTES": str(len(g4_4k_blob) - 1)}
            ):
                with self.assertRaises(MongrelKVValidationError):
                    resolve_mongrelkv_page_path("gemma4_31b_4004.mkkv", td)
                self.assertEqual(
                    resolve_mongrelkv_page_path(
                        "gemma4_31b_4004.mkkv", td, max_blob_bytes=len(g4_4k_blob)
                    ),
                    p4k.resolve(),
                )

            pc = MongrelKVPageCache()
            summary, _, _ = pc.load_verified_summary(
                "gemma4_31b_4004.mkkv", allowed_dir=td, tenant_id="t1"
            )
            self.assertEqual(summary.page_metadata.n_tokens, 4004)
            with self.assertRaises(MongrelKVValidationError):
                pc.load_verified_summary(
                    "gemma4_31b_4004.mkkv",
                    allowed_dir=td,
                    tenant_id="t1",
                    max_decoded_bytes=256 * 1024 * 1024,
                )
            with self.assertRaises(MongrelKVValidationError):
                pc.load_verified_summary(
                    "gemma4_31b_4004.mkkv",
                    allowed_dir=td,
                    tenant_id="t1",
                    max_blob_bytes=len(g4_4k_blob) - 1,
                )

        rng = np.random.default_rng(17)
        small_kv = {
            0: (
                rng.standard_normal((8, 2, 32)).astype(np.float32) * 0.2,
                rng.standard_normal((8, 2, 32)).astype(np.float32) * 0.2,
            )
        }
        small_v1 = encode_mkkv_v1(
            scope="generic_global",
            quant=KvQuantKind.INT8_G32,
            n_tokens=8,
            layers_kv=small_kv,
            n_kv_heads=2,
        )
        small_v2 = encode_mkkv_v2(
            scope="generic_global",
            n_tokens=8,
            layers_kv=small_kv,
            layer_quants={0: KvQuantKind.INT8_G32},
            n_kv_heads=2,
        )
        with self.assertRaises(MongrelKVValidationError):
            encode_mkkv_v2(
                scope="generic_global",
                n_tokens=8,
                layers_kv=small_kv,
                layer_quants={0: KvQuantKind.INT8_G32},
                n_kv_heads=2,
                max_decoded_bytes=4095,
            )
        with self.assertRaises(MongrelKVValidationError):
            encode_mkkv_v1(
                scope="generic_global",
                quant=KvQuantKind.INT8_G32,
                n_tokens=8,
                layers_kv=small_kv,
                n_kv_heads=2,
                max_blob_bytes=len(small_v1) - 1,
            )

        for bad in ("", "   ", "0", "-1", "+1024", " 1024 ", "100MB", "1.5", "abc", str((1 << 40) + 1)):
            with patch.dict(os.environ, {"MONGRELKV_MAX_BLOB_BYTES": bad}):
                with self.assertRaises(MongrelKVValidationError):
                    resolve_max_blob_bytes()
            with patch.dict(os.environ, {"MONGRELKV_MAX_DECODED_BYTES": bad}):
                with self.assertRaises(MongrelKVValidationError):
                    resolve_max_decoded_bytes()
        for bad_kw in (0, -1, True, False, "1024", 1.5, (1 << 40) + 1):
            with self.assertRaises(MongrelKVValidationError):
                resolve_max_blob_bytes(bad_kw)  # type: ignore[arg-type]
            with self.assertRaises(MongrelKVValidationError):
                resolve_max_decoded_bytes(bad_kw)  # type: ignore[arg-type]

    def test_v120_fwht_quant_hydration_extraction_and_generic_mla_fail_closed(self):
        # 1. Wire IDs & scope/quant metadata for MongrelKV v1.2.0.
        self.assertEqual(SCOPE_TO_WIRE_ID["generic_mla"], 9)
        self.assertEqual(WIRE_ID_TO_SCOPE[9], "generic_mla")
        self.assertTrue(is_mla_scope("generic_mla"))
        self.assertFalse(is_mla_scope("generic_global"))
        self.assertFalse(scope_has_local_layers("generic_mla"))
        self.assertEqual(MLA_B512_ROT_DIM, 512)
        self.assertEqual(MLA_B512_HEAD_DIM, 576)

        for wid, qk, lbl in (
            (1, KvQuantKind.BF16, "bf16"),
            (2, KvQuantKind.INT8_G32, "int8_g32"),
            (3, KvQuantKind.INT4_G32, "int4_g32"),
            (4, KvQuantKind.K_INT8_V_INT4_G32_FWHT, "k_int8_v_int4_g32_fwht"),
            (5, KvQuantKind.K_INT4_V_INT4_G32_FWHT, "k_int4_v_int4_g32_fwht"),
            (6, KvQuantKind.MLA_INT4_G32_FWHT, "mla_int4_g32_fwht"),
            (7, KvQuantKind.MLA_INT4_G32_FWHT_B512, "mla_int4_g32_fwht_b512"),
        ):
            self.assertEqual(KvQuantKind.from_v2_u8(wid), qk)
            self.assertEqual(qk.as_v2_u8(), wid)
            self.assertEqual(KvQuantKind.from_str(lbl), qk)
            self.assertEqual(qk.label, lbl)
        for bad_id in (0, 8, 9, 255):
            with self.assertRaises(MongrelKVValidationError):
                KvQuantKind.from_v2_u8(bad_id)

        # 2. Canonical orthonormal Sylvester FWHT self-inverse + block-512 RoPE tail invariance.
        rng = np.random.default_rng(120)
        x512 = rng.standard_normal((3, 2, 512)).astype(np.float32) * 0.5
        y512 = fwht_f32_last_dim(x512)
        x512_rt = fwht_f32_last_dim(y512)
        self.assertLess(float(np.max(np.abs(x512_rt - x512))), 1e-5)

        x576 = rng.standard_normal((2, 1, 576)).astype(np.float32) * 0.5
        y576 = block_fwht_512_f32_last_dim(x576)
        # Unrotated tail [512:576] MUST be preserved bit-for-bit.
        np.testing.assert_array_equal(
            y576[..., 512:].view(np.uint32), x576[..., 512:].view(np.uint32)
        )
        x576_rt = block_fwht_512_f32_last_dim(y576)
        self.assertLess(float(np.max(np.abs(x576_rt[..., :512] - x576[..., :512]))), 1e-5)
        np.testing.assert_array_equal(
            x576_rt[..., 512:].view(np.uint32), x576[..., 512:].view(np.uint32)
        )
        with self.assertRaises(MongrelKVValidationError):
            fwht_f32_last_dim(np.zeros((1, 1, 96), dtype=np.float32))
        with self.assertRaises(MongrelKVValidationError):
            block_fwht_512_f32_last_dim(np.zeros((1, 1, 512), dtype=np.float32))

        # 3. Zero-borrow INT4 unpack exhaustive parity across all 256 byte values (NumPy + MLX).
        all_bytes = np.arange(256, dtype=np.uint8)
        scales_one = np.full((16,), np.float16(1.0), dtype="<f2").tobytes()
        dq_np = dequantize_mkkv_tensor(all_bytes.tobytes(), scales_one, KvQuantKind.INT4_G32, (1, 1, 512))
        ref_vals = []
        for b in range(256):
            lo = (b & 0x0F) - (16 if (b & 0x08) else 0)
            hi = (b >> 4) - (16 if (b & 0x80) else 0)
            ref_vals.extend([float(lo), float(hi)])
        np.testing.assert_array_equal(dq_np.reshape(-1), np.asarray(ref_vals, dtype=np.float32))
        p_mx = mx.array(all_bytes.reshape(16, 16))
        s_u16_mx = mx.full((16, 1), 0x3C00, dtype=mx.uint16)
        out_mx, ok_mx = _codec_mod._mx_dequant_int4_g32(p_mx, s_u16_mx, s_u16_mx.view(mx.float16))
        mx.eval(out_mx, ok_mx)
        self.assertTrue(bool(ok_mx.item()))
        np.testing.assert_array_equal(
            np.asarray(out_mx, dtype=np.float32).reshape(-1),
            np.asarray(ref_vals, dtype=np.float32),
        )

        # 4. FWHT layer_quant_id 4 & 5: lazy vs eager hydration parity (pos_offset=0, RoPE rebase, partial overlap)
        #    and live extraction roundtrip.
        model = gemma4_text.Model(
            gemma4_text.ModelArgs(
                hidden_size=32,
                num_hidden_layers=24,
                intermediate_size=64,
                num_attention_heads=2,
                head_dim=64,
                global_head_dim=128,
                global_partial_rotary_factor=0.25,
                vocab_size=64,
                vocab_size_per_layer_input=64,
                num_key_value_heads=2,
                num_kv_shared_layers=0,
                hidden_size_per_layer_input=16,
                sliding_window=512,
                sliding_window_pattern=6,
                layer_types=[
                    "full_attention" if is_global_layer(i) else "sliding_attention"
                    for i in range(24)
                ],
                use_double_wide_mlp=False,
            )
        )
        n_tok, n_kv, hd = 6, 2, 64
        # Build synthetic pure-GQA 2-layer model for full coverage extraction & partial overlap testing.
        raw_kv = {
            5: (
                rng.standard_normal((n_tok, 2, 128)).astype(np.float32) * 0.35,
                rng.standard_normal((n_tok, 2, 128)).astype(np.float32) * 0.35,
            ),
            11: (
                rng.standard_normal((n_tok, 2, 128)).astype(np.float32) * 0.35,
                rng.standard_normal((n_tok, 2, 128)).astype(np.float32) * 0.35,
            ),
            17: (
                rng.standard_normal((n_tok, 2, 128)).astype(np.float32) * 0.35,
                rng.standard_normal((n_tok, 2, 128)).astype(np.float32) * 0.35,
            ),
            23: (
                rng.standard_normal((n_tok, 2, 128)).astype(np.float32) * 0.35,
                rng.standard_normal((n_tok, 2, 128)).astype(np.float32) * 0.35,
            ),
        }
        # Confirm asymmetric wire lengths for layer_quant_id=4 (INT8 K, INT4 V).
        kd, vd, ks, vs = expected_mkkv_layer_kv_lengths(
            "fa_5_11_17_23", KvQuantKind.K_INT8_V_INT4_G32_FWHT, n_tok, 2, 128
        )
        self.assertEqual(kd, n_tok * 2 * 128)
        self.assertEqual(vd, (n_tok * 2 * 128) // 2)
        self.assertEqual(ks, ((n_tok * 2 * 128) // 32) * 2)
        self.assertEqual(vs, ks)

        for lq_map in (
            {
                5: KvQuantKind.K_INT8_V_INT4_G32_FWHT,
                11: KvQuantKind.K_INT8_V_INT4_G32_FWHT,
                17: KvQuantKind.K_INT8_V_INT4_G32_FWHT,
                23: KvQuantKind.INT8_G32,
            },
            {
                5: KvQuantKind.K_INT4_V_INT4_G32_FWHT,
                11: KvQuantKind.K_INT4_V_INT4_G32_FWHT,
                17: KvQuantKind.K_INT4_V_INT4_G32_FWHT,
                23: KvQuantKind.K_INT4_V_INT4_G32_FWHT,
            },
        ):
            blob = encode_mkkv_v2(
                scope="fa_5_11_17_23",
                n_tokens=n_tok,
                layers_kv=raw_kv,
                layer_quants=lq_map,
                n_kv_heads=2,
            )
            eager_p = parse_mkkv(blob, decode_tensors=True)
            lazy_p = parse_mkkv(blob, decode_tensors=False, validate_numeric=True)
            for pos_off in (0, 4):
                c_eager = make_prompt_cache(model)
                c_lazy = make_prompt_cache(model)
                if pos_off > 0:
                    sys_toks = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
                    mx.eval(model(sys_toks, cache=c_eager))
                    mx.eval(model(sys_toks, cache=c_lazy))
                hydrate_prompt_cache(
                    model,
                    c_eager,
                    eager_p,
                    pos_offset=pos_off,
                    dtype=mx.float32,
                )
                hydrate_prompt_cache(
                    model,
                    c_lazy,
                    lazy_p,
                    pos_offset=pos_off,
                    dtype=mx.float32,
                )
                for lid in (5, 11, 17, 23):
                    mx.eval(c_eager[lid].keys, c_eager[lid].values, c_lazy[lid].keys, c_lazy[lid].values)
                    np.testing.assert_array_equal(
                        np.asarray(c_eager[lid].keys, dtype=np.float32),
                        np.asarray(c_lazy[lid].keys, dtype=np.float32),
                    )
                    np.testing.assert_array_equal(
                        np.asarray(c_eager[lid].values, dtype=np.float32),
                        np.asarray(c_lazy[lid].values, dtype=np.float32),
                    )

            # Live extraction roundtrip with FWHT quant (v2 succeeds, v1 fails closed).
            c_src = make_prompt_cache(model)
            mx.eval(model(mx.array([[10, 20, 30, 40]], dtype=mx.int32), cache=c_src))
            ext_blob = extract_mkkv_page(
                model,
                c_src,
                version=2,
                scope="fa_5_11_17_23",
                quant=KvQuantKind.K_INT8_V_INT4_G32_FWHT,
                last_layer_q8=True,
            )
            ext_parsed = parse_mkkv(ext_blob, decode_tensors=True)
            self.assertEqual(ext_parsed.layers[0].quant, KvQuantKind.K_INT8_V_INT4_G32_FWHT)
            self.assertEqual(ext_parsed.layers[-1].quant, KvQuantKind.INT8_G32)
            with self.assertRaises(MongrelKVValidationError):
                extract_mkkv_page(
                    model,
                    c_src,
                    version=1,
                    scope="fa_5_11_17_23",
                    quant=KvQuantKind.K_INT8_V_INT4_G32_FWHT,
                )

        # Pure-GQA partial-overlap hydration on lazy FWHT page (slices V & applies inverse FWHT).
        gqa_kv = {
            0: (
                rng.standard_normal((n_tok, n_kv, hd)).astype(np.float32) * 0.3,
                rng.standard_normal((n_tok, n_kv, hd)).astype(np.float32) * 0.3,
            )
        }
        gqa_blob = encode_mkkv_v2(
            scope="generic_global",
            n_tokens=n_tok,
            layers_kv=gqa_kv,
            layer_quants={0: KvQuantKind.K_INT8_V_INT4_G32_FWHT},
            n_kv_heads=n_kv,
        )
        gqa_eager = parse_mkkv(gqa_blob, decode_tensors=True)
        gqa_lazy = parse_mkkv(gqa_blob, decode_tensors=False, validate_numeric=True)
        c_ov_e = [KVCache()]
        c_ov_l = [KVCache()]
        pref_k = mx.zeros((1, n_kv, 2, hd), dtype=mx.float32)
        pref_v = mx.zeros((1, n_kv, 2, hd), dtype=mx.float32)
        c_ov_e[0].update_and_fetch(pref_k, pref_v)
        c_ov_l[0].update_and_fetch(pref_k, pref_v)
        res_ov = hydrate_prompt_cache(None, c_ov_l, gqa_lazy, pos_offset=0, dtype=mx.float32)
        hydrate_prompt_cache(None, c_ov_e, gqa_eager, pos_offset=0, dtype=mx.float32)
        self.assertTrue(res_ov.extra_metadata["partial_overlap"])
        self.assertEqual(res_ov.n_tokens, n_tok - 2)
        mx.eval(c_ov_e[0].keys, c_ov_e[0].values, c_ov_l[0].keys, c_ov_l[0].values)
        np.testing.assert_array_equal(
            np.asarray(c_ov_e[0].keys, dtype=np.float32),
            np.asarray(c_ov_l[0].keys, dtype=np.float32),
        )
        np.testing.assert_array_equal(
            np.asarray(c_ov_e[0].values, dtype=np.float32),
            np.asarray(c_ov_l[0].values, dtype=np.float32),
        )

        # 5. scope_id=9 (`generic_mla`) with layer_quant_id 6 (d=512) & 7 (d=576):
        #    wire encode/decode/lazy-validate roundtrip + fail closed on strict_bolt & KVCache hydration/extraction.
        for mla_q, mla_hd in (
            (KvQuantKind.MLA_INT4_G32_FWHT, 512),
            (KvQuantKind.MLA_INT4_G32_FWHT_B512, 576),
        ):
            k_mla = rng.standard_normal((2, 1, mla_hd)).astype(np.float32) * 0.4
            mla_blob = encode_mkkv_v2(
                scope="generic_mla",
                n_tokens=2,
                layers_kv={0: (k_mla, None)},
                layer_quants={0: mla_q},
                n_kv_heads=1,
            )
            with self.assertRaises(MongrelKVValidationError):
                parse_mkkv(mla_blob, strict_bolt_geometry=True)
            mla_p = parse_mkkv(mla_blob, strict_bolt_geometry=False, decode_tensors=True)
            self.assertTrue(mla_p.is_mla)
            self.assertTrue(mla_p.has_decoded_tensors)
            self.assertIsNone(mla_p.layers[0].v)
            self.assertEqual(mla_p.layers[0].k.shape, (2, 1, mla_hd))
            mla_lazy = parse_mkkv(mla_blob, strict_bolt_geometry=False, decode_tensors=False)
            mla_lazy.validate_numeric()
            k_dq, v_dq = mla_lazy.layers[0].dequantize(2, 1, scope="generic_mla")
            self.assertIsNone(v_dq)
            np.testing.assert_array_equal(k_dq, mla_p.layers[0].k)

            # Hydrating K-only MLA into standard MLX KVCache fails closed without mutating cache.
            c_untouched = [KVCache()]
            with self.assertRaises(MongrelKVCompatibilityError):
                hydrate_prompt_cache(None, c_untouched, mla_p, dtype=mx.float32)
            self.assertEqual(c_untouched[0].offset, 0)
            self.assertIsNone(c_untouched[0].keys)

            # prepare_and_hydrate_prompt_cache with pos_offset > 0 MUST reject MLA BEFORE prefix prefill!
            c_pref_untouched = make_prompt_cache(model)
            with self.assertRaises(MongrelKVCompatibilityError):
                prepare_and_hydrate_prompt_cache(
                    model,
                    [1, 2, 3, 4],
                    mla_p,
                    pos_offset=2,
                    prompt_cache=c_pref_untouched,
                    dtype=mx.float32,
                )
            for layer_c in c_pref_untouched:
                self.assertEqual(layer_c.offset, 0)
                self.assertIsNone(layer_c.keys)

            # Extracting generic_mla or MLA quant from standard MLX cache fails closed.
            with self.assertRaises(MongrelKVCompatibilityError):
                extract_mkkv_page(model, make_prompt_cache(model), scope="generic_mla", quant=mla_q)
            with self.assertRaises(MongrelKVCompatibilityError):
                extract_mkkv_page(model, make_prompt_cache(model), scope="fa_5_11_17_23", quant=mla_q)

        # Malformed in-memory MKKV pages (unknown scope, empty layers, oversized head_dim)
        # MUST fail closed in prepare_and_hydrate_prompt_cache BEFORE prefix prefill.
        for bad_page in (
            _codec_mod.MongrelKVPage(2, True, "unknown_scope", KvQuantKind.BF16, 0, 1, 2, ()),
            _codec_mod.MongrelKVPage(
                2,
                True,
                "generic_global",
                KvQuantKind.BF16,
                0,
                1,
                2,
                (_codec_mod.MongrelKVLayer(0, 65536, True, KvQuantKind.K_INT8_V_INT4_G32_FWHT, None, None),),
            ),
        ):
            c_bad = make_prompt_cache(model)
            with self.assertRaises(MongrelKVValidationError):
                prepare_and_hydrate_prompt_cache(
                    model, [1, 2, 3, 4], bad_page, pos_offset=2, prompt_cache=c_bad, dtype=mx.float32
                )
            for layer_c in c_bad:
                self.assertEqual(layer_c.offset, 0)
                self.assertIsNone(layer_c.keys)

    def test_official_v120_conformance_68_of_68_vectors(self):
        env_dir = os.environ.get("MONGRELKV_CONFORMANCE_DIR")
        conf_dir = (
            Path(env_dir)
            if env_dir
            else Path(__file__).resolve().parents[2] / "mongrelkv" / "conformance"
        )
        vectors_path = conf_dir / "vectors.json"
        if not vectors_path.is_file():
            if env_dir or os.environ.get("MONGRELKV_REQUIRE_CONFORMANCE") == "1":
                self.fail(f"Required MongrelKV conformance vectors missing at {vectors_path}")
            self.skipTest(f"Sibling MongrelKV conformance fixtures not found at {vectors_path}")

        doc = json.loads(vectors_path.read_text(encoding="utf-8"))
        pos_list = doc["positive"]
        neg_list = doc["negative"]
        rope_list = doc["rope"]
        neg_sec_list = doc["negative_security"]
        self.assertEqual(len(pos_list), 15)
        self.assertEqual(len(neg_list), 38)
        self.assertEqual(len(rope_list), 3)
        self.assertEqual(len(neg_sec_list), 8)
        checked = 0

        def _sha256_f32_arrays(arrays):
            h = hashlib.sha256()
            for a in arrays:
                h.update(np.ascontiguousarray(a, dtype="<f4").tobytes())
            return h.hexdigest()

        # 1. All 15 positive fixtures (byte_len, CRC32, SHA-256, decoded FP32 digests, bit-exact re-encode, lazy parse).
        for entry in pos_list:
            raw = (conf_dir / entry["path"]).read_bytes()
            self.assertEqual(len(raw), entry["byte_len"], entry["id"])
            verify_crc32(raw, entry["crc32"])
            self.assertEqual(compute_sha256_hex(raw), entry["sha256"], entry["id"])
            strict_bolt = bool(entry.get("strict_bolt_geometry", True))
            page = parse_mongrelkv_page(raw, strict_bolt_geometry=strict_bolt)
            lazy = parse_mongrelkv_page_metadata(
                raw, strict_bolt_geometry=strict_bolt, validate_numeric=True
            )
            self.assertEqual(type(page), type(lazy), entry["id"])

            if entry["format"] == "MKKV":
                self.assertEqual(page.scope, entry["scope"], entry["id"])
                self.assertEqual(list(page.layer_ids), entry["layer_ids"], entry["id"])
                got_first8 = page.layers[0].k.reshape(-1)[:8].tolist()
                self.assertEqual(
                    got_first8, [float(x) for x in entry["dequant_f32_first8"]], entry["id"]
                )
                arrs = []
                for lv in page.layers:
                    arrs.append(lv.k)
                    if lv.v is not None:
                        arrs.append(lv.v)
                self.assertEqual(
                    _sha256_f32_arrays(arrs), entry["dequant_f32_le_sha256"], entry["id"]
                )
                layers_kv = {lv.layer_id: (lv.k, lv.v) for lv in page.layers}
                if page.is_mixed_v2:
                    reenc = encode_mkkv_v2(
                        scope=page.scope,
                        n_tokens=page.n_tokens,
                        layers_kv=layers_kv,
                        layer_quants={lv.layer_id: lv.quant for lv in page.layers},
                        n_kv_heads=page.n_kv_heads,
                    )
                else:
                    reenc = encode_mkkv_v1(
                        scope=page.scope,
                        quant=page.page_quant,
                        n_tokens=page.n_tokens,
                        layers_kv=layers_kv,
                        n_kv_heads=page.n_kv_heads,
                    )
                self.assertEqual(reenc, raw, entry["id"])
            elif entry["format"] == "MHSP":
                shape = (page.envelope.n_pos, page.header.n_kv_heads, page.header.head_dim)
                kv_arrs = []
                for layer in page.layers:
                    if layer.k_bytes is not None and layer.v_bytes is not None:
                        kv_arrs.append(decode_hybrid_kv_tensor(layer.k_bytes, page.header.kv_type, shape))
                        kv_arrs.append(decode_hybrid_kv_tensor(layer.v_bytes, page.header.kv_type, shape))
                st_arrs = [
                    layer.gdn.state
                    for layer in page.layers
                    if layer.gdn is not None and layer.gdn.state is not None
                ]
                self.assertEqual(_sha256_f32_arrays(kv_arrs), entry["decoded_kv_f32_le_sha256"], entry["id"])
                self.assertEqual(_sha256_f32_arrays(st_arrs), entry["decoded_state_f32_le_sha256"], entry["id"])
                self.assertEqual(_sha256_f32_arrays([page.ple_conv]), entry["ple_conv_f32_le_sha256"], entry["id"])
                self.assertEqual(encode_mhsp(page, page.recurrent_quant), raw, entry["id"])
            elif entry["format"] == "CHSP":
                shape = (page.envelope.n_pos, page.header.n_kv_heads, page.header.head_dim)
                kv_arrs = []
                for al in page.attn_layers:
                    kv_arrs.append(decode_hybrid_kv_tensor(al.k_bytes, page.header.kv_type, shape))
                    kv_arrs.append(decode_hybrid_kv_tensor(al.v_bytes, page.header.kv_type, shape))
                ssm_arrs = [ml.ssm_state for ml in page.mamba_layers]
                self.assertEqual(_sha256_f32_arrays(kv_arrs), entry["decoded_kv_f32_le_sha256"], entry["id"])
                self.assertEqual(_sha256_f32_arrays(ssm_arrs), entry["decoded_ssm_f32_le_sha256"], entry["id"])
                self.assertEqual(_sha256_f32_arrays([page.last_hidden]), entry["last_hidden_f32_le_sha256"], entry["id"])
                self.assertEqual(encode_chsp(page, page.recurrent_quant), raw, entry["id"])
            else:
                self.fail(f"Unexpected positive format {entry['format']!r}")
            checked += 1

        # 2. Numeric parity: Q8_0 direct FP32 division boundary vector (1).
        q8_par = doc["numeric_parity"]["q8_0_direct_division_boundary"]
        q8_vals = np.asarray(q8_par["input_f32_32"], dtype=np.float32).reshape(1, 1, 32)
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            self.assertEqual(
                encode_hybrid_kv_tensor(q8_vals, Qwen4KvType.Q8_0).hex(),
                q8_par["expected_q8_0_hex"],
            )
            self.assertEqual(
                encode_hybrid_kv_tensor(np.zeros((1, 1, 32), dtype=np.float32), Qwen4KvType.Q8_0),
                b"\x00" * 34,
            )
        checked += 1

        # 3. Positive security vectors (3): hmac_golden, cache_salt_golden, bound_bundle.
        sec = doc["security"]
        hg = sec["hmac_golden"]
        hg_m = parse_strict_json_object((conf_dir / hg["manifest_path"]).read_bytes(), "hmac_golden")
        hg_key = hg["hmac_key_utf8"].encode("utf-8")
        self.assertEqual(sign_manifest_hmac(hg_m, hg_key), hg["expected_hmac_hex"])
        verify_manifest_hmac(hg_m, hg_key)
        hg_pretty = parse_strict_json_object((conf_dir / hg["pretty_manifest_path"]).read_bytes(), "hmac_pretty")
        verify_manifest_hmac(hg_pretty, hg_key)
        checked += 1

        csg = sec["cache_salt_golden"]
        self.assertEqual(
            compute_prefix_cache_isolation_salt(
                csg["tenant_id"],
                csg["page_sha256s"],
                system_prompt_sha256=csg.get("system_prompt_sha256"),
                base_fingerprint=csg.get("base_fingerprint"),
                pos_offset=int(csg["pos_offset"]),
            ),
            csg["expected_salt"],
        )
        checked += 1

        bb = sec["bound_bundle"]
        bb_blob = (conf_dir / bb["page_path"]).read_bytes()
        bb_raw = (conf_dir / bb["raw_path"]).read_bytes()
        bb_manifest = parse_strict_json_object((conf_dir / bb["manifest_path"]).read_bytes(), "bound_manifest")
        bb_bfp = parse_strict_json_object((conf_dir / bb["base_fingerprint_path"]).read_bytes(), "bound_bfp")
        self.assertEqual(compute_sha256_hex(bb_raw), bb["expected_raw_sha256"])
        self.assertEqual(compute_combined_page_checksum(bb_raw, bb_blob), bb["expected_combined_checksum"])
        self.assertEqual(bb_bfp["vo_basis_sha256"], bb["expected_vo_basis_sha256"])
        self.assertIs(bb_bfp["is_oscar_rv_folded"], bb["expected_is_oscar_rv_folded"])
        bb_page = parse_mongrelkv_page(bb_blob, strict_bolt_geometry=True)
        verify_page_security(
            bb_blob,
            bb_page,
            manifest=bb_manifest,
            raw_sidecar_bytes=bb_raw,
            expected_crc32=bb["expected_crc32"],
            expected_sha256=bb["expected_page_sha256"],
            expected_system_prompt_sha256=bb["expected_system_prompt_sha256"],
            expected_base_fingerprint=bb["expected_vo_basis_sha256"],
            expected_is_oscar_rv_folded=bb["expected_is_oscar_rv_folded"],
            hmac_key=bb["hmac_key_utf8"],
        )
        checked += 1

        # 4. All 3 RoPE vectors (tolerance + bit-exact unrotated dims).
        for entry in rope_list:
            in_raw = (conf_dir / entry["input_f32_path"]).read_bytes()
            exp_raw = (conf_dir / entry["expected_f32_path"]).read_bytes()
            self.assertEqual(compute_sha256_hex(in_raw), entry["input_sha256"], entry["id"])
            self.assertEqual(compute_sha256_hex(exp_raw), entry["expected_sha256"], entry["id"])
            shape = (int(entry["n_vectors"]), int(entry["head_dim"]))
            keys_in = np.frombuffer(in_raw, dtype="<f4").reshape(shape).copy()
            expected = np.frombuffer(exp_raw, dtype="<f4").reshape(shape).copy()
            got = rebase_partial_rope_keys(
                keys_in,
                delta_pos=int(entry["delta_pos"]),
                rope_dim=int(entry["rope_dim"]),
                rope_base=float(entry["rope_base"]),
                rope_type=str(entry["style"]),
                freq_scale=float(entry["freq_scale"]),
            )
            self.assertLessEqual(float(np.max(np.abs(got - expected))), float(entry["max_abs_tol"]), entry["id"])
            for lo, hi in entry["unrotated_exact_ranges"]:
                np.testing.assert_array_equal(
                    got[..., int(lo) : int(hi)].view(np.uint32),
                    keys_in[..., int(lo) : int(hi)].view(np.uint32),
                )
            checked += 1

        # 5. All 38 adversarial negative parse fixtures with expected_error category validation.
        def _matches_err(exp_err: str, msg: str) -> bool:
            low = msg.lower()
            checks = {
                "bad_magic": "magic" in low,
                "bad_version": "version" in low,
                "truncated": "truncat" in low or "size mismatch" in low or "shorter" in low,
                "trailing_bytes": "trailing" in low,
                "nonzero_flags": "flag" in low,
                "enable_thinking_forbidden": "enable_thinking" in low or "flag" in low,
                "invalid_quant_id": "quant" in low or "restricted" in low or "forbidden" in low,
                "unsupported_kv_type": "kv_type" in low or "f32" in low,
                "non_canonical_int8": "-128" in low or "non-canonical" in low,
                "negative_scale": "negative" in low,
                "non_canonical_zero_scale": "zero scale" in low,
                "non_finite": "non-finite" in low or "finite" in low,
                "prefix_sha_mismatch": "prefix_token_sha256" in low or "mismatch" in low,
                "invalid_layer_id": "layer" in low or "is_global" in low,
                "n_pos_exceeds_tmax": "n_pos" in low or "tmax" in low,
                "invalid_header": (
                    "head_dim" in low
                    or "header" in low
                    or "ssm_inner" in low
                    or "layer_pattern" in low
                    or "position_contract" in low
                    or "printable" in low
                    or "power of 2" in low
                ),
            }
            return checks.get(exp_err, False)

        for entry in neg_list:
            raw = (conf_dir / entry["path"]).read_bytes()
            self.assertEqual(len(raw), entry["byte_len"], entry["id"])
            strict_bolt = bool(entry.get("strict_bolt_geometry", True))
            with self.assertRaises(MongrelKVValidationError, msg=entry["id"]) as ctx:
                parse_mongrelkv_page(raw, strict_bolt_geometry=strict_bolt)
            self.assertTrue(
                _matches_err(entry["expected_error"], str(ctx.exception)),
                f"{entry['id']}: expected {entry['expected_error']!r}, got {ctx.exception!r}",
            )
            checked += 1

        # 6. All 8 negative_security vectors.
        for entry in neg_sec_list:
            exp_err = entry["expected_error"]
            m_bytes = (conf_dir / entry["manifest_path"]).read_bytes() if "manifest_path" in entry else None
            r_bytes = (conf_dir / entry["raw_path"]).read_bytes() if "raw_path" in entry else None
            p_bytes = (conf_dir / entry["page_path"]).read_bytes() if "page_path" in entry else None
            p_obj = parse_mongrelkv_page(p_bytes) if p_bytes is not None else None
            if exp_err == "duplicate_manifest_key":
                with self.assertRaises(MongrelKVSecurityError, msg=entry["id"]):
                    parse_strict_json_object(m_bytes, entry["id"])
            else:
                m_obj = parse_strict_json_object(m_bytes, entry["id"]) if m_bytes is not None else None
                if exp_err == "unknown_manifest_field":
                    with self.assertRaises(MongrelKVSecurityError, msg=entry["id"]):
                        verify_manifest_hmac(m_obj, entry["hmac_key_utf8"])
                elif "wrong_hmac_key_utf8" in entry:
                    with self.assertRaises(MongrelKVIntegrityError, msg=entry["id"]):
                        verify_manifest_hmac(m_obj, entry["wrong_hmac_key_utf8"])
                else:
                    exp_exc = MongrelKVIntegrityError if exp_err == "crc32_mismatch" else MongrelKVSecurityError
                    with self.assertRaises(exp_exc, msg=entry["id"]):
                        verify_page_security(
                            p_bytes,
                            p_obj,
                            manifest=m_obj,
                            raw_sidecar_bytes=r_bytes,
                            expected_crc32=entry.get("expected_crc32"),
                            expected_system_prompt_sha256=(
                                entry.get("wrong_system_prompt_sha256")
                                or entry.get("expected_system_prompt_sha256")
                            ),
                            expected_base_fingerprint=(
                                entry.get("wrong_vo_basis_sha256")
                                or entry.get("expected_vo_basis_sha256")
                            ),
                            hmac_key=entry.get("hmac_key_utf8"),
                        )
            checked += 1

        self.assertEqual(checked, 68)


if __name__ == "__main__":
    unittest.main()
