# mongrelkv-mlx

Standalone [**Mindfall™**](https://github.com/visorcraft/mindfall) [**MongrelKV™**](https://github.com/visorcraft/MongrelKV) (`.mkkv` v1/v2), **MHSP** v1/v2 (Qwen4), and **CHSP** v1/v2 (Cascade 3 / Nemotron-H) binary page loader and native cache hydrator for **stock unmodified `mlx-lm`** on Apple Silicon.

See the canonical wire-format specifications and **68/68** conformance vectors in [`visorcraft/MongrelKV`](https://github.com/visorcraft/MongrelKV) (`v1.2.0`) and benchmark evaluations in [`visorcraft/visorcraft-papers`](https://github.com/visorcraft/visorcraft-papers).

## Why

Large hybrid and sliding-window models on Apple Silicon Macs (Qwen4-35B-A3B, Cascade 3-30B-A3B, Gemma 4 / Bolt E4B) spend substantial unified memory and prefill time recomputing long context prefixes. `mongrelkv-mlx` loads precomputed Mindfall binary pages straight into stock `mlx-lm` prompt caches without patching `mlx-lm`:

| Architecture | Binary Format | Disk Footprint | Hydrated `mlx-lm` Cache |
| --- | --- | --- | --- |
| Gemma 4 / Bolt E4B (`gemma4_text`) | `.mkkv` v1/v2 (`fa_5_11_17_23`, `generic_global`, `l23q8_restq4`, FWHT `layer_quant_id 4/5`) | `5,632 B/tok` (`l23q8_restq4`, ~10.18× smaller than 24-layer BF16); `6,656 B/tok` (uniform `id=4` `k_int8_v_int4_g32_fwht`); `4,608 B/tok` (uniform `id=5` `k_int4_v_int4_g32_fwht`) | Global layers `(5, 11, 17, 23)` in `KVCache` (with canonical FP64 inverse FWHT on rotated V); all 20 SWA `RotatingKVCache` entries untouched/empty; `scope_id=9` (`generic_mla`) K-only pages parse/encode/verify at wire level (`layer_quant_id 6/7`) and fail closed on 2-plane `KVCache` hydration |
| Qwen4-35B-A3B (`qwen4_exp`) | `MHSP` v1/v2 (`Int8Group32` recurrent + `Q8_0` KV) | ~3.22× smaller than FP32 `MHSP` v1 | QSA in `CacheList(KVCache, KVCache)` (`self_attn` + `QSAIndexer`); GDN & PLE in `ArraysCache` with FP32 recurrent state |
| Cascade 3-30B-A3B (`nemotron_h`) | `CHSP` v1/v2 (`Int8Group32` recurrent + `Q8_0` KV) | ~3.42× smaller than FP32 `CHSP` v1 | Mamba-2 in `ArraysCache(2)` with FP32 SSM state; attention in `KVCache` |

## Installation

On Apple Silicon macOS (with stock `mlx-lm`):

```bash
pip install mongrelkv-mlx
```

From a local checkout (or on Linux CPU for testing):

```bash
pip install -e .
# On x86_64 Linux CPU:
pip install -e ".[cpu,dev]"
```

## Quick Start

### Python API (stock `mlx-lm`)

```python
import mlx.core as mx
from mlx_lm import generate, load
from mlx_lm.models.cache import make_prompt_cache
from mongrelkv_mlx import hydrate_prompt_cache, load_mongrelkv_page

model, tokenizer = load("/path/to/model")
cache = make_prompt_cache(model)

page = load_mongrelkv_page(
    "/path/to/context.mhsp",
    expected_base_fingerprint="<64-hex-sha256>",
)
hydrate_prompt_cache(model, cache, page)

text = generate(model, tokenizer, prompt="Answer using the loaded context.", prompt_cache=cache)
```

For Bolt E4B sparse `.mkkv` injection **after** a prefilled system prompt (`pos_offset > 0`), prefill the system prompt first and pass `pos_offset=len(sys_tokens)` so global keys are rotated via exact FP64 proportional RoPE rebasing:

```python
sys_tokens = tokenizer.encode(system_prompt)
model(mx.array([sys_tokens]), cache=cache)
page = load_mongrelkv_page("/path/to/memory.mkkv", expected_base_fingerprint=base_fp)
hydrate_prompt_cache(model, cache, page, pos_offset=len(sys_tokens))
```

### CLI Wrapper (`mongrelkv-mlx-generate`)

```bash
mongrelkv-mlx-generate \
  --model /path/to/model \
  --mongrel-kv-page /path/to/memory.mkkv \
  --mongrel-kv-base-fingerprint <64-hex-sha256> \
  --prompt "Summarize the constraints."
```

### OpenAI-Compatible Server Wrapper (`mongrelkv-mlx-server`)

```bash
mongrelkv-mlx-server \
  --model /path/to/model \
  --mongrel-kv-dir /srv/mongrelkv-pages \
  --mongrel-kv-base-fingerprint <64-hex-sha256>
```

Per-request page hydration (strictly restricted to `--mongrel-kv-dir`):

```bash
curl -s http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "What was the contract deadline?"}],
    "mongrel_kv_page": "tenant-a/contract.chsp",
    "max_tokens": 128
  }'
```

## Security & Fail-Closed Guarantees

- **Byte-exact wire validation**: Rejects bad magic, unsupported versions, non-zero flags, invalid v2 quant sentinels, truncated payloads, trailing bytes, decompression-bomb headers (checked before allocation), NaN/Inf/negative scales, adversarial `Int8Group32` encodings (`q == -128`, zero scale with non-zero weight, `-0.0` scale), MHSP `prefix_token_sha256` mismatches, `idx_hd == 0` with `PRESENCE_INDEXER`, and invalid CHSP `layer_pattern` / non-printable `position_contract`.
- **Integrity & provenance**: Verifies CRC32, SHA-256, optional RFC 2104 HMAC-SHA256 (`--mongrel-kv-hmac-key-file` with mandatory `.raw` combined checksum binding), `system_prompt_sha256` (unconditionally rejected on `/v1/completions`), and `base_fingerprint` / `vo_basis_sha256`.
- **Live cache extraction & dynamic capabilities**: Exports `extract_mkkv_page`, `extract_mhsp_page`, `extract_chsp_page`, `extract_mongrelkv_page`, and `describe_mongrelkv_capabilities` (also served at `GET /v1/mongrelkv/capabilities`).
- **Safe server allowlist & cache isolation**: Per-request `mongrel_kv_page` fails closed unless `--mongrel-kv-dir` is set; uses single-pinned-`dirfd` `O_NOFOLLOW | O_DIRECTORY` + `O_NONBLOCK` + `fstat(S_ISREG)` loading to block path traversal, symlink escapes, and FIFOs; fails closed on thinking/reasoning controls; returns HTTP `400` on `MongrelKVError`; disables batching and never reads from or writes into `mlx_lm.server`'s shared `LRUPromptCache`.

## License & Trademarks

- **Code:** Licensed under the **MIT License** ([`LICENSE`](LICENSE)).
- **Trademarks:** **MongrelKV™** and **Mindfall™** are trademarks of VisorCraft (`https://visorcraft.com`). See [`TRADEMARKS.md`](TRADEMARKS.md) for permitted uses and restrictions.
