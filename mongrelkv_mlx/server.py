# SPDX-License-Identifier: MIT

"""Standalone OpenAI-compatible server wrapper (`mongrelkv-mlx-server`) over stock mlx-lm."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import mlx.core as mx
from mlx_lm.generate import (
    DEFAULT_QUANTIZED_KV_START,
    TextStateMachine,
    stream_generate,
)
from mlx_lm.models.cache import LRUPromptCache
from mlx_lm.server import (
    APIHandler,
    GenerationArguments,
    GenerationContext,
    ModelProvider,
    Response,
    ResponseGenerator,
    _apply_stop_words,
    _format_top_logprobs,
    _make_logits_processors,
    _make_sampler,
    _run_http_server,
)
from mlx_lm.utils import _parse_size, maybe_set_recommended_wired_limit

from .codec import (
    DEFAULT_HYDRATED_CACHE_MAX_BYTES,
    DEFAULT_HYDRATED_CACHE_MAX_ENTRIES,
    MongrelKVCompatibilityError,
    MongrelKVError,
    MongrelKVPage,
    MongrelKVPageCache,
    _normalize_hex_digest,
    _parse_expected_crc32,
    _read_bounded_regular_file,
    describe_mongrelkv_capabilities,
    enforce_mongrel_kv_thinking_disabled,
    extract_chat_system_prompt,
    prepare_and_hydrate_prompt_cache,
    resolve_mongrelkv_page_path,
    verify_effective_system_prompt,
    verify_local_model_base_fingerprint,
    warmup_mongrelkv_mlx,
)


@dataclass
class MongrelKVArguments:
    page: str
    pos_offset: int = 0
    system_prompt_sha256: Optional[str] = None
    base_fingerprint: Optional[str] = None
    from_request: bool = False
    expected_crc32: Optional[Union[int, str]] = None
    expected_sha256: Optional[str] = None
    tenant_id: str = ""


@dataclass
class MongrelKVGenerationArguments(GenerationArguments):
    mongrel_kv: Optional[MongrelKVArguments] = None


class MongrelKVResponseGenerator(ResponseGenerator):
    """Stock `ResponseGenerator` subclass adding isolated MongrelKV page hydration."""

    def _get_mongrel_kv_cache(self) -> MongrelKVPageCache:
        cache = getattr(self, "_mongrel_kv_cache", None)
        if cache is None:
            cli = getattr(self, "cli_args", None)
            cache = MongrelKVPageCache(
                immutable_page_cache=bool(
                    getattr(cli, "mongrel_kv_immutable_page_cache", False)
                ),
                strict_disk_reverify=getattr(
                    cli, "mongrel_kv_strict_disk_reverify", None
                ),
                hydrated_cache_max_bytes=int(
                    getattr(
                        cli,
                        "mongrel_kv_hydrated_cache_bytes",
                        DEFAULT_HYDRATED_CACHE_MAX_BYTES,
                    )
                ),
                hydrated_cache_max_entries=int(
                    getattr(
                        cli,
                        "mongrel_kv_hydrated_cache_entries",
                        DEFAULT_HYDRATED_CACHE_MAX_ENTRIES,
                    )
                ),
            )
            self._mongrel_kv_cache = cache
        return cache

    def invalidate_mongrel_kv_caches(self) -> None:
        """Clear all MongrelKV verification, immutable path, and hydrated MLX caches."""
        self._get_mongrel_kv_cache().clear()

    def invalidate_immutable_page_cache(self) -> int:
        """Invalidate the opt-in immutable path cache generation."""
        return self._get_mongrel_kv_cache().invalidate_immutable_page_cache()

    def invalidate_path_meta_cache(self) -> int:
        """Invalidate the stat-verified path-metadata cache generation."""
        return self._get_mongrel_kv_cache().invalidate_path_meta_cache()

    def invalidate_hydrated_cache(self) -> int:
        """Invalidate the tenant-isolated hydrated MLX array cache generation."""
        return self._get_mongrel_kv_cache().invalidate_hydrated_cache()

    def _is_batchable(self, args: Any) -> bool:
        return super()._is_batchable(args) and getattr(args, "mongrel_kv", None) is None

    def _serve_single(self, request: Any, stream: Any) -> None:
        rqueue, req, args = request
        mongrel_kv = getattr(args, "mongrel_kv", None)
        if mongrel_kv is None:
            return super()._serve_single(request, stream)

        def progress(tokens_processed: int, tokens_total: int) -> None:
            rqueue.put((tokens_processed, tokens_total))

        try:
            model = self.model_provider.model
            tokenizer = self.model_provider.tokenizer
            draft_model = self.model_provider.draft_model

            if draft_model is not None:
                raise MongrelKVError(
                    "MongrelKV page hydration is not supported with speculative draft models."
                )

            effective_sys_prompt = (
                extract_chat_system_prompt(req.messages)
                if req.request_type == "chat"
                else ""
            )
            effective_tpl_kwargs = enforce_mongrel_kv_thinking_disabled(
                chat_template_kwargs=args.chat_template_kwargs,
                server_template_args=getattr(self.cli_args, "chat_template_args", None),
            )
            tokenize_args = MongrelKVGenerationArguments(
                model=args.model,
                sampling=args.sampling,
                logits=args.logits,
                stop_words=args.stop_words,
                max_tokens=args.max_tokens,
                num_draft_tokens=args.num_draft_tokens,
                logprobs=args.logprobs,
                top_logprobs=args.top_logprobs,
                seed=args.seed,
                chat_template_kwargs=effective_tpl_kwargs,
                mongrel_kv=mongrel_kv,
            )

            prompt, _, _, initial_state, vision = self._tokenize(
                tokenizer, req, tokenize_args
            )
            if str(initial_state or "").strip().lower() in ("reasoning", "thinking"):
                raise MongrelKVCompatibilityError(
                    "Reasoning/thinking generation state is forbidden with MongrelKV pages (spec/SECURITY.md §2.3)"
                )
            stop_sm = TextStateMachine.from_stop_words(args.stop_words)
            text_sm = TextStateMachine.from_tokenizer(tokenizer)

            if vision is not None and mongrel_kv.pos_offset > 0:
                raise MongrelKVCompatibilityError(
                    "Non-zero mongrel_kv_pos_offset is not supported with image inputs."
                )

            allowed_dir = getattr(self.cli_args, "mongrel_kv_dir", None)
            if mongrel_kv.from_request and allowed_dir is None:
                raise MongrelKVError(
                    "Per-request mongrel_kv_page requires starting the server with --mongrel-kv-dir."
                )
            hmac_key_file = getattr(self.cli_args, "mongrel_kv_hmac_key_file", None)
            hmac_key = (
                _read_bounded_regular_file(Path(hmac_key_file), 64 * 1024).rstrip(
                    b"\r\n"
                )
                if hmac_key_file
                else None
            )
            effective_crc32 = (
                mongrel_kv.expected_crc32
                if mongrel_kv.expected_crc32 is not None
                else getattr(self.cli_args, "mongrel_kv_crc32", None)
            )
            effective_sha256 = (
                mongrel_kv.expected_sha256
                if mongrel_kv.expected_sha256 is not None
                else getattr(self.cli_args, "mongrel_kv_sha256", None)
            )
            page_cache = self._get_mongrel_kv_cache()
            effective_allowed_dir = allowed_dir if mongrel_kv.from_request else None
            summary, raw_blob, policy_digest = page_cache.load_verified_summary(
                mongrel_kv.page,
                tenant_id=mongrel_kv.tenant_id,
                allowed_dir=effective_allowed_dir,
                expected_crc32=effective_crc32,
                expected_sha256=effective_sha256,
                expected_system_prompt_sha256=mongrel_kv.system_prompt_sha256,
                expected_base_fingerprint=mongrel_kv.base_fingerprint,
                expected_model_fingerprint=getattr(
                    self.cli_args, "mongrel_kv_model_fingerprint", None
                ),
                expected_tokenizer_fingerprint=getattr(
                    self.cli_args, "mongrel_kv_tokenizer_fingerprint", None
                ),
                expected_adapter_fingerprint=getattr(
                    self.cli_args, "mongrel_kv_adapter_fingerprint", None
                ),
                expected_prefix_token_sha256=getattr(
                    self.cli_args, "mongrel_kv_prefix_token_sha256", None
                ),
                hmac_key=hmac_key,
            )
            loaded_page = summary.to_loaded_page()
            if req.request_type != "chat" and (
                loaded_page.system_prompt_sha256 is not None
                or mongrel_kv.system_prompt_sha256 is not None
            ):
                raise MongrelKVCompatibilityError(
                    "MongrelKV pages binding system_prompt_sha256 cannot be used on /v1/completions; "
                    "use /v1/chat/completions"
                )
            if vision is not None and (
                not isinstance(loaded_page.page, MongrelKVPage)
                or loaded_page.captured_token_origin != 0
            ):
                raise MongrelKVCompatibilityError(
                    "Hybrid pages or non-zero captured_token_origin are not supported with image inputs."
                )
            verify_effective_system_prompt(
                loaded_page,
                effective_sys_prompt,
                expected_system_prompt_sha256=mongrel_kv.system_prompt_sha256,
            )
            model_key = getattr(self.model_provider, "model_key", None)
            model_key_path = (
                model_key[0] if isinstance(model_key, tuple) and model_key else None
            )
            verify_local_model_base_fingerprint(
                loaded_page,
                model_key_path,
                expected_base_fingerprint=mongrel_kv.base_fingerprint,
                fallback_model_path=getattr(self.cli_args, "model", None),
            )

            raw_blob_loader = (
                (
                    lambda: page_cache.load_pinned_blob(
                        mongrel_kv.page,
                        summary,
                        allowed_dir=effective_allowed_dir,
                    )
                )
                if raw_blob is None
                else None
            )

            with mx.stream(stream):
                cache, continuation_prompt, _ = prepare_and_hydrate_prompt_cache(
                    model,
                    prompt,
                    loaded_page,
                    pos_offset=mongrel_kv.pos_offset,
                    prefill_step_size=self.cli_args.prefill_step_size,
                    page_cache=page_cache,
                    raw_blob=raw_blob,
                    raw_blob_loader=raw_blob_loader,
                    tenant_id=mongrel_kv.tenant_id,
                    policy_digest=policy_digest,
                    model_key=model_key,
                )

            ctx = GenerationContext(
                has_thinking=False,
                has_tool_calling=tokenizer.has_tool_calling,
                tool_parser=tokenizer.tool_parser,
                text_sm=text_sm,
                initial_state=initial_state,
                prompt=prompt,
                prompt_cache_count=0,
            )
            rqueue.put(ctx)

            if args.seed is not None:
                mx.random.seed(args.seed)

            sampler = _make_sampler(args, tokenizer)
            logits_processors = _make_logits_processors(args)

            input_embeddings = None
            if vision is not None:
                if pixel_values := vision.pixel_values:
                    input_embeddings = model.embed_inputs(
                        mx.array(continuation_prompt), pixel_values=pixel_values
                    )
                    mx.eval(input_embeddings)

            # Never read from or insert into shared `self.prompt_cache`.
            stop_reader = stop_sm.reader()
            for gen in stream_generate(
                model=model,
                stream=stream,
                tokenizer=tokenizer,
                prompt=continuation_prompt,
                max_tokens=args.max_tokens,
                sampler=sampler,
                logits_processors=logits_processors,
                prompt_cache=cache,
                draft_model=None,
                num_draft_tokens=0,
                input_embeddings=input_embeddings,
                prompt_progress_callback=progress,
                prefill_step_size=self.cli_args.prefill_step_size,
                kv_bits=self.cli_args.kv_bits,
                kv_group_size=self.cli_args.kv_group_size,
                quantized_kv_start=self.cli_args.quantized_kv_start,
            ):
                text, finish_reason = _apply_stop_words(
                    stop_reader, gen.text, finish_reason=gen.finish_reason
                )
                rqueue.put(
                    Response(
                        text,
                        gen.token,
                        gen.logprobs[gen.token].item() if args.logprobs else None,
                        finish_reason,
                        _format_top_logprobs(
                            gen.logprobs, args.top_logprobs, tokenizer
                        ),
                    )
                )
                if ctx._should_stop:
                    if self._is_distributed:
                        raise NotImplementedError()
                    break
                if finish_reason is not None:
                    break

            rqueue.put(None)
        except Exception as e:
            rqueue.put(e)


class _BoundMongrelKVGenerator:
    """Per-request proxy attaching `MongrelKVArguments` and flagging HTTP 400 on error."""

    def __init__(
        self,
        inner: Any,
        mongrel_kv: MongrelKVArguments,
        handler: "MongrelKVAPIHandler",
    ):
        self._inner = inner
        self._mongrel_kv = mongrel_kv
        self._handler = handler

    @property
    def cli_args(self):
        return self._inner.cli_args

    def generate(self, request, args, progress_callback=None):
        upgraded = MongrelKVGenerationArguments(
            model=args.model,
            sampling=args.sampling,
            logits=args.logits,
            stop_words=args.stop_words,
            max_tokens=args.max_tokens,
            num_draft_tokens=args.num_draft_tokens,
            logprobs=args.logprobs,
            top_logprobs=args.top_logprobs,
            seed=args.seed,
            chat_template_kwargs=args.chat_template_kwargs,
            mongrel_kv=self._mongrel_kv,
        )
        try:
            return self._inner.generate(
                request, upgraded, progress_callback=progress_callback
            )
        except MongrelKVError:
            self._handler._mongrel_kv_http_status = 400
            raise


class MongrelKVAPIHandler(APIHandler):
    """Stock `APIHandler` subclass validating and enforcing fail-closed MongrelKV fields."""

    def validate_model_parameters(self):
        super().validate_model_parameters()
        self._validate_mongrel_kv_parameters()

    def _validate_mongrel_kv_parameters(self):
        cli_args = self.response_generator.cli_args
        allowed_dir = getattr(cli_args, "mongrel_kv_dir", None)
        default_page = getattr(cli_args, "mongrel_kv_page", None)
        server_sys_sha = getattr(cli_args, "mongrel_kv_system_prompt_sha256", None)
        server_base_fp = getattr(cli_args, "mongrel_kv_base_fingerprint", None)
        server_crc32 = getattr(cli_args, "mongrel_kv_crc32", None)
        server_sha256 = getattr(cli_args, "mongrel_kv_sha256", None)

        req_page = self.body.get("mongrel_kv_page")
        req_offset = self.body.get("mongrel_kv_pos_offset")
        req_sys_sha = self.body.get("mongrel_kv_system_prompt_sha256")
        req_base_fp = self.body.get("mongrel_kv_base_fingerprint")
        req_crc32 = self.body.get("mongrel_kv_crc32")
        req_sha256 = self.body.get("mongrel_kv_sha256")
        req_tenant_id = self.body.get("mongrel_kv_tenant_id")

        if req_page is not None:
            if not isinstance(req_page, str) or not req_page.strip():
                raise ValueError("mongrel_kv_page must be a non-empty string")
            if allowed_dir is None:
                raise ValueError(
                    "Per-request mongrel_kv_page is disabled; start server with --mongrel-kv-dir"
                )
            try:
                resolve_mongrelkv_page_path(req_page, allowed_dir)
            except MongrelKVError as e:
                raise ValueError(str(e)) from e
            effective_page = req_page
            from_request = True
        elif default_page is not None:
            effective_page = default_page
            from_request = False
        else:
            if (
                req_offset is not None
                or req_sys_sha is not None
                or req_base_fp is not None
                or req_crc32 is not None
                or req_sha256 is not None
                or req_tenant_id is not None
            ):
                raise ValueError(
                    "mongrel_kv_pos_offset, mongrel_kv_system_prompt_sha256, "
                    "mongrel_kv_base_fingerprint, mongrel_kv_crc32, mongrel_kv_sha256, "
                    "and mongrel_kv_tenant_id require mongrel_kv_page"
                )
            self.mongrel_kv_args = None
            return

        if req_offset is None:
            pos_offset = 0
        else:
            if (
                isinstance(req_offset, bool)
                or not isinstance(req_offset, int)
                or req_offset < 0
            ):
                raise ValueError("mongrel_kv_pos_offset must be a non-negative integer")
            pos_offset = req_offset

        if req_sys_sha is not None:
            if not isinstance(req_sys_sha, str) or not req_sys_sha.strip():
                raise ValueError(
                    "mongrel_kv_system_prompt_sha256 must be a non-empty string"
                )
            if (
                server_sys_sha is not None
                and req_sys_sha.strip().lower() != server_sys_sha.strip().lower()
            ):
                raise ValueError(
                    "mongrel_kv_system_prompt_sha256 conflicts with server policy"
                )
            effective_sys_sha = req_sys_sha
        else:
            effective_sys_sha = server_sys_sha

        if req_base_fp is not None:
            if not isinstance(req_base_fp, str) or not req_base_fp.strip():
                raise ValueError(
                    "mongrel_kv_base_fingerprint must be a non-empty string"
                )
            if (
                server_base_fp is not None
                and req_base_fp.strip().lower() != server_base_fp.strip().lower()
            ):
                raise ValueError(
                    "mongrel_kv_base_fingerprint conflicts with server policy"
                )
            effective_base_fp = req_base_fp
        else:
            effective_base_fp = server_base_fp

        effective_crc32: Optional[int] = None
        if server_crc32 is not None:
            try:
                effective_crc32 = _parse_expected_crc32(server_crc32)
            except MongrelKVError as e:
                raise ValueError(f"Invalid server --mongrel-kv-crc32: {e}") from e
        if req_crc32 is not None:
            try:
                parsed_req_crc = _parse_expected_crc32(req_crc32)
            except MongrelKVError as e:
                raise ValueError(f"Invalid mongrel_kv_crc32: {e}") from e
            if effective_crc32 is not None and parsed_req_crc != effective_crc32:
                raise ValueError("mongrel_kv_crc32 conflicts with server policy")
            effective_crc32 = parsed_req_crc

        effective_sha256: Optional[str] = None
        if server_sha256 is not None:
            try:
                effective_sha256 = _normalize_hex_digest(
                    server_sha256, "server --mongrel-kv-sha256"
                )
            except MongrelKVError as e:
                raise ValueError(str(e)) from e
        if req_sha256 is not None:
            try:
                parsed_req_sha = _normalize_hex_digest(
                    req_sha256, "mongrel_kv_sha256"
                )
            except MongrelKVError as e:
                raise ValueError(str(e)) from e
            if effective_sha256 is not None and parsed_req_sha != effective_sha256:
                raise ValueError("mongrel_kv_sha256 conflicts with server policy")
            effective_sha256 = parsed_req_sha

        if req_tenant_id is not None:
            if not isinstance(req_tenant_id, str):
                raise ValueError("mongrel_kv_tenant_id must be a string")
            tenant_id = req_tenant_id
        else:
            tenant_id = ""

        try:
            body_obj = getattr(self, "body", None)
            enforce_mongrel_kv_thinking_disabled(
                chat_template_kwargs=(
                    body_obj.get("chat_template_kwargs")
                    if isinstance(body_obj, dict)
                    else None
                ),
                server_template_args=getattr(cli_args, "chat_template_args", None),
                body=body_obj if isinstance(body_obj, dict) else None,
            )
        except MongrelKVError as e:
            raise ValueError(str(e)) from e

        self.mongrel_kv_args = MongrelKVArguments(
            page=effective_page,
            pos_offset=pos_offset,
            system_prompt_sha256=effective_sys_sha,
            base_fingerprint=effective_base_fp,
            from_request=from_request,
            expected_crc32=effective_crc32,
            expected_sha256=effective_sha256,
            tenant_id=tenant_id,
        )

    def do_GET(self):
        if self.path.startswith("/v1/mongrelkv/capabilities"):
            self.handle_mongrelkv_capabilities_request()
            return
        super().do_GET()

    def handle_mongrelkv_capabilities_request(self):
        """Return dynamic MongrelKV + Hybrid (MKKV/MHSP/CHSP) capabilities for the active model."""
        cli_args = self.response_generator.cli_args
        provider = getattr(self.response_generator, "model_provider", None)
        model = getattr(provider, "model", None) if provider is not None else None
        caps = describe_mongrelkv_capabilities(model).to_dict()
        payload = {
            "enabled": bool(
                getattr(cli_args, "mongrel_kv_dir", None)
                or getattr(cli_args, "mongrel_kv_page", None)
            ),
            "hmac_required": getattr(cli_args, "mongrel_kv_hmac_key_file", None)
            is not None,
            "model": caps,
        }
        self._set_completion_headers(200)
        self.end_headers()
        self.wfile.write(json.dumps(payload).encode())

    def _set_completion_headers(self, status_code: int = 200):
        override = getattr(self, "_mongrel_kv_http_status", None)
        if status_code == 404 and override is not None:
            status_code = override
            self._mongrel_kv_http_status = None
        super()._set_completion_headers(status_code)

    def handle_completion(self, request, stop_words):
        mk_args = getattr(self, "mongrel_kv_args", None)
        if mk_args is None:
            return super().handle_completion(request, stop_words)
        orig_gen = self.response_generator
        self._mongrel_kv_http_status = None
        self.response_generator = _BoundMongrelKVGenerator(orig_gen, mk_args, self)
        try:
            return super().handle_completion(request, stop_words)
        finally:
            self.response_generator = orig_gen
            self._mongrel_kv_http_status = None


def setup_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MLX Http Server with MongrelKV.")
    parser.add_argument(
        "--model",
        type=str,
        help="The path to the MLX model weights, tokenizer, and config",
    )
    parser.add_argument(
        "--adapter-path",
        type=str,
        help="Optional path for the trained adapter weights and config.",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Host for the HTTP server (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8080,
        help="Port for the HTTP server (default: 8080)",
    )
    parser.add_argument(
        "--allowed-origins",
        type=lambda x: x.split(","),
        default="*",
        help="Allowed origins (default: *)",
    )
    parser.add_argument(
        "--draft-model",
        type=str,
        help="A model to be used for speculative decoding.",
        default=None,
    )
    parser.add_argument(
        "--num-draft-tokens",
        type=int,
        help="Number of tokens to draft when using speculative decoding.",
        default=3,
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Enable trusting remote code for tokenizer",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Set the logging level (default: INFO)",
    )
    parser.add_argument(
        "--chat-template",
        type=str,
        default="",
        help="Specify a chat template for the tokenizer",
        required=False,
    )
    parser.add_argument(
        "--use-default-chat-template",
        action="store_true",
        help="Use the default chat template",
    )
    parser.add_argument(
        "--temp",
        type=float,
        default=0.0,
        help="Default sampling temperature (default: 0.0)",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=1.0,
        help="Default nucleus sampling top-p (default: 1.0)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=0,
        help="Default top-k sampling (default: 0, disables top-k)",
    )
    parser.add_argument(
        "--min-p",
        type=float,
        default=0.0,
        help="Default min-p sampling (default: 0.0, disables min-p)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=512,
        help="Default maximum number of tokens to generate (default: 512)",
    )
    parser.add_argument(
        "--chat-template-args",
        type=json.loads,
        help="JSON arguments for apply_chat_template",
        default="{}",
    )
    parser.add_argument(
        "--decode-concurrency",
        type=int,
        default=32,
        help="When a request is batchable then decode that many requests in parallel",
    )
    parser.add_argument(
        "--prompt-concurrency",
        type=int,
        default=8,
        help="When a request is batchable then process that many prompts in parallel",
    )
    parser.add_argument(
        "--prefill-step-size",
        type=int,
        default=2048,
        help="Step size for prefill processing (default: 2048)",
    )
    parser.add_argument(
        "--prompt-cache-size",
        type=int,
        default=10,
        help="Maximum number of distinct KV caches to hold in the prompt cache",
    )
    parser.add_argument(
        "--prompt-cache-bytes",
        type=_parse_size,
        help="Maximum size in bytes of the KV caches",
    )
    parser.add_argument(
        "--kv-bits",
        type=int,
        default=None,
        help="Number of bits for KV cache quantization (default: None)",
    )
    parser.add_argument(
        "--kv-group-size",
        type=int,
        default=64,
        help="Group size for KV cache quantization (default: 64)",
    )
    parser.add_argument(
        "--quantized-kv-start",
        type=int,
        default=DEFAULT_QUANTIZED_KV_START,
        help=f"Token position to start KV cache quantization (default: {DEFAULT_QUANTIZED_KV_START})",
    )
    parser.add_argument(
        "--pipeline",
        action="store_true",
        help="Use pipelining instead of tensor parallelism",
    )
    parser.add_argument(
        "--mongrel-kv-page",
        type=str,
        default=None,
        help="Optional default Mindfall MongrelKV (.mkkv/.mhsp/.chsp) page to hydrate per request.",
    )
    parser.add_argument(
        "--mongrel-kv-dir",
        type=str,
        default=None,
        help="Allowlisted root directory for per-request mongrel_kv_page paths (fail closed when unset).",
    )
    parser.add_argument(
        "--mongrel-kv-system-prompt-sha256",
        type=str,
        default=None,
        help="Expected system_prompt_sha256 hex digest enforced on MongrelKV pages.",
    )
    parser.add_argument(
        "--mongrel-kv-base-fingerprint",
        type=str,
        default=None,
        help="Expected base/model fingerprint hex digest enforced on MongrelKV pages.",
    )
    parser.add_argument(
        "--mongrel-kv-hmac-key-file",
        type=str,
        default=None,
        help="Optional path to a regular file holding the HMAC-SHA256 key for sidecar manifests.",
    )
    parser.add_argument(
        "--mongrel-kv-model-fingerprint",
        type=str,
        default=None,
        help="Expected model fingerprint enforced on hybrid/manifest pages.",
    )
    parser.add_argument(
        "--mongrel-kv-tokenizer-fingerprint",
        type=str,
        default=None,
        help="Expected tokenizer fingerprint enforced on hybrid/manifest pages.",
    )
    parser.add_argument(
        "--mongrel-kv-adapter-fingerprint",
        type=str,
        default=None,
        help="Expected adapter fingerprint enforced on hybrid/manifest pages.",
    )
    parser.add_argument(
        "--mongrel-kv-prefix-token-sha256",
        type=str,
        default=None,
        help="Expected prefix_token_sha256 enforced on hybrid/manifest pages.",
    )
    parser.add_argument(
        "--mongrel-kv-crc32",
        type=str,
        default=None,
        help="Expected unsigned 32-bit CRC32 hex/int digest pinned for MongrelKV pages.",
    )
    parser.add_argument(
        "--mongrel-kv-sha256",
        type=str,
        default=None,
        help="Expected 64-char hex SHA-256 digest pinned for MongrelKV pages.",
    )
    parser.add_argument(
        "--mongrel-kv-immutable-page-cache",
        action="store_true",
        default=False,
        help=(
            "Opt-in immutable page path cache (disabled by default). Enable ONLY when "
            "the MongrelKV page directory is content-addressed or strictly immutable."
        ),
    )
    parser.add_argument(
        "--mongrel-kv-strict-disk-reverify",
        action="store_true",
        default=None,
        help=(
            "Force full disk re-read and SHA-256/CRC32 re-verification on every request "
            "(disables the stat-verified hydrated-first fast path; env: MONGRELKV_STRICT_DISK_REVERIFY=1)."
        ),
    )
    parser.add_argument(
        "--mongrel-kv-hydrated-cache-bytes",
        type=int,
        default=DEFAULT_HYDRATED_CACHE_MAX_BYTES,
        help="Maximum byte budget for tenant-isolated hydrated MLX page cache.",
    )
    parser.add_argument(
        "--mongrel-kv-hydrated-cache-entries",
        type=int,
        default=DEFAULT_HYDRATED_CACHE_MAX_ENTRIES,
        help="Maximum entry count for tenant-isolated hydrated MLX page cache.",
    )
    return parser


def run(
    host: str,
    port: int,
    model_provider: ModelProvider,
    server_class=ThreadingHTTPServer,
    handler_class=MongrelKVAPIHandler,
) -> None:
    group = mx.distributed.init()
    warmup_mongrelkv_mlx()
    prompt_cache = LRUPromptCache(model_provider.cli_args.prompt_cache_size)
    response_generator = MongrelKVResponseGenerator(model_provider, prompt_cache)
    if group.rank() == 0:
        _run_http_server(
            host,
            port,
            response_generator,
            server_class=server_class,
            handler_class=handler_class,
        )
    else:
        response_generator.join()


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = setup_arg_parser()
    args = parser.parse_args(argv)
    _ = maybe_set_recommended_wired_limit()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), None),
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    run(args.host, args.port, ModelProvider(args))


if __name__ == "__main__":
    main()
