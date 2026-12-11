# SPDX-License-Identifier: Apache-2.0
"""``lmcache query kvcache`` — look up prompt coverage on the MP coordinator."""

# Standard
import argparse
import sys

# First Party
from lmcache.cli.commands.base import BaseCommand, positive_int
from lmcache.cli.commands.query._kvcache import summarize_lookup
from lmcache.cli.commands.query._prompt import PromptBuilder
from lmcache.cli.commands.quota._helpers import http_request
from lmcache.cli.http import (
    add_api_key_file_arg,
    lmcache_auth_headers,
    normalize_url,
)
from lmcache.v1.common.logging import init_logger

logger = init_logger(__name__)

_DEFAULT_URL = "http://127.0.0.1:9300"


class KVCacheCommand(BaseCommand):
    """Report advisory complete-chunk placement coverage for one prompt."""

    def name(self) -> str:
        """Return the lookup subcommand name."""
        return "kvcache"

    def help(self) -> str:
        """Return the short lookup description."""
        return "Look up prompt cache coverage on the MP coordinator."

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        """Register prompt, tokenizer, namespace and coordinator arguments.

        Args:
            parser: Parser for this subcommand.
        """
        parser.add_argument(
            "--url",
            default=_DEFAULT_URL,
            help=f"Coordinator base URL (default: {_DEFAULT_URL}).",
        )
        parser.add_argument(
            "--prompt",
            required=True,
            help="Prompt text with optional {name} placeholders.",
        )
        parser.add_argument(
            "--documents",
            action="extend",
            nargs="+",
            default=[],
            metavar="NAME=PATH",
            help="Load file text for {NAME} in --prompt; accepts multiple values.",
        )
        parser.add_argument(
            "--model",
            required=True,
            metavar="ID",
            help="Model/tokenizer ID or local path matching the stored prompt.",
        )
        parser.add_argument(
            "--world-size",
            type=positive_int,
            default=1,
            help="Stored request's world size (positive integer; default: 1).",
        )
        parser.add_argument(
            "--cache-salt",
            default="",
            help="Stored request's exact cache salt (default: empty string).",
        )
        add_api_key_file_arg(parser)

    def execute(self, args: argparse.Namespace) -> None:
        """Expand and tokenize one prompt, then emit coordinator lookup metrics.

        Args:
            args: Parsed lookup and shared output arguments.

        Raises:
            SystemExit: Status 1 for prompt, tokenizer, HTTP or reply failures;
                status 2 for authentication configuration errors. No report is
                emitted before a valid reply has been summarized.
        """
        # Keep tokenizer support out of discovery and help.
        # First Party
        from lmcache.cli.commands.bench.engine_bench.tokenizers import (
            try_load_tokenizer,
        )

        try:
            prompt = PromptBuilder(args.prompt, args.documents).complete_prompt
            tokenizer = try_load_tokenizer(args.model)
            if tokenizer is None:
                raise ValueError(
                    f"Cannot load tokenizer for {args.model!r}. "
                    "This lookup requires transformers; ensure it is available "
                    "and use a valid model ID or local tokenizer path."
                )
            token_ids = tokenizer.encode(prompt, add_special_tokens=True)
            if not token_ids:
                raise ValueError("Prompt tokenization returned an empty token sequence")

            body = http_request(
                "POST",
                normalize_url(args.url) + "/directory/lookup",
                data={
                    "token_ids": token_ids,
                    "model_name": args.model,
                    "world_size": args.world_size,
                    "cache_salt": args.cache_salt,
                },
                timeout=10,
                headers=lmcache_auth_headers(args),
            )
            summary = summarize_lookup(len(token_ids), body)
        except (OSError, RuntimeError, ValueError) as err:
            logger.exception("KV cache lookup failed: %s", err)
            sys.exit(1)

        metrics = self.create_metrics("Query KV Cache", args)
        metrics.add("model", "Model", args.model)
        metrics.add("prompt_tokens", "Prompt tokens", summary.prompt_tokens)
        metrics.add("cached_chunks_hit", "Cached chunks", summary.cached_chunks_hit)
        metrics.add("cached_chunks_total", "Total chunks", summary.cached_chunks_total)
        metrics.add("cached_tokens_hit", "Cached tokens", summary.cached_tokens_hit)
        metrics.add("cached_tokens_total", "Total tokens", summary.prompt_tokens)
        metrics.add(
            "cached_chunk_location", "Cache locations", summary.cached_chunk_location
        )
        metrics.add("cache_status", "Cache status", summary.cache_status)
        metrics.emit()
