# SPDX-License-Identifier: Apache-2.0
"""Dependency-light validation and coverage accounting for directory lookups."""

# Standard
from dataclasses import dataclass


def _nonempty_string(value: object, field: str) -> str:
    """Validate a consumed string field.

    Args:
        value: Decoded field value.
        field: Field path used in diagnostics.

    Returns:
        The nonempty string.

    Raises:
        ValueError: If the value is not a nonempty string.
    """
    if not isinstance(value, str) or not value:
        raise ValueError(f"Invalid lookup reply: {field} must be a nonempty string")
    return value


def summarize_lookup(prompt_tokens: int, body: object) -> "LookupSummary":
    """Validate a directory reply and summarize reusable-prefix coverage.

    Group rows by ``key.chunk_hash_hex`` in first-occurrence order across ranks
    and object groups. Every returned row for a hash must have a placement;
    coverage stops before the first incomplete hash. Count each prefix hash
    once overall and per ``tier/backend``, without requiring a common location
    across rows. Nonempty token metadata on any row supplies the hash's length;
    absent metadata on a prefix hash makes cached-token coverage unknown.
    Validate the entire reply, including rows after a gap, before selecting
    the prefix. No chunk size or trailing-token coverage is inferred.

    Args:
        prompt_tokens: Nonnegative integer full prompt length, excluding bool.
        body: Decoded JSON object with integer ``chunks`` and list ``results``.
            Each row needs a key with a nonempty string ``chunk_hash_hex``,
            a list of placements with nonempty string ``tier`` and ``backend``,
            and an integer ``token_ids`` list (empty means unknown).
            Unrelated fields are ignored.

    Returns:
        A summary with sorted location labels and MISS/PARTIAL/HIT status
        describing zero/some/all response chunks in the reusable prefix, not
        serving availability. The input is not mutated.

    Raises:
        ValueError: On invalid input or consumed reply fields, distinct-hash
            count differing from chunks, inconsistent nonempty token lengths,
            or a known token sum over all hashes with any placement exceeding
            the prompt length, including partial chunks and those after a gap.
    """
    if type(prompt_tokens) is not int or prompt_tokens < 0:
        raise ValueError("prompt_tokens must be a nonnegative integer")
    if not isinstance(body, dict):
        raise ValueError("Invalid lookup reply: expected a JSON object")
    chunks = body.get("chunks")
    if type(chunks) is not int or not 0 <= chunks <= prompt_tokens:
        raise ValueError("Invalid lookup reply: chunks must be within 0..prompt_tokens")
    results = body.get("results")
    if not isinstance(results, list):
        raise ValueError("Invalid lookup reply: results must be a list")

    locations_by_hash: dict[str, set[str]] = {}
    incomplete_hashes: set[str] = set()
    token_lengths: dict[str, int] = {}
    for row in results:
        if not isinstance(row, dict) or not isinstance(row.get("key"), dict):
            raise ValueError("Invalid lookup reply: each result must have a key object")
        chunk_hash = _nonempty_string(
            row["key"].get("chunk_hash_hex"), "key.chunk_hash_hex"
        )
        placements = row.get("placements")
        if not isinstance(placements, list):
            raise ValueError("Invalid lookup reply: placements must be a list")
        locations = locations_by_hash.setdefault(chunk_hash, set())
        if not placements:
            incomplete_hashes.add(chunk_hash)
        for placement in placements:
            if not isinstance(placement, dict):
                raise ValueError(
                    "Invalid lookup reply: each placement must be an object"
                )
            tier = _nonempty_string(placement.get("tier"), "placement.tier")
            backend = _nonempty_string(placement.get("backend"), "placement.backend")
            locations.add(f"{tier}/{backend}")

        tokens = row.get("token_ids")
        if not isinstance(tokens, list) or any(
            type(token) is not int for token in tokens
        ):
            raise ValueError(
                "Invalid lookup reply: token_ids must be a list of integers"
            )
        if tokens:
            length = len(tokens)
            if chunk_hash in token_lengths and token_lengths[chunk_hash] != length:
                raise ValueError(
                    "Invalid lookup reply: inconsistent token lengths for "
                    f"chunk {chunk_hash!r}"
                )
            token_lengths[chunk_hash] = length

    if len(locations_by_hash) != chunks:
        raise ValueError(
            "Invalid lookup reply: distinct chunk hashes must equal chunks"
        )

    # This whole-reply bound also covers placed hashes outside the usable prefix.
    known_placed_tokens = sum(
        token_lengths[chunk_hash]
        for chunk_hash, locations in locations_by_hash.items()
        if locations and chunk_hash in token_lengths
    )
    if known_placed_tokens > prompt_tokens:
        raise ValueError(
            "Invalid lookup reply: cached token lengths exceed prompt_tokens"
        )

    location_counts: dict[str, int] = {}
    hits = 0
    known_tokens = 0
    unknown_tokens = False
    for chunk_hash, locations in locations_by_hash.items():
        if chunk_hash in incomplete_hashes:
            break
        hits += 1
        for location in locations:
            location_counts[location] = location_counts.get(location, 0) + 1
        if chunk_hash in token_lengths:
            known_tokens += token_lengths[chunk_hash]
        else:
            unknown_tokens = True
    status = "MISS" if hits == 0 else "HIT" if hits == chunks else "PARTIAL"
    return LookupSummary(
        prompt_tokens=prompt_tokens,
        cached_chunks_hit=hits,
        cached_chunks_total=chunks,
        cached_tokens_hit=None if unknown_tokens else known_tokens,
        cached_chunk_location=dict(sorted(location_counts.items())),
        cache_status=status,
    )


@dataclass(frozen=True)
class LookupSummary:
    """Validated reusable-prefix coverage of distinct hashes in response order.

    Attributes:
        prompt_tokens: Full prompt length, including any incomplete suffix.
        cached_chunks_hit: Leading hashes with placements on every returned row.
        cached_chunks_total: Full distinct-hash count, including after a gap.
        cached_tokens_hit: Sum of prefix hash lengths, None if any is unknown,
            or zero for an empty prefix.
        cached_chunk_location: Sorted tier/backend labels to distinct prefix
            hash counts, using the union of each hash's row locations.
        cache_status: MISS for an empty prefix, HIT for a nonempty prefix spanning
            every response chunk, otherwise PARTIAL. Unknown token metadata does
            not change status; directory hints do not guarantee availability.
    """

    prompt_tokens: int
    cached_chunks_hit: int
    cached_chunks_total: int
    cached_tokens_hit: int | None
    cached_chunk_location: dict[str, int]
    cache_status: str
