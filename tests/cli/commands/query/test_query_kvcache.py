# SPDX-License-Identifier: Apache-2.0
"""Acceptance contracts for coordinator-backed prompt cache lookup."""

# Standard
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock, patch
import copy
import importlib
import io
import json
import random
import sys
import urllib.error

# Third Party
import pytest

# First Party
from lmcache.cli.main import main
from tests.cli.lmcache_auth import LogRecorder


def _row(
    chunk_hash: str,
    tokens: list[int],
    *locations: str,
    rank: int = 0,
    group: int = 0,
) -> dict[str, object]:
    """Build a wire row with independent rank/group and placement identities."""
    return {
        "key": {
            "chunk_hash_hex": chunk_hash,
            "model_name": "m",
            "kv_rank": rank,
            "object_group_id": group,
            "cache_salt": "",
        },
        "token_ids": tokens,
        "placements": [
            {
                "tier": label.split("/")[0],
                "backend": label.split("/")[1],
                "instance_id": f"owner-{index}",
            }
            for index, label in enumerate(locations)
        ],
        "access_count": 9,
    }


def _report(
    prompt: int,
    hits: int,
    total: int,
    tokens: int | None,
    locations: dict[str, int],
    status: str,
) -> dict[str, object]:
    """Return exact public summary fields, without presentation-only metrics."""
    return {
        "prompt_tokens": prompt,
        "cached_chunks_hit": hits,
        "cached_chunks_total": total,
        "cached_tokens_hit": tokens,
        "cached_chunk_location": locations,
        "cache_status": status,
    }


EXAMPLES: list[tuple[int, dict[str, object], dict[str, object]]] = [
    (
        8,
        {
            "chunks": 2,
            "results": [
                _row("aa", [1, 2, 3, 4], "l1/dram"),
                _row("aa", [1, 2, 3, 4], "l1/dram", rank=1),
                _row("bb", [5, 6, 7, 8], "l1/dram"),
            ],
        },
        _report(8, 2, 2, 8, {"l1/dram": 2}, "HIT"),
    ),
    (
        10,
        {
            "chunks": 2,
            "results": [
                _row("aa", [1, 2, 3, 4], "l2/fs", "l1/dram"),
                _row("bb", [5, 6, 7, 8]),
            ],
        },
        _report(10, 1, 2, 4, {"l1/dram": 1, "l2/fs": 1}, "PARTIAL"),
    ),
    (3, {"chunks": 0, "results": []}, _report(3, 0, 0, 0, {}, "MISS")),
    (
        8,
        {
            "chunks": 2,
            "results": [
                _row("aa", [1, 2, 3, 4], "l1/dram"),
                _row("bb", [], "l1/dram"),
            ],
        },
        _report(8, 2, 2, None, {"l1/dram": 2}, "HIT"),
    ),
]


@pytest.fixture
def lookup_io(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[MagicMock, MagicMock]]:
    """Replace only the optional tokenizer and network at their public seams."""
    monkeypatch.delenv("LMCACHE_API_KEY", raising=False)
    monkeypatch.delenv("LMCACHE_API_KEY_FILE", raising=False)
    with (
        patch(
            "lmcache.cli.commands.bench.engine_bench.tokenizers.try_load_tokenizer"
        ) as loader,
        patch("urllib.request.urlopen") as network,
    ):
        loader.return_value.encode.return_value = [11, 22, 33]
        network.return_value.__enter__.return_value.read.return_value = (
            b'{"chunks":0,"results":[]}'
        )
        yield loader, network


class TestCLI:
    """Exercise discovery, arguments, encoding, wire handling and real renderers."""

    @pytest.mark.parametrize(("count", "body", "expected"), EXAMPLES)
    def test_examples(
        self,
        count: int,
        body: dict[str, object],
        expected: dict[str, object],
        lookup_io: tuple[MagicMock, MagicMock],
        capfd: pytest.CaptureFixture[str],
    ) -> None:
        loader, network = lookup_io
        loader.return_value.encode.return_value = list(range(count))
        network.return_value.__enter__.return_value.read.return_value = json.dumps(
            body
        ).encode()
        main(
            [
                "query",
                "kvcache",
                "--prompt",
                "hello",
                "--model",
                "m",
                "--format",
                "json",
            ]
        )
        rendered = json.loads(capfd.readouterr().out)
        assert rendered == {
            "title": "Query KV Cache",
            "metrics": {"model": "m", **expected, "cached_tokens_total": count},
        }
        loader.assert_called_once_with("m")
        loader.return_value.encode.assert_called_once_with(
            "hello", add_special_tokens=True
        )
        request = network.call_args.args[0]
        assert network.call_count == 1
        assert request.full_url == "http://127.0.0.1:9300/directory/lookup"
        assert request.get_method() == "POST"
        assert request.get_header("Content-type") == "application/json"
        assert network.call_args.kwargs["timeout"] == 10
        assert json.loads(request.data) == {
            "token_ids": list(range(count)),
            "model_name": "m",
            "world_size": 1,
            "cache_salt": "",
        }

    def test_documents_identity_auth_and_quiet_file(
        self,
        tmp_path: Path,
        lookup_io: tuple[MagicMock, MagicMock],
        capfd: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        loader, network = lookup_io
        first, second = tmp_path / "first.txt", tmp_path / "second.txt"
        first.write_text("first\n", encoding="utf-8")
        second.write_text("second", encoding="utf-8")
        key, output = tmp_path / "key", tmp_path / "report.json"
        key.write_text("acceptance-file-key\n", encoding="utf-8")
        monkeypatch.setenv("LMCACHE_API_KEY", "ignored-environment-key")
        main(
            [
                "query",
                "kvcache",
                "--prompt",
                "{a}|{b}|{c}",
                "--model",
                "m",
                "--documents",
                f"a={first}",
                f"b={second}",
                "--documents",
                f"c={first}",
                "--world-size",
                "2",
                "--cache-salt",
                "tenant-a",
                "--url",
                "cache.example:1234///",
                "--api-key-file",
                str(key),
                "--format",
                "json",
                "--output",
                str(output),
                "-q",
            ]
        )
        loader.return_value.encode.assert_called_once_with(
            "first\n|second|first\n", add_special_tokens=True
        )
        assert capfd.readouterr().out == ""
        report = json.loads(output.read_text(encoding="utf-8"))
        assert report["metrics"] == {
            "model": "m",
            **_report(3, 0, 0, 0, {}, "MISS"),
            "cached_tokens_total": 3,
        }
        request = network.call_args.args[0]
        assert network.call_count == 1
        assert request.full_url == "http://cache.example:1234/directory/lookup"
        assert request.get_header("Authorization") == "Bearer acceptance-file-key"
        assert json.loads(request.data) == {
            "token_ids": [11, 22, 33],
            "model_name": "m",
            "world_size": 2,
            "cache_salt": "tenant-a",
        }

    def test_terminal_unknown_and_same_output_file(
        self,
        tmp_path: Path,
        lookup_io: tuple[MagicMock, MagicMock],
        capfd: pytest.CaptureFixture[str],
    ) -> None:
        loader, network = lookup_io
        loader.return_value.encode.return_value = list(range(8))
        network.return_value.__enter__.return_value.read.return_value = json.dumps(
            EXAMPLES[3][1]
        ).encode()
        output = tmp_path / "report.txt"
        main(
            [
                "query",
                "kvcache",
                "--prompt",
                "hello",
                "--model",
                "m",
                "--output",
                str(output),
            ]
        )
        stdout = capfd.readouterr().out
        assert output.read_text(encoding="utf-8") == stdout
        for text in ("Query KV Cache", "N/A", "HIT", "l1/dram"):
            assert text in stdout

    @pytest.mark.parametrize(
        "flags",
        [
            [],
            ["--prompt", "x"],
            ["--model", "m"],
            ["--prompt", "x", "--model", "m", "--world-size", "0"],
            ["--prompt", "x", "--model", "m", "--world-size", "-1"],
            ["--prompt", "x", "--model", "m", "--world-size", "1.5"],
        ],
    )
    def test_invalid_arguments_before_io(
        self,
        flags: list[str],
        lookup_io: tuple[MagicMock, MagicMock],
        capfd: pytest.CaptureFixture[str],
    ) -> None:
        loader, network = lookup_io
        with pytest.raises(SystemExit) as exc:
            main(["query", "kvcache", *flags])
        assert exc.value.code == 2
        assert capfd.readouterr().err
        loader.assert_not_called()
        network.assert_not_called()

    @pytest.mark.parametrize(
        "failure",
        [
            "tokenizer",
            "empty",
            "placeholder",
            "document",
            "auth",
            "connection",
            "timeout",
            "server",
            "unauthorized",
            "json",
            "utf8",
            "reply",
        ],
    )
    def test_errors_emit_no_report(
        self,
        failure: str,
        tmp_path: Path,
        lookup_io: tuple[MagicMock, MagicMock],
        capfd: pytest.CaptureFixture[str],
        lmcache_logs: LogRecorder,
    ) -> None:
        loader, network = lookup_io
        output = tmp_path / "must-not-exist.json"
        flags = ["--prompt", "hello", "--model", "missing-model"]
        if failure == "tokenizer":
            loader.return_value = None
        elif failure == "empty":
            loader.return_value.encode.return_value = []
        elif failure == "placeholder":
            flags = ["--prompt", "{unknown}", "--model", "m"]
        elif failure == "document":
            flags += ["--documents", f"ctx={tmp_path / 'absent'}"]
        elif failure == "auth":
            flags += ["--api-key-file", str(tmp_path / "absent-key")]
        elif failure == "connection":
            network.side_effect = urllib.error.URLError("connection refused")
        elif failure == "timeout":
            network.side_effect = TimeoutError("timed out")
        elif failure in ("server", "unauthorized"):
            code = 401 if failure == "unauthorized" else 503
            network.side_effect = urllib.error.HTTPError(
                "http://127.0.0.1:9300/directory/lookup",
                code,
                "unavailable",
                None,
                io.BytesIO(b'{"error":"unavailable"}'),
            )
        else:
            payloads = {"json": b"not-json", "utf8": b"\xff", "reply": b"[]"}
            network.return_value.__enter__.return_value.read.return_value = payloads[
                failure
            ]
        with pytest.raises(SystemExit) as exc:
            main(
                [
                    "query",
                    "kvcache",
                    *flags,
                    "--format",
                    "json",
                    "--output",
                    str(output),
                ]
            )
        assert exc.value.code == (2 if failure == "auth" else 1)
        captured = capfd.readouterr()
        diagnostic = captured.err + "\n".join(lmcache_logs.messages)
        assert captured.out == ""
        assert diagnostic.strip()
        assert not output.exists()
        if failure in ("tokenizer", "empty", "placeholder", "document", "auth"):
            network.assert_not_called()
        if failure == "tokenizer":
            assert "transformers" in diagnostic.lower()
            assert "missing-model" in diagnostic
            assert "local" in diagnostic.lower()
        if failure == "unauthorized":
            assert "401" in diagnostic
            assert "LMCACHE_API_KEY" in diagnostic
            assert "--api-key-file" in diagnostic

    def test_execution_without_optional_tokenizer(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
        lmcache_logs: LogRecorder,
    ) -> None:
        """Missing transformers fails through the real optional bench loader."""
        monkeypatch.setitem(sys.modules, "transformers", None)
        with patch("urllib.request.urlopen") as network:
            with pytest.raises(SystemExit) as exc:
                main(
                    [
                        "query",
                        "kvcache",
                        "--prompt",
                        "hello",
                        "--model",
                        "local-model",
                    ]
                )
        assert exc.value.code == 1
        captured = capfd.readouterr()
        diagnostic = captured.err + "\n".join(lmcache_logs.messages)
        assert captured.out == ""
        assert "transformers" in diagnostic.lower()
        assert "local-model" in diagnostic
        assert "local" in diagnostic.lower()
        network.assert_not_called()


def test_request_conforms_to_model(
    lookup_io: tuple[MagicMock, MagicMock],
    capfd: pytest.CaptureFixture[str],
) -> None:
    """Compare transmitted requests to Spec.makeRequest over seeded identities."""
    loader, network = lookup_io
    rng = random.Random(6327)
    sequences = [[0], [11, 22, 33], [1, 1, 0], [2**31 - 1]]
    sequences += [
        [rng.randrange(100_000) for _ in range(rng.randrange(1, 33))]
        for _ in range(1000)
    ]
    for index, ids in enumerate(sequences):
        model = rng.choice(
            [
                "org/model",
                r"C:\models\local tokenizer",
                f"local-model-{index % 7}",
            ]
        )
        world = rng.randrange(1, 9)
        salt = rng.choice(["", "_default", "tenant-a", "two words", "caf\u00e9"])
        loader.return_value.encode.return_value = ids[:]
        network.reset_mock()
        main(
            [
                "query",
                "kvcache",
                "--prompt",
                "raw text",
                "--model",
                model,
                "--world-size",
                str(world),
                "--cache-salt",
                salt,
                "--format",
                "json",
            ]
        )
        assert network.call_count == 1
        # Spec.makeRequest is the identity constructor over these four arguments.
        assert json.loads(network.call_args.args[0].data) == {
            "token_ids": ids,
            "model_name": model,
            "world_size": world,
            "cache_salt": salt,
        }
        assert json.loads(capfd.readouterr().out)["metrics"]["prompt_tokens"] == len(
            ids
        )
    print(f"request implementation and model agree on {len(sequences)} cases")


@pytest.fixture
def coverage() -> ModuleType:
    """Load the pinned public interface without blocking entry-point collection."""
    return importlib.import_module("lmcache.cli.commands.query._kvcache")


@pytest.mark.parametrize(
    ("count", "body", "expected"),
    EXAMPLES
    + [
        (0, {"chunks": 0, "results": []}, _report(0, 0, 0, 0, {}, "MISS")),
        (
            10,
            {
                "chunks": 2,
                "results": [
                    _row("aa", [1, 2, 3, 4], "l1/dram"),
                    _row("bb", [5, 6, 7, 8], "l1/dram"),
                ],
            },
            _report(10, 2, 2, 8, {"l1/dram": 2}, "HIT"),
        ),
        (
            8,
            {"chunks": 2, "results": [_row("aa", []), _row("bb", [1, 2, 3, 4])]},
            _report(8, 0, 2, 0, {}, "MISS"),
        ),
        (
            8,
            {
                "chunks": 2,
                "ignored": {"future": True},
                "results": [
                    _row("aa", [], "l2/fs", "l2/fs", rank=1, group=2),
                    _row("aa", [1, 2, 3, 4], rank=0),
                    _row("bb", []),
                ],
            },
            _report(8, 1, 2, 4, {"l2/fs": 1}, "PARTIAL"),
        ),
    ],
)
def test_summary_examples(
    count: int,
    body: dict[str, object],
    expected: dict[str, object],
    coverage: ModuleType,
) -> None:
    """Cover documented examples plus suffix, empty and cross-row metadata cases."""
    original = copy.deepcopy(body)
    summary = coverage.summarize_lookup(count, body)
    assert isinstance(summary, coverage.LookupSummary)
    assert asdict(summary) == expected
    assert body == original


@pytest.mark.parametrize(
    ("prompt", "body"),
    [
        *[(bad, {"chunks": 0, "results": []}) for bad in (-1, True, 1.5, "8", None)],
        *[(8, bad) for bad in (None, [], "reply", 1, {})],
        *[(8, {"chunks": bad, "results": []}) for bad in (-1, True, 1.5, "0", None, 9)],
        (8, {"chunks": 0}),
        *[(8, {"chunks": 0, "results": bad}) for bad in (None, {}, (), "rows")],
        *[(8, {"chunks": 1, "results": [bad]}) for bad in (None, [], {}, 1)],
        *[
            (8, {"chunks": 1, "results": [{**_row("aa", []), "key": bad}]})
            for bad in (None, [], {}, {"chunk_hash_hex": ""}, {"chunk_hash_hex": 1})
        ],
        *[
            (8, {"chunks": 1, "results": [{**_row("aa", []), "placements": bad}]})
            for bad in (
                None,
                {},
                [None],
                [{}],
                [{"tier": "", "backend": "fs"}],
                [{"tier": "l1", "backend": ""}],
                [{"tier": 1, "backend": "fs"}],
                [{"tier": "l1", "backend": False}],
            )
        ],
        *[
            (8, {"chunks": 1, "results": [{**_row("aa", []), "token_ids": bad}]})
            for bad in (None, (), "ids", [1, "2"], [True], [1.5])
        ],
        (
            8,
            {
                "chunks": 1,
                "results": [
                    {
                        key: value
                        for key, value in _row("aa", []).items()
                        if key != "token_ids"
                    }
                ],
            },
        ),
        (
            8,
            {
                "chunks": 1,
                "results": [
                    {
                        key: value
                        for key, value in _row("aa", []).items()
                        if key != "placements"
                    }
                ],
            },
        ),
        (8, {"chunks": 1, "results": []}),
        (8, {"chunks": 1, "results": [_row("aa", []), _row("bb", [])]}),
        (8, {"chunks": 2, "results": [_row("aa", []), _row("aa", [])]}),
        (8, {"chunks": 1, "results": [_row("aa", [1]), _row("aa", [1, 2])]}),
        (1, {"chunks": 1, "results": [_row("aa", [1, 2], "l1/dram")]}),
        (
            2,
            {
                "chunks": 2,
                "results": [
                    _row("aa", [1, 2, 3], "l1/dram"),
                    _row("bb", [], "l2/fs"),
                ],
            },
        ),
    ],
)
def test_summary_rejects_malformed(
    prompt: object,
    body: object,
    coverage: ModuleType,
) -> None:
    """Invalid consumed wire fields must raise, never produce success defaults."""
    with pytest.raises(ValueError, match=r"\S"):
        coverage.summarize_lookup(prompt, body)


Chunk = tuple[list[list[str]], int | None]


def _model_cached_tokens(chunks: list[Chunk]) -> int | None:
    """Port Spec.cachedTokens, including unknown propagation only for hits."""
    if not chunks:
        return 0
    copies, tokens = chunks[0]
    rest = _model_cached_tokens(chunks[1:])
    if any(bool(placements) for placements in copies):
        return None if tokens is None or rest is None else tokens + rest
    return rest


def _model_summary(prompt: int, chunks: list[Chunk]) -> dict[str, object]:
    """Port Spec.summarize using normalized chunks and injective string labels."""
    hits = sum(any(bool(placements) for placements in copies) for copies, _ in chunks)
    labels = sorted({label for copies, _ in chunks for row in copies for label in row})
    locations = {
        label: sum(any(label in row for row in copies) for copies, _ in chunks)
        for label in labels
    }
    status = "MISS" if hits == 0 else "HIT" if hits == len(chunks) else "PARTIAL"
    return _report(
        prompt, hits, len(chunks), _model_cached_tokens(chunks), locations, status
    )


def test_summary_conforms_to_model(coverage: ModuleType) -> None:
    """Compare real aggregation to the Lean model, including fan-out invariance."""
    rng = random.Random(20261212)
    agreed = 0
    for _ in range(2000):
        chunks: list[Chunk] = []
        rows: list[dict[str, object]] = []
        for chunk_index in range(rng.randrange(7)):
            known = rng.choice([None, 1, 2, 4])
            copies = [
                rng.choices(["l2/fs", "l1/dram", "l2/s3"], k=rng.randrange(4))
                for _ in range(rng.randrange(1, 5))
            ]
            chunks.append((copies, known))
            for index, labels in enumerate(copies):
                tokens = (
                    [rng.randrange(100) for _ in range(known)]
                    if known is not None and (index == 0 or rng.choice([False, True]))
                    else []
                )
                rows.append(
                    _row(
                        f"{chunk_index:02x}",
                        tokens,
                        *labels,
                        rank=index % 2,
                        group=index // 2,
                    )
                )
        prompt = sum(tokens or 1 for _, tokens in chunks) + rng.randrange(5)
        expected = _model_summary(prompt, chunks)
        duplicated = copy.deepcopy(rows + rows)
        rng.shuffle(duplicated)
        for row in duplicated:
            placements = row["placements"]
            assert isinstance(placements, list)
            row["placements"] = list(reversed(placements * 2))
        for results in (rows, duplicated):
            body = {"chunks": len(chunks), "results": results, "unused": None}
            before = copy.deepcopy(body)
            actual = coverage.summarize_lookup(prompt, body)
            assert asdict(actual) == expected, body
            assert body == before
            assert 0 <= actual.cached_chunks_hit <= actual.cached_chunks_total
            assert all(
                count <= actual.cached_chunks_hit
                for count in actual.cached_chunk_location.values()
            )
            assert list(actual.cached_chunk_location) == sorted(
                actual.cached_chunk_location
            )
            assert actual.cached_tokens_hit is None or (
                0 <= actual.cached_tokens_hit <= prompt
            )
            agreed += 1
    print(f"summary implementation and model agree on {agreed} cases")
