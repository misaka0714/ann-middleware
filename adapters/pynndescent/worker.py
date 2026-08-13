#!/usr/bin/env python3
"""Long-lived PyNNDescent worker for the ANN middleware binary protocol."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import traceback
import zipfile

import numpy as np
import pynndescent
from pynndescent import NNDescent


if pynndescent.__version__ != "0.5.13":
    raise RuntimeError(
        "PyNNDescent worker requires pynndescent==0.5.13; found "
        f"{pynndescent.__version__}"
    )


REQUEST_MAGIC = b"ANNWRQ01"
RESPONSE_MAGIC = b"ANNWRS01"
ARTIFACT_MAGIC = "ANN_PYNNDESCENT_01"
PROTOCOL_VERSION = 1
HELLO = 1
BUILD = 2
SEARCH = 3
SAVE = 4
LOAD = 5
OK = 0
INVALID_ARGUMENT = 1
FAILED_PRECONDITION = 5
IO_ERROR = 7
BACKEND_ERROR = 8
REQUEST_HEADER = struct.Struct("<8sIIQQ")
RESPONSE_HEADER = struct.Struct("<8sIIIQQ")
HELLO_METADATA = struct.Struct("<II")
BUILD_METADATA = struct.Struct("<QIiiiiiIqdddI")
SEARCH_METADATA = struct.Struct("<QId")
STATS = struct.Struct("<QQ")
MAX_METADATA_BYTES = 1 << 20
MAX_REQUEST_BYTES = 1 << 40
MAX_ARTIFACT_MEMBER_BYTES = 1 << 36
METRIC_NAMES = {0: "sqeuclidean", 1: "cosine"}
PARAMETER_NAMES = {
    "n_neighbors", "n_trees", "leaf_size", "pruning_degree_multiplier",
    "diversify_prob", "tree_init", "random_state", "low_memory",
    "max_candidates", "max_rptree_depth", "n_iters", "delta", "n_jobs",
    "compressed",
}


class RequestError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


def read_exact(size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining:
        chunk = sys.stdin.buffer.read(remaining)
        if not chunk:
            raise EOFError("request stream closed")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def write_response(command: int, status: int = OK, metadata: bytes = b"",
                   data: bytes = b"") -> None:
    sys.stdout.buffer.write(
        RESPONSE_HEADER.pack(RESPONSE_MAGIC, PROTOCOL_VERSION, command, status,
                             len(metadata), len(data))
    )
    sys.stdout.buffer.write(metadata)
    sys.stdout.buffer.write(data)
    sys.stdout.buffer.flush()


def checked_shape(rows: int, dimension: int) -> tuple[int, int]:
    if rows < 0 or dimension < 1:
        raise RequestError(INVALID_ARGUMENT, "invalid matrix shape")
    if rows > MAX_REQUEST_BYTES // (dimension * np.dtype("<f4").itemsize):
        raise RequestError(INVALID_ARGUMENT, "matrix byte size exceeds worker limit")
    return rows, dimension


def canonical_distances(metric: int, queries: np.ndarray,
                        vectors: np.ndarray) -> np.ndarray:
    if metric == 0:
        result = np.empty(vectors.shape[:2], dtype=np.float32)
        for rank in range(vectors.shape[1]):
            differences = queries - vectors[:, rank, :]
            result[:, rank] = np.einsum(
                "qd,qd->q", differences, differences, dtype=np.float64
            )
        return result
    products = np.einsum("qd,qkd->qk", queries, vectors,
                         dtype=np.float64)
    query_norms = np.linalg.norm(queries, axis=1).astype(np.float64)
    vector_norms = np.linalg.norm(vectors, axis=2).astype(np.float64)
    return (1.0 - products / (query_norms[:, None] * vector_norms)).astype(
        np.float32
    )


def artifact_digest(metadata: dict[str, object], ids: np.ndarray,
                    vectors: np.ndarray) -> str:
    hasher = hashlib.sha256()
    encoded = json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode()
    hasher.update(encoded)
    hasher.update(np.asarray(ids, dtype="<i8", order="C").tobytes())
    hasher.update(np.asarray(vectors, dtype="<f4", order="C").tobytes())
    return hasher.hexdigest()


def member_info(archive: zipfile.ZipFile, name: str,
                expected_size: int | None = None,
                maximum_size: int = MAX_ARTIFACT_MEMBER_BYTES) -> zipfile.ZipInfo:
    try:
        info = archive.getinfo(name)
    except KeyError as error:
        raise RequestError(IO_ERROR, f"artifact is missing {name}") from error
    if (info.compress_type != zipfile.ZIP_STORED or info.flag_bits & 1 or
            info.file_size > maximum_size or
            (expected_size is not None and info.file_size != expected_size)):
        raise RequestError(IO_ERROR, f"invalid artifact member {name}")
    return info


def member_bytes(archive: zipfile.ZipFile, name: str,
                 expected_size: int | None = None,
                 maximum_size: int = MAX_ARTIFACT_MEMBER_BYTES) -> bytes:
    info = member_info(archive, name, expected_size, maximum_size)
    return archive.read(info)


def is_integer(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def unique_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise RequestError(IO_ERROR, f"duplicate JSON field {key}")
        result[key] = value
    return result


def reject_json_constant(value: str) -> object:
    raise RequestError(IO_ERROR, f"invalid JSON constant {value}")


def validate_parameters(parameters: object, count: int) -> dict[str, object]:
    if not isinstance(parameters, dict) or set(parameters) != PARAMETER_NAMES:
        raise RequestError(IO_ERROR, "invalid artifact parameter names")
    integer_ranges = {
        "n_neighbors": (2, count - 1),
        "n_trees": (-1, 1_000_000),
        "leaf_size": (-1, 1_000_000),
        "max_candidates": (-1, 1_000_000_000),
        "max_rptree_depth": (1, 1_000_000),
        "n_iters": (-1, 1_000_000),
        "n_jobs": (-1, 1_000_000),
        "random_state": (0, 2**31 - 1),
    }
    for name, (minimum, maximum) in integer_ranges.items():
        value = parameters.get(name)
        if not is_integer(value) or not minimum <= value <= maximum:
            raise RequestError(IO_ERROR, f"invalid artifact parameter {name}")
    if parameters["n_jobs"] == 0:
        raise RequestError(IO_ERROR, "invalid artifact parameter n_jobs")
    for name in ("n_trees", "leaf_size", "max_candidates", "n_iters"):
        if parameters[name] == 0:
            raise RequestError(IO_ERROR, f"invalid artifact parameter {name}")
    float_ranges = {
        "pruning_degree_multiplier": (1.0, 100.0),
        "diversify_prob": (0.0, 1.0),
        "delta": (0.0, 1.0),
    }
    for name, (minimum, maximum) in float_ranges.items():
        value = parameters.get(name)
        if (not isinstance(value, (int, float)) or isinstance(value, bool) or
                not np.isfinite(value) or not minimum <= value <= maximum):
            raise RequestError(IO_ERROR, f"invalid artifact parameter {name}")
    for name in ("tree_init", "low_memory", "compressed"):
        if not isinstance(parameters.get(name), bool):
            raise RequestError(IO_ERROR, f"invalid artifact parameter {name}")
    return parameters


class Worker:
    def __init__(self) -> None:
        self.dimension: int | None = None
        self.metric: int | None = None
        self.index: NNDescent | None = None
        self.ids: np.ndarray | None = None
        self.vectors: np.ndarray | None = None
        self.parameters: dict[str, object] | None = None

    def stats(self) -> bytes:
        if self.ids is None or self.vectors is None:
            raise RuntimeError("index statistics requested before build")
        resident = self.ids.nbytes + self.vectors.nbytes
        graph = getattr(self.index, "_neighbor_graph", None)
        if graph is not None:
            resident += sum(value.nbytes for value in graph
                            if hasattr(value, "nbytes"))
        return STATS.pack(self.ids.size, resident)

    def construct(self, vectors: np.ndarray,
                  parameters: dict[str, object]) -> NNDescent:
        if vectors.shape[0] < 3:
            raise RequestError(INVALID_ARGUMENT,
                               "PyNNDescent requires at least three vectors")
        try:
            parameters = validate_parameters(parameters, vectors.shape[0])
        except RequestError as error:
            raise RequestError(INVALID_ARGUMENT, str(error)) from error
        kwargs = dict(parameters)
        kwargs["metric"] = METRIC_NAMES[self.metric]
        kwargs["parallel_batch_queries"] = False
        kwargs["verbose"] = False
        for name in ("n_trees", "leaf_size", "max_candidates", "n_iters"):
            if kwargs[name] == -1:
                kwargs[name] = None
        index = NNDescent(vectors, **kwargs)
        index.prepare()
        return index

    def hello(self, metadata: bytes, data: bytes) -> tuple[bytes, bytes]:
        if len(metadata) != HELLO_METADATA.size or data:
            raise RequestError(INVALID_ARGUMENT, "invalid hello request")
        dimension, metric = HELLO_METADATA.unpack(metadata)
        if dimension < 1 or metric not in METRIC_NAMES:
            raise RequestError(INVALID_ARGUMENT, "invalid index specification")
        self.dimension = dimension
        self.metric = metric
        return b"pynndescent/0.5.13", b""

    def build(self, metadata: bytes, data: bytes) -> tuple[bytes, bytes]:
        if self.dimension is None or len(metadata) != BUILD_METADATA.size:
            raise RequestError(FAILED_PRECONDITION, "worker is not initialized")
        (rows, n_neighbors, n_trees, leaf_size, max_candidates, n_iters,
         n_jobs, max_depth, random_state, pruning, diversify, delta,
         flags) = BUILD_METADATA.unpack(metadata)
        checked_shape(rows, self.dimension)
        expected = rows * 8 + rows * self.dimension * 4
        if len(data) != expected:
            raise RequestError(INVALID_ARGUMENT, "invalid build payload size")
        ids = np.frombuffer(data, dtype="<i8", count=rows).copy()
        vectors = np.frombuffer(data, dtype="<f4", count=rows * self.dimension,
                                offset=rows * 8).reshape(rows, self.dimension).copy()
        if (np.any(ids < 0) or np.unique(ids).size != rows or
                not np.all(np.isfinite(vectors))):
            raise RequestError(INVALID_ARGUMENT,
                               "invalid build vectors or external ids")
        if self.metric == 1 and np.any(np.linalg.norm(vectors, axis=1) == 0.0):
            raise RequestError(INVALID_ARGUMENT,
                               "cosine data contains a zero vector")
        if flags & ~7:
            raise RequestError(INVALID_ARGUMENT, "invalid build flags")
        parameters: dict[str, object] = {
            "n_neighbors": n_neighbors,
            "n_trees": n_trees,
            "leaf_size": leaf_size,
            "pruning_degree_multiplier": pruning,
            "diversify_prob": diversify,
            "tree_init": bool(flags & 2),
            "random_state": random_state,
            "low_memory": bool(flags & 1),
            "max_candidates": max_candidates,
            "max_rptree_depth": max_depth,
            "n_iters": n_iters,
            "delta": delta,
            "n_jobs": n_jobs,
            "compressed": bool(flags & 4),
        }
        index = self.construct(vectors, parameters)
        self.index = index
        self.ids = ids
        self.vectors = vectors
        self.parameters = parameters
        return b"", self.stats()

    def search(self, metadata: bytes, data: bytes) -> tuple[bytes, bytes]:
        if self.index is None or self.ids is None or self.vectors is None:
            raise RequestError(FAILED_PRECONDITION, "index is not built")
        if len(metadata) != SEARCH_METADATA.size:
            raise RequestError(INVALID_ARGUMENT, "invalid search metadata")
        rows, requested_k, epsilon = SEARCH_METADATA.unpack(metadata)
        checked_shape(rows, self.dimension)
        if requested_k < 1 or not 0.0 <= epsilon <= 0.5:
            raise RequestError(INVALID_ARGUMENT, "invalid search parameters")
        if len(data) != rows * self.dimension * 4:
            raise RequestError(INVALID_ARGUMENT, "invalid query payload size")
        queries = np.frombuffer(data, dtype="<f4").reshape(rows,
                                                               self.dimension)
        if not np.all(np.isfinite(queries)):
            raise RequestError(INVALID_ARGUMENT, "queries contain NaN or Inf")
        if self.metric == 1 and np.any(np.linalg.norm(queries, axis=1) == 0.0):
            raise RequestError(INVALID_ARGUMENT,
                               "cosine queries contain a zero vector")
        effective_k = min(requested_k, self.ids.size)
        internal_ids, _ = self.index.query(queries, k=effective_k,
                                           epsilon=epsilon)
        if (internal_ids.shape != (rows, effective_k) or
                np.any(internal_ids < 0) or
                np.any(internal_ids >= self.ids.size) or
                (effective_k > 1 and np.any(
                    np.diff(np.sort(internal_ids, axis=1), axis=1) == 0
                ))):
            raise RuntimeError("PyNNDescent returned invalid internal ids")
        candidates = self.vectors[internal_ids]
        distances = canonical_distances(self.metric, queries, candidates)
        external_ids = self.ids[internal_ids]
        order = np.lexsort((external_ids, distances), axis=1)
        external_ids = np.take_along_axis(external_ids, order, axis=1)
        distances = np.take_along_axis(distances, order, axis=1)
        counts = np.full(rows, effective_k, dtype="<u4")
        padded_ids = np.full((rows, requested_k), -1, dtype="<i8")
        padded_distances = np.full((rows, requested_k), np.inf, dtype="<f4")
        padded_ids[:, :effective_k] = external_ids
        padded_distances[:, :effective_k] = distances
        return b"", (counts.tobytes() + padded_ids.tobytes() +
                     padded_distances.tobytes())

    def save(self, metadata: bytes, data: bytes) -> tuple[bytes, bytes]:
        if self.index is None or self.ids is None or self.vectors is None:
            raise RequestError(FAILED_PRECONDITION, "index is not built")
        if data:
            raise RequestError(INVALID_ARGUMENT, "save request has trailing data")
        try:
            path = Path(metadata.decode("utf-8"))
        except UnicodeDecodeError as error:
            raise RequestError(INVALID_ARGUMENT, "path is not UTF-8") from error
        if not str(path):
            raise RequestError(INVALID_ARGUMENT, "path is required")
        artifact_metadata: dict[str, object] = {
            "magic": ARTIFACT_MAGIC,
            "format_version": 1,
            "pynndescent_version": "0.5.13",
            "dimension": self.dimension,
            "metric": self.metric,
            "count": int(self.ids.size),
            "parameters": self.parameters,
        }
        digest = artifact_digest(artifact_metadata, self.ids, self.vectors)
        artifact_metadata["sha256"] = digest
        temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
        try:
            with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_STORED) as out:
                out.writestr("metadata.json", json.dumps(
                    artifact_metadata, sort_keys=True, separators=(",", ":")))
                out.writestr("ids.i64", np.asarray(self.ids, dtype="<i8").tobytes())
                out.writestr("vectors.f32", np.asarray(
                    self.vectors, dtype="<f4", order="C").tobytes())
            os.replace(temporary, path)
        except OSError as error:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
            raise RequestError(IO_ERROR, f"failed to save index: {error}") from error
        return b"", b""

    def load(self, metadata: bytes, data: bytes) -> tuple[bytes, bytes]:
        if self.dimension is None or data:
            raise RequestError(INVALID_ARGUMENT, "invalid load request")
        try:
            path = Path(metadata.decode("utf-8"))
            with zipfile.ZipFile(path, "r") as source:
                names = source.namelist()
                if len(names) != 3 or set(names) != {
                    "metadata.json", "ids.i64", "vectors.f32"
                }:
                    raise RequestError(IO_ERROR, "invalid artifact members")
                raw_metadata = member_bytes(
                    source, "metadata.json", maximum_size=MAX_METADATA_BYTES
                )
                artifact = json.loads(
                    raw_metadata,
                    object_pairs_hook=unique_json_object,
                    parse_constant=reject_json_constant,
                )
                if not isinstance(artifact, dict):
                    raise RequestError(IO_ERROR, "invalid artifact metadata")
                if set(artifact) != {
                    "magic", "format_version", "pynndescent_version",
                    "dimension", "metric", "count", "parameters", "sha256"
                }:
                    raise RequestError(IO_ERROR,
                                       "invalid artifact metadata fields")
                count = artifact.get("count")
                if (not is_integer(count) or count < 3 or
                        count > np.iinfo(np.uint32).max):
                    raise RequestError(IO_ERROR, "invalid artifact vector count")
                expected = {
                    "magic": ARTIFACT_MAGIC,
                    "format_version": 1,
                    "pynndescent_version": "0.5.13",
                    "dimension": self.dimension,
                    "metric": self.metric,
                }
                if any(artifact.get(key) != value
                       for key, value in expected.items()):
                    raise RequestError(
                        FAILED_PRECONDITION,
                        "artifact does not match the index specification",
                    )
                parameters = validate_parameters(
                    artifact.get("parameters"), count
                )
                ids_bytes = member_bytes(source, "ids.i64", count * 8)
                vector_bytes = member_bytes(
                    source, "vectors.f32", count * self.dimension * 4
                )
        except RequestError:
            raise
        except (OSError, UnicodeDecodeError, zipfile.BadZipFile,
                json.JSONDecodeError, RecursionError) as error:
            raise RequestError(IO_ERROR, f"failed to read index: {error}") from error
        unsigned_artifact = dict(artifact)
        digest = unsigned_artifact.pop("sha256")
        ids = np.frombuffer(ids_bytes, dtype="<i8").copy()
        vectors = np.frombuffer(vector_bytes, dtype="<f4").reshape(
            count, self.dimension).copy()
        if (not np.all(np.isfinite(vectors)) or np.any(ids < 0) or
                np.unique(ids).size != count):
            raise RequestError(IO_ERROR, "invalid artifact vectors or ids")
        if self.metric == 1 and np.any(np.linalg.norm(vectors, axis=1) == 0.0):
            raise RequestError(IO_ERROR, "cosine artifact contains a zero vector")
        if artifact_digest(unsigned_artifact, ids, vectors) != digest:
            raise RequestError(IO_ERROR, "artifact checksum mismatch")
        try:
            index = self.construct(vectors, parameters)
        except RequestError:
            raise
        except (KeyError, TypeError, ValueError) as error:
            raise RequestError(IO_ERROR,
                               f"invalid artifact parameters: {error}") from error
        self.index = index
        self.ids = ids
        self.vectors = vectors
        self.parameters = parameters
        return b"", self.stats()

    def dispatch(self, command: int, metadata: bytes,
                 data: bytes) -> tuple[bytes, bytes]:
        handlers = {
            HELLO: self.hello,
            BUILD: self.build,
            SEARCH: self.search,
            SAVE: self.save,
            LOAD: self.load,
        }
        try:
            handler = handlers[command]
        except KeyError as error:
            raise RequestError(INVALID_ARGUMENT, "unknown worker command") from error
        return handler(metadata, data)


def main() -> int:
    worker = Worker()
    while True:
        try:
            raw_header = read_exact(REQUEST_HEADER.size)
        except EOFError:
            return 0
        magic, version, command, metadata_size, data_size = REQUEST_HEADER.unpack(
            raw_header
        )
        if (magic != REQUEST_MAGIC or version != PROTOCOL_VERSION or
                metadata_size > MAX_METADATA_BYTES or
                data_size > MAX_REQUEST_BYTES):
            return 2
        try:
            metadata = read_exact(metadata_size)
            data = read_exact(data_size)
            response_metadata, response_data = worker.dispatch(command, metadata,
                                                                data)
            write_response(command, OK, response_metadata, response_data)
        except RequestError as error:
            write_response(command, error.status, str(error).encode("utf-8"))
        except Exception as error:  # Keep tracebacks off the protocol stream.
            traceback.print_exc(file=sys.stderr)
            write_response(command, BACKEND_ERROR, str(error).encode("utf-8"))


if __name__ == "__main__":
    raise SystemExit(main())
