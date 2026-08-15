# Architecture and roadmap

## Components

1. `ann_core` validates public specifications, loads C ABI plugins and manages
   named index instances.
2. Plugins translate the public model into one backend without leaking its ABI.
3. Worker adapters will use the same model over IPC for Python, Rust and CUDA
   runtimes that should not share a process with the core.
4. The exact plugin is both a usable baseline and the ground-truth oracle for
   adapter contract tests.

## Capability rules

Capabilities are queried before index construction. Each operation is explicit:
build, search, add, update, delete, save, load, native filter, sparse input,
range search, GPU execution and concurrency. An implementation must not set a
capability until its contract test passes.

## Adapter order

1. Implemented: hnswlib `HNSW` with L2, cosine and inner product.
2. Implemented: Faiss `IVF_FLAT`, `IVF_PQ`, and composed `OPQ_IVF_PQ`.
3. Implemented: NMSLIB `sw-graph` for static NSW.
4. Implemented: ZJULearning NSG as a static-index plugin.
5. Implemented: FALCONN LSH as a static-index plugin.
6. Implemented: PyNNDescent as an isolated Python worker.
7. Implemented: Microsoft DiskANN3 using its in-memory `DataProvider` behind a
   Rust worker.
8. Implemented: IVF-RaBitQ as an experimental CUDA worker pinned to its
   dedicated fork branch, with external-ID mapping and checked persistence.

## Artifact layout

```text
indexes/<index-id>/<version>/
  manifest.json
  backend/
  idmap.bin
  tombstones.roaring
  checksums.sha256
  READY
```

The manifest will include the algorithm, implementation, upstream commit,
adapter ABI, compiler/ISA/CUDA details, vector schema, canonical metric,
training/build/query defaults, input hashes and file checksums. Publication will
follow `BUILDING -> VALIDATING -> READY -> ACTIVE`; activation is an atomic
catalog switch.
