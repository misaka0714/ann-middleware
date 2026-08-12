# Backend matrix

The public API separates an algorithm name from its implementation provider.
This avoids collisions where one library implements several index designs and
lets another provider be introduced without changing callers.

| Requested algorithm | Public `algorithm` | `implementation` | Runtime | Status |
|---|---|---|---|---|
| exact oracle | `EXACT_FLAT` | `exact` | in-process C++ | implemented |
| HNSW | `HNSW` | `hnswlib` | in-process C++ | implemented |
| IVF-Flat | `IVF_FLAT` | `faiss` | in-process C++ | implemented |
| IVF-PQ | `IVF_PQ` | `faiss` | in-process C++ | implemented |
| OPQ + IVF-PQ | `OPQ_IVF_PQ` | `faiss` | in-process C++ | implemented |
| NSW | `NSW` | `nmslib` | in-process C++ | planned |
| DiskANN | `DISKANN` | `diskann3` | isolated Rust worker | planned |
| NN-Descent | `NN_DESCENT` | `pynndescent` | isolated Python worker | planned |
| NSG | `NSG` | `nsg` | in-process C++ | planned |
| IVF-RaBitQ | `IVF_RABITQ` | `cuvs_rabitq` | isolated CUDA worker | planned/experimental |
| LSH | `LSH` | `falconn` | in-process C++ | planned |

## Implemented parameters

### hnswlib / HNSW

Build parameters are `M` (default 16), `ef_construction` (200), `ef_search`
(16), `random_seed` (100), `max_elements` (input row count), and
`allow_replace_deleted` (`true`). A query can override `ef_search`; because
hnswlib stores this value on the index, such a query is serialized while
default-parameter searches remain concurrent.

### Faiss / IVF family

All variants accept `nlist` (1024) and `nprobe` (16). `IVF_PQ` additionally
accepts `pq_m` (dimension / 8, at least 1) and `nbits` (8). `OPQ_IVF_PQ` also
accepts `opq_m` (defaults to `pq_m`). `nprobe` can be overridden per query.
The adapter uses `IndexIDMap2` so callers retain explicit 64-bit IDs.

Both plugins normalize vectors for cosine distance and translate backend scores
to the public smaller-is-closer distance contract. Persistence uses a native
backend index plus an `.annmeta` sidecar; loading validates dimensions, metric,
algorithm, IDs, deletion state, and record counts.

## Next adapter boundary

The next in-process plugin should be NMSLIB NSW because it can reuse the C ABI,
ID rules, metric conversion, artifact checks, and contract-test harness already
exercised by HNSW. Python, Rust, and CUDA integrations should use a separate
worker protocol rather than loading their runtimes into `ann_core`.
