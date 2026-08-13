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
| NSW | `NSW` | `nmslib` | in-process C++ | implemented |
| DiskANN | `DISKANN` | `diskann3` | isolated Rust worker | planned |
| NN-Descent | `NN_DESCENT` | `pynndescent` | isolated Python worker | planned |
| NSG | `NSG` | `nsg` | in-process C++ | implemented |
| IVF-RaBitQ | `IVF_RABITQ` | `cuvs_rabitq` | isolated CUDA worker | planned/experimental |
| LSH | `LSH` | `falconn` | in-process C++ | implemented |

## Implemented parameters

### NMSLIB / NSW

The adapter uses NMSLIB's `sw-graph` method. Build parameters are `NN` (default
10), `efConstruction` (defaults to `NN`), `indexThreadQty` (hardware thread
count), `efSearch` (defaults to `NN`), and `algoType` (`old` or `v1merge`). A
query can override `efSearch` and `algoType`.

NMSLIB has 32-bit internal object IDs, so the adapter assigns dense internal
IDs and keeps caller-provided 64-bit IDs in a checked mapping. NSW is exposed as
a static index: build, search, save, and load are supported; add, update, and
delete deliberately return `kUnsupported`. The `.annmeta` sidecar contains the
vectors and external IDs required to reconstruct the dataset before NMSLIB
loads its native graph file.

### ZJULearning / NSG

Build parameters are `L` (default min(40, row count)), `R` (default
min(32, row count - 1)), `C` (default max(500, `R`)), and `L_search` (defaults
to `L`).
A query can override `L_search`. Upstream NSG consumes a fixed-degree dense-ID
kNN graph, so callers can provide `knn_graph_path`. Without one, the adapter
creates an exact O(n^2) graph using `knn_k`; this correctness-oriented fallback
is limited to 10,000 rows by default through `exact_knn_max_rows`.
External graph node IDs must be zero-based input row positions; for cosine
indexes, the graph must reflect cosine similarity (equivalently, squared L2 on
normalized vectors).

The upstream implementation routes every declared metric through squared L2.
The adapter therefore exposes native squared L2 plus cosine distance by
normalizing vectors before build/search; negative inner product is deliberately
not advertised. Dimensions are zero-padded to a multiple of eight for upstream
AVX correctness. Searches are serialized because upstream uses process-global
`rand()` state.

NSG is static and maps dense 32-bit internal nodes to explicit 64-bit external
IDs. Persistence consists of the native NSG graph and an `.annmeta` sidecar with
the prepared vectors, ID map, defaults, and a native-file fingerprint. Both the
input kNN graph and a native graph are structurally validated before unsafe
upstream readers receive them.

### hnswlib / HNSW

Build parameters are `M` (default 16), `ef_construction` (200), `ef_search`
(16), `random_seed` (100), `max_elements` (input row count), and
`allow_replace_deleted` (`true`). A query can override `ef_search`; because
hnswlib stores this value on the index, such a query is serialized while
default-parameter searches remain concurrent.

### FALCONN / LSH

The adapter supports dense float32 data with `hyperplane` and
`cross_polytope` LSH families. It exposes squared L2 and negative inner
product directly, and cosine distance by normalizing data and queries. Build
parameters are `lsh_family`, `k`, `l`, `num_setup_threads`, `seed`,
`storage_hash_table`, `num_probes`, and `max_num_candidates`.
Cross-polytope additionally accepts `last_cp_dimension` and `num_rotations`.
Storage values are `bit_packed_flat` (default), `flat`, `stl`, and
`linear_probing`.

Queries may override `num_probes` and `max_num_candidates`. FALCONN requires
at least one probe per table, so `num_probes >= l`; a zero candidate limit in
the middleware means unlimited. Each search call constructs independent query
state while sharing the immutable table, allowing concurrent search.

LSH is exposed as a static index with dense 32-bit internal row IDs mapped to
explicit 64-bit external IDs. Upstream does not serialize constructed tables,
so the middleware artifact stores the prepared vectors, ID map, complete
effective parameter set, fixed seed, and an artifact checksum. Loading validates
the file and deterministically rebuilds the table, which means load time is
comparable to build time.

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

The remaining Python, Rust, and CUDA integrations should use a separate worker
protocol rather than loading their runtimes into `ann_core`. The next vertical
slice should establish that protocol with PyNNDescent.
