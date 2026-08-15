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
| DiskANN | `DISKANN` | `diskann3` | isolated Rust worker | implemented |
| NN-Descent | `NN_DESCENT` | `pynndescent` | isolated Python worker | implemented |
| NSG | `NSG` | `nsg` | in-process C++ | implemented |
| IVF-RaBitQ | `IVF_RABITQ` | `cuvs_rabitq` | isolated CUDA worker | implemented/experimental |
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

### PyNNDescent / NN-Descent

The adapter supports dense float32 data with squared L2 and cosine distance.
Negative inner product is deliberately not advertised: PyNNDescent's `dot`
metric performs angular normalization and therefore is not a maximum inner
product search. The index is static at the middleware boundary.

Build parameters are `n_neighbors` (the smaller of 30 and `count - 1`),
`n_trees`, `leaf_size`, `pruning_degree_multiplier` (1.5),
`diversify_probability` (1.0), `max_candidates`, `n_iters`, `delta` (0.001),
`n_jobs` (1), `max_rptree_depth` (200), `random_state` (42), `low_memory`
(`true`), `tree_init` (`true`), and `compressed` (`false`). Query parameter
`epsilon` defaults to 0.1 and is limited to `[0, 0.5]`.

Each index handle owns one long-lived Python worker. Calls on that handle are
serialized over a bounded binary protocol, so concurrent search is not
advertised. The worker maps dense internal rows to explicit 64-bit external
IDs and the C++ side validates returned counts, IDs, distances, and frame
sizes.

Artifacts are non-executable ZIP containers with JSON metadata, raw
little-endian IDs and vectors, and a SHA-256 digest. Loading never unpickles
data: it validates the complete schema, exact dimensions, metric, parameter
ranges, member sizes, IDs, vectors, and digest, then rebuilds the index using
the saved parameter set and random seed. Load time is therefore comparable to
build time.

### Microsoft DiskANN3 / DiskANN

The adapter uses the Rust DiskANN3 rewrite and its official
`diskann-inmem::Provider`; it does not use the legacy `cpp_main` code. It
supports dense float32 squared L2, cosine distance, and negative inner product.
The worker recomputes canonical distances for the approximate candidates so
all results obey the middleware's smaller-is-closer contract.

Build parameters are `R` (the smaller of 32 and `count - 1`), `max_degree`
(ceil(`1.3 * R`)), `L_build` (max(50, `R`)), `L_search` (max(50, `R`)),
`beam_width` (1), `alpha` (1.2), and `max_vectors` (the build row count).
`max_degree` must be at least `R`; callers that need later additions must set
`max_vectors` above the initial count. `delete_search_l` and
`delete_search_k` control the visited-and-top-k graph repair used for in-place
deletion. Queries may override `L_search` and `beam_width`, with
`L_search >= k`. The adapter bounds graph degree at 1,000,000, search lists at
10,000,000, and beam width at 1,000,000 before the worker allocates memory.

Build, search, add, upsert, remove, save, and load are implemented. Each index
handle owns a serialized Rust worker, so concurrent search is deliberately not
advertised even though the underlying provider supports concurrency. External
64-bit IDs remain distinct from DiskANN3's internal 32-bit slots. The provider
uses one frozen navigation point; the worker compensates for it when applying
the public `k` result limit.

The upstream in-memory provider currently describes itself as ephemeral and
does not expose native save/load. The middleware therefore writes a
non-executable, fixed-width artifact containing the exact upstream commit,
dimension, metric, effective parameters, active IDs/vectors, deletion count,
and a checksum. Publication is an atomic rename. Load validates sizes,
overflow, fields, IDs, finite vectors, cosine invariants, and checksum before
rebuilding a replacement index; a failed load leaves the current index intact.

### cuVS / IVF-RaBitQ

The experimental adapter uses the dedicated `cuvs_ivf_rabitq` branch at the
exact commit in `dependencies.lock.yaml`. Because that branch itself follows
RAPIDS `main`, configuration also verifies the exact RAFT and RMM commits listed
as locked build dependencies. It supports dense float32 squared L2 on a
selected CUDA device. Other metrics are not advertised because the pinned
upstream build path currently trains balanced k-means with squared L2
unconditionally.

Build parameters are `n_lists` (the smaller of 1024 and at least one list per
128 input rows), `bits_per_dim` (3, supported range 1 through 9),
`kmeans_n_iters` (20), `max_train_points_per_cluster` (256),
`fast_quantize` (`true`), `streaming_batch_size` (100000), and
`force_streaming` (`false`). `n_lists` cannot exceed the input row count. Query
parameters are `n_probes` (the smaller of 20 and `n_lists`) and `mode`, one of
`lut16`, `lut32`, `quant4` (default), or `quant8`.

The pinned implementation stores source positions as unsigned 32-bit PIDs, so
one index is limited to 4,294,967,295 vectors even though external IDs remain
signed 64-bit values.

Each index handle owns a long-lived worker bound to `IndexSpec.device_id`.
CUDA, RAFT, RMM, and cuVS stay outside the middleware host process, and calls
on one handle are serialized. The worker copies strided host queries into
device memory, maps cuVS row positions back to caller-provided 64-bit IDs, and
pads requests where `k` exceeds the collection with `-1` and positive
infinity. Results are sorted by distance in the worker because the upstream
selection call does not promise sorted output. Upstream does not expose a resident-memory accessor, so
`resident_bytes` is reported as unknown (`0`) rather than estimated.

Save/load uses the native cuVS index plus an `.annmeta` sidecar. The sidecar
pins the upstream identity and stores dimension, metric, IVF/quantization
settings, external IDs, the native file size and checksums. Load validates both
files before replacing a live index; dimension, metric, or upstream revision
mismatches fail as preconditions, while corruption is reported as an I/O
error. The pinned branch requires a native serialize/deserialize pass before a
new index is searchable, and cannot reliably serialize that transposed form a
second time. The worker hides both constraints by retaining a private managed
copy of the canonical native artifact; repeated save/load cycles therefore use
the same validated representation.

### Faiss / IVF family

All variants accept `nlist` (1024) and `nprobe` (16). `IVF_PQ` additionally
accepts `pq_m` (dimension / 8, at least 1) and `nbits` (8). `OPQ_IVF_PQ` also
accepts `opq_m` (defaults to `pq_m`). `nprobe` can be overridden per query.
The adapter uses `IndexIDMap2` so callers retain explicit 64-bit IDs.

Both plugins normalize vectors for cosine distance and translate backend scores
to the public smaller-is-closer distance contract. Persistence uses a native
backend index plus an `.annmeta` sidecar; loading validates dimensions, metric,
algorithm, IDs, deletion state, and record counts.

## Adapter coverage

All algorithm families in the initial repository list now have an adapter.
IVF-RaBitQ remains explicitly experimental because it tracks a dedicated cuVS
development branch rather than a released upstream API.
