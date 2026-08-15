# ann-middleware

`ann-middleware` is a versioned adapter layer for heterogeneous approximate
nearest-neighbor libraries. It keeps lifecycle, IDs, distance semantics and
artifact metadata consistent while preserving backend-specific capabilities and
parameters.

The repository is an early implementation. The working vertical slice currently
contains:

- a C++20 public model and index interface;
- a stable C plugin ABI that does not pass STL objects or C++ exceptions;
- runtime plugin discovery and implementation routing;
- a thread-safe in-process index manager;
- `fvecs`, `bvecs`, and `ivecs` public-dataset readers plus an ANNS benchmark
  command;
- an exact float32 backend used as the correctness oracle;
- contract tests for build, search, IDs, mutation and persistence;
- working adapters for NMSLIB NSW, hnswlib HNSW, Microsoft DiskANN3,
  ZJULearning NSG, FALCONN LSH, PyNNDescent NN-Descent, and the Faiss IVF
  family, plus experimental GPU IVF-RaBitQ through cuVS;
- opt-in external dependency builds with exact upstream commit pins.

## Distance contract

All returned distances use smaller-is-closer semantics:

| Public metric | Value |
|---|---|
| `kL2Squared` | `sum((x-y)^2)` |
| `kCosineDistance` | `1 - cosine(x, y)` |
| `kNegativeInnerProduct` | `-dot(x, y)` |

The MVP supports dense `float32` inputs. Zero vectors are rejected for cosine
distance so backends cannot silently diverge on normalization behavior.

## Build and test

```bash
cmake --preset dev
cmake --build --preset dev -j
ctest --preset dev
./build/dev/ann_quickstart ./build/dev/libann_exact.so
```

## Public dataset benchmark

`ann_benchmark` reads the conventional ANN benchmark formats directly. For
example, after extracting GIST1M:

```bash
./build/hnsw/ann_benchmark \
  --plugin ./build/hnsw/libann_hnswlib.so \
  --implementation hnswlib \
  --algorithm HNSW \
  --base /data/gist/gist_base.fvecs \
  --query /data/gist/gist_query.fvecs \
  --ground-truth /data/gist/gist_groundtruth.ivecs \
  --k 10 \
  --build-param M=32 \
  --build-param ef_construction=200 \
  --query-param ef_search=100 \
  --output gist-hnsw.json
```

The JSON report contains Recall@K, build/search time, QPS, P50/P95/P99 query
latency, and backend-reported resident bytes. Use `--base-limit` and
`--query-limit` for smoke runs. A base prefix is not compatible with the
original full-dataset ground truth, so Recall@K from such a base-limited run is
only diagnostic.

The same GIST files can exercise the GPU adapter without conversion:

```bash
./build/cuvs-rabitq/ann_benchmark \
  --plugin ./build/cuvs-rabitq/adapters/cuvs_rabitq/libann_cuvs_rabitq.so \
  --implementation cuvs_rabitq \
  --algorithm IVF_RABITQ \
  --device cuda --device-id 0 \
  --base /data/gist/gist_base.fvecs \
  --query /data/gist/gist_query.fvecs \
  --ground-truth /data/gist/gist_groundtruth.ivecs \
  --k 10 \
  --build-param n_lists=1024 \
  --build-param bits_per_dim=5 \
  --query-param n_probes=64 \
  --query-param mode=lut32 \
  --output gist-rabitq.json
```

See [docs/datasets.md](docs/datasets.md) for format, memory, metric, and
benchmark details.

External adapters are disabled by default and never download dependencies during
configuration. Enable them only after providing a reviewed local dependency:

```bash
cmake -S . -B build/hnsw \
  -DANN_BUILD_HNSWLIB=ON \
  -DANN_HNSWLIB_ROOT=/opt/hnswlib

cmake -S . -B build/faiss \
  -DANN_BUILD_FAISS=ON \
  -DANN_FAISS_ROOT=/opt/faiss

cmake -S . -B build/nmslib \
  -DANN_BUILD_NMSLIB=ON \
  -DANN_NMSLIB_ROOT=/opt/nmslib

git -C /opt/nsg apply \
  /path/to/ann-middleware/patches/nsg/5ec8fad-memory-safety.patch
cmake -S /opt/nsg -B /opt/nsg/build/ann-release \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  -DCMAKE_CXX_FLAGS=-I/opt/boost/include
cmake --build /opt/nsg/build/ann-release --target efanna2e_s -j
cmake -S . -B build/nsg \
  -DANN_BUILD_NSG=ON \
  -DANN_NSG_ROOT=/opt/nsg \
  -DANN_NSG_BOOST_ROOT=/opt/boost

cmake -S . -B build/falconn \
  -DANN_BUILD_FALCONN=ON \
  -DANN_FALCONN_ROOT=/opt/falconn

cmake -S . -B build/pynndescent \
  -DANN_BUILD_PYNNDESCENT=ON \
  -DANN_PYNNDESCENT_PYTHON_EXECUTABLE=/opt/pynndescent/bin/python

cmake -S . -B build/diskann \
  -DANN_BUILD_DISKANN=ON \
  -DANN_DISKANN_ROOT=/opt/DiskANN \
  -DANN_DISKANN_CARGO_EXECUTABLE=/opt/rust/bin/cargo

cmake -S . -B build/cuvs-rabitq \
  -DANN_BUILD_CUVS_RABITQ=ON \
  -DANN_CUVS_RABITQ_ROOT=/opt/cuvs_rabitq \
  -DANN_CUVS_RABITQ_INSTALL_PREFIX=/opt/cuvs_rabitq/cpp/build/install \
  -DCMAKE_CUDA_ARCHITECTURES=120
```

The current Faiss pin requires CMake 3.24 or newer to build Faiss itself.
`ANN_FAISS_ROOT` must point to an installed Faiss prefix containing its CMake
package configuration.

`ANN_NMSLIB_ROOT` may point either to an installed NMSLIB prefix or to a
checkout whose library has been built under `similarity_search/release`.

`ANN_NSG_ROOT` must use the exact commit in `dependencies.lock.yaml`, have the
version-specific patch applied, and contain a position-independent
`libefanna2e_s`. NSG also requires Boost headers and an AVX2-capable x86 CPU,
as required by upstream.

FALCONN is header-only. `ANN_FALCONN_ROOT` must point to the exact checkout in
`dependencies.lock.yaml`, including its vendored Eigen and simple-serializer
headers.

The PyNNDescent interpreter must contain exactly `pynndescent==0.5.13` and its
NumPy, SciPy, scikit-learn, Numba, llvmlite, and joblib dependencies. The
adapter starts a long-lived isolated Python process; Python and Numba are never
loaded into the C++ host process.

`ANN_DISKANN_ROOT` must point to the exact Rust DiskANN3 commit in
`dependencies.lock.yaml`; the former C++ implementation from `cpp_main` is not
used. The checkout requires the Rust toolchain declared by its
`rust-toolchain.toml` (currently 1.95). CMake builds the isolated worker with
the committed Cargo lock file and never fetches or updates the DiskANN checkout.

`ANN_CUVS_RABITQ_ROOT` must point to the exact experimental commit in
`dependencies.lock.yaml`, and `ANN_CUVS_RABITQ_INSTALL_PREFIX` must contain its
installed cuVS CMake package. By default the adapter derives the associated
cuVS build tree from the parent of that `install` directory; set
`ANN_CUVS_RABITQ_BUILD_DIR` explicitly for a different layout. The current
branch follows RAPIDS `main`, so the RAFT and RMM build-tree commits are also
checked against `build_dependencies` in the lock file. It requires CUDA 13,
CMake 4.0 or newer, and a C++20-capable CUDA host compiler; use the architecture
appropriate for the target GPU (`120` for RTX 5090). The adapter and its
real-GPU contract test are opt-in, so normal CPU builds do not configure CUDA
or load cuVS.

## Design boundaries

- `algorithm` identifies the index design, such as `HNSW` or `IVF_PQ`.
- `implementation` identifies the provider, such as `hnswlib` or `faiss`.
- Unsupported operations return `kUnsupported`; adapters do not silently emulate
  native filtering, updates or persistence.
- Algorithm-specific settings remain namespaced string parameters. A future
  tuning service will map quality profiles to those settings.
- Python, Rust and CUDA backends run in isolated workers but implement the
  same logical protocol.

See [docs/architecture.md](docs/architecture.md) for the implementation roadmap.
The current provider/algorithm mapping and parameter names are documented in
[docs/backends.md](docs/backends.md).
