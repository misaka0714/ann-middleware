# ANN Middleware

一个面向异构近似最近邻搜索（Approximate Nearest Neighbor Search，ANNS）
库的统一 C++20 中间层。项目用一致的索引生命周期、距离语义、64 位外部 ID、
持久化约束和插件 ABI，统一管理 NSW、HNSW、DiskANN、NN-Descent、NSG、
Faiss IVF 系列、GPU IVF-RaBitQ 与 LSH。

项目主页：<https://github.com/misaka0714/ann-middleware>

> 当前状态：MVP 已完成。最初规划的 10 类 ANNS 算法均已有可构建适配器，
> 公共数据集读取、统一 benchmark、合同测试和索引持久化已经落地。
> IVF-RaBitQ 基于实验性 cuVS 分支，因此单独标记为 experimental。

## 为什么需要这个项目

不同 ANNS 库在接口和运行时上差异很大：

- 参数命名不同，例如 `M`、`ef_search`、`nprobe`、`L_search`；
- 返回值可能是平方 L2、相似度、内积或余弦距离；
- 有的库使用 32 位内部节点 ID，有的接受 64 位标签；
- 有的库可动态增删，有的只能构建静态索引；
- Python、Rust、CUDA 运行时不适合全部链接进同一个宿主进程；
- 原生索引文件通常缺少版本、维度、ID 映射和完整性校验。

ANN Middleware 不试图抹平所有差异。它提供统一的公共合同，同时通过能力查询
和后端参数保留各算法的真实特性；不支持的操作会明确返回 `kUnsupported`，不会
偷偷使用另一种算法模拟。

## 架构概览

```text
应用 / benchmark
       |
       v
IndexManager + PluginRegistry + 公共数据模型
       |
       +------------------- 稳定 C ABI -------------------+
       |                                                  |
       v                                                  v
进程内 C++ 插件                                  隔离 worker 插件
Exact / HNSW / NSW / NSG                         PyNNDescent (Python)
Faiss IVF / FALCONN                              DiskANN3 (Rust)
                                                  IVF-RaBitQ (CUDA)
```

核心设计：

- `algorithm` 表示算法设计，如 `HNSW`、`IVF_PQ`；
- `implementation` 表示实现提供方，如 `hnswlib`、`faiss`；
- 插件 ABI 不跨动态库边界传递 STL 对象或 C++ 异常；
- Python、Rust、CUDA 后端通过带边界检查的二进制协议运行在独立 worker；
- 每个索引保持调用方提供的非负、唯一 `int64_t` 外部 ID；
- 持久化文件绑定算法、维度、距离类型、上游版本与 ID 映射，并进行完整性校验。

更详细的设计见 [架构说明](docs/architecture.md) 和
[worker 协议](docs/worker-protocol.md)。

## 算法与完成度

| 原始需求 | 公共 `algorithm` | `implementation` | 运行时 | 距离类型 | 动态变更 | 状态 |
|---|---|---|---|---|---|---|
| [NSW](https://github.com/nmslib/nmslib) | `NSW` | `nmslib` | 进程内 C++ | L2 / Cosine / IP | 静态 | 已实现 |
| [HNSW](https://github.com/nmslib/hnswlib) | `HNSW` | `hnswlib` | 进程内 C++ | L2 / Cosine / IP | 增删改 | 已实现 |
| [DiskANN](https://github.com/microsoft/DiskANN) | `DISKANN` | `diskann3` | 隔离 Rust worker | L2 / Cosine / IP | 增删改 | 已实现 |
| [NN-Descent](https://github.com/lmcinnes/pynndescent) | `NN_DESCENT` | `pynndescent` | 隔离 Python worker | L2 / Cosine | 静态 | 已实现 |
| [NSG](https://github.com/ZJULearning/nsg) | `NSG` | `nsg` | 进程内 C++ | L2 / Cosine | 静态 | 已实现 |
| [IVF-Flat](https://github.com/facebookresearch/faiss) | `IVF_FLAT` | `faiss` | 进程内 C++ | L2 / Cosine / IP | 增删改 | 已实现 |
| [IVF-PQ](https://github.com/facebookresearch/faiss) | `IVF_PQ` | `faiss` | 进程内 C++ | L2 / Cosine / IP | 增删改 | 已实现 |
| [IVF-RaBitQ](https://github.com/VectorDB-NTU/cuvs_rabitq) | `IVF_RABITQ` | `cuvs_rabitq` | 隔离 CUDA worker | L2 | 静态 | 已实现，实验性 |
| [OPQ + IVF-PQ](https://github.com/facebookresearch/faiss) | `OPQ_IVF_PQ` | `faiss` | 进程内 C++ | L2 / Cosine / IP | 增删改 | 已实现 |
| [LSH](https://github.com/FALCONN-LIB/FALCONN) | `LSH` | `falconn` | 进程内 C++ | L2 / Cosine / IP | 静态 | 已实现 |

另外提供 `EXACT_FLAT` / `exact`，用于小规模精确搜索、功能演示和正确性基准。

所有表中后端均支持：

- `build` 和 `search`；
- 显式 64 位外部 ID；
- `save` 和 `load`；
- float32 稠密向量；
- 对应后端的合同测试。

“动态变更”只表示中间层已暴露并验证 `add`、`upsert`、`remove`；静态算法不会
伪装成动态索引。完整参数、默认值和后端限制见
[后端矩阵](docs/backends.md)。

### 当前完成度

| 模块 | 完成情况 |
|---|---|
| 公共 C++ 数据模型与索引接口 | 已完成 |
| 稳定 C 插件 ABI 与运行时加载 | 已完成 |
| 索引注册、命名和生命周期管理 | 已完成 |
| 10 类目标算法适配 | 10/10 |
| 精确结果 oracle | 已完成 |
| `fvecs` / `bvecs` / `ivecs` 读取 | 已完成 |
| Recall、QPS、P50/P95/P99 benchmark | 已完成 |
| 索引保存、加载和损坏检测 | 已完成 |
| Python / Rust / CUDA 进程隔离 | 已完成 |
| 原生过滤、范围检索、稀疏向量 | 尚未实现 |
| 自动依赖下载和统一二进制发行包 | 尚未实现 |
| 分布式索引、自动调参服务 | 规划中 |

## 距离合同

公共 API 始终使用“值越小越接近”的语义：

| 公共距离 | 定义 |
|---|---|
| `kL2Squared` | `sum((x - y)^2)` |
| `kCosineDistance` | `1 - cosine(x, y)` |
| `kNegativeInnerProduct` | `-dot(x, y)` |

对于 Cosine，适配器会在需要时进行一致的归一化；零向量会被拒绝，避免各后端
产生不一致结果。命令行中对应 `--metric l2|cosine|ip`。

## 环境要求

构建核心和 exact 插件需要：

- Linux；
- 支持 C++20 的编译器；
- CMake 3.20 或更高版本；
- POSIX Threads 和动态库支持。

外部算法默认全部关闭，CMake 配置阶段不会自行下载它们。需要先根据
[dependencies.lock.yaml](dependencies.lock.yaml) 准备经过审查的本地依赖，再
打开相应构建开关。这使依赖版本和构建行为保持可复现。

## 快速开始

### 1. 获取源码

```bash
git clone https://github.com/misaka0714/ann-middleware.git
cd ann-middleware
```

### 2. 构建核心、exact 插件和测试

```bash
cmake --preset dev
cmake --build --preset dev -j
ctest --preset dev
```

### 3. 运行最小示例

```bash
./build/dev/ann_quickstart ./build/dev/libann_exact.so
```

预期输出类似：

```text
id=20 distance=0.02
id=10 distance=2.02
```

示例源码见 [examples/quickstart.cpp](examples/quickstart.cpp)。它演示了以下统一
流程：加载插件、创建命名索引、构建、查询并读取外部 ID。

```cpp
auto registry = std::make_shared<ann::PluginRegistry>();
registry->load_plugin("./libann_exact.so");

ann::IndexSpec spec;
spec.algorithm = "EXACT_FLAT";
spec.implementation = "exact";
spec.dimension = 2;
spec.metric = ann::Metric::kL2Squared;

ann::IndexManager manager(registry);
manager.create("demo", spec);

std::vector<float> vectors{0, 0, 1, 1, 4, 4};
std::vector<std::int64_t> ids{10, 20, 30};
manager.build("demo", {vectors.data(), 3, 2, 0}, ids);

std::vector<float> query{0.9F, 1.1F};
ann::SearchResult result;
manager.search("demo", {query.data(), 1, 2, 0}, 2, {}, &result);
```

生产代码应检查每个调用返回的 `ann::Status`；完整示例已经包含错误处理。

## 构建外部后端

通用形式如下：

```bash
cmake -S . -B build/<backend> \
  -DANN_BUILD_<BACKEND>=ON \
  -D<DEPENDENCY_LOCATION>=/path/to/local/dependency
cmake --build build/<backend> -j
ctest --test-dir build/<backend> --output-on-failure
```

主要开关和路径参数：

| 后端 | 开关 | 依赖路径参数 |
|---|---|---|
| hnswlib | `ANN_BUILD_HNSWLIB` | `ANN_HNSWLIB_ROOT` |
| Faiss | `ANN_BUILD_FAISS` | `ANN_FAISS_ROOT`，指向安装前缀 |
| NMSLIB | `ANN_BUILD_NMSLIB` | `ANN_NMSLIB_ROOT` |
| NSG | `ANN_BUILD_NSG` | `ANN_NSG_ROOT`、`ANN_NSG_BOOST_ROOT` |
| FALCONN | `ANN_BUILD_FALCONN` | `ANN_FALCONN_ROOT` |
| PyNNDescent | `ANN_BUILD_PYNNDESCENT` | `ANN_PYNNDESCENT_PYTHON_EXECUTABLE` |
| DiskANN3 | `ANN_BUILD_DISKANN` | `ANN_DISKANN_ROOT`、`ANN_DISKANN_CARGO_EXECUTABLE` |
| cuVS RaBitQ | `ANN_BUILD_CUVS_RABITQ` | `ANN_CUVS_RABITQ_ROOT`、安装前缀和构建目录 |

### hnswlib 示例

```bash
cmake -S . -B build/hnsw \
  -DANN_BUILD_HNSWLIB=ON \
  -DANN_HNSWLIB_ROOT=/opt/hnswlib
cmake --build build/hnsw -j
ctest --test-dir build/hnsw --output-on-failure
```

插件位于：

```text
build/hnsw/adapters/hnswlib/libann_hnswlib.so
```

### Faiss IVF 系列示例

```bash
cmake -S . -B build/faiss \
  -DANN_BUILD_FAISS=ON \
  -DANN_FAISS_ROOT=/opt/faiss
cmake --build build/faiss -j
ctest --test-dir build/faiss --output-on-failure
```

一个 Faiss 插件同时提供 `IVF_FLAT`、`IVF_PQ` 和 `OPQ_IVF_PQ`。

### PyNNDescent 示例

先准备独立 Python 环境：

```bash
python3 -m venv /opt/pynndescent
/opt/pynndescent/bin/pip install -r requirements-pynndescent.txt

cmake -S . -B build/pynndescent \
  -DANN_BUILD_PYNNDESCENT=ON \
  -DANN_PYNNDESCENT_PYTHON_EXECUTABLE=/opt/pynndescent/bin/python
cmake --build build/pynndescent -j
```

Python 和 Numba 只存在于 worker，不会加载到 C++ 宿主进程。

### GPU IVF-RaBitQ 示例

该后端使用实验性 [cuVS RaBitQ 分支](https://github.com/VectorDB-NTU/cuvs_rabitq)，
需要 CUDA 13、CMake 4.0 及 C++20 CUDA host compiler。RTX 5090 对应
`CMAKE_CUDA_ARCHITECTURES=120`。

```bash
cmake -S . -B build/cuvs-rabitq \
  -DANN_BUILD_CUVS_RABITQ=ON \
  -DANN_CUVS_RABITQ_ROOT=/opt/cuvs_rabitq \
  -DANN_CUVS_RABITQ_INSTALL_PREFIX=/opt/cuvs_rabitq/cpp/build/install \
  -DANN_CUVS_RABITQ_BUILD_DIR=/opt/cuvs_rabitq/cpp/build \
  -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build/cuvs-rabitq -j
```

该适配器会检查 cuVS、RAFT 和 RMM 的确切提交。四种查询模式为 `lut16`、
`lut32`、`quant4`、`quant8`。

NSG 还需要应用仓库中的内存安全补丁；各后端的精确依赖要求、默认参数和特殊
限制统一记录在 [docs/backends.md](docs/backends.md)。

## 公共数据集 benchmark

`ann_benchmark` 可直接读取常见 ANNS 文件：

- `fvecs`：float32 向量；
- `bvecs`：uint8 向量，读取后转换为 float32；
- `ivecs`：ground truth 邻居 ID。

报告包含 Recall@K、构建时间、搜索时间、QPS、P50/P95/P99 延迟、向量数量和
后端可提供的内存统计。

### HNSW + GIST1M

```bash
./build/hnsw/ann_benchmark \
  --plugin ./build/hnsw/adapters/hnswlib/libann_hnswlib.so \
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

### GPU IVF-RaBitQ + GIST1M

```bash
./build/cuvs-rabitq/ann_benchmark \
  --plugin ./build/cuvs-rabitq/adapters/cuvs_rabitq/libann_cuvs_rabitq.so \
  --implementation cuvs_rabitq \
  --algorithm IVF_RABITQ \
  --device cuda --device-id 0 \
  --base /data/gist/gist_base.fvecs \
  --query /data/gist/gist_query.fvecs \
  --ground-truth /data/gist/gist_groundtruth.ivecs \
  --k 10 --warmup 10 \
  --build-param n_lists=1024 \
  --build-param bits_per_dim=5 \
  --query-param n_probes=64 \
  --query-param mode=lut32 \
  --output gist-rabitq.json
```

本项目在 NVIDIA RTX 5090、CUDA 13 上完成过一次完整 GIST1M 验证：

| 数据规模 | 参数 | Recall@10 | 构建 | 搜索 1000 queries | QPS |
|---|---|---:|---:|---:|---:|
| 1,000,000 × 960 | 1024 lists、5 bits、64 probes、LUT32 | 0.9181 | 12.94 s | 13.22 s | 75.67 |

这些数字用于证明完整流程与检索质量，不应直接视为跨机器性能排名。数据冷读取
不计入构建和搜索时间。使用 `--base-limit` 与 `--query-limit` 可做冒烟测试，
但截断 base 后原始完整 ground truth 不再匹配，因此此时 Recall 只具有诊断意义。

详细格式、内存占用和统计口径见 [数据集文档](docs/datasets.md)。

## 持久化与安全边界

- 原生索引通常与 `.annmeta` sidecar 配合保存；
- sidecar 记录维度、距离、算法、参数、外部 ID 和上游版本；
- 加载前验证文件大小、字段范围、ID 唯一性和校验和；
- 损坏文件、维度不符或上游提交不一致不会替换现有索引；
- PyNNDescent 使用非可执行 ZIP 数据容器，加载时不会反序列化 pickle；
- worker 帧长和所有关键乘法在分配前进行溢出检查；
- CUDA worker 将第三方普通输出重定向到 stderr，避免破坏二进制协议。

## 项目目录

```text
include/ann/        公共 C++ API、类型和插件 ABI
src/                核心实现
adapters/           每个后端的适配器、插件与 worker
tests/              核心及后端合同测试
tools/              ann_benchmark
examples/           最小使用示例
docs/               架构、后端、数据集与 worker 文档
patches/            经版本绑定的上游兼容/安全补丁
dependencies.lock.yaml  上游仓库和精确版本锁
```

## 已知限制与后续计划

- 当前公共向量类型仅为稠密 float32；
- 尚无公共过滤表达式、range search 或稀疏向量接口；
- 公共数据集加载器当前会将完整矩阵加载进内存，尚未提供 mmap/流式公共 API；
- 多 GPU 分片、分布式路由、后台 compaction 和索引 catalog 尚未实现；
- 自动依赖下载有意暂缓，当前优先保证版本可审查和构建可复现；
- IVF-RaBitQ 跟踪专用开发分支，在上游 API 稳定前继续标记为 experimental；
- benchmark 默认逐条查询以统计延迟分布，不等同于最大吞吐量批处理测试。

后续重点是统一过滤与范围检索、内存映射数据加载、质量/延迟参数配置文件、CI
覆盖矩阵，以及可部署的版本化索引目录和原子激活流程。

## 贡献与许可

提交修改前建议至少运行：

```bash
cmake --preset dev
cmake --build --preset dev -j
ctest --preset dev
```

涉及外部后端时，还应运行对应 `*_plugin_contract` 测试。新增能力只有在合同测试
通过后才应加入 capabilities。

项目使用 [MIT License](LICENSE)。各第三方算法库仍遵循各自许可证；本
仓库不会重新许可其源代码或二进制文件。
