# Public datasets and benchmarking

## Supported files

`ann::LoadVectorDataset` supports the fixed-dimension, little-endian formats
used by common ANN benchmark distributions:

| Extension | Row encoding | Returned representation |
|---|---|---|
| `.fvecs` | `int32 dimension`, then `dimension` float32 values | float32 |
| `.bvecs` | `int32 dimension`, then `dimension` uint8 values | float32 |
| `.ivecs` | `int32 neighbor_count`, then that many int32 IDs | int64 IDs |

Auto detection uses the filename extension. `--base-format` and
`--query-format` can override it when a dataset uses a different suffix.
Every loaded row must have the same positive dimension, the file size must be
an exact multiple of the encoded row size, and all allocation arithmetic is
checked before reading.

The current loader materializes one contiguous float32 matrix because that is
the common input contract of all adapters. Consequently, GIST1M base vectors
need approximately 3.84 GB for `1,000,000 * 960 * sizeof(float)`, in addition
to the selected backend's index memory. Loading bvecs expands every byte value
to float32 and therefore uses roughly four times the encoded vector payload.

## Command

```text
ann_benchmark --plugin FILE --implementation NAME --algorithm NAME \
  --base FILE --query FILE --ground-truth FILE [options]
```

Run `ann_benchmark --help` for all options. Build and query parameters are
repeatable `KEY=VALUE` pairs and are passed unchanged to the selected adapter.
The accepted parameter names and defaults are listed in
[backends.md](backends.md).

Base rows receive IDs `0..N-1`, matching the ID space used by standard GIST and
SIFT ivecs ground truth. Recall@K is the set intersection between the first K
returned IDs and first K ground-truth IDs, divided by `query_count * K`.
Negative padding IDs never count as matches.

QPS is measured over sequential, one-query search calls. The same calls supply
the per-query P50/P95/P99 latency distribution. `--warmup N` runs up to N
queries before the timed loop. Dataset loading and warmup are excluded from
build and search time.

The vector metric is not inferred from a dataset. It defaults to squared L2;
use `--metric cosine` or `--metric ip` only when the ground truth was generated
for that metric. Public distance values remain smaller-is-closer as documented
in the project README.

## Limits

- Compressed archives must be extracted before use.
- Downloading datasets and verifying publisher checksums are not yet automated.
- The loader is intentionally eager; streaming/memory-mapped backend builds are
  not yet part of the common adapter API.
- `--base-limit` keeps only a prefix. Ground truth generated over the complete
  base set may reference omitted rows, so recall from a base-limited run is not
  a valid quality score.
