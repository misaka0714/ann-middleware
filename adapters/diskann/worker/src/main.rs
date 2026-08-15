use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::num::NonZeroU32;
use std::panic::{self, AssertUnwindSafe};
use std::path::{Path, PathBuf};

use diskann::graph::{
    DiskANNIndex, InplaceDeleteMethod,
    config::{Builder, MaxDegree},
    search::Knn,
};
use diskann_inmem::{Context, Provider, Strategy, layers};
use diskann_vector::distance::Metric;

const REQUEST_MAGIC: &[u8; 8] = b"ANNWRQ01";
const RESPONSE_MAGIC: &[u8; 8] = b"ANNWRS01";
const ARTIFACT_MAGIC: &[u8; 8] = b"ANNDAN03";
const UPSTREAM_COMMIT: &str = "2bb3a533e41e409c23694502b8d7198e58d088ed";
const IDENTITY: &str = "diskann3/0.55.0@2bb3a533e41e409c23694502b8d7198e58d088ed";
const PROTOCOL_VERSION: u32 = 1;
const ARTIFACT_VERSION: u32 = 1;
const HELLO: u32 = 1;
const BUILD: u32 = 2;
const SEARCH: u32 = 3;
const SAVE: u32 = 4;
const LOAD: u32 = 5;
const ADD: u32 = 6;
const UPSERT: u32 = 7;
const REMOVE: u32 = 8;
const OK: u32 = 0;
const INVALID_ARGUMENT: u32 = 1;
const NOT_FOUND: u32 = 2;
const ALREADY_EXISTS: u32 = 3;
const FAILED_PRECONDITION: u32 = 5;
const RESOURCE_EXHAUSTED: u32 = 6;
const IO_ERROR: u32 = 7;
const BACKEND_ERROR: u32 = 8;
const INTERNAL: u32 = 9;
const MAX_METADATA_BYTES: u64 = 1 << 20;
const MAX_FRAME_BYTES: u64 = 1 << 40;
const MAX_ARTIFACT_BYTES: u64 = 1 << 40;
const MAX_GRAPH_DEGREE: u32 = 1_000_000;
const MAX_SEARCH_LIST: u32 = 10_000_000;
const MAX_BEAM_WIDTH: u32 = 1_000_000;
const ARTIFACT_PREFIX_BYTES: usize = 120;
const ARTIFACT_HEADER_BYTES: usize = ARTIFACT_PREFIX_BYTES + 8;

type Index = DiskANNIndex<Provider<layers::Full<f32>, i64>>;
type WorkerResult<T> = Result<T, WorkerError>;

#[derive(Debug)]
struct WorkerError {
    status: u32,
    message: String,
}

impl WorkerError {
    fn new(status: u32, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
        }
    }

    fn invalid(message: impl Into<String>) -> Self {
        Self::new(INVALID_ARGUMENT, message)
    }

    fn io(message: impl Into<String>) -> Self {
        Self::new(IO_ERROR, message)
    }

    fn backend(message: impl Into<String>) -> Self {
        Self::new(BACKEND_ERROR, message)
    }
}

#[derive(Debug, Clone, Copy)]
struct BuildConfig {
    r: u32,
    max_degree: u32,
    l_build: u32,
    l_search: u32,
    beam_width: u32,
    delete_search_l: u32,
    delete_search_k: u32,
    max_vectors: u64,
    alpha: f64,
}

struct State {
    index: Index,
    config: BuildConfig,
    records: BTreeMap<i64, Vec<f32>>,
    deleted_count: u64,
}

struct Worker {
    dimension: Option<usize>,
    metric_code: Option<u32>,
    metric: Option<Metric>,
    state: Option<State>,
    runtime: tokio::runtime::Runtime,
}

struct Cursor<'a> {
    data: &'a [u8],
    offset: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, offset: 0 }
    }

    fn take(&mut self, size: usize) -> WorkerResult<&'a [u8]> {
        let end = self
            .offset
            .checked_add(size)
            .ok_or_else(|| WorkerError::invalid("binary field offset overflow"))?;
        if end > self.data.len() {
            return Err(WorkerError::invalid("truncated binary metadata"));
        }
        let result = &self.data[self.offset..end];
        self.offset = end;
        Ok(result)
    }

    fn u32(&mut self) -> WorkerResult<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> WorkerResult<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn i64(&mut self) -> WorkerResult<i64> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn f32(&mut self) -> WorkerResult<f32> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn f64(&mut self) -> WorkerResult<f64> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn finish(&self) -> WorkerResult<()> {
        if self.offset == self.data.len() {
            Ok(())
        } else {
            Err(WorkerError::invalid("trailing binary metadata"))
        }
    }
}

fn push_u32(output: &mut Vec<u8>, value: u32) {
    output.extend_from_slice(&value.to_le_bytes());
}

fn push_u64(output: &mut Vec<u8>, value: u64) {
    output.extend_from_slice(&value.to_le_bytes());
}

fn push_i64(output: &mut Vec<u8>, value: i64) {
    output.extend_from_slice(&value.to_le_bytes());
}

fn push_f32(output: &mut Vec<u8>, value: f32) {
    output.extend_from_slice(&value.to_le_bytes());
}

fn push_f64(output: &mut Vec<u8>, value: f64) {
    output.extend_from_slice(&value.to_le_bytes());
}

fn read_exact_or_eof<R: Read>(source: &mut R, output: &mut [u8]) -> io::Result<bool> {
    let mut offset = 0;
    while offset < output.len() {
        match source.read(&mut output[offset..])? {
            0 if offset == 0 => return Ok(false),
            0 => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "truncated frame",
                ));
            }
            read => offset += read,
        }
    }
    Ok(true)
}

fn write_response<W: Write>(
    target: &mut W,
    command: u32,
    status: u32,
    metadata: &[u8],
    data: &[u8],
) -> io::Result<()> {
    target.write_all(RESPONSE_MAGIC)?;
    target.write_all(&PROTOCOL_VERSION.to_le_bytes())?;
    target.write_all(&command.to_le_bytes())?;
    target.write_all(&status.to_le_bytes())?;
    target.write_all(&(metadata.len() as u64).to_le_bytes())?;
    target.write_all(&(data.len() as u64).to_le_bytes())?;
    target.write_all(metadata)?;
    target.write_all(data)?;
    target.flush()
}

fn checked_payload_size(rows: usize, dimension: usize) -> WorkerResult<usize> {
    let id_bytes = rows
        .checked_mul(8)
        .ok_or_else(|| WorkerError::invalid("id payload size overflow"))?;
    let vector_bytes = rows
        .checked_mul(dimension)
        .and_then(|x| x.checked_mul(4))
        .ok_or_else(|| WorkerError::invalid("vector payload size overflow"))?;
    id_bytes
        .checked_add(vector_bytes)
        .filter(|&x| (x as u64) <= MAX_FRAME_BYTES)
        .ok_or_else(|| WorkerError::new(RESOURCE_EXHAUSTED, "payload exceeds worker limit"))
}

fn parse_batch(rows: usize, dimension: usize, data: &[u8]) -> WorkerResult<Vec<(i64, Vec<f32>)>> {
    if data.len() != checked_payload_size(rows, dimension)? {
        return Err(WorkerError::invalid("invalid vector payload size"));
    }
    let mut ids = Cursor::new(&data[..rows * 8]);
    let mut vectors = Cursor::new(&data[rows * 8..]);
    let mut seen = BTreeSet::new();
    let mut result = Vec::with_capacity(rows);
    for _ in 0..rows {
        let id = ids.i64()?;
        if id < 0 || !seen.insert(id) {
            return Err(WorkerError::invalid("ids must be unique and non-negative"));
        }
        result.push((id, Vec::with_capacity(dimension)));
    }
    for (_, vector) in &mut result {
        for _ in 0..dimension {
            let value = vectors.f32()?;
            if !value.is_finite() {
                return Err(WorkerError::invalid("vectors contain NaN or Inf"));
            }
            vector.push(value);
        }
    }
    ids.finish()?;
    vectors.finish()?;
    Ok(result)
}

fn validate_config(config: BuildConfig, count: usize) -> WorkerResult<()> {
    if config.r == 0
        || config.max_degree < config.r
        || config.l_build == 0
        || config.l_search == 0
        || config.beam_width == 0
        || config.delete_search_k == 0
        || config.delete_search_l < config.delete_search_k
        || config.max_vectors < count as u64
        || config.max_vectors > u32::MAX as u64
        || config.r > MAX_GRAPH_DEGREE
        || config.max_degree > MAX_GRAPH_DEGREE
        || config.l_build > MAX_SEARCH_LIST
        || config.l_search > MAX_SEARCH_LIST
        || config.delete_search_l > MAX_SEARCH_LIST
        || config.delete_search_k > MAX_SEARCH_LIST
        || config.beam_width > MAX_BEAM_WIDTH
        || !config.alpha.is_finite()
        || !(1.0..=2.0).contains(&config.alpha)
    {
        return Err(WorkerError::invalid("invalid DiskANN3 build parameters"));
    }
    Ok(())
}

fn validate_cosine(metric: Metric, records: &BTreeMap<i64, Vec<f32>>) -> WorkerResult<()> {
    if metric == Metric::Cosine
        && records.values().any(|vector| {
            vector
                .iter()
                .map(|x| (*x as f64) * (*x as f64))
                .sum::<f64>()
                == 0.0
        })
    {
        return Err(WorkerError::invalid(
            "zero vectors are not allowed for cosine distance",
        ));
    }
    Ok(())
}

fn medoid(records: &BTreeMap<i64, Vec<f32>>, dimension: usize) -> WorkerResult<Vec<f32>> {
    if records.is_empty() {
        return Ok(vec![0.0; dimension]);
    }
    let mut centroid = vec![0.0f64; dimension];
    for vector in records.values() {
        for (sum, value) in centroid.iter_mut().zip(vector) {
            *sum += *value as f64;
        }
    }
    for value in &mut centroid {
        *value /= records.len() as f64;
    }
    records
        .values()
        .min_by(|left, right| {
            let score = |vector: &&Vec<f32>| {
                vector
                    .iter()
                    .zip(&centroid)
                    .map(|(x, c)| {
                        let delta = *x as f64 - *c;
                        delta * delta
                    })
                    .sum::<f64>()
            };
            score(left).total_cmp(&score(right))
        })
        .cloned()
        .ok_or_else(|| WorkerError::invalid("cannot choose a DiskANN3 start point"))
}

fn construct_index(
    runtime: &tokio::runtime::Runtime,
    dimension: usize,
    metric: Metric,
    config: BuildConfig,
    records: &BTreeMap<i64, Vec<f32>>,
) -> WorkerResult<Index> {
    validate_config(config, records.len())?;
    validate_cosine(metric, records)?;
    let start_point = medoid(records, dimension)?;
    let mut provider_config = diskann_inmem::provider::Config::new(
        config.max_vectors as usize,
        config.max_degree as usize,
    );
    provider_config.set_freelist_recycle_capacity(NonZeroU32::new(
        config.max_vectors.min(u32::MAX as u64) as u32,
    ));
    let provider = Provider::new(
        layers::Full::<f32>::new(dimension, metric),
        provider_config,
        std::iter::once(start_point.as_slice()),
    )
    .map_err(|error| WorkerError::backend(format!("failed to create provider: {error}")))?;

    let mut builder = Builder::new(
        config.r as usize,
        MaxDegree::new(config.max_degree as usize),
        config.l_build as usize,
        metric.into(),
    );
    builder.alpha(config.alpha as f32);
    let graph_config = builder
        .build()
        .map_err(|error| WorkerError::invalid(format!("invalid graph config: {error}")))?;
    let index = DiskANNIndex::new(graph_config, provider, None);
    for (id, vector) in records {
        runtime
            .block_on(index.insert(&Strategy, &Context, id, vector.as_slice()))
            .map_err(|error| WorkerError::backend(format!("DiskANN3 insertion failed: {error}")))?;
    }
    Ok(index)
}

fn canonical_distance(metric: Metric, query: &[f32], vector: &[f32]) -> f32 {
    let mut squared = 0.0f64;
    let mut dot = 0.0f64;
    let mut query_norm = 0.0f64;
    let mut vector_norm = 0.0f64;
    for (left, right) in query.iter().zip(vector) {
        let left = *left as f64;
        let right = *right as f64;
        let delta = left - right;
        squared += delta * delta;
        dot += left * right;
        query_norm += left * left;
        vector_norm += right * right;
    }
    match metric {
        Metric::L2 => squared as f32,
        Metric::InnerProduct => (-dot) as f32,
        Metric::Cosine | Metric::CosineNormalized => {
            (1.0 - dot / (query_norm * vector_norm).sqrt()) as f32
        }
    }
}

fn stats_bytes(state: &State, dimension: usize) -> Vec<u8> {
    let active = state.records.len() as u64;
    let record_bytes = active.saturating_mul(8 + dimension as u64 * 4);
    let provider_bytes = state
        .config
        .max_vectors
        .saturating_mul(dimension as u64 * 4 + state.config.max_degree as u64 * 4 + 16);
    let mut output = Vec::with_capacity(24);
    push_u64(&mut output, active);
    push_u64(&mut output, state.deleted_count);
    push_u64(&mut output, record_bytes.saturating_add(provider_bytes));
    output
}

fn delete_from_index(
    runtime: &tokio::runtime::Runtime,
    state: &State,
    id: &i64,
) -> WorkerResult<()> {
    runtime
        .block_on(state.index.inplace_delete(
            Strategy,
            &Context,
            id,
            state.config.r as usize,
            InplaceDeleteMethod::VisitedAndTopK {
                k_value: state.config.delete_search_k as usize,
                l_value: state.config.delete_search_l as usize,
            },
        ))
        .map_err(|error| WorkerError::backend(format!("DiskANN3 deletion failed: {error}")))
}

impl Worker {
    fn new() -> WorkerResult<Self> {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .map_err(|error| {
                WorkerError::new(INTERNAL, format!("runtime creation failed: {error}"))
            })?;
        Ok(Self {
            dimension: None,
            metric_code: None,
            metric: None,
            state: None,
            runtime,
        })
    }

    fn ready(&self) -> WorkerResult<(usize, Metric)> {
        match (self.dimension, self.metric) {
            (Some(dimension), Some(metric)) => Ok((dimension, metric)),
            _ => Err(WorkerError::new(
                FAILED_PRECONDITION,
                "worker has not completed the hello handshake",
            )),
        }
    }

    fn state(&self) -> WorkerResult<&State> {
        self.state
            .as_ref()
            .ok_or_else(|| WorkerError::new(FAILED_PRECONDITION, "index has not been built"))
    }

    fn hello(&mut self, metadata: &[u8], data: &[u8]) -> WorkerResult<(Vec<u8>, Vec<u8>)> {
        if !data.is_empty() {
            return Err(WorkerError::invalid("hello request has trailing data"));
        }
        let mut input = Cursor::new(metadata);
        let dimension = input.u32()?;
        let metric_code = input.u32()?;
        input.finish()?;
        let metric = match metric_code {
            0 => Metric::L2,
            1 => Metric::Cosine,
            2 => Metric::InnerProduct,
            _ => return Err(WorkerError::invalid("unsupported metric code")),
        };
        if dimension == 0 {
            return Err(WorkerError::invalid("dimension must be positive"));
        }
        self.dimension = Some(dimension as usize);
        self.metric_code = Some(metric_code);
        self.metric = Some(metric);
        self.state = None;
        Ok((IDENTITY.as_bytes().to_vec(), Vec::new()))
    }

    fn build(&mut self, metadata: &[u8], data: &[u8]) -> WorkerResult<(Vec<u8>, Vec<u8>)> {
        let (dimension, metric) = self.ready()?;
        let mut input = Cursor::new(metadata);
        let rows = usize::try_from(input.u64()?)
            .map_err(|_| WorkerError::invalid("row count exceeds usize"))?;
        let config = BuildConfig {
            r: input.u32()?,
            max_degree: input.u32()?,
            l_build: input.u32()?,
            l_search: input.u32()?,
            beam_width: input.u32()?,
            delete_search_l: input.u32()?,
            delete_search_k: input.u32()?,
            max_vectors: input.u64()?,
            alpha: input.f64()?,
        };
        input.finish()?;
        if rows < 2 {
            return Err(WorkerError::invalid(
                "DiskANN3 build requires at least two vectors",
            ));
        }
        validate_config(config, rows)?;
        let batch = parse_batch(rows, dimension, data)?;
        let records: BTreeMap<_, _> = batch.into_iter().collect();
        validate_cosine(metric, &records)?;
        let index = construct_index(&self.runtime, dimension, metric, config, &records)?;
        let next = State {
            index,
            config,
            records,
            deleted_count: 0,
        };
        let stats = stats_bytes(&next, dimension);
        self.state = Some(next);
        Ok((Vec::new(), stats))
    }

    fn search(&mut self, metadata: &[u8], data: &[u8]) -> WorkerResult<(Vec<u8>, Vec<u8>)> {
        let (dimension, metric) = self.ready()?;
        let mut input = Cursor::new(metadata);
        let rows = usize::try_from(input.u64()?)
            .map_err(|_| WorkerError::invalid("query row count exceeds usize"))?;
        let k = input.u32()? as usize;
        let requested_l = input.u32()? as usize;
        let requested_beam = input.u32()? as usize;
        input.finish()?;
        if k == 0 {
            return Err(WorkerError::invalid("k must be positive"));
        }
        if requested_l > MAX_SEARCH_LIST as usize || requested_beam > MAX_BEAM_WIDTH as usize {
            return Err(WorkerError::invalid(
                "query parameters exceed worker resource limits",
            ));
        }
        let expected = rows
            .checked_mul(dimension)
            .and_then(|x| x.checked_mul(4))
            .ok_or_else(|| WorkerError::invalid("query payload size overflow"))?;
        if data.len() != expected {
            return Err(WorkerError::invalid("invalid query payload size"));
        }
        let mut values = Cursor::new(data);
        let mut queries = Vec::with_capacity(rows);
        for _ in 0..rows {
            let mut query = Vec::with_capacity(dimension);
            for _ in 0..dimension {
                let value = values.f32()?;
                if !value.is_finite() {
                    return Err(WorkerError::invalid("queries contain NaN or Inf"));
                }
                query.push(value);
            }
            if metric == Metric::Cosine
                && query.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>() == 0.0
            {
                return Err(WorkerError::invalid(
                    "zero queries are not allowed for cosine distance",
                ));
            }
            queries.push(query);
        }
        values.finish()?;

        let state = self.state()?;
        let effective_k = k.min(state.records.len());
        let l = if requested_l == 0 {
            (state.config.l_search as usize).max(effective_k)
        } else {
            requested_l
        };
        if l < effective_k {
            return Err(WorkerError::invalid("L_search must be at least k"));
        }
        let beam = if requested_beam == 0 {
            state.config.beam_width as usize
        } else {
            requested_beam
        };
        // The in-memory provider keeps one frozen navigation point without an
        // external ID. Give the upstream search one extra slot, then apply the
        // public k limit after the provider translates/filter IDs.
        let params = Knn::new(l.saturating_add(1), Some(beam))
            .map_err(|error| WorkerError::invalid(format!("invalid search config: {error}")))?;

        let total = rows
            .checked_mul(k)
            .ok_or_else(|| WorkerError::new(RESOURCE_EXHAUSTED, "search result overflow"))?;
        let mut counts = Vec::with_capacity(rows);
        let mut output_ids = vec![-1i64; total];
        let mut output_distances = vec![f32::INFINITY; total];
        for (row, query) in queries.iter().enumerate() {
            if effective_k == 0 {
                counts.push(0);
                continue;
            }
            let mut neighbors = Vec::<diskann::neighbor::Neighbor<i64>>::new();
            self.runtime
                .block_on(state.index.search(
                    params,
                    &Strategy,
                    &Context,
                    query.as_slice(),
                    &mut neighbors,
                ))
                .map_err(|error| {
                    WorkerError::backend(format!("DiskANN3 search failed: {error}"))
                })?;
            let count = neighbors.len().min(effective_k);
            let mut canonical = Vec::with_capacity(count);
            for neighbor in neighbors.into_iter().take(count) {
                let id = *neighbor.id();
                let vector = state.records.get(&id).ok_or_else(|| {
                    WorkerError::backend("DiskANN3 returned an unknown external id")
                })?;
                let distance = canonical_distance(metric, query, vector);
                if !distance.is_finite() {
                    return Err(WorkerError::backend(
                        "DiskANN3 produced a non-finite distance",
                    ));
                }
                canonical.push((distance, id));
            }
            canonical.sort_by(|left, right| {
                left.0
                    .total_cmp(&right.0)
                    .then_with(|| left.1.cmp(&right.1))
            });
            counts.push(canonical.len() as u32);
            for (rank, (distance, id)) in canonical.into_iter().enumerate() {
                output_ids[row * k + rank] = id;
                output_distances[row * k + rank] = distance;
            }
        }

        let byte_count = rows
            .checked_mul(4)
            .and_then(|x| x.checked_add(total.checked_mul(12)?))
            .ok_or_else(|| WorkerError::new(RESOURCE_EXHAUSTED, "search response overflow"))?;
        let mut output = Vec::with_capacity(byte_count);
        for value in counts {
            push_u32(&mut output, value);
        }
        for value in output_ids {
            push_i64(&mut output, value);
        }
        for value in output_distances {
            push_f32(&mut output, value);
        }
        Ok((Vec::new(), output))
    }

    fn mutate(
        &mut self,
        metadata: &[u8],
        data: &[u8],
        upsert: bool,
    ) -> WorkerResult<(Vec<u8>, Vec<u8>)> {
        let (dimension, metric) = self.ready()?;
        let mut input = Cursor::new(metadata);
        let rows = usize::try_from(input.u64()?)
            .map_err(|_| WorkerError::invalid("mutation row count exceeds usize"))?;
        input.finish()?;
        if rows == 0 {
            return Err(WorkerError::invalid("mutation batch must not be empty"));
        }
        let batch = parse_batch(rows, dimension, data)?;
        let state = self
            .state
            .as_mut()
            .ok_or_else(|| WorkerError::new(FAILED_PRECONDITION, "index has not been built"))?;
        let new_ids = batch
            .iter()
            .filter(|(id, _)| !state.records.contains_key(id))
            .count();
        if !upsert {
            if let Some((id, _)) = batch.iter().find(|(id, _)| state.records.contains_key(id)) {
                return Err(WorkerError::new(
                    ALREADY_EXISTS,
                    format!("id already exists: {id}"),
                ));
            }
        }
        if state.records.len().saturating_add(new_ids) > state.config.max_vectors as usize {
            return Err(WorkerError::new(
                RESOURCE_EXHAUSTED,
                "mutation exceeds max_vectors capacity",
            ));
        }
        let temporary: BTreeMap<_, _> = batch.iter().cloned().collect();
        validate_cosine(metric, &temporary)?;

        for (id, vector) in batch {
            if upsert && state.records.contains_key(&id) {
                delete_from_index(&self.runtime, state, &id)?;
                state.records.remove(&id);
            }
            self.runtime
                .block_on(
                    state
                        .index
                        .insert(&Strategy, &Context, &id, vector.as_slice()),
                )
                .map_err(|error| {
                    WorkerError::backend(format!("DiskANN3 insertion failed: {error}"))
                })?;
            state.records.insert(id, vector);
        }
        Ok((Vec::new(), stats_bytes(state, dimension)))
    }

    fn remove(&mut self, metadata: &[u8], data: &[u8]) -> WorkerResult<(Vec<u8>, Vec<u8>)> {
        let (dimension, _) = self.ready()?;
        let mut input = Cursor::new(metadata);
        let count = usize::try_from(input.u64()?)
            .map_err(|_| WorkerError::invalid("remove count exceeds usize"))?;
        input.finish()?;
        if data.len()
            != count
                .checked_mul(8)
                .ok_or_else(|| WorkerError::invalid("remove size overflow"))?
        {
            return Err(WorkerError::invalid("invalid remove payload size"));
        }
        let mut values = Cursor::new(data);
        let mut ids = Vec::with_capacity(count);
        let mut unique = BTreeSet::new();
        for _ in 0..count {
            let id = values.i64()?;
            if id < 0 || !unique.insert(id) {
                return Err(WorkerError::invalid(
                    "remove ids must be unique and non-negative",
                ));
            }
            ids.push(id);
        }
        values.finish()?;
        let state = self
            .state
            .as_mut()
            .ok_or_else(|| WorkerError::new(FAILED_PRECONDITION, "index has not been built"))?;
        if let Some(id) = ids.iter().find(|id| !state.records.contains_key(id)) {
            return Err(WorkerError::new(NOT_FOUND, format!("id not found: {id}")));
        }
        for id in ids {
            delete_from_index(&self.runtime, state, &id)?;
            state.records.remove(&id);
            state.deleted_count = state.deleted_count.saturating_add(1);
        }
        Ok((Vec::new(), stats_bytes(state, dimension)))
    }

    fn save(&self, metadata: &[u8], data: &[u8]) -> WorkerResult<(Vec<u8>, Vec<u8>)> {
        if !data.is_empty() {
            return Err(WorkerError::invalid("save request has trailing data"));
        }
        let path = std::str::from_utf8(metadata)
            .map_err(|_| WorkerError::invalid("artifact path is not UTF-8"))?;
        if path.is_empty() {
            return Err(WorkerError::invalid("artifact path is required"));
        }
        let (dimension, _) = self.ready()?;
        let state = self.state()?;
        save_artifact(Path::new(path), dimension, self.metric_code.unwrap(), state)?;
        Ok((Vec::new(), Vec::new()))
    }

    fn load(&mut self, metadata: &[u8], data: &[u8]) -> WorkerResult<(Vec<u8>, Vec<u8>)> {
        if !data.is_empty() {
            return Err(WorkerError::invalid("load request has trailing data"));
        }
        let path = std::str::from_utf8(metadata)
            .map_err(|_| WorkerError::invalid("artifact path is not UTF-8"))?;
        if path.is_empty() {
            return Err(WorkerError::invalid("artifact path is required"));
        }
        let (dimension, metric) = self.ready()?;
        let (config, records, deleted_count) = load_artifact(
            Path::new(path),
            dimension,
            self.metric_code.unwrap(),
            metric,
        )?;
        let index = construct_index(&self.runtime, dimension, metric, config, &records)?;
        let next = State {
            index,
            config,
            records,
            deleted_count,
        };
        let stats = stats_bytes(&next, dimension);
        self.state = Some(next);
        Ok((Vec::new(), stats))
    }

    fn dispatch(
        &mut self,
        command: u32,
        metadata: &[u8],
        data: &[u8],
    ) -> WorkerResult<(Vec<u8>, Vec<u8>)> {
        match command {
            HELLO => self.hello(metadata, data),
            BUILD => self.build(metadata, data),
            SEARCH => self.search(metadata, data),
            SAVE => self.save(metadata, data),
            LOAD => self.load(metadata, data),
            ADD => self.mutate(metadata, data, false),
            UPSERT => self.mutate(metadata, data, true),
            REMOVE => self.remove(metadata, data),
            _ => Err(WorkerError::invalid("unknown worker command")),
        }
    }
}

fn artifact_prefix(dimension: usize, metric_code: u32, state: &State) -> WorkerResult<Vec<u8>> {
    let dimension =
        u32::try_from(dimension).map_err(|_| WorkerError::io("artifact dimension exceeds u32"))?;
    let mut output = Vec::with_capacity(128);
    output.extend_from_slice(ARTIFACT_MAGIC);
    push_u32(&mut output, ARTIFACT_VERSION);
    output.extend_from_slice(UPSTREAM_COMMIT.as_bytes());
    push_u32(&mut output, dimension);
    push_u32(&mut output, metric_code);
    push_u64(&mut output, state.records.len() as u64);
    push_u64(&mut output, state.deleted_count);
    push_u32(&mut output, state.config.r);
    push_u32(&mut output, state.config.max_degree);
    push_u32(&mut output, state.config.l_build);
    push_u32(&mut output, state.config.l_search);
    push_u32(&mut output, state.config.beam_width);
    push_u32(&mut output, state.config.delete_search_l);
    push_u32(&mut output, state.config.delete_search_k);
    push_u64(&mut output, state.config.max_vectors);
    push_f64(&mut output, state.config.alpha);
    Ok(output)
}

#[derive(Clone, Copy)]
struct Fnv64(u64);

impl Fnv64 {
    fn new() -> Self {
        Self(0xcbf29ce484222325)
    }

    fn update(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.0 ^= *byte as u64;
            self.0 = self.0.wrapping_mul(0x100000001b3);
        }
    }
}

fn temporary_path(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_os_string();
    name.push(format!(".tmp.{}", std::process::id()));
    PathBuf::from(name)
}

fn save_artifact(
    path: &Path,
    dimension: usize,
    metric_code: u32,
    state: &State,
) -> WorkerResult<()> {
    let prefix = artifact_prefix(dimension, metric_code, state)?;
    if prefix.len() != ARTIFACT_PREFIX_BYTES {
        return Err(WorkerError::new(
            INTERNAL,
            "artifact header layout does not match its declared size",
        ));
    }
    let checksum_offset = prefix.len() as u64;
    let temporary = temporary_path(path);
    let result = (|| -> WorkerResult<()> {
        let mut output = File::create(&temporary)
            .map_err(|error| WorkerError::io(format!("cannot create artifact: {error}")))?;
        output
            .write_all(&prefix)
            .and_then(|_| output.write_all(&0u64.to_le_bytes()))
            .map_err(|error| WorkerError::io(format!("cannot write artifact header: {error}")))?;
        let mut checksum = Fnv64::new();
        checksum.update(&prefix);
        for (id, vector) in &state.records {
            let id_bytes = id.to_le_bytes();
            output
                .write_all(&id_bytes)
                .map_err(|error| WorkerError::io(format!("cannot write artifact id: {error}")))?;
            checksum.update(&id_bytes);
            for value in vector {
                let bytes = value.to_le_bytes();
                output.write_all(&bytes).map_err(|error| {
                    WorkerError::io(format!("cannot write artifact vector: {error}"))
                })?;
                checksum.update(&bytes);
            }
        }
        output
            .seek(SeekFrom::Start(checksum_offset))
            .and_then(|_| output.write_all(&checksum.0.to_le_bytes()))
            .and_then(|_| output.sync_all())
            .map_err(|error| WorkerError::io(format!("cannot finalize artifact: {error}")))?;
        fs::rename(&temporary, path)
            .map_err(|error| WorkerError::io(format!("cannot publish artifact: {error}")))?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result
}

fn load_artifact(
    path: &Path,
    expected_dimension: usize,
    expected_metric_code: u32,
    metric: Metric,
) -> WorkerResult<(BuildConfig, BTreeMap<i64, Vec<f32>>, u64)> {
    let file_size = fs::metadata(path)
        .map_err(|error| WorkerError::io(format!("cannot stat artifact: {error}")))?
        .len();
    if file_size > MAX_ARTIFACT_BYTES || file_size > usize::MAX as u64 {
        return Err(WorkerError::new(
            RESOURCE_EXHAUSTED,
            "artifact exceeds worker size limit",
        ));
    }
    let mut source = File::open(path)
        .map_err(|error| WorkerError::io(format!("cannot open artifact: {error}")))?;
    let mut header = [0u8; ARTIFACT_HEADER_BYTES];
    source
        .read_exact(&mut header)
        .map_err(|error| WorkerError::io(format!("cannot read artifact header: {error}")))?;
    let mut input = Cursor::new(&header[..ARTIFACT_PREFIX_BYTES]);
    if input.take(8)? != ARTIFACT_MAGIC {
        return Err(WorkerError::io("invalid artifact magic"));
    }
    if input.u32()? != ARTIFACT_VERSION {
        return Err(WorkerError::new(
            FAILED_PRECONDITION,
            "unsupported artifact version",
        ));
    }
    if input.take(UPSTREAM_COMMIT.len())? != UPSTREAM_COMMIT.as_bytes() {
        return Err(WorkerError::new(
            FAILED_PRECONDITION,
            "artifact was created by a different DiskANN3 commit",
        ));
    }
    let dimension = input.u32()? as usize;
    let metric_code = input.u32()?;
    if dimension != expected_dimension || metric_code != expected_metric_code {
        return Err(WorkerError::new(
            FAILED_PRECONDITION,
            "artifact dimension or metric does not match the index spec",
        ));
    }
    let count = usize::try_from(input.u64()?)
        .map_err(|_| WorkerError::new(RESOURCE_EXHAUSTED, "artifact count exceeds usize"))?;
    let deleted_count = input.u64()?;
    let config = BuildConfig {
        r: input.u32()?,
        max_degree: input.u32()?,
        l_build: input.u32()?,
        l_search: input.u32()?,
        beam_width: input.u32()?,
        delete_search_l: input.u32()?,
        delete_search_k: input.u32()?,
        max_vectors: input.u64()?,
        alpha: input.f64()?,
    };
    validate_config(config, count).map_err(|error| {
        WorkerError::io(format!("invalid artifact parameters: {}", error.message))
    })?;
    input.finish()?;
    let expected_checksum = u64::from_le_bytes(
        header[ARTIFACT_PREFIX_BYTES..]
            .try_into()
            .expect("artifact checksum field has fixed width"),
    );
    let expected_body = count
        .checked_mul(
            8usize
                .checked_add(expected_dimension.checked_mul(4).ok_or_else(|| {
                    WorkerError::new(RESOURCE_EXHAUSTED, "artifact vector size overflow")
                })?)
                .ok_or_else(|| {
                    WorkerError::new(RESOURCE_EXHAUSTED, "artifact row size overflow")
                })?,
        )
        .ok_or_else(|| WorkerError::new(RESOURCE_EXHAUSTED, "artifact body size overflow"))?;
    let expected_file_size = ARTIFACT_HEADER_BYTES
        .checked_add(expected_body)
        .ok_or_else(|| WorkerError::new(RESOURCE_EXHAUSTED, "artifact size overflow"))?;
    if file_size != expected_file_size as u64 {
        return Err(WorkerError::io("invalid artifact length"));
    }
    let mut checksum = Fnv64::new();
    checksum.update(&header[..ARTIFACT_PREFIX_BYTES]);

    let mut records = BTreeMap::new();
    let vector_byte_count = expected_dimension
        .checked_mul(4)
        .ok_or_else(|| WorkerError::new(RESOURCE_EXHAUSTED, "artifact vector size overflow"))?;
    let mut vector_bytes = Vec::new();
    vector_bytes
        .try_reserve_exact(vector_byte_count)
        .map_err(|_| {
            WorkerError::new(RESOURCE_EXHAUSTED, "cannot reserve artifact vector buffer")
        })?;
    vector_bytes.resize(vector_byte_count, 0);
    for _ in 0..count {
        let mut id_bytes = [0u8; 8];
        source
            .read_exact(&mut id_bytes)
            .and_then(|_| source.read_exact(&mut vector_bytes))
            .map_err(|error| WorkerError::io(format!("cannot read artifact body: {error}")))?;
        checksum.update(&id_bytes);
        checksum.update(&vector_bytes);
        let id = i64::from_le_bytes(id_bytes);
        if id < 0 {
            return Err(WorkerError::io("artifact contains a negative id"));
        }
        let mut vector = Vec::new();
        vector
            .try_reserve_exact(expected_dimension)
            .map_err(|_| WorkerError::new(RESOURCE_EXHAUSTED, "cannot reserve artifact vector"))?;
        let mut values = Cursor::new(&vector_bytes);
        for _ in 0..expected_dimension {
            let value = values.f32()?;
            if !value.is_finite() {
                return Err(WorkerError::io("artifact contains NaN or Inf"));
            }
            vector.push(value);
        }
        values.finish()?;
        if records.insert(id, vector).is_some() {
            return Err(WorkerError::io("artifact contains duplicate ids"));
        }
    }
    if checksum.0 != expected_checksum {
        return Err(WorkerError::io("artifact checksum mismatch"));
    }
    validate_cosine(metric, &records)
        .map_err(|error| WorkerError::io(format!("invalid artifact vectors: {}", error.message)))?;
    Ok((config, records, deleted_count))
}

fn run() -> WorkerResult<()> {
    let mut worker = Worker::new()?;
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut source = stdin.lock();
    let mut target = stdout.lock();
    loop {
        let mut header = [0u8; 32];
        if !read_exact_or_eof(&mut source, &mut header)
            .map_err(|error| WorkerError::io(format!("cannot read request header: {error}")))?
        {
            return Ok(());
        }
        if &header[..8] != REQUEST_MAGIC {
            return Err(WorkerError::invalid("invalid request magic"));
        }
        let mut fields = Cursor::new(&header[8..]);
        let version = fields.u32()?;
        let command = fields.u32()?;
        let metadata_size = fields.u64()?;
        let data_size = fields.u64()?;
        fields.finish()?;
        if version != PROTOCOL_VERSION {
            return Err(WorkerError::invalid("unsupported protocol version"));
        }
        if metadata_size > MAX_METADATA_BYTES || data_size > MAX_FRAME_BYTES {
            write_response(
                &mut target,
                command,
                RESOURCE_EXHAUSTED,
                b"request exceeds worker frame limit",
                &[],
            )
            .map_err(|error| WorkerError::io(format!("cannot write response: {error}")))?;
            return Ok(());
        }
        let mut metadata = vec![0u8; metadata_size as usize];
        let mut data = vec![0u8; data_size as usize];
        source
            .read_exact(&mut metadata)
            .and_then(|_| source.read_exact(&mut data))
            .map_err(|error| WorkerError::io(format!("cannot read request body: {error}")))?;
        let result = panic::catch_unwind(AssertUnwindSafe(|| {
            worker.dispatch(command, &metadata, &data)
        }));
        match result {
            Ok(Ok((response_metadata, response_data))) => {
                write_response(&mut target, command, OK, &response_metadata, &response_data)
            }
            Ok(Err(error)) => write_response(
                &mut target,
                command,
                error.status,
                error.message.as_bytes(),
                &[],
            ),
            Err(_) => write_response(
                &mut target,
                command,
                INTERNAL,
                b"DiskANN3 worker panicked while handling a request",
                &[],
            ),
        }
        .map_err(|error| WorkerError::io(format!("cannot write response: {error}")))?;
    }
}

fn main() {
    if let Err(error) = run() {
        eprintln!("DiskANN3 worker failure: {}", error.message);
        std::process::exit(1);
    }
}
