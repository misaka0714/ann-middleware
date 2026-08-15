# Worker process protocol

Python, Rust, and CUDA runtimes stay outside the middleware host process. The
core starts workers with `posix_spawn`, connects one full-duplex Unix socket,
and transfers fixed-width little-endian frames. Worker standard output is
reserved for the protocol; diagnostics go to standard error.

## Framing

A request header contains the eight-byte magic `ANNWRQ01`, protocol version,
command, metadata byte count, and data byte count. A response contains magic
`ANNWRS01`, version, echoed command, middleware status code, metadata byte
count, and data byte count. Metadata is command-specific fixed-width binary or
UTF-8. Large matrices and result arrays occupy the data section without text
encoding.

Both sides enforce operation-specific size limits before allocation. A bad
magic, version, command echo, or oversized response terminates the connection
instead of attempting to resynchronize it. Broken workers become backend
errors; socket writes suppress `SIGPIPE`, so a worker crash cannot terminate
the host.

## Lifecycle and concurrency

One index handle owns one worker for its full lifetime. Requests on that handle
are serialized because they share a stream and backend state. PyNNDescent uses
commands for hello, build, search, save, and load. DiskANN3 adds add, upsert,
and remove commands while keeping the same outer framing. cuVS RaBitQ uses the
five static-index commands and starts its worker with a validated CUDA device
ID; the worker duplicates the protocol socket and redirects ordinary standard
output to standard error before initializing CUDA, preventing upstream output
from corrupting binary frames. It also owns the private canonical index file
required by the experimental upstream serialization layout and removes that
file when the state is replaced or the worker exits. Closing the handle closes the socket, waits
briefly for a clean worker exit, sends `SIGTERM` if
needed, and finally uses `SIGKILL` only as a bounded cleanup fallback.

The transport is intentionally runtime-neutral. Commands and metadata schemas
belong to each adapter, while process creation, exact reads/writes, failure
mapping, and cleanup remain in `ann_core`.
