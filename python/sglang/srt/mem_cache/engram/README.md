# HiCache Engram storage

HiCache provides a unified storage interface for immutable Engram tables.
Models supply integer row IDs and interpret the returned bytes; storage backends
own the tables and perform the reads. `HiCacheEngramStorage` defines this contract
through `initialize`, `lookup` and `close`, independently of the KV page/key
interface. Engram storage does not require `--enable-hierarchical-cache` or a
host KV pool.

The current backend, `MooncakeEngramStorage`, uses Mooncake EngramStore to own
local host snapshots and read rows on the caller's CUDA stream. Enable it with
`--enable-hi-engram`. This boolean flag defaults to disabled. Select the backend
through `--hi-engram-config`; `backend` defaults to `local`. Omitting the flag
preserves each model's native implementation. Use `deepep_rdma` for remote
storage.

## Model integration

Supported models include **DeepSeek-V4.1-Flash** and **Qwen4-Exp** (including Qwen3.8-Flash-Next PLE N-gram tables).
Additional models can use the same byte-row storage contract.

For vocab-parallel tables, `HiCacheVocabParallelEmbedding` preserves checkpoint
loading, TP shard masking, dtype conversion and the embedding/prefetch interface.
It delegates row access to `HiCacheEngramStorage` through
`sglang.srt.mem_cache.engram.create_storage`. These tensor and model concerns
stay outside `MooncakeEngramStorage`, so the storage backend does not depend on
embedding dtypes or distributed model state. Qwen4-Exp selects the embedding
class directly from `enable_hi_engram`; hashing, scales, projections, request
history, collectives and prefetch scheduling remain in the model.

## Usage

Install the CUDA-enabled wheel from
[Mooncake #4701](https://github.com/kvcache-ai/Mooncake/pull/4701), which supplies
`mooncake.engram.EngramStore` and `mooncake._engram_cuda`. The ordinary Mooncake KV
backend does not provide this table API. Native execution does not import it.

Start a supported model with local HiCache Engram storage:

```bash
python -m sglang.launch_server \
  --model-path /models/Qwen3.8-Flash-Next-FP8 \
  --tp-size 4 --ep-size 4 \
  --ple-offload-embedding \
  --enable-hi-engram \
  --hi-engram-config '{"backend": "local", "local_dir": "/dev/shm/sglang-engram"}'
```

Local HiCache Engram storage keeps the table on the host even when native PLE
offloading is disabled. `--ple-offload-embedding` enables Qwen4-Exp's existing
side-stream prefetch. `--ple-offload-backend` and `--ple-offload-dir` configure the
native offloader. HiCache accepts storage options as a JSON object through
`--hi-engram-config`. Supported keys are `backend` (default `local`) and
`local_dir` (default `/dev/shm/sglang-engram`). The config may be omitted when
using these defaults. Malformed JSON, unsupported backends,
unknown keys and invalid directory values are rejected when the Engram component
is constructed, before allocating or loading its embedding weights.

### DeepSeek-V4.1-Flash

Run one CUDA engine per storage node with the same model path and revision.
Use a matching [Mooncake Master and Python extension](https://github.com/kvcache-ai/Mooncake/pull/5129).
For a two-node group, run this command on both hosts.

```bash
export MOONCAKE_MASTER=master-host:50051
export NCCL_CUMEM_ENABLE=1
export NCCL_WIN_STRIDE=137438953472
python -m sglang.launch_server \
  --model-path /models/DeepSeek-V4.1-Flash \
  --tp-size 8 --ep-size 8 --attn-dp-size 8 \
  --enable-hi-engram \
  --hi-engram-config '{"backend":"deepep_rdma","assignment":"auto","group_size":2}'
```

Set the NCCL window stride before starting the engine. With group size one,
each of the two layers needs a window of about 94.4 GiB. A 128 GiB stride
accommodates either layer on systems where NCCL defaults to an 80 GiB window.
The stride reserves address space. It does not allocate 128 GiB of GPU memory.

For local storage, use `--enable-hi-engram` alone. Omit both HiCache flags
to use native Engram. The native `--engram-config` and HiCache flags are
mutually exclusive. These settings do not require PLE offload.

Each layer has its own Store. The adapter packs 256 E4M3 bytes followed by
eight E8M0 scale bytes per row. Local storage retains the TP row partition
and exchanges results between ranks. In RDMA mode, each rank loads a disjoint
part of its node's assigned hash columns into one shared staging buffer.
The TP ranks must share `/dev/shm` with room for both layer shards
(about 189 GiB for group size one). After a barrier, the Store publishes
the columns and the adapter releases staging memory. Each caller looks up
only its own tokens with global hash IDs. Both modes require the FP8 Engram
checkpoint layout and dequantize to BF16 on the lookup stream.

For CUDA prefill with multiple RDMA shards and multi-stream overlap enabled,
the model issues both lookups on a side stream once the hashes are ready.
Each Engram layer waits for its own event before projecting the rows. In
breakable CUDA graphs, these launches and waits run between segments on every
replay. Decode, context-parallel prefill, local storage and group size one
keep their original scheduling. The prefetch needs one BF16 output per layer
until that layer consumes it (12 MiB per layer at 1,024 tokens per rank).

On a single-request chunked prefill, the same stream can also look up the
first Engram layer of the next full chunk. The first chunk still fetches on
demand. The adapter keeps one extra BF16 chunk per rank and reuses it only
when the input tokens, their n-gram predecessors and the output shape match.
A different request window, a partial final chunk or a batch without this
metadata uses the regular per-step lookup. The second layer's event covers
the queued read before the next forward. Lookahead never commits history.

### Sharing a table across prefill and decode engines

For a 3P1D deployment, start one engine per host. Use the same checkpoint,
revision, TP size, and Mooncake Master on all four hosts. Set `ROLE=prefill`
on three hosts and `ROLE=decode` on the fourth. Add the following arguments
to each model's P/D launch command, replacing its Engram arguments. Set
`IB_DEVICE` to the local HCA for KV transfers.

```bash
--disaggregation-mode "$ROLE" \
--disaggregation-transfer-backend mooncake \
--disaggregation-ib-device "$IB_DEVICE" \
--enable-hi-engram \
--hi-engram-config '{"backend":"deepep_rdma","assignment":"auto","group_size":4}'
```

Start all four engines before waiting for any one of them to become ready.
They publish the table together. After publication each engine looks up its
own token IDs independently. The three prefill engines and the decode engine
each own six of the 24 hash heads per DeepSeek layer, or four of the 16 heads
for Qwen3.8-Flash-Next. Set `group_size` to 1 on all four engines for a
full-table baseline while keeping P/D routing and KV transport unchanged.
For DeepSeek, keep the NCCL window setting above in both configurations.

## Ownership and ordering

DeepSeek publishes its immutable tables at the end of checkpoint loading.
Qwen publishes local tables on the first eager lookup.
Each table and TP rank owns an anonymous snapshot (`persistent=False`), so
worker exit leaves no named table files and instances cannot reuse stale weights.
After successful publication, the adapter releases the checkpoint parameter's
CPU storage; only the snapshot retains the table data. Initialization temporarily
holds both copies. CUDA lookup pins the snapshot in full. This is not an
on-demand host page cache; a disk directory does not eliminate the RAM requirement.

Lookup accepts int32/int64 IDs and returns byte rows on the same device. ID -1
produces zeros for masked shards. CPU lookup is synchronous; CUDA lookup enqueues
on the caller's current stream. Consumers on another stream must wait, as Qwen's
prefetch path already does. Warm up every table and CUDA lookup shape before graph
capture. Destroy graphs and finish outstanding GPU work before closing storage.

Tables cannot be updated after publication. Restart the engine when changing PLE
weights; live weight reload is not supported for this backend.

## Validation

Validation results and experiment settings are recorded in the PR. The standalone
benchmark and integration-check scripts are maintained with the experiment
artifacts outside the SGLang source tree.

Compare native and HiCache execution in fresh processes with identical inputs,
TP/EP, per-worker NIC mapping, host offloading, KV capacity and graph settings.
Check output tokens and logprobs under controlled scheduling; measure latency
and throughput separately.

## DeepEP RDMA backend

Use the matching Mooncake Engram Config branch and its rebuilt Master/Python
extension. `--enable-hi-engram` remains a boolean flag; select the backend in
JSON. Reuse the existing `MOONCAKE_MASTER=host:port` or Mooncake configuration.
Enable `NCCL_CUMEM_ENABLE=1` before launch, as required by NCCL GIN windows.
NIC selection reuses NCCL configuration, including `NCCL_IB_HCA` when set.
Engram does not override it; Engine, ModelRunner and distributed bootstrap
are unchanged.

```bash
export MOONCAKE_MASTER=master-host:50051
export NCCL_CUMEM_ENABLE=1
# Identical configuration on every participating storage node:
--enable-hi-engram \
--hi-engram-config '{"backend":"deepep_rdma","assignment":"auto","group_size":2}'
```

Manual mode uses `assignment: "manual"` with matching `group_id` and a unique
`shard_id` in `[0,group_size)` on each node. `group_size` counts storage nodes,
not GPUs. Auto admission forms successive complete groups in registration
order, with no topology optimization or total-node-count setting.

SGLang automatically supplies the node/model identity, dense `caller_id`,
`num_callers`, and a conservative `max_lookup_rows` bound including graph
padding and speculative/attention-DP expansion. User JSON rejects caller,
identity, lookup-capacity, Master-address and session fields. The only optional
remote override is `timeout`. Remote JSON does not use `local_dir` or
`persistent`.

NCCL selects devices using its topology discovery and configuration. To
restrict the eligible NICs, set `NCCL_IB_HCA` before launch. This affects both
model and Engram communication. On multi-NIC hosts, allow the GPU-local
devices on each node. For example, on eight-GPU hosts with eight matching
RoCE bonds, use the following setting on every engine:

```bash
export NCCL_IB_HCA='=mlx5_bond_0,mlx5_bond_1,mlx5_bond_2,mlx5_bond_3,mlx5_bond_4,mlx5_bond_5,mlx5_bond_6,mlx5_bond_7'
```

Check GPU affinity with `nvidia-smi topo -m` and verify per-port traffic
during prefill. Pinning all callers to one NIC can queue many small row reads
even at low average port utilization. The Mooncake P/D transfer device is
configured separately with `--disaggregation-ib-device`.

The Engram adapter constructs `EngramStoreConfig` and `EngramStore`, obtains
placement before allocating the local weight buffer, then translates Qwen head
boundaries/byte rows into `populate_and_sync(local_tables, table_owners=...)`.
Head placement remains contiguous by head count. Hashing, scaling, masking,
collectives and prefetch stay in the model. Each participating rank holds one
Store per Engram embedding, managing all of that embedding's hash heads.
Same-node callers share its final CPU allocation, while each caller owns its
communicator and lookup workspace. Checkpoint staging can still temporarily
hold extra copies.

Current scope is PP1 with one model replica per engine, uniform caller counts
and identical table layouts. Attention-DP within a TP group remains supported.
Restarted nodes recover their original shard while Master remains alive, but
every group member must rebuild its Store/communication state before reuse.
Live resharding and transparent single-node recovery are not supported.
