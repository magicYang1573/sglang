"""DeepSeek-V4.1 FP8 Engram rows backed by Mooncake EngramStore."""

import contextlib
import os
import tempfile

import torch
import triton
import triton.language as tl
from torch import nn

from sglang.kernels.ops.quantization.fp4_fake_quant import FP8_BLOCK_SIZE
from sglang.srt.arg_groups.engram_config import EngramLookup, cols_per_rank
from sglang.srt.layers.engram import EngramEmbedding, shard_range
from sglang.srt.mem_cache.engram import _parse_config, create_storage
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (
    eager_on_graph,
)
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    get_tc_piecewise_forward_context,
)
from sglang.srt.runtime_context import get_memory, get_parallel
from sglang.srt.utils.device import async_h2d


@triton.jit
def _unpack(rows, output, DIM: tl.constexpr, BLK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, DIM)
    width: tl.constexpr = DIM + DIM // BLK
    value = (
        tl.load(rows + row * width + col).to(tl.float8e4nv, bitcast=True).to(tl.float32)
    )
    exponent = tl.load(rows + row * width + DIM + col // BLK).to(tl.int32)
    scale = (exponent << 23).to(tl.float32, bitcast=True)
    scale = tl.where(exponent == 0, 2.0**-127, scale)
    tl.store(output + row * DIM + col, (value * scale).to(tl.bfloat16))


def _shared_rows(group, rows, width):
    size = rows * width
    owner = group.rank_in_group == 0
    with (
        tempfile.NamedTemporaryFile(dir="/dev/shm")
        if owner
        else contextlib.nullcontext()
    ) as file:
        if owner:
            os.posix_fallocate(file.fileno(), 0, size)
        path = group.broadcast_object(file.name if owner else None, src=0)
        data = torch.from_file(
            path, shared=True, size=size, dtype=torch.uint8, device="cpu"
        )
        # Every rank must map the file before rank zero unlinks it.
        group.barrier()
    return data.view(rows, width)


class HiCacheEngramEmbedding(EngramEmbedding):
    """Local TP shards use native exchanges. RDMA serves each caller's own IDs."""

    def __init__(
        self, num_embeddings, dim, layer_id, column_bounds, *, weight_dtype, layout
    ):
        nn.Module.__init__(self)
        if weight_dtype != torch.float8_e4m3fn or dim != 256:
            raise ValueError("DeepSeek HiCache Engram requires 256-wide FP8 E4M3 rows")
        parallel = get_parallel()
        config = get_memory().hi_engram_config
        options = _parse_config(config)
        self.remote = options.get("backend") == "deepep_rdma"
        self.prefetch_on_extend = self.remote and options["group_size"] > 1
        if self.remote and parallel.nnodes != 1:
            raise ValueError("DeepSeek RDMA requires one node per TP engine")
        self._next_chunk = None
        self.dim = dim
        self.layer_id = layer_id
        self.tp_size = parallel.tp_size
        self.host_table = self.peer = None
        self._offload_backend = None
        self.staged_by_scheduler = self._all_gather_columns = False
        self._cols_per_rank = cols_per_rank(len(column_bounds) - 1, self.tp_size)
        self.lookup = (
            EngramLookup.ALL_TO_ALL
            if self._cols_per_rank and parallel.attn_dp_size == self.tp_size
            else EngramLookup.ALL_REDUCE
        )
        self._derived_weight_cache_error = "HiCache Engram tables are immutable"
        width = dim + dim // FP8_BLOCK_SIZE
        self.storage = create_storage(
            config,
            head_bounds=column_bounds,
            namespace=f"deepseek-v41-layer-{layer_id}",
            row_bytes=width,
        )
        rank = parallel.tp_rank
        if self.remote:
            start, end = self.storage.row_start, self.storage.row_end
            count = end - start
            self.packed = _shared_rows(parallel.tp_group, count, width)
            # Disjoint checkpoint reads fill one staging matrix per engine.
            lo, hi = count * rank // self.tp_size, count * (rank + 1) // self.tp_size
            self.row_start, self.rows = start + lo, hi - lo
            local = self.packed[lo:hi]
        else:
            self.row_start, end = shard_range(
                num_embeddings, column_bounds, rank, self.tp_size
            )
            self.rows = end - self.row_start
            local = self.packed = torch.empty(
                (self.rows, width), dtype=torch.uint8, device="cpu"
            )
        self.weight = nn.Parameter(
            local[:, :dim].view(weight_dtype), requires_grad=False
        )
        self.scale = nn.Parameter(
            local[:, dim:].view(torch.float8_e8m0fnu), requires_grad=False
        )
        self.weight.weight_loader = self._load_rows
        self.scale.weight_loader = self._load_rows

    def finish_load(self, label):
        if self.packed is None:
            raise RuntimeError("HiCache Engram tables are immutable")
        if self.remote:
            get_parallel().tp_group.barrier()
        self.storage.initialize(self.packed)
        self.weight.data = self.weight.new_empty(0)
        self.scale.data = self.scale.new_empty(0)
        self.packed = None

    def _read(self, ids):
        out = self.new_rows(ids)
        self._read_into(ids, out)
        return out

    @eager_on_graph
    def prefetch(self, ids, out, stream, ready):
        # Run between graph segments. A stream fork inside a captured segment
        # would be joined at its first attention break, before the rows are used.
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self._read_into(ids, out)
            ready.record(stream)

    @eager_on_graph
    def prefetch_chunk(self, ids, out, stream, ready, hasher, chunk, replay):
        # A captured batch has no request data. Resolve the live windows for
        # each replay, including the n-1 predecessors at the chunk boundary.
        if replay:
            chunk = get_tc_piecewise_forward_context().forward_batch.engram_chunk
        saved, self._next_chunk = self._next_chunk, None
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            if (
                saved is not None
                and chunk is not None
                and saved[0] == chunk[0]
                and saved[1].shape == out.shape
            ):
                out.copy_(saved[1])
            else:
                self._read_into(ids, out)
            ready.record(stream)

            # Queue behind the current read. The next Engram layer on this
            # same stream joins all pending work before the batch can finish.
            n = hasher.max_ngram_size
            if chunk is None or len(chunk[1]) != ids.shape[0] + n - 1:
                return
            tokens = async_h2d(chunk[1], dtype=torch.int64, device=ids.device)
            windows = tokens.unfold(0, n, 1).flip(1)
            blocked = torch.zeros_like(windows, dtype=torch.bool)
            future, _ = hasher.hash_windows(windows, blocked)
            self._next_chunk = (chunk[1], self._read(future[:, 0]))

    def _read_into(self, ids, out):
        if ids.numel():
            packed = self.storage.lookup(ids)
            _unpack[(ids.numel(),)](
                packed, out, DIM=self.dim, BLK=FP8_BLOCK_SIZE, num_warps=4
            )

    def _owned_rows(self, indices):
        local = indices - self.row_start
        return self._read(local.masked_fill((local < 0) | (local >= self.rows), -1))

    def forward(self, indices, forward_batch=None, *, cp_all_tokens=False):
        if self.remote:
            if forward_batch is not None and forward_batch.forward_mode.is_idle():
                return self.new_rows(indices).zero_()
            return self._read(indices)
        return super().forward(indices, forward_batch, cp_all_tokens=cp_all_tokens)
