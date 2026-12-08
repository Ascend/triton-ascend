# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
"""Launcher workspace lifetime regression tests.

The launcher materializes a per-block scratch workspace before queueing the
kernel. Because the kernel runs asynchronously, that workspace has to stay
alive until the device is done with it. A launcher that hands the buffer to
``aclrtFree`` right after queueing the kernel frees memory that the device is
still writing.

Detecting that from Python needs care:

* ``aclrtFree`` does not wait for queued work. Freeing a buffer that a stream
  is still writing succeeds immediately and the next stream synchronisation
  reports a device error, so there is no implicit ordering to lean on.
* A single launch is not enough. The workspace is dropped on TorchNPU's
  release thread, which runs behind the calling thread, so one launch finishes
  long before its workspace is released and the block is idle again. The
  ``_pipelined`` tests therefore queue many launches back to back and keep
  allocating over the workspace block; once the pipeline is full, release of
  iteration ``i`` overlaps execution of iteration ``i + n`` and a premature
  free really does hand live memory to a new tensor.

The grid stays at 64 blocks so the same launch can be replayed under
``mssanitizer``, which rejects kernels with ``blockDim > 100``.

Two oracles are used deliberately. The block-reuse test observes ownership
directly through the caching allocator and is the stock/patched discriminator
for the cached path. The kernel only reads its workspace and the device does
not fault on a dead read, so the uncached path (where the allocation is
unmapped) is discriminated by ``mssanitizer`` in the validation harness, not
by a Python content check.
"""

import os
import subprocess
import sys

import pytest
import torch
import torch_npu

import triton
import triton.language as tl

DEV = "npu"
SIZE = 512
BLOCK = 64
GRID = SIZE // BLOCK  # 64 blocks, below the mssanitizer 100-block limit
# Enough iterations that the release thread is several launches behind the
# caller, which is what opens the window. Each iteration also allocates one
# workspace-sized tensor, so the pool has something to reuse the block for.
ITERATIONS = 64


@triton.jit
def workspace_matmul_kernel(A, B, C, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m, pid_n = tl.program_id(0), tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kk in tl.range(0, K, BK):
        a = tl.load(A + rm[:, None] * K + (kk + rk)[None, :])
        b = tl.load(B + (kk + rk)[:, None] * N + rn[None, :])
        acc = tl.dot(a, b, acc)
    # Keeping the reduction live in the epilogue is what makes the backend
    # request a real workspace instead of folding everything into registers.
    m = tl.max(acc, 1)
    e = tl.exp(acc - m[:, None])
    s = tl.sum(e, 1)
    tl.store(C + rm[:, None] * N + rn[None, :], e / s[:, None])


def _launch(a, b, c, stream=None):
    grid = (GRID, GRID)
    args = (a, b, c, SIZE, SIZE, SIZE, BLOCK, BLOCK, BLOCK)
    if stream is None:
        return workspace_matmul_kernel[grid](*args, num_warps=4)
    with torch.npu.stream(stream):
        return workspace_matmul_kernel[grid](*args, num_warps=4)


def _reference(a, b):
    # Each program owns one (BLOCK, BLOCK) tile of the score matrix, so the
    # softmax is normalised per tile, not across the whole 512-wide row.
    scores = a.to(torch.float32) @ b.to(torch.float32)
    tiles = scores.view(SIZE, GRID, BLOCK)
    return torch.softmax(tiles, dim=2).view(SIZE, SIZE)


def _assert_close(c, a, b):
    torch.testing.assert_close(c, _reference(a, b), atol=2e-2, rtol=2e-2)


def _workspace_bytes(kernel):
    size = getattr(kernel.metadata, "workspace_size", 0)
    assert size > 0, "kernel no longer requests a workspace; this regression cannot cover the launcher"
    # The launcher allocates one block per program, so the buffer the allocator
    # actually hands out is workspace_size * grid.
    return size * GRID * GRID


def _churn(size, value):
    # Same size as the launcher workspace, so the allocator can satisfy it from
    # the block that was just released.
    return torch.full((size,), value, device=DEV, dtype=torch.uint8)


def _assert_untouched(tensors, value):
    # Any byte a still-running kernel wrote into a reused block shows up here.
    expected = torch.full((tensors[0].numel(),), value, device=DEV, dtype=torch.uint8)
    for index, tensor in enumerate(tensors):
        assert torch.equal(tensor, expected), (
            f"workspace kernel wrote into a block that was already reused (churn tensor {index})"
        )


def test_workspace_is_non_zero():
    a = torch.randn(SIZE, SIZE, device=DEV, dtype=torch.float16)
    b = torch.randn(SIZE, SIZE, device=DEV, dtype=torch.float16)
    c = torch.empty(SIZE, SIZE, device=DEV, dtype=torch.float32)
    kernel = _launch(a, b, c)
    _workspace_bytes(kernel)
    torch.npu.synchronize()
    _assert_close(c, a, b)


def test_workspace_outlives_async_submission():
    """Allocate over the workspace block before the queued kernel has run."""
    a = torch.randn(SIZE, SIZE, device=DEV, dtype=torch.float16)
    b = torch.randn(SIZE, SIZE, device=DEV, dtype=torch.float16)
    c = torch.empty(SIZE, SIZE, device=DEV, dtype=torch.float32)
    kernel = _launch(a, b, c)
    # No synchronize in between: the allocation is queued behind the launch and
    # the allocator is free to hand the workspace block back to it.
    churn = _churn(_workspace_bytes(kernel), 7)
    torch.npu.synchronize()
    _assert_close(c, a, b)
    _assert_untouched([churn], 7)


def test_workspace_survives_side_stream():
    """The block must be retired on the stream the kernel was queued on."""
    side = torch.npu.Stream()
    a = torch.randn(SIZE, SIZE, device=DEV, dtype=torch.float16)
    b = torch.randn(SIZE, SIZE, device=DEV, dtype=torch.float16)
    c = torch.empty(SIZE, SIZE, device=DEV, dtype=torch.float32)
    # The inputs are produced on the default stream; the side stream has to
    # wait for them before the kernel reads them.
    side.wait_stream(torch.npu.current_stream())
    kernel = _launch(a, b, c, stream=side)
    churn = _churn(_workspace_bytes(kernel), 3)
    torch.npu.current_stream().wait_stream(side)
    torch.npu.synchronize()
    _assert_close(c, a, b)
    _assert_untouched([churn], 3)


def test_workspace_survives_pipelined_launches():
    """Keep the release thread behind the caller so blocks are freed in flight.

    Every iteration queues a kernel and then allocates a workspace-sized
    tensor. Once the pipeline is full, the workspace of an earlier iteration is
    released while later kernels are still queued; if the launcher frees it
    without associating it with the launch stream, the allocator hands that
    live block to the churn tensor and the kernel overwrites it.
    """
    a = torch.randn(SIZE, SIZE, device=DEV, dtype=torch.float16)
    b = torch.randn(SIZE, SIZE, device=DEV, dtype=torch.float16)
    c = torch.empty(SIZE, SIZE, device=DEV, dtype=torch.float32)
    kernel = _launch(a, b, c)
    size = _workspace_bytes(kernel)
    torch.npu.synchronize()

    churn = []
    for _ in range(ITERATIONS):
        _launch(a, b, c)
        churn.append(_churn(size, 9))
    torch.npu.synchronize()
    _assert_close(c, a, b)
    _assert_untouched(churn, 9)


def _pinned_workspace_block(size):
    """Return the address of an exact-size block the allocator just freed.

    The fill is synchronized before the block is released so the free has no
    pending stream work: the block then goes straight back to the pool and is
    the only exact-size block the next allocation can take. Without that
    synchronization the freed block is parked behind a fill event and the
    launcher may allocate a different block, which makes the oracle flaky.

    Returns the address of the block that was just returned to the pool.
    """
    torch.npu.synchronize()
    torch.npu.empty_cache()
    block = torch.full((size,), 0xAB, device=DEV, dtype=torch.uint8)
    torch.npu.synchronize()
    address = block.data_ptr()
    del block
    return address


@pytest.mark.skipif(
    os.environ.get("PYTORCH_NO_NPU_MEMORY_CACHING", "0") not in ("", "0"),
    reason="the block-reuse oracle requires the caching allocator",
)
@pytest.mark.skipif(
    os.environ.get("TASK_QUEUE_ENABLE") == "0"
    or os.environ.get("TRITON_ENABLE_TASKQUEUE") == "0"
    or os.environ.get("ASCEND_LAUNCH_BLOCKING", "0") not in ("", "0"),
    reason="the synchronous launcher completes the kernel before returning",
)
def test_workspace_block_not_recycled_before_retire():
    """The launcher must not return its workspace block before retirement.

    The kernel only reads the workspace, so its bytes cannot expose a stale
    pointer. The caching allocator can: pin one exact-size block, free it,
    launch, then request the same size. A launcher that drops the temporary
    workspace before the kernel retires hands that pinned block straight back;
    a launcher that owns it through submission cannot.
    """
    a = torch.randn(SIZE, SIZE, device=DEV, dtype=torch.float16)
    b = torch.randn(SIZE, SIZE, device=DEV, dtype=torch.float16)
    c = torch.empty(SIZE, SIZE, device=DEV, dtype=torch.float32)
    size = _workspace_bytes(_launch(a, b, c))
    torch.npu.synchronize()

    # Control: the allocator must recycle a pinned exact-size block. Without
    # this, a pass could just mean the setup never reuses blocks at all.
    addr = _pinned_workspace_block(size)
    probe = torch.empty((size,), device=DEV, dtype=torch.uint8)
    assert probe.data_ptr() == addr, "setup invalid: allocator did not recycle the pinned block"
    del probe

    addr = _pinned_workspace_block(size)
    _launch(a, b, c)
    probe = torch.empty((size,), device=DEV, dtype=torch.uint8)
    assert probe.data_ptr() != addr, (
        "launcher returned the workspace block to the allocator before the kernel retired it"
    )
    torch.npu.synchronize()
    _assert_close(c, a, b)


@pytest.mark.skipif(
    os.environ.get("TASK_QUEUE_ENABLE") == "2",
    reason="task-queue mode 2 aborts graph capture on torch_npu",
)
def test_workspace_survives_graph_replay():
    """Capture once, replay three times; functional coverage, not an oracle."""
    a = torch.randn(SIZE, SIZE, device=DEV, dtype=torch.float16)
    b = torch.randn(SIZE, SIZE, device=DEV, dtype=torch.float16)
    c = torch.empty(SIZE, SIZE, device=DEV, dtype=torch.float32)
    # Build and warm the kernel before capture so capture does not JIT-compile.
    _launch(a, b, c)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        _launch(a, b, c)
    for _ in range(3):
        c.zero_()
        graph.replay()
        torch.npu.synchronize()
        _assert_close(c, a, b)


@pytest.mark.parametrize("cache_off", [False, True], ids=["caching-allocator", "no-caching-allocator"])
def test_workspace_survives_async_launch(cache_off):
    """Replay the pipelined launch in a fresh interpreter.

    ``PYTORCH_NO_NPU_MEMORY_CACHING`` is read once into a static, so the
    cache-off configuration needs its own process. Cache-off is also where a
    stale workspace write is no longer masked by pool reuse.
    """
    env = dict(os.environ)
    env["PYTORCH_NO_NPU_MEMORY_CACHING"] = "1" if cache_off else "0"
    env["TRITON_WORKSPACE_CHILD"] = "1"
    # The child imports triton from wherever this process resolved it, so carry
    # the resolved sys.path over instead of re-deriving it.
    env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)
    result = subprocess.run([sys.executable, __file__], env=env, capture_output=True, text=True, timeout=1800)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "WORKSPACE_ASYNC_OK" in result.stdout


def _child_main():
    a = torch.randn(SIZE, SIZE, device=DEV, dtype=torch.float16)
    b = torch.randn(SIZE, SIZE, device=DEV, dtype=torch.float16)
    c = torch.empty(SIZE, SIZE, device=DEV, dtype=torch.float32)
    kernel = _launch(a, b, c)
    size = _workspace_bytes(kernel)
    torch.npu.synchronize()

    churn = []
    for _ in range(ITERATIONS):
        _launch(a, b, c)
        churn.append(_churn(size, 5))
    torch.npu.synchronize()
    _assert_close(c, a, b)
    _assert_untouched(churn, 5)
    print("WORKSPACE_ASYNC_OK")


if __name__ == "__main__":
    _child_main()
