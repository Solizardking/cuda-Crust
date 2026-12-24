"""Mirror agreement tests for the CUDA host model.

Runs the Python mirror in model/cuda.py through the same worked
examples the Lean model's `.crust` obligations decide over, plus the
cross-stream and context rules, and checks the outcomes agree. This
is differential agreement between two implementations of one model —
reported as agreement, never as proof. The proof obligations live in
specs/ and are discharged by the Lean kernel (see receipts/).

Run: python3 model/test_mirror.py  (exit 0 iff every check passes)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cuda as M

CHECKS = 0


def check(cond, label):
    global CHECKS
    CHECKS += 1
    if not cond:
        raise AssertionError(f"check {CHECKS} failed: {label}")
    print(f"ok {CHECKS:2d} - {label}")


def main():
    # Worked-example builders (same scenarios as the Lean obligations).
    st = M.st_alloc()
    check(st is not None and M.get_buf(st, 0)["alive"] is True
          and M.get_buf(st, 0)["size"] == 64,
          "alloc: buffer 0 alive, 64 bytes")

    st = M.st_launched()
    check(st is not None and M.get_buf(st, 0)["borrows"] == [0],
          "launch: borrow of launch 0 recorded on buffer 0")
    check(M.free(st, 0) is None,
          "free refused while the borrowing launch is in flight")
    check(M.live_borrows(st, 0) == [0],
          "liveBorrows: launch 0 still live before sync")

    st_sync = M.sync_stream(st, 0)
    check(M.get_buf(st_sync, 0)["borrows"] == [],
          "sync: borrows held by the stream's launches are released")
    check(M.live_borrows(st_sync, 0) == [],
          "liveBorrows: none live after sync")
    check(M.free(st_sync, 0) is not None,
          "free succeeds once the borrowing launch completed")

    st = M.st_freed()
    check(st is not None and M.get_buf(st, 0)["alive"] is False,
          "free: buffer 0 no longer alive")
    check(M.launch(st, 0, [(0, True)]) is None,
          "launch refused on a freed buffer (no use after free)")
    check(M.free(st, 0) is None,
          "free refused on an already-freed buffer")

    st = M.st_two_bufs()
    check(M.launch(st, 0, [(0, True), (0, True)]) is None,
          "launch refused: two write partitions on one buffer")
    check(M.launch(st, 0, [(0, True), (0, False)]) is None,
          "launch refused: write partition overlaps a read partition")
    check(M.launch(st, 0, [(0, False), (0, False)]) is not None,
          "launch allowed: shared read partitions on one buffer")
    ok = M.launch(st, 0, [(0, True), (1, True)])
    check(ok is not None
          and M.get_buf(ok, 0)["borrows"] == [0]
          and M.get_buf(ok, 1)["borrows"] == [0],
          "launch allowed: disjoint write partitions, both borrowed")

    st = M.st_evented()
    check(M.event_done(st, 0) is False,
          "event not complete before the stream is synchronized")
    check(M.launch_done(st, 0) is False,
          "launch not complete before the stream is synchronized")
    st_sync = M.sync_stream(st, 0)
    check(M.event_done(st_sync, 0) is True,
          "event complete after sync")
    check(M.launch_done(st_sync, 0) is True,
          "launch enqueued before the event is complete after sync")

    # noConflict unit checks.
    check(M.no_conflict([]) is True, "noConflict: empty")
    check(M.no_conflict([(0, False), (0, False)]) is True,
          "noConflict: read/read sharing")
    check(M.no_conflict([(0, True), (0, False)]) is False,
          "noConflict: write overlaps read")
    check(M.no_conflict([(0, False), (1, True)]) is True,
          "noConflict: different buffers")

    # Cross-stream exclusion (the runtime's access-lease rule).
    st = M.new_stream(M.st_alloc(), 0)          # streams 0 and 1
    st = M.launch(st, 0, [(0, True)])           # write borrow on stream 0
    check(M.launch(st, 1, [(0, True)]) is None,
          "cross-stream: second write launch refused while first in flight")
    check(M.launch(st, 1, [(0, False)]) is None,
          "cross-stream: read launch refused against an in-flight write")
    check(M.launch(st, 0, [(0, True)]) is not None,
          "same-stream: a later launch serializes, no conflict")
    st2 = M.sync_stream(st, 0)
    check(M.launch(st2, 1, [(0, True)]) is not None,
          "cross-stream: launch allowed after the first stream syncs")

    # Context rules.
    check(M.alloc(M.base(), 9, 64) is None,
          "alloc refused in a non-live context")
    st = M.base()
    st["contexts"] = [0, 1]
    st = M.new_stream(st, 1)                    # stream 1 lives in ctx 1
    st = M.alloc(st, 0, 64)                     # buffer 0 lives in ctx 0
    check(M.launch(st, 1, [(0, True)]) is None,
          "launch refused: buffer and stream in different contexts")
    check(M.launch(st, 0, [(0, True)]) is not None,
          "launch allowed: buffer and stream in the same context")

    print(f"\nmirror agreement: {CHECKS} checks passed, 0 failed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
