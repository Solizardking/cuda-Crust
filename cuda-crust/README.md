# cuda-crust

**Model-level formal verification for the CUDA host runtime and the
kernel launch boundary, in Crust.**

cuda-crust is the Crust rewrite of the cuda-rust stack: it takes the
host-side discipline that NVIDIA's cuda-rust implements in Rust —
device-buffer allocation lifetimes, access leases across streams,
completion-bound retirement, stream-ordered events, and the launch
boundary where mutable buffers are partitioned disjointly and their
borrows are held while GPU work is in flight — and re-expresses that
discipline as a small Lean execution model with Crust proof specs
over it, discharged by the Lean kernel into verifiable receipts.

It follows the Crust toolchain's chains pattern (one target module:
Lean model + Python mirror + an explicit list of what the model
abstracts away), aimed at a fifth target, `cuda`, alongside Solana,
Bitcoin, Ethereum, and Zcash.

## Claim ceiling — read this first

Everything in this repository is **model-level**. The Lean model is
an original, deliberately small abstraction of the CUDA host
runtime's lifetime and ordering discipline. A kernel-checked
obligation is a statement about *that model*, never about:

- any deployed CUDA program, driver, or GPU;
- PTX, SASS, cubin, or any other generated code — cuda-crust has no
  codegen backend and emits no GPU code;
- the cuda-rust implementation itself — no cuda-rust source is
  copied here (see NOTICE), and no correspondence between the model
  and the Rust code is claimed beyond the design discipline both
  describe;
- actual GPU execution — nothing here runs on, or even talks to, a
  GPU or a CUDA driver.

The specs carry the `model-level` fidelity label, the only label the
Crust compiler will mint for a chain spec, and the receipts record
exactly which kernel runs back each obligation.

## Layout

```
cuda-crust/
├── README.md                  this file
├── LICENSE                    proprietary, (c) 2026 Solana Clawd
├── NOTICE                     originality / upstream-study notice
├── check.sh                   re-runs every check below; nonzero on failure
├── model/
│   ├── Cuda.lean              the Lean host execution model (Crust.Cuda)
│   ├── cuda.py                the model module: MODEL_LEAN, Python mirror,
│   │                          ABSTRACTS, SIMP_DEFS (chains/ pattern)
│   └── test_mirror.py         mirror agreement tests (agreement, not proof)
├── specs/
│   ├── alloc_lifetime.crust   buffer lifetimes: no free under a live
│   │                          borrow, no use after free
│   ├── stream_ordering.crust  events: completion covers prior launches
│   ├── launch_boundary.crust  disjoint mutable partitions; borrows held
│   │                          across the launch until completion
│   ├── compile_obligations.py local crust/obligations/v1 compiler (below)
│   └── *.obligations.json     compiled obligation manifests
├── tools/
│   └── prove.py               local-kernel prover; mints the receipts
└── receipts/
    └── *.receipt.json         crust/verification-receipt/v1 documents
```

## The model

`model/Cuda.lean` (namespace `Crust.Cuda`) models:

- **state** — live context ids; buffers (owning context, byte size,
  liveness, borrow list); streams (owning context plus `nextSeq` /
  `doneSeq` sequence frontiers); events and launches (stream +
  sequence position; launches also carry their partition list).
  Buffers, streams, events, and launches are addressed by append-only
  list index, so ids are never reused.
- **operations** — `alloc` / `newStream` (refused outside a live
  context), `free` (refused while any borrow is live, and on a dead
  buffer), `launch` (refused unless the stream exists, partitions
  are pairwise non-conflicting, every partition's buffer is alive and
  in the stream's context, and cross-stream exclusion holds),
  `recordEvent`, and `syncStream` (advances the completion frontier
  and releases that stream's borrows).
- **guard lemmas, proved in the model file** —
  `free_some_live_borrows` (a successful free had no live borrows),
  `launch_some_noConflict` (a successful launch had pairwise
  non-conflicting partitions), and `event_done_launch_done` (event
  completion implies every earlier launch on the stream completed).

What the model abstracts away is listed in `model/cuda.py` as
`ABSTRACTS`: device addresses and element types, allocation owner
kinds, CUDA graphs, the completion reactor, driver errors, and all
device-side kernel execution.

The Python mirror in `model/cuda.py` implements the same transitions;
`model/test_mirror.py` runs it through the same worked examples the
Lean obligations decide over, plus the cross-stream and context
rules. Mirror agreement is reported as *agreement*, never as proof.

## The specs

Three `.crust` specs in the toolchain's spec format (`spec` block,
`chain cuda;`, obligations carrying Lean propositions verbatim with
provided tactic proofs), 8 obligations in total:

| spec | obligations |
| --- | --- |
| `alloc_lifetime` | `free_refused_while_borrowed`, `freed_buffer_not_launchable` (both `by decide` over worked examples), `free_requires_no_live_borrows` (general, via the model's guard lemma) |
| `stream_ordering` | `event_completion_covers_launch` (general, via the model's guard lemma), `event_completes_after_sync` (`by decide`) |
| `launch_boundary` | `overlapping_partitions_rejected`, `borrows_held_across_launch` (both `by decide`), `launch_requires_disjoint_partitions` (general, via the model's guard lemma) |

### Why there is a local obligations compiler

The stock Crust compiler refuses the `cuda` chain today
(`unknown chain 'cuda' (expected one of ['solana', 'bitcoin',
'ethereum', 'zcash'])` — its chain tuple is fixed), and the toolchain
is not edited from this repository. `specs/compile_obligations.py`
therefore compiles the specs to `crust/obligations/v1` manifests
locally, following the toolchain's schema exactly and importing the
toolchain's own `statement_sha256` so the statement-pinning rule
cannot drift. It refuses any fidelity label other than
`model-level`, exactly as the stock compiler does.

### Receipts

`tools/prove.py` discharges each obligation against the local Lean
kernel, in the toolchain prover's order (provided proof, then
`decide` / `simp` / `omega`), deriving every verdict only from the
Lean exit code over the canonical artifact (model module + theorem +
`#print axioms`), and reading the axiom list back from the same run.
Receipts are `crust/verification-receipt/v1` documents in the
toolchain's shape, with kernel-check evidence records built by the
toolchain's own conformance helpers. `summary.verified` is true only
when every obligation in the spec proved.

## Phase plan

- **Phase 1 (this scaffold)** — the CUDA host execution model, the
  three specs above, local obligations compilation, and local-kernel
  receipts. Done, and re-checkable end to end with `./check.sh`.
- **Phase 2** — the kernel launch boundary in depth: partition
  refinements (sub-buffer views and split points), multi-launch
  pipelines with cross-stream event waits, and graph capture as a
  modeled operation. Specs first, kernel-checked the same way.
- **Later, separately approved** — toolchain integration: adding
  `cuda` as a fifth chain in the Crust toolchain itself (chain
  module, spec-parser tuple, prover corpus + gate), so the stock
  `crust compile / prove / verify` commands handle these specs
  directly. That is an edit to the Crust repository and lands only
  on its own approval.

## Running the checks

```
./check.sh
```

This re-runs, in order: Lean elaboration of the model; the
MODEL_LEAN sync check; the Python mirror agreement tests; a fresh
obligations compile compared against the committed manifests; and a
fresh kernel prove compared against the committed receipts. It exits
nonzero on any failure or drift. Requirements: the pinned Lean
4.36.0 (`~/.elan/bin/lean`) and the Crust toolchain checkout for its
schema helpers (`CRUST_HOME`, default `~/workspace/dionysus-lang`) —
used read-only.
