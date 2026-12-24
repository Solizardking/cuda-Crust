"""CUDA host execution model: contexts, streams, device buffers with
allocation lifetimes, events, and in-flight launches with disjoint
mutable partitions.

This is the cuda-crust model module, written in the pattern of the
Crust toolchain's `chains/` package (one module per target: Lean
model text, a Python mirror, an ABSTRACTS list, SIMP_DEFS). It is an
original model of the CUDA host runtime discipline exercised by the
cuda-rust stack (cuda-core allocations and access leases, cuda-async
lazy operations and completion-bound retirement) — it models that
discipline; it is not a translation of any cuda-rust source file.

Abstracts away: device addresses and element types, allocation owner
kinds (synchronous / stream-ordered / borrowed / foreign), graphs,
the flag-write completion reactor, driver error codes, and all
device-side kernel execution. What is modeled is the host-side
lifetime and ordering discipline: a buffer is never freed under a
live borrow, a launch's mutable partitions are pairwise disjoint,
borrows are held across a launch until it completes, and an event
completes only after the work enqueued before it on its stream.
"""

import copy

NAME = "cuda"
DISPLAY = "CUDA host runtime"
NAMESPACE = "Crust.Cuda"
ABSTRACTS = ("device addresses, element types, allocation owner kinds, "
             "CUDA graphs, the completion reactor, driver errors and "
             "device-side kernel execution are abstracted away; the "
             "model tracks contexts, buffer liveness and borrows, and "
             "per-stream sequence frontiers only")

MODEL_LEAN = "namespace Crust.Cuda\n\n/-- A device buffer reduced to what this model tracks: the owning\n    context id, the byte size, liveness, and the ids of the launches\n    that currently borrow it. The device address, the element type and\n    the allocation's owner kind (synchronous / stream-ordered /\n    borrowed / foreign) are abstracted away. -/\nstructure Buffer where\n  ctx : Nat\n  size : Nat\n  alive : Bool\n  borrows : List Nat\nderiving DecidableEq, Repr\n\n/-- A stream reduced to its owning context and two sequence counters:\n    `nextSeq` counts the work items (launches and events) enqueued on\n    the stream so far, `doneSeq` counts the leading items that have\n    completed. Stream order is total: item `k` has completed exactly\n    when `k < doneSeq`. -/\nstructure StreamS where\n  ctx : Nat\n  nextSeq : Nat\n  doneSeq : Nat\nderiving DecidableEq, Repr\n\n/-- An event recorded on a stream at sequence position `seq`. The\n    event completes once every item enqueued before it on that stream\n    has completed, i.e. when `seq < doneSeq` of its stream. -/\nstructure EventR where\n  stream : Nat\n  seq : Nat\nderiving DecidableEq, Repr\n\n/-- A kernel launch enqueued on a stream at sequence position `seq`.\n    `parts` is the launch's partition list: (buffer id, is-write)\n    pairs. Mutable partitions must be pairwise disjoint; the borrows\n    they create are held until the launch completes. -/\nstructure LaunchR where\n  stream : Nat\n  seq : Nat\n  parts : List (Nat × Bool)\nderiving DecidableEq, Repr\n\n/-- The modeled host state: live context ids plus buffers, streams,\n    events and launches, each addressed by its list index. Ids are\n    never reused (the lists are append-only), so a freed buffer id can\n    never silently come back as a different allocation. -/\nstructure State where\n  contexts : List Nat\n  buffers : List Buffer\n  streams : List StreamS\n  events : List EventR\n  launches : List LaunchR\nderiving DecidableEq, Repr\n\ndef emptyState : State :=\n  { contexts := [], buffers := [], streams := [], events := [], launches := [] }\n\ndef getBuf (st : State) (b : Nat) : Buffer := st.buffers.getD b ⟨0, 0, false, []⟩\n\ndef setBuf (st : State) (b : Nat) (buf : Buffer) : State :=\n  { st with buffers := st.buffers.set b buf }\n\ndef getStream (st : State) (s : Nat) : StreamS := st.streams.getD s ⟨0, 0, 0⟩\n\ndef setStream (st : State) (s : Nat) (strm : StreamS) : State :=\n  { st with streams := st.streams.set s strm }\n\ndef getLaunch (st : State) (lid : Nat) : LaunchR := st.launches.getD lid ⟨0, 0, []⟩\n\ndef getEvent (st : State) (eid : Nat) : EventR := st.events.getD eid ⟨0, 0⟩\n\n/-- A launch has completed once its stream has completed past the\n    launch's sequence position. -/\ndef launchDone (st : State) (lid : Nat) : Bool :=\n  (getLaunch st lid).seq < (getStream st (getLaunch st lid).stream).doneSeq\n\n/-- An event has completed once its stream has completed past the\n    event's sequence position. -/\ndef eventDone (st : State) (eid : Nat) : Bool :=\n  (getEvent st eid).seq < (getStream st (getEvent st eid).stream).doneSeq\n\n/-- The borrows of a buffer that are still live: those whose launch\n    has not completed. A completed launch's borrow no longer pins the\n    buffer (the runtime retires it against the completion event). -/\ndef liveBorrows (st : State) (b : Nat) : List Nat :=\n  (getBuf st b).borrows.filter (fun lid => !launchDone st lid)\n\n/-- Allocate a buffer of `size` bytes in context `ctx`. Fails unless\n    the context is live. The new buffer's id is its list index. -/\ndef alloc (st : State) (ctx size : Nat) : Option State :=\n  if st.contexts.contains ctx = true then\n    some { st with buffers := st.buffers ++\n      [{ ctx := ctx, size := size, alive := true, borrows := [] }] }\n  else none\n\n/-- Open a stream in context `ctx`. Fails unless the context is live. -/\ndef newStream (st : State) (ctx : Nat) : Option State :=\n  if st.contexts.contains ctx = true then\n    some { st with streams := st.streams ++\n      [{ ctx := ctx, nextSeq := 0, doneSeq := 0 }] }\n  else none\n\n/-- Free a buffer. Refused while the buffer carries any live borrow\n    (a launch that borrowed it has not completed) — the modeled form\n    of the runtime's completion-bound retirement: memory is never\n    released while accepted work may still touch it. Also refused for\n    a buffer that is not alive. -/\ndef free (st : State) (b : Nat) : Option State :=\n  if (getBuf st b).alive = true then\n    if liveBorrows st b = [] then\n      some (setBuf st b { getBuf st b with alive := false, borrows := [] })\n    else none\n  else none\n\n/-- Two partitions conflict when they name the same buffer and at\n    least one of them writes. Read/read sharing is fine. -/\ndef conflict (a b : Nat × Bool) : Bool := (a.1 == b.1) && (a.2 || b.2)\n\n/-- A partition list is launchable when no element conflicts with a\n    later element: mutable partitions are pairwise disjoint and no\n    buffer appears both as a write partition and as any other\n    partition. -/\ndef noConflict : List (Nat × Bool) → Bool\n  | [] => true\n  | p :: rest => (rest.all (fun q => !conflict p q)) && noConflict rest\n\n/-- Does launch `l` borrow buffer `b` for writing? -/\ndef partWrite (l : LaunchR) (b : Nat) : Bool :=\n  match l.parts.find? (fun p => p.1 == b) with\n  | some p => p.2\n  | none => false\n\n/-- Cross-stream exclusion, mirroring the runtime's access leases: a\n    new partition on stream `s` conflicts with a live borrow of the\n    same buffer held by a launch on a DIFFERENT stream when either\n    side writes. Same-stream borrows serialize in stream order and\n    never conflict. -/\ndef crossOk (st : State) (s : Nat) (p : Nat × Bool) : Bool :=\n  (getBuf st p.1).borrows.all (fun lid =>\n    let l := getLaunch st lid\n    if launchDone st lid = true then true\n    else if l.stream == s then true\n    else !(p.2 || partWrite l p.1))\n\n/-- One partition is acceptable: the buffer is alive, lives in the\n    stream's context, and passes cross-stream exclusion. -/\ndef partOk (st : State) (s : Nat) (p : Nat × Bool) : Bool :=\n  (getBuf st p.1).alive && ((getBuf st p.1).ctx == (getStream st s).ctx)\n    && crossOk st s p\n\n/-- A launch is acceptable when the stream exists, its partitions\n    are pairwise non-conflicting, and every partition is acceptable. -/\ndef launchOk (st : State) (s : Nat) (parts : List (Nat × Bool)) : Bool :=\n  noConflict parts && (decide (s < st.streams.length) && parts.all (partOk st s))\n\ndef addBorrow (st : State) (lid : Nat) (b : Nat) : State :=\n  setBuf st b { getBuf st b with borrows := (getBuf st b).borrows ++ [lid] }\n\n/-- Enqueue a launch of partitions `parts` on stream `s`. Refused\n    unless `launchOk`. On success the launch takes the stream's next\n    sequence position, and every partition's buffer records a borrow\n    under the new launch id — the borrow is held across the launch,\n    until the launch completes. -/\ndef launch (st : State) (s : Nat) (parts : List (Nat × Bool)) : Option State :=\n  if launchOk st s parts = true then\n    let lid := st.launches.length\n    let seq := (getStream st s).nextSeq\n    let st1 : State := { st with launches := st.launches ++\n      [{ stream := s, seq := seq, parts := parts }] }\n    let strm := getStream st1 s\n    let st2 := setStream st1 s { strm with nextSeq := strm.nextSeq + 1 }\n    some (parts.foldl (fun acc p => addBorrow acc lid p.1) st2)\n  else none\n\n/-- Record an event on stream `s` at the stream's next sequence\n    position. The event completes after all work enqueued before it\n    on the stream. -/\ndef recordEvent (st : State) (s : Nat) : Option State :=\n  if decide (s < st.streams.length) = true then\n    let seq := (getStream st s).nextSeq\n    let st1 : State := { st with events := st.events ++\n      [{ stream := s, seq := seq }] }\n    let strm := getStream st1 s\n    some (setStream st1 s { strm with nextSeq := strm.nextSeq + 1 })\n  else none\n\n/-- Drop a buffer's borrows held by launches on stream `s`. -/\ndef clearBorrows (st : State) (s : Nat) (buf : Buffer) : Buffer :=\n  { buf with borrows := buf.borrows.filter (fun lid => decide ((getLaunch st lid).stream ≠ s)) }\n\n/-- Synchronize stream `s`: every enqueued item completes, in order.\n    Borrows held by launches on `s` are released (those launches are\n    complete now); borrows of other streams' launches are untouched. -/\ndef syncStream (st : State) (s : Nat) : State :=\n  let strm := getStream st s\n  let st1 := setStream st s { strm with doneSeq := strm.nextSeq }\n  { st1 with buffers := st1.buffers.map (clearBorrows st1 s) }\n\n/-- Guard lemma: a successful free means the buffer had no live\n    borrows at the moment of the free. -/\ntheorem free_some_live_borrows (st : State) (b : Nat) (st' : State)\n    (h : free st b = some st') : liveBorrows st b = [] := by\n  by_cases ha : (getBuf st b).alive = true\n  · by_cases hb : liveBorrows st b = []\n    · exact hb\n    · simp [free, ha, hb] at h\n  · simp [free, ha] at h\n\n/-- Guard lemma (engine form): `launchOk` includes the pairwise\n    non-conflict check on the partition list. -/\ntheorem launchOk_noConflict {st : State} {s : Nat} {parts : List (Nat × Bool)}\n    (h : launchOk st s parts = true) : noConflict parts = true := by\n  unfold launchOk at h\n  exact (Bool.and_eq_true_iff.mp h).1\n\n/-- Guard lemma: a successful launch means its mutable partitions\n    were pairwise disjoint (no partition conflicts with another). -/\ntheorem launch_some_noConflict (st : State) (s : Nat)\n    (parts : List (Nat × Bool)) (st' : State)\n    (h : launch st s parts = some st') : noConflict parts = true := by\n  by_cases hc : launchOk st s parts = true\n  · exact launchOk_noConflict hc\n  · simp [launch, hc] at h\n\n/-- Guard lemma: event completion implies launched work completed.\n    If an event recorded on a stream completes, then every launch\n    enqueued on that stream at or before the event's sequence\n    position has completed too — stream order is total, so the\n    completion frontier that passed the event passed the launch. -/\ntheorem event_done_launch_done (st : State) (lid eid : Nat)\n    (hs : (getLaunch st lid).stream = (getEvent st eid).stream)\n    (hle : (getLaunch st lid).seq ≤ (getEvent st eid).seq)\n    (h : eventDone st eid = true) : launchDone st lid = true := by\n  have h' : (getEvent st eid).seq\n      < (getStream st (getEvent st eid).stream).doneSeq := of_decide_eq_true h\n  rw [← hs] at h'\n  have h2 : (getLaunch st lid).seq\n      < (getStream st (getLaunch st lid).stream).doneSeq :=\n    Nat.lt_of_le_of_lt hle h'\n  exact decide_eq_true h2\n\n/-- Worked-example base state: one context (0) and one stream (0) in\n    it, nothing allocated. The `.crust` specs and the Python mirror\n    exercise exactly these builders. -/\ndef base : State :=\n  { contexts := [0], buffers := [],\n    streams := [{ ctx := 0, nextSeq := 0, doneSeq := 0 }],\n    events := [], launches := [] }\n\ndef stAlloc : Option State := alloc base 0 64\n\ndef stTwoBufs : Option State := stAlloc >>= (fun st => alloc st 0 32)\n\ndef stLaunched : Option State := stAlloc >>= (fun st => launch st 0 [(0, true)])\n\ndef stEvented : Option State := stLaunched >>= (fun st => recordEvent st 0)\n\ndef stFreed : Option State := stAlloc >>= (fun st => free st 0)\n\nend Crust.Cuda\n"

SIMP_DEFS = ["alloc", "free", "launch", "recordEvent", "syncStream",
             "launchOk", "noConflict", "liveBorrows", "launchDone",
             "eventDone", "getBuf", "getStream", "getLaunch", "getEvent"]

# ---------------------------------------------------------------- state
# Buffers, streams, events and launches are plain dicts in lists,
# addressed by list index, exactly as in the Lean model. A missing
# index reads as the zero default, exactly as `getD` does there.

_BUF0 = {"ctx": 0, "size": 0, "alive": False, "borrows": []}
_STR0 = {"ctx": 0, "nextSeq": 0, "doneSeq": 0}
_EVT0 = {"stream": 0, "seq": 0}
_LCH0 = {"stream": 0, "seq": 0, "parts": []}


def empty_state():
    return {"contexts": [], "buffers": [], "streams": [],
            "events": [], "launches": []}


def get_buf(st, b):
    return st["buffers"][b] if b < len(st["buffers"]) else dict(_BUF0)


def set_buf(st, b, buf):
    if b < len(st["buffers"]):
        st["buffers"][b] = buf
    return st


def get_stream(st, s):
    return st["streams"][s] if s < len(st["streams"]) else dict(_STR0)


def set_stream(st, s, strm):
    if s < len(st["streams"]):
        st["streams"][s] = strm
    return st


def get_launch(st, lid):
    return st["launches"][lid] if lid < len(st["launches"]) else {
        "stream": 0, "seq": 0, "parts": []}


def get_event(st, eid):
    return st["events"][eid] if eid < len(st["events"]) else dict(_EVT0)


def launch_done(st, lid):
    l = get_launch(st, lid)
    return l["seq"] < get_stream(st, l["stream"])["doneSeq"]


def event_done(st, eid):
    e = get_event(st, eid)
    return e["seq"] < get_stream(st, e["stream"])["doneSeq"]


def live_borrows(st, b):
    return [lid for lid in get_buf(st, b)["borrows"]
            if not launch_done(st, lid)]


# ------------------------------------------------------------ operations
# Each operation takes and returns a state (or None for refusal),
# mirroring the Lean `Option State` transitions. Inputs are not
# mutated.

def alloc(st, ctx, size):
    if ctx not in st["contexts"]:
        return None
    st = copy.deepcopy(st)
    st["buffers"].append({"ctx": ctx, "size": size, "alive": True,
                           "borrows": []})
    return st


def new_stream(st, ctx):
    if ctx not in st["contexts"]:
        return None
    st = copy.deepcopy(st)
    st["streams"].append({"ctx": ctx, "nextSeq": 0, "doneSeq": 0})
    return st


def free(st, b):
    if get_buf(st, b)["alive"] is not True:
        return None
    if live_borrows(st, b) != []:
        return None
    st = copy.deepcopy(st)
    buf = dict(get_buf(st, b))
    buf["alive"] = False
    buf["borrows"] = []
    return set_buf(st, b, buf)


def conflict(a, b):
    return a[0] == b[0] and (a[1] or b[1])


def no_conflict(parts):
    parts = list(parts)
    for i, p in enumerate(parts):
        for q in parts[i + 1:]:
            if conflict(p, q):
                return False
    return True


def part_write(l, b):
    for p in l["parts"]:
        if p[0] == b:
            return p[1]
    return False


def cross_ok(st, s, p):
    for lid in get_buf(st, p[0])["borrows"]:
        l = get_launch(st, lid)
        if launch_done(st, lid):
            continue
        if l["stream"] == s:
            continue
        if p[1] or part_write(l, p[0]):
            return False
    return True


def part_ok(st, s, p):
    buf = get_buf(st, p[0])
    return (buf["alive"] is True
            and buf["ctx"] == get_stream(st, s)["ctx"]
            and cross_ok(st, s, p))


def launch_ok(st, s, parts):
    return (no_conflict(parts)
            and s < len(st["streams"])
            and all(part_ok(st, s, p) for p in parts))


def _add_borrow(st, lid, b):
    buf = dict(get_buf(st, b))
    buf["borrows"] = list(buf["borrows"]) + [lid]
    return set_buf(st, b, buf)


def launch(st, s, parts):
    parts = [tuple(p) for p in parts]
    if not launch_ok(st, s, parts):
        return None
    st = copy.deepcopy(st)
    lid = len(st["launches"])
    seq = get_stream(st, s)["nextSeq"]
    st["launches"].append({"stream": s, "seq": seq, "parts": parts})
    strm = dict(get_stream(st, s))
    strm["nextSeq"] = strm["nextSeq"] + 1
    st = set_stream(st, s, strm)
    for p in parts:
        st = _add_borrow(st, lid, p[0])
    return st


def record_event(st, s):
    if not (s < len(st["streams"])):
        return None
    st = copy.deepcopy(st)
    seq = get_stream(st, s)["nextSeq"]
    st["events"].append({"stream": s, "seq": seq})
    strm = dict(get_stream(st, s))
    strm["nextSeq"] = strm["nextSeq"] + 1
    return set_stream(st, s, strm)


def sync_stream(st, s):
    st = copy.deepcopy(st)
    strm = dict(get_stream(st, s))
    strm["doneSeq"] = strm["nextSeq"]
    st = set_stream(st, s, strm)
    for i, buf in enumerate(st["buffers"]):
        nb = dict(buf)
        nb["borrows"] = [lid for lid in buf["borrows"]
                         if get_launch(st, lid)["stream"] != s]
        st["buffers"][i] = nb
    return st


# ------------------------------------------------------- worked examples
# The same builders the Lean model defines (base, stAlloc, stTwoBufs,
# stLaunched, stEvented, stFreed); the mirror tests exercise these.

def base():
    return {"contexts": [0], "buffers": [],
            "streams": [{"ctx": 0, "nextSeq": 0, "doneSeq": 0}],
            "events": [], "launches": []}


def st_alloc():
    return alloc(base(), 0, 64)


def st_two_bufs():
    st = st_alloc()
    return None if st is None else alloc(st, 0, 32)


def st_launched():
    st = st_alloc()
    return None if st is None else launch(st, 0, [(0, True)])


def st_evented():
    st = st_launched()
    return None if st is None else record_event(st, 0)


def st_freed():
    st = st_alloc()
    return None if st is None else free(st, 0)
