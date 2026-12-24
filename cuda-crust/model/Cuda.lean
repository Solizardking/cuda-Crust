namespace Crust.Cuda

/-- A device buffer reduced to what this model tracks: the owning
    context id, the byte size, liveness, and the ids of the launches
    that currently borrow it. The device address, the element type and
    the allocation's owner kind (synchronous / stream-ordered /
    borrowed / foreign) are abstracted away. -/
structure Buffer where
  ctx : Nat
  size : Nat
  alive : Bool
  borrows : List Nat
deriving DecidableEq, Repr

/-- A stream reduced to its owning context and two sequence counters:
    `nextSeq` counts the work items (launches and events) enqueued on
    the stream so far, `doneSeq` counts the leading items that have
    completed. Stream order is total: item `k` has completed exactly
    when `k < doneSeq`. -/
structure StreamS where
  ctx : Nat
  nextSeq : Nat
  doneSeq : Nat
deriving DecidableEq, Repr

/-- An event recorded on a stream at sequence position `seq`. The
    event completes once every item enqueued before it on that stream
    has completed, i.e. when `seq < doneSeq` of its stream. -/
structure EventR where
  stream : Nat
  seq : Nat
deriving DecidableEq, Repr

/-- A kernel launch enqueued on a stream at sequence position `seq`.
    `parts` is the launch's partition list: (buffer id, is-write)
    pairs. Mutable partitions must be pairwise disjoint; the borrows
    they create are held until the launch completes. -/
structure LaunchR where
  stream : Nat
  seq : Nat
  parts : List (Nat × Bool)
deriving DecidableEq, Repr

/-- The modeled host state: live context ids plus buffers, streams,
    events and launches, each addressed by its list index. Ids are
    never reused (the lists are append-only), so a freed buffer id can
    never silently come back as a different allocation. -/
structure State where
  contexts : List Nat
  buffers : List Buffer
  streams : List StreamS
  events : List EventR
  launches : List LaunchR
deriving DecidableEq, Repr

def emptyState : State :=
  { contexts := [], buffers := [], streams := [], events := [], launches := [] }

def getBuf (st : State) (b : Nat) : Buffer := st.buffers.getD b ⟨0, 0, false, []⟩

def setBuf (st : State) (b : Nat) (buf : Buffer) : State :=
  { st with buffers := st.buffers.set b buf }

def getStream (st : State) (s : Nat) : StreamS := st.streams.getD s ⟨0, 0, 0⟩

def setStream (st : State) (s : Nat) (strm : StreamS) : State :=
  { st with streams := st.streams.set s strm }

def getLaunch (st : State) (lid : Nat) : LaunchR := st.launches.getD lid ⟨0, 0, []⟩

def getEvent (st : State) (eid : Nat) : EventR := st.events.getD eid ⟨0, 0⟩

/-- A launch has completed once its stream has completed past the
    launch's sequence position. -/
def launchDone (st : State) (lid : Nat) : Bool :=
  (getLaunch st lid).seq < (getStream st (getLaunch st lid).stream).doneSeq

/-- An event has completed once its stream has completed past the
    event's sequence position. -/
def eventDone (st : State) (eid : Nat) : Bool :=
  (getEvent st eid).seq < (getStream st (getEvent st eid).stream).doneSeq

/-- The borrows of a buffer that are still live: those whose launch
    has not completed. A completed launch's borrow no longer pins the
    buffer (the runtime retires it against the completion event). -/
def liveBorrows (st : State) (b : Nat) : List Nat :=
  (getBuf st b).borrows.filter (fun lid => !launchDone st lid)

/-- Allocate a buffer of `size` bytes in context `ctx`. Fails unless
    the context is live. The new buffer's id is its list index. -/
def alloc (st : State) (ctx size : Nat) : Option State :=
  if st.contexts.contains ctx = true then
    some { st with buffers := st.buffers ++
      [{ ctx := ctx, size := size, alive := true, borrows := [] }] }
  else none

/-- Open a stream in context `ctx`. Fails unless the context is live. -/
def newStream (st : State) (ctx : Nat) : Option State :=
  if st.contexts.contains ctx = true then
    some { st with streams := st.streams ++
      [{ ctx := ctx, nextSeq := 0, doneSeq := 0 }] }
  else none

/-- Free a buffer. Refused while the buffer carries any live borrow
    (a launch that borrowed it has not completed) — the modeled form
    of the runtime's completion-bound retirement: memory is never
    released while accepted work may still touch it. Also refused for
    a buffer that is not alive. -/
def free (st : State) (b : Nat) : Option State :=
  if (getBuf st b).alive = true then
    if liveBorrows st b = [] then
      some (setBuf st b { getBuf st b with alive := false, borrows := [] })
    else none
  else none

/-- Two partitions conflict when they name the same buffer and at
    least one of them writes. Read/read sharing is fine. -/
def conflict (a b : Nat × Bool) : Bool := (a.1 == b.1) && (a.2 || b.2)

/-- A partition list is launchable when no element conflicts with a
    later element: mutable partitions are pairwise disjoint and no
    buffer appears both as a write partition and as any other
    partition. -/
def noConflict : List (Nat × Bool) → Bool
  | [] => true
  | p :: rest => (rest.all (fun q => !conflict p q)) && noConflict rest

/-- Does launch `l` borrow buffer `b` for writing? -/
def partWrite (l : LaunchR) (b : Nat) : Bool :=
  match l.parts.find? (fun p => p.1 == b) with
  | some p => p.2
  | none => false

/-- Cross-stream exclusion, mirroring the runtime's access leases: a
    new partition on stream `s` conflicts with a live borrow of the
    same buffer held by a launch on a DIFFERENT stream when either
    side writes. Same-stream borrows serialize in stream order and
    never conflict. -/
def crossOk (st : State) (s : Nat) (p : Nat × Bool) : Bool :=
  (getBuf st p.1).borrows.all (fun lid =>
    let l := getLaunch st lid
    if launchDone st lid = true then true
    else if l.stream == s then true
    else !(p.2 || partWrite l p.1))

/-- One partition is acceptable: the buffer is alive, lives in the
    stream's context, and passes cross-stream exclusion. -/
def partOk (st : State) (s : Nat) (p : Nat × Bool) : Bool :=
  (getBuf st p.1).alive && ((getBuf st p.1).ctx == (getStream st s).ctx)
    && crossOk st s p

/-- A launch is acceptable when the stream exists, its partitions
    are pairwise non-conflicting, and every partition is acceptable. -/
def launchOk (st : State) (s : Nat) (parts : List (Nat × Bool)) : Bool :=
  noConflict parts && (decide (s < st.streams.length) && parts.all (partOk st s))

def addBorrow (st : State) (lid : Nat) (b : Nat) : State :=
  setBuf st b { getBuf st b with borrows := (getBuf st b).borrows ++ [lid] }

/-- Enqueue a launch of partitions `parts` on stream `s`. Refused
    unless `launchOk`. On success the launch takes the stream's next
    sequence position, and every partition's buffer records a borrow
    under the new launch id — the borrow is held across the launch,
    until the launch completes. -/
def launch (st : State) (s : Nat) (parts : List (Nat × Bool)) : Option State :=
  if launchOk st s parts = true then
    let lid := st.launches.length
    let seq := (getStream st s).nextSeq
    let st1 : State := { st with launches := st.launches ++
      [{ stream := s, seq := seq, parts := parts }] }
    let strm := getStream st1 s
    let st2 := setStream st1 s { strm with nextSeq := strm.nextSeq + 1 }
    some (parts.foldl (fun acc p => addBorrow acc lid p.1) st2)
  else none

/-- Record an event on stream `s` at the stream's next sequence
    position. The event completes after all work enqueued before it
    on the stream. -/
def recordEvent (st : State) (s : Nat) : Option State :=
  if decide (s < st.streams.length) = true then
    let seq := (getStream st s).nextSeq
    let st1 : State := { st with events := st.events ++
      [{ stream := s, seq := seq }] }
    let strm := getStream st1 s
    some (setStream st1 s { strm with nextSeq := strm.nextSeq + 1 })
  else none

/-- Drop a buffer's borrows held by launches on stream `s`. -/
def clearBorrows (st : State) (s : Nat) (buf : Buffer) : Buffer :=
  { buf with borrows := buf.borrows.filter (fun lid => decide ((getLaunch st lid).stream ≠ s)) }

/-- Synchronize stream `s`: every enqueued item completes, in order.
    Borrows held by launches on `s` are released (those launches are
    complete now); borrows of other streams' launches are untouched. -/
def syncStream (st : State) (s : Nat) : State :=
  let strm := getStream st s
  let st1 := setStream st s { strm with doneSeq := strm.nextSeq }
  { st1 with buffers := st1.buffers.map (clearBorrows st1 s) }

/-- Guard lemma: a successful free means the buffer had no live
    borrows at the moment of the free. -/
theorem free_some_live_borrows (st : State) (b : Nat) (st' : State)
    (h : free st b = some st') : liveBorrows st b = [] := by
  by_cases ha : (getBuf st b).alive = true
  · by_cases hb : liveBorrows st b = []
    · exact hb
    · simp [free, ha, hb] at h
  · simp [free, ha] at h

/-- Guard lemma (engine form): `launchOk` includes the pairwise
    non-conflict check on the partition list. -/
theorem launchOk_noConflict {st : State} {s : Nat} {parts : List (Nat × Bool)}
    (h : launchOk st s parts = true) : noConflict parts = true := by
  unfold launchOk at h
  exact (Bool.and_eq_true_iff.mp h).1

/-- Guard lemma: a successful launch means its mutable partitions
    were pairwise disjoint (no partition conflicts with another). -/
theorem launch_some_noConflict (st : State) (s : Nat)
    (parts : List (Nat × Bool)) (st' : State)
    (h : launch st s parts = some st') : noConflict parts = true := by
  by_cases hc : launchOk st s parts = true
  · exact launchOk_noConflict hc
  · simp [launch, hc] at h

/-- Guard lemma: event completion implies launched work completed.
    If an event recorded on a stream completes, then every launch
    enqueued on that stream at or before the event's sequence
    position has completed too — stream order is total, so the
    completion frontier that passed the event passed the launch. -/
theorem event_done_launch_done (st : State) (lid eid : Nat)
    (hs : (getLaunch st lid).stream = (getEvent st eid).stream)
    (hle : (getLaunch st lid).seq ≤ (getEvent st eid).seq)
    (h : eventDone st eid = true) : launchDone st lid = true := by
  have h' : (getEvent st eid).seq
      < (getStream st (getEvent st eid).stream).doneSeq := of_decide_eq_true h
  rw [← hs] at h'
  have h2 : (getLaunch st lid).seq
      < (getStream st (getLaunch st lid).stream).doneSeq :=
    Nat.lt_of_le_of_lt hle h'
  exact decide_eq_true h2

/-- Worked-example base state: one context (0) and one stream (0) in
    it, nothing allocated. The `.crust` specs and the Python mirror
    exercise exactly these builders. -/
def base : State :=
  { contexts := [0], buffers := [],
    streams := [{ ctx := 0, nextSeq := 0, doneSeq := 0 }],
    events := [], launches := [] }

def stAlloc : Option State := alloc base 0 64

def stTwoBufs : Option State := stAlloc >>= (fun st => alloc st 0 32)

def stLaunched : Option State := stAlloc >>= (fun st => launch st 0 [(0, true)])

def stEvented : Option State := stLaunched >>= (fun st => recordEvent st 0)

def stFreed : Option State := stAlloc >>= (fun st => free st 0)

end Crust.Cuda
