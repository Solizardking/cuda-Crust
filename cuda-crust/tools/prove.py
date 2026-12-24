"""cuda-crust prover: discharge spec obligations against the local
Lean kernel and mint crust/verification-receipt/v1 receipts.

This follows the Crust toolchain prover's discipline (prover/engine.py
in the toolchain) without editing it — the stock prover cannot run
here because the stock compiler refuses the `cuda` chain. The verdict
for every obligation derives ONLY from the Lean exit code over the
canonical artifact (model module + `open Crust.Cuda` + theorem +
`#print axioms`), and the axiom list is read back from that same run.
Discharge order per obligation: the spec's provided proof script,
then the automation ladder (decide / simp over the model definitions
/ omega). Kernel-check evidence records are built with the
toolchain's own conformance helpers (imported read-only), so the
evidence format is the toolchain's, byte for byte.

No prover-v2 endpoint and no Aristotle submission is attempted in
this lane: local kernel only. `summary.verified` is true only when
every obligation in the spec proved; the receipt's verdict is
"proved" only then.

Usage:
  python3 tools/prove.py           # prove all specs, write receipts/
  python3 tools/prove.py --check   # re-prove, compare with receipts/
Exit code: 0 iff every spec's receipt is verified (all proved).
"""
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CRUST_HOME = Path(os.environ.get("CRUST_HOME",
                                 Path.home() / "workspace" / "dionysus-lang"))
sys.path.insert(0, str(CRUST_HOME))
sys.path.insert(0, str(ROOT / "specs"))

from compiler.codegen_lean import canonical_json, statement_sha256  # noqa: E402
from conformance.aristotle import build_proof_request  # noqa: E402
from conformance.proof_request import record_kernel_check  # noqa: E402
from prover.engine import (RECEIPT_KIND, RECEIPT_SCHEMA, find_lean,  # noqa: E402
                           lean_version, parse_axioms, run_lean)
import compile_obligations as CO  # noqa: E402
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "cuda_model", ROOT / "model" / "cuda.py")
CUDA_MODEL = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(CUDA_MODEL)

FIDELITY = "model-level"
MODEL_MODULE_NAME = "Cuda.lean"
NAMESPACE = CUDA_MODEL.NAMESPACE
SIMP_DEFS = CUDA_MODEL.SIMP_DEFS
MODEL_TEXT = (ROOT / "model" / "Cuda.lean").read_text(encoding="utf-8")


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _first_error(log, limit=300):
    for line in log.splitlines():
        if "error" in line:
            return line.strip()[:limit]
    return log.strip().splitlines()[0][:limit] if log.strip() else "no checker output"


def artifact_for(obligation_name, statement, proof_script):
    """The canonical per-obligation kernel artifact (engine shape)."""
    return (MODEL_TEXT
            + f"\nopen {NAMESPACE}\n\n"
            + f"theorem {obligation_name} : {statement} := "
            + f"{proof_script}\n\n#print axioms {obligation_name}\n")


def automation_ladder():
    simp_set = ", ".join(SIMP_DEFS)
    return ["by decide", f"by simp [{simp_set}]", "by omega"]


def prove_obligation(lean, spec_name, source_text, obligation):
    record = {
        "name": obligation["name"],
        "statement": obligation["statement"],
        "statement_sha256": statement_sha256(obligation["statement"]),
        "fidelity": obligation["fidelity"],
        "status": "not_attempted",
        "backend": None,
        "attempts": [],
        "proof_script": None,
        "proof_sha256": None,
        "axioms": None,
        "axioms_source": None,
        "kernel_evidence": None,
        "endpoint_result": None,
        "caveats": [],
        "reason": None,
    }
    candidates = []
    if obligation.get("proof"):
        candidates.append(("provided proof", obligation["proof"]))
    candidates += [("automation", t) for t in automation_ladder()]
    last = None
    for label, script in candidates:
        artifact = artifact_for(obligation["name"], obligation["statement"],
                                script)
        rc, out, err = run_lean(lean, artifact)
        record["attempts"].append({
            "backend": "lean-local",
            "outcome": "accepted" if rc == 0 else "refused",
            "detail": f"{label}: lean exit {rc}",
        })
        record["proof_script"] = script
        record["proof_sha256"] = _sha(artifact)
        last = (rc, out, err, artifact)
        if rc == 0:
            axioms = parse_axioms(out, obligation["name"])
            record["status"] = "proved"
            record["backend"] = "lean-local"
            record["axioms"] = axioms if axioms is not None else []
            record["axioms_source"] = (
                "local #print axioms" if axioms is not None
                else "axiom list not reported by checker")
            request = build_proof_request(
                request_id=f"{spec_name}-{obligation['name']}",
                theorem=obligation["name"],
                model_module=MODEL_MODULE_NAME,
                source_bytes=source_text.encode("utf-8"),
                artifact_bytes=artifact.encode("utf-8"))
            record["kernel_evidence"] = record_kernel_check(
                request, checker_exit_code=0, axioms=record["axioms"],
                log_bytes=(out + err).encode("utf-8"))
            record["reason"] = None
            return record
    rc, out, err, artifact = last
    request = build_proof_request(
        request_id=f"{spec_name}-{obligation['name']}",
        theorem=obligation["name"],
        model_module=MODEL_MODULE_NAME,
        source_bytes=source_text.encode("utf-8"),
        artifact_bytes=artifact.encode("utf-8"))
    record["kernel_evidence"] = record_kernel_check(
        request, checker_exit_code=rc if rc != 0 else 1, axioms=[],
        log_bytes=(out + err).encode("utf-8"))
    record["status"] = "failed"
    record["reason"] = ("local kernel refused every attempt; last: "
                        + _first_error(err or out))
    return record


def prove_spec(lean, version, spec_path):
    source_text = spec_path.read_text(encoding="utf-8")
    manifest = CO.manifest_for(spec_path)
    parsed = {ob["name"]: ob for ob in
              CO.parse_spec(source_text, str(spec_path))[2]}
    records = []
    evidence = []
    for entry in manifest["obligations"]:
        ob = dict(entry)
        ob["proof"] = parsed[entry["name"]]["proof"]
        record = prove_obligation(lean, manifest["spec"], source_text, ob)
        records.append(record)
        if record["kernel_evidence"] is not None:
            evidence.append(record["kernel_evidence"])
    proved_n = sum(1 for r in records if r["status"] == "proved")
    failed_n = sum(1 for r in records if r["status"] == "failed")
    open_n = sum(1 for r in records if r["status"] == "not_attempted")
    all_proved = proved_n == len(records) and bool(records)
    return {
        "schema": RECEIPT_SCHEMA,
        "kind": RECEIPT_KIND,
        "chain": manifest["chain"],
        "spec": manifest["spec"],
        "fidelity": FIDELITY,
        "source": source_text,
        "source_sha256": _sha(source_text),
        "model_module": MODEL_TEXT,
        "model_sha256": _sha(MODEL_TEXT),
        "checker": {"name": "lean", "version": version},
        "obligations": records,
        "kernel_evidence": evidence,
        "chain_anchor": None,
        "summary": {
            "total": len(records),
            "proved": proved_n,
            "failed": failed_n,
            "not_attempted": open_n,
            "verified": bool(all_proved),
        },
        "verdict": "proved" if all_proved else "open",
    }


def main(argv):
    check = "--check" in argv
    lean = find_lean()
    if lean is None:
        print("lean toolchain not found; obligations not attempted")
        return 3
    version = lean_version(lean)
    rc = 0
    for spec_path in sorted((ROOT / "specs").glob("*.crust")):
        receipt = prove_spec(lean, version, spec_path)
        out_path = ROOT / "receipts" / f"{receipt['spec']}.receipt.json"
        blob = canonical_json(receipt) + b"\n"
        s = receipt["summary"]
        line = (f"{receipt['spec']}: {s['proved']}/{s['total']} proved, "
                f"verified={s['verified']}, verdict={receipt['verdict']!r}")
        if check:
            if not out_path.is_file() or out_path.read_bytes() != blob:
                print(f"DRIFT: {out_path.name} does not match a fresh prove")
                rc = 2
            else:
                print(f"ok: {out_path.name} matches a fresh prove ({line})")
        else:
            out_path.write_bytes(blob)
            print(f"wrote {out_path.name} ({line})")
        if not s["verified"]:
            rc = 2
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
