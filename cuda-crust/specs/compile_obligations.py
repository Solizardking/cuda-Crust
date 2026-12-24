"""Local obligations compiler for cuda-crust specs.

The stock Crust compiler (compiler/spec.py in the Crust toolchain)
refuses the `cuda` chain — its CHAINS tuple is
('solana', 'bitcoin', 'ethereum', 'zcash') and parsing any cuda-crust
spec fails with "unknown chain 'cuda'". Toolchain integration of a
fifth chain is a separate, separately-approved step, and the
toolchain is not edited from here.

Until then this script compiles specs/*.crust to
crust/obligations/v1 manifests locally, following the toolchain's
schema exactly (compiler/codegen_lean.py `obligations_manifest`):
{schema, spec, chain, fidelity, source_sha256, obligations:
[{name, statement, statement_sha256, fidelity, proof}]}, with
statement_sha256 imported from the toolchain itself so the pinning
rule can never drift. The spec grammar accepted here is the subset
the toolchain's SpecParser accepts: `spec <name> { chain <ident>;`
then `fn` helpers (rejected here — cuda-crust specs carry none) and
`obligation <name> { statement: "..."; proof: "..."; fidelity:
model-level; }` blocks. Fidelity labels other than `model-level` are
refused, exactly as the stock compiler refuses them.

Usage:
  python3 specs/compile_obligations.py           # write manifests
  python3 specs/compile_obligations.py --check   # verify, no writes
"""
import hashlib
import json
import os
import re
import sys
from pathlib import Path

CRUST_HOME = Path(os.environ.get("CRUST_HOME",
                                 Path.home() / "workspace" / "dionysus-lang"))
sys.path.insert(0, str(CRUST_HOME))
from compiler.codegen_lean import OBLIGATIONS_SCHEMA, statement_sha256  # noqa: E402
from compiler.spec import FIDELITY_MODEL  # noqa: E402

SPECS_DIR = Path(__file__).resolve().parent


class SpecError(ValueError):
    pass


def _string(src, i):
    """Read a double-quoted string literal at src[i]; return (value, next)."""
    assert src[i] == '"'
    out = []
    i += 1
    while i < len(src):
        c = src[i]
        if c == "\\":
            nxt = src[i + 1]
            out.append({"n": "\n", "t": "\t", '"': '"', "\\": "\\"}[nxt])
            i += 2
        elif c == '"':
            return "".join(out), i + 1
        else:
            out.append(c)
            i += 1
    raise SpecError("unterminated string literal")


def parse_spec(src, where):
    """Parse the spec-grammar subset; return (name, chain, obligations)."""
    src = re.sub(r"//[^\n]*", "", src)  # line comments, as in the examples
    m = re.search(r"\bspec\s+([A-Za-z][A-Za-z0-9_]*)\s*\{", src)
    if not m:
        raise SpecError(f"{where}: no spec declaration")
    name = m.group(1)
    i = m.end()
    m = re.compile(r"\s*chain\s+([A-Za-z][A-Za-z0-9_]*)\s*;").match(src, i)
    if not m:
        raise SpecError(f"{where}: spec must open with a chain field")
    chain = m.group(1)
    i = m.end()
    obligations = []
    seen = set()
    while True:
        m = re.compile(r"\s*obligation\s+([A-Za-z][A-Za-z0-9_]*)\s*\{").match(src, i)
        if not m:
            break
        ob_name = m.group(1)
        if ob_name in seen:
            raise SpecError(f"{where}: duplicate obligation {ob_name!r}")
        seen.add(ob_name)
        i = m.end()
        fields = {}
        while True:
            m = re.compile(r"\s*([A-Za-z][A-Za-z0-9_]*)\s*:").match(src, i)
            if not m:
                raise SpecError(f"{where}: obligation {ob_name}: expected a field")
            field = m.group(1)
            i = m.end()
            while i < len(src) and src[i] in " \t\r\n":
                i += 1
            if src[i] == '"':
                value, i = _string(src, i)
            else:
                m = re.compile(r"[A-Za-z][A-Za-z0-9_-]*").match(src, i)
                value = m.group(0)
                i = m.end()
            if field in fields:
                raise SpecError(f"{where}: obligation {ob_name}: "
                                f"duplicate field {field!r}")
            fields[field] = value
            m = re.compile(r"\s*;").match(src, i)
            if not m:
                raise SpecError(f"{where}: obligation {ob_name}: expected ';'")
            i = m.end()
            m = re.compile(r"\s*\}").match(src, i)
            if m:
                i = m.end()
                break
        unknown = sorted(set(fields) - {"statement", "proof", "fidelity"})
        if unknown:
            raise SpecError(f"{where}: obligation {ob_name}: unknown "
                            f"field(s): {', '.join(unknown)}")
        if not fields.get("statement", "").strip():
            raise SpecError(f"{where}: obligation {ob_name} has no statement")
        fidelity = fields.get("fidelity", FIDELITY_MODEL)
        if fidelity != FIDELITY_MODEL:
            raise SpecError(f"{where}: obligation {ob_name}: fidelity "
                            f"{fidelity!r} refused: chain specs are "
                            f"{FIDELITY_MODEL!r}")
        obligations.append({
            "name": ob_name,
            "statement": fields["statement"],
            "proof": fields.get("proof"),
            "fidelity": fidelity,
        })
    if not obligations:
        raise SpecError(f"{where}: spec {name!r} declares no obligations")
    return name, chain, obligations


def manifest_for(spec_path):
    source_text = spec_path.read_text(encoding="utf-8")
    name, chain, obligations = parse_spec(source_text, str(spec_path))
    return {
        "schema": OBLIGATIONS_SCHEMA,
        "spec": name,
        "chain": chain,
        "fidelity": FIDELITY_MODEL,
        "source_sha256": hashlib.sha256(source_text.encode("utf-8")).hexdigest(),
        "obligations": [
            {
                "name": ob["name"],
                "statement": ob["statement"],
                "statement_sha256": statement_sha256(ob["statement"]),
                "fidelity": ob["fidelity"],
                "proof": "provided" if ob["proof"] else "automation",
            }
            for ob in obligations
        ],
    }


def main(argv):
    check = "--check" in argv
    rc = 0
    for spec_path in sorted(SPECS_DIR.glob("*.crust")):
        manifest = manifest_for(spec_path)
        out_path = spec_path.with_suffix(".obligations.json")
        text = json.dumps(manifest, indent=2, sort_keys=True,
                          ensure_ascii=False) + "\n"
        if check:
            if not out_path.is_file() or out_path.read_text(encoding="utf-8") != text:
                print(f"DRIFT: {out_path.name} does not match a fresh compile")
                rc = 2
            else:
                print(f"ok: {out_path.name} matches a fresh compile")
        else:
            out_path.write_text(text, encoding="utf-8")
            print(f"wrote {out_path.name}: {len(manifest['obligations'])} "
                  f"obligations, chain {manifest['chain']!r}")
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
