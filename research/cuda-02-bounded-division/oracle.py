# SPDX-FileCopyrightText: 2026 5200zlwz-droid
# SPDX-License-Identifier: Apache-2.0
"""Independent integer/rational check of a complete stream of binary32 words."""
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re
import sys


LOW, HIGH = -2048, 2048
BOUND = Fraction(1, 32768)
TIGHT = BOUND / 2


def decode(word):
    """Decode exactly. Reject NaN and infinity rather than propagating them."""
    exponent = (word >> 23) & 255
    if exponent == 255:
        raise ValueError("non-finite word")
    significand = word & 0x7fffff
    if exponent:
        significand += 1 << 23
    if word >> 31:
        significand = -significand
    shift = max(1, exponent) - 150
    return Fraction(significand << max(shift, 0), 1 << max(-shift, 0))


def nearest(q):
    """Search ordered positive *encodings*. No host float casts or division."""
    sign = 0x80000000 if q < 0 else 0
    q = abs(q)
    lo, hi = 0, 0x44800000  # +0 and 1024, inclusive for this problem
    if q > 1024:
        raise ValueError("outside the oracle bracket")
    while hi - lo > 1:
        mid = (hi + lo) // 2
        if decode(mid) <= q:
            lo = mid
        else:
            hi = mid
    down, up = q - decode(lo), decode(hi) - q
    choose_lo = down < up or (down == up and lo % 2 == 0)
    return sign | (lo if choose_lo else hi)


def check_stream(raw):
    lines = raw.splitlines()
    if len(lines) != HIGH - LOW + 1:
        raise ValueError(f"expected 4097 words, got {len(lines)}")
    worst = Fraction(0)
    exact = 0
    tight_failures = 0
    witness = None
    for x, line in enumerate(lines, LOW):
        if not re.fullmatch(rb"[0-9a-f]{8}", line):
            raise ValueError(f"x={x}: malformed word")
        word = int(line, 16)
        observed = decode(word)
        target = Fraction(3, 10) * x + Fraction(1, 10)
        expected = nearest(target)
        if word != expected:
            raise ValueError(f"x={x}: got {word:08x}, expected {expected:08x}")
        error = abs(observed - target)
        if error > BOUND:
            raise ValueError(f"x={x}: error {error} > {BOUND}")
        worst = max(worst, error)
        exact += error == 0
        tight_failures += error > TIGHT
        if x == 2046:
            witness = dict(x=x, word=f"{word:08x}", exact=str(target),
                           observed=str(observed), absolute_error=str(error))
    if not witness or Fraction(witness["absolute_error"]) <= TIGHT:
        raise ValueError("the proposed counterexample did not falsify the tighter bound")
    return {
        "inclusive_domain": [LOW, HIGH], "count": len(lines),
        "encoding_mismatches": 0, "exact_results": exact,
        "bound": str(BOUND), "bound_violations": 0,
        "maximum_absolute_error": str(worst),
        "rejected_bound": str(TIGHT), "rejected_bound_violations": tight_failures,
        "counterexample": witness,
        "words_sha256": sha256(b"\n".join(lines) + b"\n").hexdigest(),
    }


if __name__ == "__main__":
    payload = Path(sys.argv[1]).read_bytes() if len(sys.argv) > 1 else sys.stdin.buffer.read()
    print(json.dumps(check_stream(payload), indent=2))
