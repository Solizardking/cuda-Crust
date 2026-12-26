# SPDX-FileCopyrightText: 2026 5200zlwz-droid
# SPDX-License-Identifier: Apache-2.0
"""Conditional arithmetic model of a specific FFMA sequence. Does not run GPU code."""
from fractions import Fraction

from oracle import BOUND, LOW, decode


def rn(q):
    """One binary32 rounding of an exact rational in this fragment's range."""
    if not q:
        return Fraction(0)
    num, den = abs(q.numerator), q.denominator
    exponent = num.bit_length() - den.bit_length()
    if num << max(-exponent, 0) < den << max(exponent, 0):
        exponent -= 1
    if not -126 <= exponent < 127:
        raise ValueError("outside the fragment model")
    unit = Fraction(2) ** (exponent - 23)
    return round(q / unit) * unit  # Fraction rounds exact halfway cases to even


def compare(verified_words):
    """Evaluate the equations for the fall-through arithmetic, assuming no helper call."""
    r0 = decode(0x3dcccccd)
    adjustment = rn(1 - 10 * r0)
    r = rn(adjustment * r0 + r0)
    bad_words = failures = 0
    peak = Fraction(0)
    example = None
    for x, word in enumerate(verified_words.splitlines(), LOW):
        n = 3 * x + 1
        target = Fraction(n, 10)
        expected = decode(int(word, 16))
        q0 = rn(n * r)
        residual = rn(n - 10 * q0)
        q1 = rn(r * residual + q0)
        if q1 != expected:
            raise ValueError(f"x={x}: corrected model differs")
        error = abs(q0 - target)
        peak = max(peak, error)
        bad_words += q0 != expected
        if error > BOUND:
            failures += 1
            if example is None:
                example = dict(x=x, target=str(target), shortcut=str(q0), corrected=str(q1),
                               shortcut_absolute_error=str(error))
    if not failures:
        raise ValueError("reciprocal shortcut failed to falsify the bound")
    return dict(reciprocal=str(r), corrected_disagreements=0, shortcut_disagreements=bad_words,
                shortcut_bound_violations=failures, shortcut_maximum_error=str(peak),
                first_shortcut_violation=example)
