"""Newcombe (1998) method 10 for a matched-pair binary risk difference.

This is the paired method with corrected phi; using an independent
two-proportion CI is wrong because the same prompt is evaluated twice.

Table convention: [[n11, n10], [n01, n00]] where first position is
reference outcome, second position is candidate outcome, and 1=event.
The return value estimates P(reference=1)-P(candidate=1). Flip signs for
candidate-minus-reference.

Reference: Newcombe (1998), Statistics in Medicine 17:2635-2650;
statsmodels 0.16.0 confint_proportions_paired (independent check).
"""
from math import sqrt
from statistics import NormalDist


def _wilson(events, total, alpha):
    if not 0 <= events <= total or not total:
        raise ValueError("Invalid Bernoulli data")
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie in (0,1)")
    z = NormalDist().inv_cdf(1.0 - alpha / 2.0)
    p = events / total
    z2 = z * z
    denominator = 1 + z2 / total
    centre = (p + z2 / (2 * total)) / denominator
    half = z / denominator * sqrt(
        (p * (1 - p) / total) + (z2 / (4 * total * total))
    )
    return (max(0.0, centre - half), min(1.0, centre + half))


def paired_newcombe_ci(n11, n10, n01, n00, *, alpha=0.025):
    """Return paired score CI for P(reference event)-P(candidate event).

    The covariance term has Newcombe's n/2 correction when positive,
    and 0 phi when any marginal proportion is 0 or 1.
    """
    cells = (n11, n10, n01, n00)
    if any(type(x) is not int or x < 0 for x in cells):
        raise ValueError("All table cells must be nonnegative integers")
    n = sum(cells)
    if n <= 0:
        raise ValueError("At least one paired observation is required")
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie in (0,1)")
    p1 = (n11 + n10) / n
    p2 = (n11 + n01) / n
    l1, u1 = _wilson(n11 + n10, n, alpha)
    l2, u2 = _wilson(n11 + n01, n, alpha)
    marg_prod = (
        (n11 + n10) * (n01 + n00) * (n11 + n01) * (n10 + n00)
    )
    if marg_prod == 0:
        phi = 0.0
    else:
        covariance = (n11 * n00) - (n10 * n01)
        if covariance > 0:
            covariance = max(covariance - n / 2.0, 0.0)
        phi = covariance / sqrt(marg_prod)
    diff = p1 - p2
    a, b = p1 - l1, u2 - p2
    lower = diff - sqrt(max(0.0, a * a - 2 * phi * a * b + b * b))
    a, b = u1 - p1, p2 - l2
    upper = diff + sqrt(max(0.0, a * a - 2 * phi * a * b + b * b))
    return (max(-1.0, lower), min(1.0, upper))


def candidate_minus_reference_ci(discordance, *, alpha=0.025):
    """Return CI for candidate-reference, using semantic analysis n00..n11."""
    table = discordance
    ci = paired_newcombe_ci(
        table["n_reference_one_boundary_one"],
        table["n_reference_one_boundary_zero"],
        table["n_reference_zero_boundary_one"],
        table["n_reference_zero_boundary_zero"],
        alpha=alpha,
    )
    return [-ci[1], -ci[0]]
