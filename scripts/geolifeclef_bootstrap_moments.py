"""Verify the first two moments of a site-weighted crossed bootstrap.

Draw G geographic groups and D paired allocations independently with replacement.
Both sampled indices apply across the entire other axis. Group sizes are fixed,
but the number of sites in a replicate varies. All computations use pooled
quantities by group size. These moments do not identify percentile endpoints.
"""

import numpy as np


def crossed_moments(table):
    """Return the empirical mean, exact resampling mean and resampling SD.

    One row per (size, allocation). The group sums of site effects are x[g,a].
    For a size class, sum_delta and sum_square sum x and x**2 over g.
    sum_square_group_means sums mean_a(x[g,a])**2 over g.
    """
    blocks = {}
    counts = {}
    if table.duplicated(["size", "allocation"]).any() or table.empty:
        raise ValueError("Expected distinct size and allocation pairs")
    d = table.allocation.nunique()
    for size, part in table.groupby("size"):
        part = part.sort_values("allocation")
        if (
            size < 1
            or size != int(size)
            or len(part) != d
            or part.groups.nunique() != 1
            or part.sum_square_group_means.nunique() != 1
        ):
            raise ValueError("Incomplete or inconsistent size classes")
        count = part.groups.iloc[0]
        if count < 1 or count != int(count):
            raise ValueError("Invalid group count")
        counts[int(size)] = int(count)
        x = part.sum_delta.to_numpy(dtype=float)
        # E_A[mean_A(x_i)^2] = (1-1/D)*mean(x_i)^2 + mean(x_i^2)/D.
        diagonal = (1 - 1 / d) * part.sum_square_group_means.iloc[0] + part.sum_square.mean() / d
        blocks[int(size)] = (x, diagonal)
    g = sum(counts.values())
    if g < 2:
        raise ValueError("At least two groups are required")
    pmf = np.zeros(max(counts) + 1)
    for size, count in counts.items():
        pmf[size] = count / g
    # Distribution of site count in the other G-2 or G-1 sampled positions.
    others = np.ones(1)
    for _ in range(g - 2):
        others = np.convolve(others, pmf)
    one_more = np.convolve(others, pmf)

    def reciprocal(prob, size, power):
        return prob @ ((np.arange(len(prob), dtype=float) + size) ** -power)

    empirical = sum(x.mean() for x, _ in blocks.values()) / sum(s * c for s, c in counts.items())
    first, second = 0.0, 0.0
    for s, (x, squared) in blocks.items():
        # G / G = 1 for a single position of the group sample.
        first += x.mean() * reciprocal(one_more, s, 1)
        second += squared * reciprocal(one_more, s, 2)
        for t, (y, _) in blocks.items():
            # The two sampled positions are distinct, their source groups can coincide.
            cross = (1 - 1 / d) * x.mean() * y.mean() + np.mean(x * y) / d
            second += (g - 1) / g * cross * reciprocal(others, s + t, 2)
    variance = second - first**2
    if not np.isfinite(variance) or variance < -1e-14:
        raise ValueError("Inconsistent moment inputs")
    return empirical, first, np.sqrt(max(0.0, variance))
