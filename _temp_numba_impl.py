# Numba-JIT optimized Sample Entropy implementation
def _count_matches_numba(x, N, m, r):
    """Count template vector matches within Chebyshev distance r."""
    count = 0
    n_templates = N - m
    for i in range(n_templates):
        for j in range(i + 1, n_templates):
            # Chebyshev distance (max absolute difference)
            max_dist = 0.0
            for k in range(m):
                diff = abs(x[i + k] - x[j + k])
                if diff > max_dist:
                    max_dist = diff
            if max_dist < r:
                count += 1
    return count

def _sample_entropy_impl(x, m=2, r_ratio=0.2):
    """Sample entropy — JIT-compiled version with fallback.
    
    Lower = more regular, higher = more complex.
    """
    try:
        # Remove NaN
        n_valid = 0
        for i in range(len(x)):
            if x[i] == x[i]:  # not NaN
                n_valid += 1
        if n_valid < 50:
            return 0.0

        # Copy valid values
        x_clean = np.empty(n_valid, dtype=np.float64)
        idx = 0
        for i in range(len(x)):
            if x[i] == x[i]:
                x_clean[idx] = x[i]
                idx += 1

        # Cap at 2000
        N = min(n_valid, 2000)
        x_work = x_clean[:N]

        # Compute std and threshold
        std_x = 0.0
        for i in range(N):
            std_x += x_work[i]
        std_x /= N
        var = 0.0
        for i in range(N):
            d = x_work[i] - std_x
            var += d * d
        std_x = (var / N) ** 0.5

        r = r_ratio * std_x
        if r < 1e-30:
            return 0.0

        B = _count_matches_numba(x_work, N, m, r)
        A = _count_matches_numba(x_work, N, m + 1, r)

        if B == 0 or A == 0:
            return 0.0

        return -np.log(A / B)
    except Exception:
        # Fallback to pure-Python if numba fails
        x = x[~np.isnan(x)]
        N = len(x)
        if N < 50:
            return 0.0
        std_x = np.std(x)
        r = r_ratio * std_x
        if r < 1e-30:
            return 0.0
        N = min(N, 2000)
        x = x[:N]

        def _count_matches(m_dim):
            templates = np.array([x[i:i + m_dim] for i in range(N - m_dim)])
            count = 0
            for i in range(len(templates)):
                for j in range(i + 1, len(templates)):
                    dist = np.max(np.abs(templates[i] - templates[j]))
                    if dist < r:
                        count += 1
            return count

        B = _count_matches(m)
        A = _count_matches(m + 1)
        if B == 0 or A == 0:
            return 0.0
        return float(-np.log(A / B))
