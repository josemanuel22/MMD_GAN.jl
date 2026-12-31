# Kernel two-sample statistics.
#
# Convention: every function here takes samples as ROWS, i.e. `X` is `n_samples × n_features`.
# Flux layers return `n_features × n_samples`, so transpose their output before calling these.

const min_var_est = 1e-8

"""
    linear_mmd2(X, Y)

Linear-time estimate of MMD² with a linear kernel.
"""
function linear_mmd2(X, Y)
    Δ = X - Y
    return mean(sum(Δ[1:(end - 1), :] .* Δ[2:end, :]; dims=2))
end

"""
    poly_mmd2(X, Y; d=2, α=1.0, c=2.0)

Linear-time estimate of MMD² with the polynomial kernel `k(x, y) = (α⟨x, y⟩ + c)^d`.
"""
function poly_mmd2(X, Y; d=2, α=1.0, c=2.0)
    k̄(A, B) = mean((α .* sum(A[1:(end - 1), :] .* B[2:end, :]; dims=2) .+ c) .^ d)
    return k̄(X, X) + k̄(Y, Y) - k̄(X, Y) - k̄(Y, X)
end

# Blocks Kₓₓ, Kₓᵧ, Kᵧᵧ of the kernel k(x, y) = Σ_σ exp(-‖x - y‖² / 2σ²), and its (constant)
# diagonal value, the number of bandwidths.
function _mix_rbf_kernel(X, Y, sigma_list)
    m = size(X, 1)

    Z = vcat(X, Y)
    T = eltype(Z)
    sq_norms = sum(abs2, Z; dims=2)
    sq_dists = sq_norms .+ sq_norms' .- 2 .* (Z * Z')

    K = sum(σ -> exp.(T(-1 / (2 * σ^2)) .* sq_dists), sigma_list)

    return K[1:m, 1:m], K[1:m, (m + 1):end], K[(m + 1):end, (m + 1):end], length(sigma_list)
end

function _check_samples(X, Y)
    size(X) == size(Y) || throw(
        DimensionMismatch(
            "X and Y must have the same size (n_samples × n_features), got $(size(X)) and $(size(Y))",
        ),
    )
    return nothing
end

"""
    mix_rbf_mmd2(X, Y, sigma_list, biased=true)

Quadratic-time estimate of MMD² between the samples `X` and `Y` (one sample per row) with a
mixture of RBF kernels of bandwidths `sigma_list`. The biased estimate is never negative, up
to rounding; the unbiased one can be, and needs at least two samples.
"""
function mix_rbf_mmd2(X, Y, sigma_list, biased=true)
    _check_samples(X, Y)
    Kₓₓ, Kₓᵧ, Kᵧᵧ, _ = _mix_rbf_kernel(X, Y, sigma_list)
    return _mmd2(Kₓₓ, Kₓᵧ, Kᵧᵧ, false, biased)
end

"""
    mix_rbf_mmd2_and_ratio(X, Y, sigma_list, biased=true)

Return `(ratio, mmd2, var_est)`, where `var_est` is an unbiased estimate of the variance of the
unbiased MMD² estimate and `ratio = mmd2 / √var_est` is the statistic to maximise for test
power. `var_est` is floored at $min_var_est in the ratio. Needs at least 4 samples.
"""
function mix_rbf_mmd2_and_ratio(X, Y, sigma_list, biased=true)
    _check_samples(X, Y)
    Kₓₓ, Kₓᵧ, Kᵧᵧ, _ = _mix_rbf_kernel(X, Y, sigma_list)
    return _mmd2_and_ratio(Kₓₓ, Kₓᵧ, Kᵧᵧ, false, biased)
end

# MMD² from the kernel blocks. `const_diagonal` is the diagonal of Kₓₓ and Kᵧᵧ when it is a
# known constant, or `false` to read it from the matrices.
function _mmd2(Kₓₓ, Kₓᵧ, Kᵧᵧ, const_diagonal=false, biased=false)
    m = size(Kₓₓ, 1)
    cross = 2 * sum(Kₓᵧ) / m^2

    biased && return (sum(Kₓₓ) + sum(Kᵧᵧ)) / m^2 - cross

    trace_sum = const_diagonal === false ? tr(Kₓₓ) + tr(Kᵧᵧ) : 2 * m * const_diagonal
    return (sum(Kₓₓ) + sum(Kᵧᵧ) - trace_sum) / (m * (m - 1)) - cross
end

function _mmd2_and_ratio(Kₓₓ, Kₓᵧ, Kᵧᵧ, const_diagonal=false, biased=false)
    mmd2, var_est = _mmd2_and_variance(Kₓₓ, Kₓᵧ, Kᵧᵧ, const_diagonal, biased)
    ratio = mmd2 / sqrt(max(var_est, oftype(var_est, min_var_est)))
    return ratio, mmd2, var_est
end

# MMD² and an unbiased estimate of the variance of its unbiased (U-statistic) version. The
# formula in Sutherland et al. (arXiv:1611.04488) underestimates that variance for small m, as
# corrected in Sutherland & Deka (arXiv:1906.02104). Here each term of
#
#   Var = Var[K̄ₓₓ] + Var[K̄ᵧᵧ] + 4Var[K̄ₓᵧ] - 4Cov[K̄ₓₓ, K̄ₓᵧ] - 4Cov[K̄ᵧᵧ, K̄ₓᵧ]
#
# is estimated without bias from sums over distinct indices, which takes at least 4 samples.
function _mmd2_and_variance(Kₓₓ, Kₓᵧ, Kᵧᵧ, const_diagonal=false, biased=false)
    size(Kₓₓ, 1) >= 4 ||
        throw(ArgumentError("the variance estimate needs at least 4 samples, got $(size(Kₓₓ, 1))"))
    mmd2 = _mmd2(Kₓₓ, Kₓᵧ, Kᵧᵧ, const_diagonal, biased)

    # Float64 on purpose: the variance is a small difference of large sums
    m = Float64(size(Kₓₓ, 1))
    C = Float64.(Kₓᵧ)
    pairs = m * (m - 1)
    triples = pairs * (m - 2)
    quadruples = triples * (m - 3)

    rows = vec(sum(C; dims=2))
    cols = vec(sum(C; dims=1))
    total = sum(C)
    sq_total = sum(abs2, C)

    # Var[K̄ₓᵧ], with means over (x, y), (x, y, y'), (x, x', y) and (x, x', y, y')
    mean_sq = (total^2 - dot(rows, rows) - dot(cols, cols) + sq_total) / pairs^2
    var_cond =
        (dot(rows, rows) - sq_total) / (m * pairs) + (dot(cols, cols) - sq_total) / (m * pairs) -
        2 * mean_sq
    var_cross = ((m - 1) * var_cond + sq_total / m^2 - mean_sq) / m^2

    return mmd2, 4 * var_cross +
                 _within_variance(Kₓₓ, const_diagonal, rows, total, m, pairs, triples, quadruples) +
                 _within_variance(Kᵧᵧ, const_diagonal, cols, total, m, pairs, triples, quadruples)
end

# Var[K̄] - 4Cov[K̄, K̄ₓᵧ], where K̄ is the mean of the off-diagonal entries of K, `cross_sums` are
# the sums of Kₓᵧ over the other sample and `cross_total` is the sum of Kₓᵧ.
function _within_variance(
    K, const_diagonal, cross_sums, cross_total, m, pairs, triples, quadruples
)
    diagonal = const_diagonal === false ? Float64.(diag(K)) : fill(Float64(const_diagonal), Int(m))
    sums = vec(sum(Float64.(K); dims=2)) .- diagonal
    total = sum(sums)
    sq_total = sum(abs2, Float64.(K)) - sum(abs2, diagonal)

    mean_sq = (total^2 - 4 * dot(sums, sums) + 2 * sq_total) / quadruples
    var_within =
        4 * (m - 2) / pairs * ((dot(sums, sums) - sq_total) / triples - mean_sq) +
        2 / pairs * (sq_total / pairs - mean_sq)
    cov_cross =
        2 / m * (
            dot(sums, cross_sums) / (m * pairs) -
            (total * cross_total - 2 * dot(sums, cross_sums)) / (m * triples)
        )
    return var_within - 4 * cov_cross
end
