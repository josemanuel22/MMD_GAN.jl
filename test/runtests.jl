using Distributions
using Flux
using LinearAlgebra
using MMD_GAN
using MMD_GAN:
    _mix_rbf_kernel,
    _mmd2,
    _mmd2_and_variance,
    linear_mmd2,
    mix_rbf_mmd2,
    mix_rbf_mmd2_and_ratio,
    poly_mmd2
using Random
using Statistics
using Test

const SIGMAS = [1.0, 2.0, 4.0, 8.0, 16.0]

# 1-Wasserstein distance between a sample and a univariate distribution
function wasserstein1(samples, target)
    n = length(samples)
    return mean(abs.(sort(vec(samples)) .- quantile.(target, ((1:n) .- 0.5) ./ n)))
end

small_models(data_dim, noise_dim) = (
    Chain(Dense(data_dim => 11, elu), Dense(11 => 29, elu)),
    Chain(Dense(29 => 11, elu), Dense(11 => data_dim)),
    Chain(
        Dense(noise_dim => 7, elu),
        Dense(7 => 13, elu),
        Dense(13 => 7, elu),
        Dense(7 => data_dim),
    ),
)

@testset "MMD_GAN.jl" begin
    @testset "mix_rbf_mmd2 reference values" begin
        X = [0.4126 0.334]
        Y = [-0.3432 0.45]
        @test mix_rbf_mmd2(X, Y, SIGMAS) ≈ 0.6955453052850462

        X = [-0.9964 1.6757 -1.0000 -0.9621 3.0564; -0.9966 1.6849 -1.0000 -0.9630 3.0814]
        Y = [-0.4433 0.1915 0.2270 0.0989 -0.1531; -0.4603 0.2200 0.1087 0.0844 -0.1827]
        @test mix_rbf_mmd2(X, Y, SIGMAS) ≈ 4.754166275960963

        X = [0.0588 24.6208 0.6140 1.9435 21.2479; 0.0780 23.8120 0.5976 1.8904 20.5289]
        Y = [0.2057 18.4525 0.4892 1.5384 15.7635; 0.1529 20.6706 0.5340 1.6841 17.7357]
        @test mix_rbf_mmd2(X, Y, SIGMAS) ≈ 4.659662358316032
    end

    @testset "_mmd2 reference values" begin
        Kₓₓ = [5.0 4.999526869857079; 4.999526869857079 5.0]
        Kₓᵧ = [2.6194483555739208 2.629665928762427; 2.610644548009624 2.6206924815501655]
        Kᵧᵧ = [5.0 4.989256995960984; 4.989256995960984 5.0]
        @test _mmd2(Kₓₓ, Kₓᵧ, Kᵧᵧ) ≈ 4.748558208869993
        @test _mmd2(Kₓₓ, Kₓᵧ, Kᵧᵧ, 5.0) ≈ 4.748558208869993
        @test _mmd2(Kₓₓ, Kₓᵧ, Kᵧᵧ, false, true) ≈ 4.754166275960963
    end

    @testset "mix_rbf_mmd2 properties" begin
        rng = Xoshiro(1)
        X, Y = randn(rng, 200, 3), randn(rng, 200, 3)
        @test mix_rbf_mmd2(X, X, SIGMAS) ≈ 0 atol = 1e-10
        @test mix_rbf_mmd2(X, Y, SIGMAS) ≈ mix_rbf_mmd2(Y, X, SIGMAS)
        # Samples are rows, so their order is irrelevant
        @test mix_rbf_mmd2(X, Y, SIGMAS) ≈ mix_rbf_mmd2(X, Y[randperm(rng, 200), :], SIGMAS)
        @test mix_rbf_mmd2(X, Y .+ 2, SIGMAS) > 50 * mix_rbf_mmd2(X, Y, SIGMAS)
        @test mix_rbf_mmd2(Float32.(X), Float32.(Y), SIGMAS) isa Float32
        @test_throws DimensionMismatch mix_rbf_mmd2(X, Y[1:100, :], SIGMAS)
    end

    @testset "linear-time estimates" begin
        rng = Xoshiro(1)
        n = 200_000
        X, Y = randn(rng, n, 2), randn(rng, n, 2) .+ [1.0 0.0]
        @test linear_mmd2(X, Y) ≈ 1 atol = 0.05
        # For k = (⟨x, y⟩ + 2)², MMD² = ‖E[xxᵀ] - E[yyᵀ]‖²_F + 4‖E[x] - E[y]‖² = 1 + 4
        @test poly_mmd2(X, Y) ≈ 5 atol = 0.2
    end

    @testset "variance of the MMD² estimate" begin
        rng = Xoshiro(1)
        for m in (8, 50)
            estimates = map(1:10_000) do _
                K = _mix_rbf_kernel(randn(rng, m, 2), randn(rng, m, 2) .+ 0.5, SIGMAS)
                _mmd2_and_variance(K[1:3]...)
            end
            @test mean(last, estimates) ≈ var(first.(estimates)) rtol = 0.07
        end

        m = 50
        X, Y = randn(rng, m, 2), randn(rng, m, 2) .+ 0.5
        ratio, mmd2, var_est = mix_rbf_mmd2_and_ratio(X, Y, SIGMAS)
        @test mmd2 ≈ mix_rbf_mmd2(X, Y, SIGMAS)
        @test ratio ≈ mmd2 / sqrt(var_est)
        K = _mix_rbf_kernel(X, Y, SIGMAS)
        @test all(_mmd2_and_variance(K[1:3]..., K[4]) .≈ _mmd2_and_variance(K[1:3]...))
        @test_throws ArgumentError mix_rbf_mmd2_and_ratio(X[1:3, :], Y[1:3, :], SIGMAS)
    end

    @testset "loss bookkeeping" begin
        hparams = HyperParamsMMD(; batch_size=8, epochs=5, num_gen=2, num_enc_dec=3)
        losses_gen, losses_dscr = train_mmd_gan(small_models(1, 1)..., hparams; progress=false)
        @test length(losses_gen) == 10
        @test length(losses_dscr) == 15
        @test all(isfinite, losses_gen) && all(isfinite, losses_dscr)
    end

    @testset "learns a univariate target, seed $seed" for seed in 1:3
        Random.seed!(seed)
        target = Normal(4.0f0, 2.0f0)
        enc, dec, gen = small_models(1, 1)
        train_mmd_gan(
            enc, dec, gen, HyperParamsMMD(; target_model=target, epochs=3000); progress=false
        )
        @test wasserstein1(gen(randn(Float32, 1, 10_000)), target) < 0.4
    end

    @testset "learns a multivariate target" begin
        Random.seed!(1)
        μ, Σ = [1.0, -1.0], [1.0 0.6; 0.6 1.0]
        enc, dec, gen = small_models(2, 2)
        hparams = HyperParamsMMD(; target_model=MvNormal(μ, Σ), latent_dim=2, epochs=3000)
        train_mmd_gan(enc, dec, gen, hparams; progress=false)
        samples = gen(randn(Float32, 2, 10_000))
        @test vec(mean(samples; dims=2)) ≈ μ atol = 0.3
        @test cov(samples; dims=2) ≈ Σ atol = 0.5
    end
end
