module MMD_GAN

using Distributions
using Flux
using LinearAlgebra
using Parameters: @with_kw
using ProgressMeter
using Random
using Statistics

include("./mmd.jl")

"""
    HyperParamsMMD

Hyper-parameters for the MMD GAN.

This structure defines hyper-parameters specific to the MMD GAN. These hyper-parameters include the target and noise models, data size, batch size, latent dimension, number of training epochs, the number of generator and encoder-decoder iterations, learning rates for the encoder, decoder, and generator, regularization parameter lambda_AE, and a list of sigma values for kernel computation.

# Fields
- `target_model::Distribution`: The target model representing the real data distribution, univariate or multivariate.
- `noise_model::Distribution`: The noise model used for generating noise data.
- `data_size::Int`: Currently unused: every batch is drawn afresh from `target_model`.
- `batch_size::Int`: The batch size used during training.
- `latent_dim::Int`: The input dimension of the generator, when `noise_model` is univariate. A multivariate `noise_model` sets it by itself.
- `epochs::Int`: The number of training epochs.
- `num_gen::Int`: The number of generator iterations.
- `num_enc_dec::Int`: The number of encoder-decoder iterations.
- `lr_enc::Float64`: The learning rate for the encoder.
- `lr_dec::Float64`: The learning rate for the decoder.
- `lr_gen::Float64`: The learning rate for the generator.
- `lambda_AE::Float64`: The regularization parameter for the autoencoder loss.
- `base::Float64`: The base value for kernel sigma computation.
- `sigma_list::Array{Float64, 1}`: A list of sigma values for kernel computation.

# Example
```julia
# Define hyper-parameters for MMD GAN 1D
hyperparameters = HyperParamsMMD(
    target_model = Normal(23.0f0, 1.0f0),
    noise_model = Normal(0.0f0, 1.0f0),
    data_size = 1000,
    batch_size = 100,
    latent_dim = 1,
    epochs = 1000,
    num_gen = 1,
    num_enc_dec = 1,
    lr_enc = 1.0e-3,
    lr_dec = 1.0e-3,
    lr_gen = 1.0e-3,
    lambda_AE = 8.0,
    base = 1.0,
    sigma_list = [1.0, 2.0, 4.0, 8.0, 16.0] ./ 1.0
)
```
"""
@with_kw struct HyperParamsMMD
    target_model = Normal(23.0f0, 1.0f0)
    noise_model = Normal(0.0f0, 1.0f0)

    data_size::Int = 1000
    batch_size::Int = 100
    latent_dim::Int = 1
    epochs::Int = 1000
    num_gen::Int = 1
    num_enc_dec::Int = 1
    lr_enc::Float64 = 1.0e-3
    lr_dec::Float64 = 1.0e-3
    lr_gen::Float64 = 1.0e-3

    lambda_AE::Float64 = 8.0

    base::Float64 = 1.0
    sigma_list::Array{Float64,1} = [1.0, 2.0, 4.0, 8.0, 16.0] ./ base
end

# Draw `n` samples as a Float32 matrix with one sample per column, as Flux expects.
_sample(rng, d::UnivariateDistribution, dim, n) = Float32.(rand(rng, d, dim, n))
_sample(rng, d::MultivariateDistribution, _, n) = Float32.(rand(rng, d, n))

# MMD between two batches of codes, `n_features × batch_size`. The floor keeps the gradient of
# the square root finite when the two batches coincide.
function _mmd(codes_x, codes_y, sigma_list)
    mmd2 = mix_rbf_mmd2(permutedims(codes_x), permutedims(codes_y), sigma_list)
    return sqrt(max(mmd2, oftype(mmd2, 1.0e-8)))
end

"""
    train_mmd_gan(enc, dec, gen, hparams::HyperParamsMMD; rng=Random.default_rng(), progress=true)

Train an MMD GAN, updating `enc`, `dec` and `gen` in place.

The encoder and decoder maximise the MMD between the codes of real and generated samples,
minus `lambda_AE` times the reconstruction error of the autoencoder. The generator minimises
the same MMD.

# Arguments
- `enc`: The encoder, from data space to code space.
- `dec`: The decoder, from code space back to data space.
- `gen`: The generator, from noise space to data space.
- `hparams::HyperParamsMMD`: Hyperparameters for the MMD GAN training.
- `rng`: Random number generator for the target and noise batches.
- `progress`: Whether to show a progress bar.

All three models take and return matrices with one sample per column.

# Returns
A tuple of two `Vector{Float32}`:
- `losses_gen`: The generator loss at each generator step.
- `losses_dscr`: The encoder-decoder loss at each encoder-decoder step.
"""
function train_mmd_gan(
    enc, dec, gen, hparams::HyperParamsMMD; rng=Random.default_rng(), progress::Bool=true
)
    (; target_model, noise_model, batch_size, latent_dim, sigma_list) = hparams
    lambda_AE = Float32(hparams.lambda_AE)

    sample_target() = _sample(rng, target_model, 1, batch_size)
    sample_noise() = _sample(rng, noise_model, latent_dim, batch_size)

    gen_opt = Flux.setup(Flux.Adam(hparams.lr_gen), gen)
    enc_opt = Flux.setup(Flux.Adam(hparams.lr_enc), enc)
    dec_opt = Flux.setup(Flux.Adam(hparams.lr_dec), dec)

    losses_gen = Float32[]
    losses_dscr = Float32[]
    @showprogress enabled = progress for _ in 1:(hparams.epochs)
        for _ in 1:(hparams.num_enc_dec)
            target = sample_target()
            noise = sample_noise()
            loss, grads = Flux.withgradient(enc, dec) do enc, dec
                generated = gen(noise)
                codes_target = enc(target)
                codes_generated = enc(generated)
                L2_AE =
                    Flux.mse(dec(codes_target), target) +
                    Flux.mse(dec(codes_generated), generated)
                lambda_AE * L2_AE - _mmd(codes_target, codes_generated, sigma_list)
            end
            Flux.update!(enc_opt, enc, grads[1])
            Flux.update!(dec_opt, dec, grads[2])
            push!(losses_dscr, loss)
        end
        for _ in 1:(hparams.num_gen)
            target = sample_target()
            noise = sample_noise()
            loss, grads = Flux.withgradient(gen) do gen
                _mmd(enc(target), enc(gen(noise)), sigma_list)
            end
            Flux.update!(gen_opt, gen, grads[1])
            push!(losses_gen, loss)
        end
    end
    return (losses_gen, losses_dscr)
end

export train_mmd_gan, HyperParamsMMD

end
