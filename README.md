# MMD_GAN.jl

[![Build Status](https://github.com/josemanuel22/MMD_GAN.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/josemanuel22/MMD_GAN.jl/actions/workflows/CI.yml?query=branch%3Amain)

## Overview
`MMD_GAN.jl` is a Julia module implementing a [Maximum Mean Discrepancy (MMD) Generative Adversarial Network](https://arxiv.org/pdf/1705.08584.pdf). This module provides functionalities to train GAN models using MMD for measuring the discrepancy between the generated and real data distributions. It is designed for easy experimentation with different hyperparameters and model architectures.

## Installation
Requires Julia 1.10 or later.

```julia
using Pkg
Pkg.add(url="https://github.com/josemanuel22/MMD_GAN.jl")
```

## Usage
- `HyperParamsMMD`: the target and noise distributions and the training hyperparameters.
- `train_mmd_gan`: trains the encoder, decoder and generator in place and returns the losses.

The models take and return matrices with one sample per column, the usual Flux layout.

### Example
```julia
using MMD_GAN, Flux, Distributions, Random, Statistics

Random.seed!(1)

enc = Chain(Dense(1 => 11, elu), Dense(11 => 29, elu))
dec = Chain(Dense(29 => 11, elu), Dense(11 => 1))
gen = Chain(Dense(1 => 7, elu), Dense(7 => 13, elu), Dense(13 => 7, elu), Dense(7 => 1))

hparams = HyperParamsMMD(;
    target_model=Normal(4.0f0, 2.0f0),
    noise_model=Normal(0.0f0, 1.0f0),
    batch_size=100,
    epochs=3000,
)

losses_gen, losses_dscr = train_mmd_gan(enc, dec, gen, hparams)

samples = gen(randn(Float32, 1, 10_000))
mean(samples), std(samples)  # close to (4, 2)
```

Multivariate distributions work too: with `target_model=MvNormal(...)` in dimension `d`, use an encoder with `d` inputs and a decoder and generator with `d` outputs. With a univariate `noise_model`, set the generator's input dimension with `latent_dim`.

### Differences from the paper
The training loop leaves out the weight clipping of the encoder and the rank-hinge (feasible set reduction) term.

## Contributing
Contributions to MMD_GAN.jl are welcome: please open an issue or a pull request.

## License
This project is licensed under the [MIT License](LICENSE).

