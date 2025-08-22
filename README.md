# HyperDualAD.jl

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://Adi-Baba.github.io/HyperDualAD.jl/stable)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://Adi-Baba.github.io/HyperDualAD.jl/dev)
[![Build Status](https://github.com/Adi-Baba/HyperDualAD.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/Adi-Baba/HyperDualAD.jl/actions/workflows/CI.yml)
[![Coverage](https://codecov.io/gh/Adi-Baba/HyperDualAD.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/Adi-Baba/HyperDualAD.jl)

`HyperDualAD.jl` is a Julia package for second-order forward-mode automatic differentiation using hyper-dual numbers.

## Overview

This package provides a simple and efficient implementation of hyper-dual numbers (`ε₁²=ε₂²=ε₁ε₂=0`) to compute exact first and second derivatives. It is particularly useful for calculating gradients and Hessians of scalar-valued functions. The implementation is optimized for performance on the CPU with minimal memory allocations by leveraging `StaticArrays.jl`.

Key features:
- `HyperDual` number type with overloaded arithmetic and elementary functions.
- `second_derivative(f, x)` for scalar functions.
- `hessian(f, x)` and `gradient_hessian(f, x)` for multivariate functions.
- In-place, non-allocating versions (`hessian!`, `gradient_hessian!`) for performance-critical code.

## Installation

The package is not yet registered in the General registry. It can be installed directly from its GitHub repository. From the Julia REPL, type `]` to enter the Pkg REPL mode and run:

```
pkg> add https://github.com/Adi-Baba/HyperDualAD.jl
```

(Note: This is a placeholder URL. Once registered, installation will be `pkg> add HyperDualAD`.)

## Usage

Here is a basic example of how to compute the gradient and Hessian of a function using `HyperDualAD.jl`.

```julia
using HyperDualAD
using LinearAlgebra

# Define a scalar-valued function of a vector
f(x) = x[1]^2 * sin(x[2])
x = [2.0, pi/2]

# Compute the gradient and Hessian simultaneously
grad, H = gradient_hessian(f, x)

# Expected Gradient at x = [2.0, pi/2]:
# ∇f(x) = [2*x[1]*sin(x[2]), x[1]^2*cos(x[2])]
# ∇f([2, π/2]) = [2*2*sin(π/2), 2^2*cos(π/2)] = [4.0, 0.0]

# Expected Hessian at x = [2.0, pi/2]:
# H(x) = [[2*sin(x[2]), 2*x[1]*cos(x[2])],
#         [2*x[1]*cos(x[2]), -x[1]^2*sin(x[2])]]
# H([2, π/2]) = [[2*sin(π/2), 2*2*cos(π/2)],
#                [2*2*cos(π/2), -2^2*sin(π/2)]]
#             = [[2.0, 0.0], [0.0, -4.0]]


println("Point: ", x)
println("\nComputed Gradient:")
display(grad)

println("\nComputed Hessian:")
display(H)
```

You can also compute just the second derivative of a scalar function:

```julia
g(t) = t^3
t = 2.0

# g'(t) = 3t^2 => g'(2) = 12
# g''(t) = 6t => g''(2) = 12

g_double_prime = second_derivative(g, t)
println("\nSecond derivative of g(t)=t^3 at t=2.0 is: ", g_double_prime)
```

## License

This project is licensed under the MIT License.