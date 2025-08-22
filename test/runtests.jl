using HyperDualAD
using Test
using LinearAlgebra

@testset "HyperDualAD.jl" begin

    @testset "Constructors and Properties" begin
        h = HyperDual(1.0, 2.0, 3.0, 4.0)
        @test real(h) == 1.0
        @test HyperDualAD.eps1(h) == 2.0
        @test HyperDualAD.eps2(h) == 3.0
        @test HyperDualAD.eps1eps2(h) == 4.0
        @test h == HyperDual{Float64}(1, 2, 3, 4)
        @test convert(HyperDual{Float32}, h) isa HyperDual{Float32}
        @test zero(h) == HyperDual(0.0, 0.0, 0.0, 0.0)
        @test one(h) == HyperDual(1.0, 0.0, 0.0, 0.0)
    end

    @testset "Arithmetic" begin
        a = HyperDual(1, 2, 3, 4)
        b = HyperDual(5, 6, 7, 8)
        
        # Addition
        @test a + b == HyperDual(6, 8, 10, 12)
        @test a + 5 == HyperDual(6, 2, 3, 4)
        @test 5 + a == HyperDual(6, 2, 3, 4)

        # Subtraction
        @test a - b == HyperDual(-4, -4, -4, -4)
        @test a - 1 == HyperDual(0, 2, 3, 4)
        @test 1 - a == HyperDual(0, -2, -3, -4)

        # Multiplication
        # (1*5, 1*6+2*5, 1*7+3*5, 1*8+2*7+3*6+4*5) = (5, 16, 22, 60)
        @test a * b == HyperDual(5, 16, 22, 60)
        @test a * 2 == HyperDual(2, 4, 6, 8)
        @test 2 * a == HyperDual(2, 4, 6, 8)

        # Division
        @test b / 2 == HyperDual(2.5, 3.0, 3.5, 4.0)
        @test isapprox(a * inv(a), one(a))
        @test isapprox(b * (a/b), a)
    end

    @testset "Elementary Functions" begin
        x = 2.0
        h = HyperDual(x, 1.0, 0.0, 0.0) # Perturb only in one direction for f'(x)

        # exp
        res_exp = exp(h)
        @test real(res_exp) ≈ exp(x)
        @test HyperDualAD.eps1(res_exp) ≈ exp(x) # f'(x)
        @test HyperDualAD.eps2(res_exp) == 0.0
        @test HyperDualAD.eps1eps2(res_exp) == 0.0

        # sin/cos
        s, c = sin(x), cos(x)
        res_sin = sin(h)
        @test real(res_sin) ≈ s
        @test HyperDualAD.eps1(res_sin) ≈ c
        res_cos = cos(h)
        @test real(res_cos) ≈ c
        @test HyperDualAD.eps1(res_cos) ≈ -s
    end

    @testset "Derivatives" begin
        # Scalar function
        f(x) = x^3 * sin(x)
        x = 1.5
        # f''(x) = (6x - x³)sin(x) + 6x²cos(x)
        f_prime_prime_exact = (6x - x^3)*sin(x) + 6x^2*cos(x)
        
        @test second_derivative(f, x) ≈ f_prime_prime_exact

        # Multivariate function
        g(v) = v[1]^2 * v[2] + exp(v[1] * v[2])
        p = [2.0, 3.0]

        # Gradient: [2xy + y*exp(xy), x² + x*exp(xy)]
        grad_exact = [12 + 3exp(6), 4 + 2exp(6)]

        # Hessian: [2y+y²exp(xy), 2x+exp(xy)+xy*exp(xy); 2x+exp(xy)+xy*exp(xy), x²exp(xy)]
        H_exact = [6+9exp(6)   4+7exp(6);
                   4+7exp(6)   4exp(6)]

        grad, H = gradient_hessian(g, p)
        @test grad ≈ grad_exact
        @test H ≈ H_exact

        # Test mutating versions
        grad_mut = similar(grad)
        H_mut = similar(H)
        workspace = [HyperDual(x) for x in p]
        gradient_hessian!(grad_mut, H_mut, g, p, workspace)
        @test grad_mut ≈ grad_exact
        @test H_mut ≈ H_exact
        
        # Test hessian only
        H_only = hessian(g, p)
        @test H_only ≈ H_exact
    end

    @testset "Promotion Rules" begin
        @test promote_type(HyperDual{Int}, HyperDual{Float64}) == HyperDual{Float64}
        @test promote_type(HyperDual{Int}, Float32) == HyperDual{Float32}
        
        h_int = HyperDual(1, 2, 3, 4)
        f_64 = 2.0

        p1_a, p1_b = promote(h_int, f_64)
        @test p1_a isa HyperDual{Float64}
        @test p1_b isa HyperDual{Float64}
        @test p1_a == HyperDual(1.0, 2.0, 3.0, 4.0)
        @test p1_b == HyperDual(2.0, 0.0, 0.0, 0.0)
    end
end