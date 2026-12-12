#!/usr/bin/env python3
"""Generates the MLIR (GPU dialect) of ZLUDA's cuRAND for Apple GPUs (src/rand.rs launches the kernels;
mlir/build.sh compiles them).

Pseudo-random generators are counter based: word g (a 64-bit position in the generator's stream) is lane g % 4 of
Philox4x32-10 (Salmon, Moraes, Dror, Shaw: "Parallel random numbers: as easy as 1, 2, 3", SC 2011) of the counter
(g / 4 low, g / 4 high, 0, 0) under the key (k0, k1). Generating n results from offset o uses words o, o + 1, ...
(two per double, two per normal pair of floats, four per normal pair of doubles). Poisson results draw from their
own substreams: counter (o + e low, o + e high, draw + 1, 0x5049).

Distributions: uniform floats in (0, 1] ((w >> 8) + 1) * 2^-24, doubles ((53 bits) + 1) * 2^-53; normal by the
Box-Muller transform of a pair of uniforms (log-normal: its exponential); Poisson by inversion of the CDF for
lambda < 12, otherwise the PTRS transformed rejection (Hoermann, "The transformed rejection method for generating
Poisson random variables", 1993).

Quasi-random: Sobol sequences, point i of dimension d is the xor of direction numbers v[d][k] over the set bits k of
i's Gray code (scrambled: xor a per-dimension constant); results ordered by dimension. Uniform: the point's top
bits plus half a unit (in (0, 1)); normal: the inverse normal CDF (Newton's method on erfc).
"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "mlir"))
from mlirgen import Kernel, buf, module  # noqa: E402

M0, M1 = 0xD2511F53, 0xCD9E8D57
W0, W1 = 0x9E3779B9, 0xBB67AE85


def u32c(k, v):
    """an i32 constant of the unsigned value v"""
    v &= 0xFFFFFFFF
    return k.const(v - (1 << 32) if v >= 1 << 31 else v, "i32")


def philox(k, c, key):
    """the four output words of Philox4x32-10"""
    c0, c1, c2, c3 = c
    k0, k1 = key
    for r in range(10):
        lo0, hi0 = k.mului_ext(u32c(k, M0), c0)
        lo1, hi1 = k.mului_ext(u32c(k, M1), c2)
        c0, c1, c2, c3 = (k.bxor(k.bxor(hi1, c1), k0), lo1, k.bxor(k.bxor(hi0, c3), k1), lo0)
        if r < 9:
            k0 = k.add(k0, u32c(k, W0))
            k1 = k.add(k1, u32c(k, W1))
    return [c0, c1, c2, c3]


def split64(k, g):
    """(low, high) i32 words of an i64"""
    lo = k.cast("trunci", g, "i32")
    hi = k.cast("trunci", k.shru(g, k.const(32, "i64")), "i32")
    return lo, hi


def word(k, g):
    """the stream's word at the i64 position g"""
    b = k.shru(g, k.const(2, "i64"))
    lane = k.cast("trunci", k.band(g, k.const(3, "i64")), "i32")
    lo, hi = split64(k, b)
    z = k.const(0, "i32")
    w = philox(k, [lo, hi, z, z], ["k0", "k1"])
    r01 = k.select(k.cmpi("eq", lane, 0), w[0], w[1])
    r23 = k.select(k.cmpi("eq", lane, 2), w[2], w[3])
    return k.select(k.cmpi("ult", lane, 2), r01, r23)


def pos(k, e, mult=1, plus=0):
    """the i64 position off + e * mult + plus"""
    e64 = k.cast("extui", e, "i64")
    if mult != 1:
        e64 = k.mul(e64, k.const(mult, "i64"))
    if plus:
        e64 = k.add(e64, k.const(plus, "i64"))
    return k.add("off", e64)


def unif_f32(k, w):
    """(w >> 8) + 1 times 2^-24: (0, 1]"""
    m = k.add(k.shru(w, 8), 1)
    return k.mul(k.cast("uitofp", m, "f32"), k.const(2.0 ** -24, "f32"))


def unif_f64(k, w0, w1):
    """53 bits of (w0, w1), plus 1, times 2^-53: (0, 1]"""
    a = k.cast("extui", w0, "i64")
    b = k.cast("extui", w1, "i64")
    m = k.bor(k.shl(k.shru(a, k.const(11, "i64")), k.const(32, "i64")), b)
    m = k.add(m, k.const(1, "i64"))
    return k.mul(k.cast("uitofp", m, "f64"), k.const(2.0 ** -53, "f64"))


PRNG_ARGS = [("n", "i32"), ("k0", "i32"), ("k1", "i32"), ("off", "i64")]


def prng_u32():
    k = Kernel("prng_u32", PRNG_ARGS + [("out", buf("i32"))])
    with k.grid_loop("n") as e:
        k.store(word(k, pos(k, e)), "out", e)
    return k.text()


def prng_uniform(t):
    k = Kernel("prng_uniform_" + t, PRNG_ARGS + [("out", buf(t))])
    with k.grid_loop("n") as e:
        if t == "f32":
            v = unif_f32(k, word(k, pos(k, e)))
        else:
            v = unif_f64(k, word(k, pos(k, e, 2)), word(k, pos(k, e, 2, 1)))
        k.store(v, "out", e)
    return k.text()


def prng_normal(t):
    """element e is the cosine (even e) or sine (odd e) half of the Box-Muller pair e / 2; log != 0: exp of it"""
    k = Kernel("prng_normal_" + t, PRNG_ARGS + [("mean", t), ("std", t), ("lg", "i32"), ("out", buf(t))])
    with k.grid_loop("n") as e:
        j = k.shru(e, 1)
        if t == "f32":
            u1 = unif_f32(k, word(k, pos(k, j, 2)))
            u2 = unif_f32(k, word(k, pos(k, j, 2, 1)))
        else:
            u1 = unif_f64(k, word(k, pos(k, j, 4)), word(k, pos(k, j, 4, 1)))
            u2 = unif_f64(k, word(k, pos(k, j, 4, 2)), word(k, pos(k, j, 4, 3)))
        r = k.math("sqrt", k.mul(k.const(-2.0, t), k.math("log", u1)))
        a = k.mul(u2, k.const(2 * math.pi, t))
        odd = k.cmpi("ne", k.band(e, 1), 0)
        cs = k.select(odd, k.math("sin", a), k.math("cos", a))
        v = k.fma(k.mul(r, cs), "std", "mean")
        ex = k.math("exp", v)
        k.store(k.select(k.cmpi("ne", "lg", 0), ex, v), "out", e)
    return k.text()


def prng_poisson():
    """Poisson(lambda) per element, from the element's own substream of uniforms"""
    k = Kernel("prng_poisson", PRNG_ARGS + [("lam", "f64"), ("out", buf("i32"))])
    lam = k.cast("truncf", "lam", "f32")
    small = k.cmpf("olt", "lam", k.const(12.0, "f64"))
    # PTRS constants
    slam = k.math("sqrt", lam)
    loglam = k.math("log", lam)
    b = k.fma(slam, k.const(2.53, "f32"), k.const(0.931, "f32"))
    a = k.fma(b, k.const(0.02483, "f32"), k.const(-0.059, "f32"))
    invalpha = k.add(k.divf(k.const(1.1328, "f32"), k.sub(b, k.const(3.4, "f32"))), k.const(1.1239, "f32"))
    vr = k.sub(k.const(0.9277, "f32"), k.divf(k.const(3.6224, "f32"), k.sub(b, k.const(2.0, "f32"))))
    loginva = k.math("log", invalpha)
    loglam64 = k.cast("extf", loglam, "f64")
    expneg = k.math("exp", k.neg(lam))
    with k.grid_loop("n") as e:
        g = pos(k, e)
        glo, ghi = split64(k, g)
        tag = k.const(0x5049, "i32")

        def draw(d):
            """the d-th (an i32 SSA value) uniform of the element: Philox of (g, d + 1, tag)"""
            w = philox(k, [glo, ghi, k.add(d, 1), tag], ["k0", "k1"])
            return unif_f32(k, w[0]), unif_f32(k, w[1])

        with k.if_(small, ["i32"]) as f:
            # inversion: the smallest k with F(k) >= u (bounded: lambda < 12 reaches F = 1 - 2^-24 long before)
            u, _ = draw(k.const(0, "i32"))
            with k.for_(0, 64, 1, [k.const(0, "i32"), expneg, expneg, k.const(0, "i32")]) as (it, (kk, p, cdf, done)):
                stop = k.bor(k.cmpi("ne", done, 0), k.cmpf("oge", cdf, u))
                with k.if_(stop, ["i32", "f32", "f32", "i32"]) as g2:
                    k.yield_(kk, p, cdf, k.const(1, "i32"))
                    g2.else_()
                    k1 = k.add(kk, 1)
                    p1 = k.mul(p, k.divf(lam, k.cast("uitofp", k1, "f32")))
                    k.yield_(k1, p1, k.add(cdf, p1), done)
                k.yield_(*g2.results)
            loop = k._last_for
            k.yield_(loop.results[0])
            f.else_()
            # PTRS
            init = [k.const(0, "i32"), k.const(0, "i32")]
            with k.for_(0, 256, 1, init) as (it, (res, done)):
                with k.if_(k.cmpi("ne", done, 0), ["i32", "i32"]) as g3:
                    k.yield_(res, done)
                    g3.else_()
                    u0, v = draw(it)
                    uu = k.sub(u0, k.const(0.5, "f32"))
                    us = k.sub(k.const(0.5, "f32"), k.math("absf", uu))
                    kf = k.math("floor", k.add(k.mul(k.add(k.divf(k.mul(a, k.const(2.0, "f32")), us), b), uu),
                                               k.add(lam, k.const(0.43, "f32"))))
                    ki = k.cast("fptosi", kf, "i32")
                    quick = k.band(k.cmpf("oge", us, k.const(0.07, "f32")), k.cmpf("ole", v, vr))
                    reject = k.bor(k.cmpf("olt", kf, k.const(0.0, "f32")),
                                   k.band(k.cmpf("olt", us, k.const(0.013, "f32")), k.cmpf("ogt", v, us)))
                    # log V + log(invalpha) - log(a / us^2 + b) <= -lambda + k log lambda - log k!   (in double)
                    lhs = k.add(k.add(k.math("log", v), loginva),
                                k.neg(k.math("log", k.add(k.divf(a, k.mul(us, us)), b))))
                    lhs64 = k.cast("extf", lhs, "f64")
                    k64 = k.cast("extf", kf, "f64")
                    rhs = k.sub(k.add(k.neg("lam"), k.mul(k64, loglam64)), logfact(k, k64))
                    accept = k.bor(quick, k.band(k.cmpi("eq", reject, 0, "i1"), k.cmpf("ole", lhs64, rhs)))
                    k.yield_(ki, k.cast("extui", accept, "i32"))
                k.yield_(*g3.results)
            k.yield_(k._last_for.results[0])
        k.store(f.results[0], "out", e)
    return k.text()


def logfact(k, x):
    """log(x!) for an integral double x >= 0: a table below 10, Stirling's series above"""
    t = "f64"
    table = [math.lgamma(i + 1.0) for i in range(10)]
    r = k.const(table[9], t)
    for i in range(8, -1, -1):
        r = k.select(k.cmpf("oeq", x, k.const(float(i), t)), k.const(table[i], t), r)
    y = k.add(x, k.const(1.0, t))
    iy = k.divf(k.const(1.0, t), y)
    iy2 = k.mul(iy, iy)
    # (y - 1/2) log y - y + log(2 pi) / 2 + 1 / (12 y) - 1 / (360 y^3) + 1 / (1260 y^5)
    ser = k.mul(iy, k.add(k.const(1.0 / 12, t), k.mul(iy2, k.add(k.const(-1.0 / 360, t),
                                                                  k.mul(iy2, k.const(1.0 / 1260, t))))))
    st = k.add(k.add(k.sub(k.mul(k.sub(y, k.const(0.5, t)), k.math("log", y)), y),
                     k.const(0.5 * math.log(2 * math.pi), t)), ser)
    return k.select(k.cmpf("olt", x, k.const(9.5, t)), r, st)


def inv_normal(k, u, t):
    """the standard normal quantile of u in (0, 1): an initial rational approximation (Abramowitz and Stegun
    26.2.23) refined by Newton's method on the CDF 0.5 erfc(-x / sqrt 2)"""
    half = k.const(0.5, t)
    lower = k.cmpf("olt", u, half)
    p = k.select(lower, u, k.sub(k.const(1.0, t), u))
    tt = k.math("sqrt", k.mul(k.const(-2.0, t), k.math("log", p)))
    num = k.fma(k.fma(tt, k.const(0.010328, t), k.const(0.802853, t)), tt, k.const(2.515517, t))
    den = k.fma(k.fma(k.fma(tt, k.const(0.001308, t), k.const(0.189269, t)), tt, k.const(1.432788, t)), tt,
                k.const(1.0, t))
    # x0 >= 0 is the quantile of 1 - p; z = -x0 that of p
    z = k.neg(k.sub(tt, k.divf(num, den)))
    for _ in range(3 if t == "f32" else 4):
        cdf = k.mul(half, k.math("erfc", k.mul(z, k.const(-1.0 / math.sqrt(2.0), t))))
        pdf = k.mul(k.math("exp", k.mul(k.mul(z, z), k.const(-0.5, t))), k.const(1.0 / math.sqrt(2 * math.pi), t))
        z = k.sub(z, k.divf(k.sub(cdf, p), pdf))
    return k.select(lower, z, k.neg(z))


def sobol(width, out):
    """out: "u" (raw), "f32" / "f64" uniform or (mode != 0) normal / log-normal. Point i (= off + j) of dimension d
    (out[d * per + j], per = n / dims)"""
    it = "i32" if width == 32 else "i64"
    ot = {"u": it, "f32": "f32", "f64": "f64"}[out]
    args = [("n", "i32"), ("dims", "i32"), ("off", "i64"), ("dirs", buf(it)), ("scr", buf(it))]
    if out != "u":
        args += [("mode", "i32"), ("mean", ot), ("std", ot)]
    k = Kernel("sobol%d_%s" % (width, out), args + [("out", buf(ot))])
    per = k.divu("n", "dims")
    with k.grid_loop("n") as e:
        d = k.divu(e, per)
        j = k.remu(e, per)
        i = k.add("off", k.cast("extui", j, "i64"))
        gray = k.bxor(i, k.shru(i, k.const(1, "i64")))
        base = k.mul(d, width)
        zero = k.const(0, it)
        with k.for_(0, width, 1, [zero]) as (b, (acc,)):
            bit = k.band(k.shru(gray, k.cast("extui", b, "i64")), k.const(1, "i64"))
            v = k.load("dirs", k.add(base, b))
            x = k.bxor(acc, v)
            k.yield_(k.select(k.cmpi("ne", bit, k.const(0, "i64")), x, acc))
        x = k.bxor(k._last_for.results[0], k.load("scr", d))
        if out == "u":
            k.store(x, "out", e)
            continue_store = False
        else:
            continue_store = True
        if continue_store:
            # (x + 1/2) 2^-width in (0, 1), from the top bits of the type's precision
            if ot == "f32":
                m = k.shru(x, 8) if width == 32 else k.cast("trunci", k.shru(x, k.const(40, "i64")), "i32")
                u = k.mul(k.add(k.cast("uitofp", m, "f32"), k.const(0.5, "f32")), k.const(2.0 ** -24, "f32"))
            else:
                if width == 32:
                    m = k.cast("extui", x, "i64")
                    u = k.mul(k.add(k.cast("uitofp", m, "f64"), k.const(0.5, "f64")), k.const(2.0 ** -32, "f64"))
                else:
                    m = k.shru(x, k.const(11, "i64"))
                    u = k.mul(k.add(k.cast("uitofp", m, "f64"), k.const(0.5, "f64")), k.const(2.0 ** -53, "f64"))
            nz = inv_normal(k, u, ot)
            v = k.fma(nz, "std", "mean")
            normal = k.select(k.cmpi("eq", "mode", 2), k.math("exp", v), v)
            k.store(k.select(k.cmpi("eq", "mode", 0), u, normal), "out", e)
    return k.text()


def main():
    funcs = [prng_u32(), prng_uniform("f32"), prng_uniform("f64"), prng_normal("f32"), prng_normal("f64"),
             prng_poisson()]
    for w in (32, 64):
        for o in ("u", "f32", "f64"):
            funcs.append(sobol(w, o))
    print(module("zluda_rand", funcs))


main()
