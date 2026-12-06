#!/usr/bin/env python3
"""Generates kernels.mlir: the device code of ZLUDA's cuFFT for Apple GPUs, in MLIR's GPU dialect.

Compiled like cuBLAS's kernels (blas/build.sh): the LLVM fork's MLIR, GPU -> AIR (convert-gpu-to-air) -> an AGX
object (gpu-module-to-binary with #air.target<chip = "agx-g14c">), see fft/build.sh and build.rs. Each kernel is
instantiated for f32 (prefix s: cufftComplex) and f64 (prefix d: cufftDoubleComplex, emulated by llvm-air2agx).

Complex data is interleaved (re, im) in an array of the real type; every kernel works on a contiguous, row-major
buffer of `total` complex elements (a batch of transforms) except the layout kernels, which move data between
that and the user's layout. src/fft.rs launches them.

* {p}fft_stage: one pass of a mixed-radix Stockham FFT (autosort: no bit reversal) along one axis. For an axis of
  length n, element stride s (the product of the later axes), radix r and Ns (the product of the radices of the
  earlier passes): output o = (blk * Ns * r) + t * Ns + k of each transform is
      sum_{q < r} x[j + q * n / r] * w[(q * (k + t * Ns) * n / (Ns * r)) mod n],   j = blk * Ns + k
  with w[e] = exp(-2 pi i e / n) (the host's table, conjugated by sgn = -1 for the inverse transform): the twiddle
  of input q and the radix-r DFT in one factor. One thread per output; r is a runtime value (any radix), r = 1 with
  Ns = n is a copy.
* {p}fft_bfly{2,3,4,5,7,8,16}: the same pass for those radices, one thread per butterfly (each input loaded once, the
  radix-r DFT in registers).
* {p}fft_small: a whole power-of-two transform up to 2048 (f32) / 1024 (f64) points per workgroup, every pass in
  threadgroup memory (one launch per axis).
* {p}fft_gather: the user's layout (cufftPlanMany's embed / stride / dist, up to three dimensions) -> contiguous
  complex. mode 0 complex input, 1 real input (imaginary 0), 2 a half spectrum (C2R input: the last axis holds
  n / 2 + 1 elements, the others are the conjugates of their mirror elements).
* {p}fft_scatter: contiguous complex -> the user's layout. mode 0 complex, 1 the real part (C2R output), 2 the half
  spectrum (R2C output: last-axis indices up to n / 2).

  gen_kernels.py > kernels.mlir   (build.sh runs it)
"""
import math


TYPES = {"s": "f32", "d": "f64"}


def hdr():
    return "module attributes {gpu.container_module} {\n  gpu.module @zluda_fft [#air.target<chip = \"agx-g14c\">] {\n"


def ftr():
    return "  }\n}\n"


def gid():
    """global thread index (i32) and the grid's thread count"""
    return """      %bid = gpu.block_id x
      %bdim = gpu.block_dim x
      %tid = gpu.thread_id x
      %gdim = gpu.grid_dim x
      %b0 = arith.muli %bid, %bdim : index
      %gi = arith.addi %b0, %tid : index
      %gn = arith.muli %gdim, %bdim : index
      %i = arith.index_cast %gi : index to i32
      %stride = arith.index_cast %gn : index to i32
"""


def stage(p, t):
    return """    gpu.func @{p}fft_stage(%total: i32, %n: i32, %r: i32, %ns: i32, %s: i32, %x: memref<?x{t}, 1>, %y: memref<?x{t}, 1>, %w: memref<?x{t}, 1>, %sgn: {t}) kernel {{
{gid}      %c0 = arith.constant 0 : i32
      %c1 = arith.constant 1 : i32
      %zero = arith.constant 0.0 : {t}
      %nsr = arith.muli %ns, %r : i32
      %np = arith.divui %n, %r : i32
      %m = arith.divui %n, %nsr : i32
      %nsv = arith.muli %n, %s : i32
      scf.for %g = %i to %total step %stride : i32 {{
        %b = arith.divui %g, %n : i32
        %o = arith.remui %g, %n : i32
        %bo = arith.divui %b, %s : i32
        %bi = arith.remui %b, %s : i32
        %base0 = arith.muli %bo, %nsv : i32
        %base = arith.addi %base0, %bi : i32
        %blk = arith.divui %o, %nsr : i32
        %rem = arith.remui %o, %nsr : i32
        %tt = arith.divui %rem, %ns : i32
        %k = arith.remui %rem, %ns : i32
        %j0 = arith.muli %blk, %ns : i32
        %j = arith.addi %j0, %k : i32
        %tns = arith.muli %tt, %ns : i32
        %tk = arith.addi %tns, %k : i32
        %step = arith.muli %tk, %m : i32
        %acc:4 = scf.for %q = %c0 to %r step %c1 iter_args(%re = %zero, %im = %zero, %e = %c0, %ix = %j) -> ({t}, {t}, i32, i32) : i32 {{
          %ps = arith.muli %ix, %s : i32
          %pos = arith.addi %base, %ps : i32
          %a0 = arith.addi %pos, %pos : i32
          %a1 = arith.addi %a0, %c1 : i32
          %a0x = arith.index_cast %a0 : i32 to index
          %a1x = arith.index_cast %a1 : i32 to index
          %xr = memref.load %x[%a0x] : memref<?x{t}, 1>
          %xi = memref.load %x[%a1x] : memref<?x{t}, 1>
          %e0 = arith.addi %e, %e : i32
          %e1 = arith.addi %e0, %c1 : i32
          %e0x = arith.index_cast %e0 : i32 to index
          %e1x = arith.index_cast %e1 : i32 to index
          %wr = memref.load %w[%e0x] : memref<?x{t}, 1>
          %wi0 = memref.load %w[%e1x] : memref<?x{t}, 1>
          %wi = arith.mulf %wi0, %sgn : {t}
          %rr = math.fma %xr, %wr, %re : {t}
          %xiwi = arith.mulf %xi, %wi : {t}
          %re2 = arith.subf %rr, %xiwi : {t}
          %ri = math.fma %xr, %wi, %im : {t}
          %im2 = math.fma %xi, %wr, %ri : {t}
          %en = arith.addi %e, %step : i32
          %wrap = arith.cmpi uge, %en, %n : i32
          %enw = arith.subi %en, %n : i32
          %e2 = arith.select %wrap, %enw, %en : i32
          %ix2 = arith.addi %ix, %np : i32
          scf.yield %re2, %im2, %e2, %ix2 : {t}, {t}, i32, i32
        }}
        %os = arith.muli %o, %s : i32
        %opos = arith.addi %base, %os : i32
        %o0 = arith.addi %opos, %opos : i32
        %o1 = arith.addi %o0, %c1 : i32
        %o0x = arith.index_cast %o0 : i32 to index
        %o1x = arith.index_cast %o1 : i32 to index
        memref.store %acc#0, %y[%o0x] : memref<?x{t}, 1>
        memref.store %acc#1, %y[%o1x] : memref<?x{t}, 1>
      }}
      gpu.return
    }}
""".format(p=p, t=t, gid=gid())


BFLY = (2, 3, 4, 5, 7, 8, 16)


def bfly(p, t, r, tag=None, shared=False):
    """{p}fft_bfly{r}: the pass of {p}fft_stage for radix r = 2, 4 or 8, one thread per butterfly: the r inputs
    x[j + q n / r] (j = blk Ns + k) loaded once, twiddled by w[q k n / (Ns r)] (below n: no reduction), a radix-r DFT
    in registers (roots exp(-i sgn 2 pi / r): +-1, +-i, (+-1 +-i) / sqrt 2) and the r outputs stored at
    blk Ns r + t Ns + k. `total` counts elements (total / r butterflies)."""
    w = []
    cnt = [0]
    sfx = "" if tag is None else "_" + tag

    def v(prefix="v"):
        cnt[0] += 1
        return "%%%s%d%s" % (prefix, cnt[0], sfx)

    def N(name):
        return name + sfx

    def op(o, a, b):
        x = v()
        w.append("        %s = arith.%s %s, %s : %s" % (x, o, a, b, t))
        return x

    def cadd(a, b):
        return (op("addf", a[0], b[0]), op("addf", a[1], b[1]))

    def csub(a, b):
        return (op("subf", a[0], b[0]), op("subf", a[1], b[1]))

    def cmul(a, b):
        # (ar br - ai bi, ar bi + ai br)
        p0 = op("mulf", a[1], b[1])
        n0 = v("n")
        w.append("        %s = arith.negf %s : %s" % (n0, p0, t))
        re = v()
        w.append("        %s = math.fma %s, %s, %s : %s" % (re, a[0], b[0], n0, t))
        p1 = op("mulf", a[1], b[0])
        im = v()
        w.append("        %s = math.fma %s, %s, %s : %s" % (im, a[0], b[1], p1, t))
        return (re, im)

    def mul_mi(a):
        """a (-i sgn): (sgn a_im, -sgn a_re)"""
        re = op("mulf", "%sgn", a[1])
        im = op("mulf", "%nsgn", a[0])
        return (re, im)

    def mul_w8(a, third):
        """a exp(-i sgn pi / 4) = c (a_re + sgn a_im, a_im - sgn a_re); the cube: c (sgn a_im - a_re, -(a_im + sgn a_re))"""
        si = op("mulf", "%sgn", a[1])
        sr = op("mulf", "%sgn", a[0])
        if not third:
            return (op("mulf", "%rt", op("addf", a[0], si)), op("mulf", "%rt", op("subf", a[1], sr)))
        return (op("mulf", "%rt", op("subf", si, a[0])), op("mulf", "%nrt", op("addf", a[1], sr)))

    def const(x):
        c = v("k")
        w.append("        %s = arith.constant %s : %s" % (c, repr(float(x)), t))
        return c

    def fma(a, b, c):
        x = v()
        w.append("        %s = math.fma %s, %s, %s : %s" % (x, a, b, c, t))
        return x

    def dft_odd(ys):
        """odd r: pairs q, r - q, A = y_q + y_(r-q), B = sgn (y_q - y_(r-q)); o_t = y_0 + sum cos(2 pi t q / r) A
        + sin(2 pi t q / r) (B_im, -B_re)"""
        r_ = len(ys)
        h = (r_ - 1) // 2
        A = [cadd(ys[q], ys[r_ - q]) for q in range(1, h + 1)]
        B = [csub(ys[q], ys[r_ - q]) for q in range(1, h + 1)]
        SBi = [op("mulf", "%sgn", b[1]) for b in B]
        NSBr = [op("mulf", "%nsgn", b[0]) for b in B]
        outs = []
        sr, si = ys[0]
        for a in A:
            sr, si = op("addf", sr, a[0]), op("addf", si, a[1])
        outs.append((sr, si))
        for tt in range(1, r_):
            re, im = ys[0]
            for q in range(1, h + 1):
                ang = 2 * math.pi * ((tt * q) % r_) / r_
                c, sn = const(math.cos(ang)), const(math.sin(ang))
                re = fma(c, A[q - 1][0], re)
                re = fma(sn, SBi[q - 1], re)
                im = fma(c, A[q - 1][1], im)
                im = fma(sn, NSBr[q - 1], im)
            outs.append((re, im))
        return outs

    def dft(ys):
        if len(ys) == 1:
            return ys
        if len(ys) == 2:
            return [cadd(ys[0], ys[1]), csub(ys[0], ys[1])]
        if len(ys) == 4:
            a, b = cadd(ys[0], ys[2]), csub(ys[0], ys[2])
            c, d = cadd(ys[1], ys[3]), mul_mi(csub(ys[1], ys[3]))
            return [cadd(a, c), cadd(b, d), csub(a, c), csub(b, d)]
        if len(ys) % 2:
            return dft_odd(ys)
        e = dft(ys[0::2])
        o = dft(ys[1::2])
        h = len(ys) // 2
        tw = [mul_root(o[q], q, len(ys)) for q in range(h)]
        return [cadd(e[q], tw[q]) for q in range(h)] + [csub(e[q], tw[q]) for q in range(h)]

    def mul_root(z, q, nn):
        """z exp(-i sgn 2 pi q / nn), q < nn / 2"""
        if q == 0:
            return z
        if 4 * q == nn:
            return mul_mi(z)
        if 8 * q == nn:
            return mul_w8(z, False)
        if 8 * q == 3 * nn:
            return mul_w8(z, True)
        ang = 2 * math.pi * q / nn
        c, sn = const(math.cos(ang)), const(math.sin(ang))
        si = op("mulf", "%sgn", z[1])
        nsr = op("mulf", "%nsgn", z[0])
        # (c zr + s sgn zi, c zi - s sgn zr)
        return (fma(c, z[0], op("mulf", sn, si)), fma(c, z[1], op("mulf", sn, nsr)))

    def sidx(pos):
        x0 = v("ix")
        w.append("        %s = arith.index_cast %s : i32 to index" % (x0, pos))
        return x0

    def cload(mem, pos):
        if shared and mem == "x":
            x0 = sidx(pos)
            re, im = v(), v()
            w.append("        %s = memref.load %%sre[%s] : memref<SHNx%s, 3>\n        %s = memref.load %%sim[%s] : memref<SHNx%s, 3>" % (re, x0, t, im, x0, t))
            return (re, im)
        a0 = v("a")
        w.append("        %s = arith.addi %s, %s : i32" % (a0, pos, pos))
        a1 = v("a")
        w.append("        %s = arith.addi %s, %%c1 : i32" % (a1, a0))
        x0, x1 = v("ix"), v("ix")
        w.append("        %s = arith.index_cast %s : i32 to index\n        %s = arith.index_cast %s : i32 to index" % (x0, a0, x1, a1))
        re, im = v(), v()
        w.append("        %s = memref.load %%%s[%s] : memref<?x%s, 1>\n        %s = memref.load %%%s[%s] : memref<?x%s, 1>" % (re, mem, x0, t, im, mem, x1, t))
        return (re, im)

    def cstore(val, pos):
        if shared:
            x0 = sidx(pos)
            w.append("        memref.store %s, %%sre[%s] : memref<SHNx%s, 3>\n        memref.store %s, %%sim[%s] : memref<SHNx%s, 3>" % (val[0], x0, t, val[1], x0, t))
            return
        a0 = v("a")
        w.append("        %s = arith.addi %s, %s : i32" % (a0, pos, pos))
        a1 = v("a")
        w.append("        %s = arith.addi %s, %%c1 : i32" % (a1, a0))
        x0, x1 = v("ix"), v("ix")
        w.append("        %s = arith.index_cast %s : i32 to index\n        %s = arith.index_cast %s : i32 to index" % (x0, a0, x1, a1))
        w.append("        memref.store %s, %%y[%s] : memref<?x%s, 1>\n        memref.store %s, %%y[%s] : memref<?x%s, 1>" % (val[0], x0, t, val[1], x1, t))

    # inputs
    xs = []
    for q in range(r):
        if q == 0:
            idx = N("%j")
        else:
            idx = v("i")
            w.append("        %s = arith.addi %s, %s : i32" % (idx, N("%j"), N("%%np%d" % q)))
        if shared:
            pos = idx
        else:
            ps = v("p")
            w.append("        %s = arith.muli %s, %%s : i32" % (ps, idx))
            pos = v("p")
            w.append("        %s = arith.addi %%base, %s : i32" % (pos, ps))
        xs.append(cload("x", pos))
    ys = [xs[0]]
    for q in range(1, r):
        e = v("e")
        w.append("        %s = arith.muli %s, %%c%d : i32" % (e, N("%km"), q))
        wr, wi0 = cload("w", e)
        wi = op("mulf", wi0, "%sgn")
        ys.append(cmul(xs[q], (wr, wi)))
    outs = dft(ys)
    compute = w[:]
    del w[:]
    for tt in range(r):
        o = v("o")
        w.append("        %s = arith.addi %s, %s : i32" % (o, N("%ob1"), N("%%nso%d" % tt) if tt else "%c0"))
        if shared:
            pos = o
        else:
            os_ = v("p")
            w.append("        %s = arith.muli %s, %%s : i32" % (os_, o))
            pos = v("p")
            w.append("        %s = arith.addi %%base, %s : i32" % (pos, os_))
        cstore(outs[tt], pos)
    if shared:
        return compute, w[:]
    w[:0] = compute
    consts = "".join("      %%c%d = arith.constant %d : i32\n" % (q, q) for q in range(2, r + 1) if q != 1)
    npq = "".join("      %%np%d = arith.muli %%np, %%c%d : i32\n" % (q, q) for q in range(1, r) if q > 1) + "      %np1 = arith.addi %np, %c0 : i32\n"
    nso = "".join("      %%nso%d = arith.muli %%ns, %%c%d : i32\n" % (q, q) for q in range(2, r)) + "      %nso1 = arith.addi %ns, %c0 : i32\n"
    return """    gpu.func @{p}fft_bfly{r}(%total: i32, %n: i32, %rr: i32, %ns: i32, %s: i32, %x: memref<?x{t}, 1>, %y: memref<?x{t}, 1>, %w: memref<?x{t}, 1>, %sgn: {t}) kernel {{
{gid}      %c0 = arith.constant 0 : i32
      %c1 = arith.constant 1 : i32
{consts}      %nsgn = arith.negf %sgn : {t}
      %rt = arith.constant 0.70710678118654752440 : {t}
      %nrt = arith.constant -0.70710678118654752440 : {t}
      %np = arith.divui %n, %c{r} : i32
{npq}{nso}      %nsr = arith.muli %ns, %c{r} : i32
      %m = arith.divui %n, %nsr : i32
      %nsv = arith.muli %n, %s : i32
      %nb = arith.divui %total, %c{r} : i32
      scf.for %g = %i to %nb step %stride : i32 {{
        %b = arith.divui %g, %np : i32
        %j = arith.remui %g, %np : i32
        %bo = arith.divui %b, %s : i32
        %bi = arith.remui %b, %s : i32
        %base0 = arith.muli %bo, %nsv : i32
        %base = arith.addi %base0, %bi : i32
        %k = arith.remui %j, %ns : i32
        %blk = arith.divui %j, %ns : i32
        %km = arith.muli %k, %m : i32
        %ob = arith.muli %blk, %nsr : i32
        %ob1 = arith.addi %ob, %k : i32
{body}
      }}
      gpu.return
    }}
""".format(p=p, t=t, r=r, gid=gid(), consts=consts, npq=npq, nso=nso, body="\n".join(w))


SMALL = {"f32": 4096, "f64": 2048}


def small(p, t):
    """{p}fft_small: a whole power-of-two transform (16 <= n <= SMALL[t], contiguous, s = 1) per workgroup of n / 4
    threads, in threadgroup memory: loaded once, np4 radix-4 Stockham passes (then one radix-2 pass if `odd`) in
    place (every thread's inputs read before a barrier, outputs written after it), stored once. One launch for the
    axis instead of one per pass."""
    sh = SMALL[t]
    c4, s4 = bfly(p, t, 4, tag="r4", shared=True)
    ca, sa = bfly(p, t, 2, tag="ra", shared=True)
    cb, sb = bfly(p, t, 2, tag="rb", shared=True)

    def j(body):
        return "\n".join(body).replace("SHN", str(sh))

    def setup(tag, r, jv, ns):
        return """        %j_{g} = arith.addi {jv}, %c0 : i32
        %k_{g} = arith.remui %j_{g}, {ns} : i32
        %blk_{g} = arith.divui %j_{g}, {ns} : i32
        %nsr_{g} = arith.muli {ns}, %c{r} : i32
        %m_{g} = arith.divui %n, %nsr_{g} : i32
        %km_{g} = arith.muli %k_{g}, %m_{g} : i32
        %ob_{g} = arith.muli %blk_{g}, %nsr_{g} : i32
        %ob1_{g} = arith.addi %ob_{g}, %k_{g} : i32
""".format(g=tag, r=r, jv=jv, ns=ns) + "".join("        %%nso%d_%s = arith.muli %s, %%c%d : i32\n" % (q, tag, ns, q) for q in range(1, r))

    return """    gpu.func @{p}fft_small(%total: i32, %n: i32, %np4: i32, %odd: i32, %x: memref<?x{t}, 1>, %y: memref<?x{t}, 1>, %w: memref<?x{t}, 1>, %sgn: {t}) workgroup(%sre: memref<{sh}x{t}, 3>, %sim: memref<{sh}x{t}, 3>) kernel {{
      %bidx = gpu.block_id x
      %gdx = gpu.grid_dim x
      %tidx = gpu.thread_id x
      %bdx = gpu.block_dim x
      %bid = arith.index_cast %bidx : index to i32
      %gd = arith.index_cast %gdx : index to i32
      %tid = arith.index_cast %tidx : index to i32
      %bd = arith.index_cast %bdx : index to i32
      %c0 = arith.constant 0 : i32
      %c1 = arith.constant 1 : i32
      %c2 = arith.constant 2 : i32
      %c3 = arith.constant 3 : i32
      %c4 = arith.constant 4 : i32
      %nsgn = arith.negf %sgn : {t}
      %rt = arith.constant 0.70710678118654752440 : {t}
      %nrt = arith.constant -0.70710678118654752440 : {t}
      %nt = arith.divui %total, %n : i32
      %q4 = arith.divui %n, %c4 : i32
      %np1_r4 = arith.addi %q4, %c0 : i32
      %np2_r4 = arith.muli %q4, %c2 : i32
      %np3_r4 = arith.muli %q4, %c3 : i32
      %h2 = arith.divui %n, %c2 : i32
      %np1_ra = arith.addi %h2, %c0 : i32
      %np1_rb = arith.addi %h2, %c0 : i32
      %tb = arith.addi %tid, %q4 : i32
      %isodd = arith.cmpi ne, %odd, %c0 : i32
      scf.for %b = %bid to %nt step %gd : i32 {{
        %base = arith.muli %b, %n : i32
        scf.for %e = %tid to %n step %bd : i32 {{
          %pe = arith.addi %base, %e : i32
          %a0 = arith.addi %pe, %pe : i32
          %a1 = arith.addi %a0, %c1 : i32
          %i0 = arith.index_cast %a0 : i32 to index
          %i1 = arith.index_cast %a1 : i32 to index
          %ie = arith.index_cast %e : i32 to index
          %xr = memref.load %x[%i0] : memref<?x{t}, 1>
          %xi = memref.load %x[%i1] : memref<?x{t}, 1>
          memref.store %xr, %sre[%ie] : memref<{sh}x{t}, 3>
          memref.store %xi, %sim[%ie] : memref<{sh}x{t}, 3>
        }}
        gpu.barrier
        %nsf = scf.for %ps = %c0 to %np4 step %c1 iter_args(%ns = %c1) -> (i32) : i32 {{
{s4setup}{c4}
          gpu.barrier
{s4}
          gpu.barrier
          scf.yield %nsr_r4 : i32
        }}
        scf.if %isodd {{
{sasetup}{sbsetup}{ca}
{cb}
          gpu.barrier
{sa}
{sb}
          gpu.barrier
        }}
        scf.for %e = %tid to %n step %bd : i32 {{
          %pe = arith.addi %base, %e : i32
          %a0 = arith.addi %pe, %pe : i32
          %a1 = arith.addi %a0, %c1 : i32
          %i0 = arith.index_cast %a0 : i32 to index
          %i1 = arith.index_cast %a1 : i32 to index
          %ie = arith.index_cast %e : i32 to index
          %xr = memref.load %sre[%ie] : memref<{sh}x{t}, 3>
          %xi = memref.load %sim[%ie] : memref<{sh}x{t}, 3>
          memref.store %xr, %y[%i0] : memref<?x{t}, 1>
          memref.store %xi, %y[%i1] : memref<?x{t}, 1>
        }}
        gpu.barrier
      }}
      gpu.return
    }}
""".format(p=p, t=t, sh=sh, s4setup=setup("r4", 4, "%tid", "%ns"), c4=j(c4), s4=j(s4),
           sasetup=setup("ra", 2, "%tid", "%nsf"), sbsetup=setup("rb", 2, "%tb", "%nsf"), ca=j(ca), cb=j(cb),
           sa=j(sa), sb=j(sb))


def coords():
    """(b, i0, i1, i2) of contiguous element g of a batch of n0 x n1 x n2 arrays"""
    return """        %b = arith.divui %g, %vol : i32
        %rr = arith.remui %g, %vol : i32
        %i2 = arith.remui %rr, %n2 : i32
        %r12 = arith.divui %rr, %n2 : i32
        %i1 = arith.remui %r12, %n1 : i32
        %i0 = arith.divui %r12, %n1 : i32
"""


def offset(name, i0, i1, i2):
    """%name = b * dist + ((i0 * e1 + i1) * e2 + i2) * str (in elements)"""
    return """        %{n}_a = arith.muli {i0}, %e1 : i32
        %{n}_b = arith.addi %{n}_a, {i1} : i32
        %{n}_c = arith.muli %{n}_b, %e2 : i32
        %{n}_d = arith.addi %{n}_c, {i2} : i32
        %{n}_e = arith.muli %{n}_d, %str : i32
        %{n}_f = arith.muli %b, %dist : i32
        %{n} = arith.addi %{n}_e, %{n}_f : i32
""".format(n=name, i0=i0, i1=i1, i2=i2)


def gather(p, t):
    return """    gpu.func @{p}fft_gather(%total: i32, %n0: i32, %n1: i32, %n2: i32, %x: memref<?x{t}, 1>, %str: i32, %dist: i32, %e1: i32, %e2: i32, %mode: i32, %y: memref<?x{t}, 1>) kernel {{
{gid}      %c0 = arith.constant 0 : i32
      %c1 = arith.constant 1 : i32
      %c2 = arith.constant 2 : i32
      %zero = arith.constant 0.0 : {t}
      %n12 = arith.muli %n1, %n2 : i32
      %vol = arith.muli %n0, %n12 : i32
      %isreal = arith.cmpi eq, %mode, %c1 : i32
      %ishalf = arith.cmpi eq, %mode, %c2 : i32
      %h0 = arith.divui %n2, %c2 : i32
      %h = arith.addi %h0, %c1 : i32
      scf.for %g = %i to %total step %stride : i32 {{
{coords}        %hi = arith.cmpi uge, %i2, %h : i32
        %mirror = arith.andi %ishalf, %hi : i1
        %m0a = arith.subi %n0, %i0 : i32
        %m0 = arith.remui %m0a, %n0 : i32
        %m1a = arith.subi %n1, %i1 : i32
        %m1 = arith.remui %m1a, %n1 : i32
        %m2 = arith.subi %n2, %i2 : i32
        %j0 = arith.select %mirror, %m0, %i0 : i32
        %j1 = arith.select %mirror, %m1, %i1 : i32
        %j2 = arith.select %mirror, %m2, %i2 : i32
{off}        %v:2 = scf.if %isreal -> ({t}, {t}) {{
          %ox = arith.index_cast %src : i32 to index
          %vr = memref.load %x[%ox] : memref<?x{t}, 1>
          scf.yield %vr, %zero : {t}, {t}
        }} else {{
          %s0 = arith.addi %src, %src : i32
          %s1 = arith.addi %s0, %c1 : i32
          %s0x = arith.index_cast %s0 : i32 to index
          %s1x = arith.index_cast %s1 : i32 to index
          %vr = memref.load %x[%s0x] : memref<?x{t}, 1>
          %vi0 = memref.load %x[%s1x] : memref<?x{t}, 1>
          %vin = arith.negf %vi0 : {t}
          %vi = arith.select %mirror, %vin, %vi0 : {t}
          scf.yield %vr, %vi : {t}, {t}
        }}
        %d0 = arith.addi %g, %g : i32
        %d1 = arith.addi %d0, %c1 : i32
        %d0x = arith.index_cast %d0 : i32 to index
        %d1x = arith.index_cast %d1 : i32 to index
        memref.store %v#0, %y[%d0x] : memref<?x{t}, 1>
        memref.store %v#1, %y[%d1x] : memref<?x{t}, 1>
      }}
      gpu.return
    }}
""".format(p=p, t=t, gid=gid(), coords=coords(), off=offset("src", "%j0", "%j1", "%j2"))


def scatter(p, t):
    return """    gpu.func @{p}fft_scatter(%total: i32, %n0: i32, %n1: i32, %n2: i32, %x: memref<?x{t}, 1>, %y: memref<?x{t}, 1>, %str: i32, %dist: i32, %e1: i32, %e2: i32, %mode: i32) kernel {{
{gid}      %c0 = arith.constant 0 : i32
      %c1 = arith.constant 1 : i32
      %c2 = arith.constant 2 : i32
      %n12 = arith.muli %n1, %n2 : i32
      %vol = arith.muli %n0, %n12 : i32
      %isreal = arith.cmpi eq, %mode, %c1 : i32
      %ishalf = arith.cmpi eq, %mode, %c2 : i32
      %h0 = arith.divui %n2, %c2 : i32
      %h = arith.addi %h0, %c1 : i32
      scf.for %g = %i to %total step %stride : i32 {{
{coords}        %hi = arith.cmpi uge, %i2, %h : i32
        %skip = arith.andi %ishalf, %hi : i1
        %keep = arith.xori %skip, %true : i1
        scf.if %keep {{
{off}          %s0 = arith.addi %g, %g : i32
          %s1 = arith.addi %s0, %c1 : i32
          %s0x = arith.index_cast %s0 : i32 to index
          %s1x = arith.index_cast %s1 : i32 to index
          %vr = memref.load %x[%s0x] : memref<?x{t}, 1>
          scf.if %isreal {{
            %ox = arith.index_cast %dst : i32 to index
            memref.store %vr, %y[%ox] : memref<?x{t}, 1>
          }} else {{
            %vi = memref.load %x[%s1x] : memref<?x{t}, 1>
            %d0 = arith.addi %dst, %dst : i32
            %d1 = arith.addi %d0, %c1 : i32
            %d0x = arith.index_cast %d0 : i32 to index
            %d1x = arith.index_cast %d1 : i32 to index
            memref.store %vr, %y[%d0x] : memref<?x{t}, 1>
            memref.store %vi, %y[%d1x] : memref<?x{t}, 1>
          }}
        }}
      }}
      gpu.return
    }}
""".format(p=p, t=t, gid=gid(), coords=coords(), off=offset("dst", "%i0", "%i1", "%i2").replace("        %", "          %")).replace(
        "      %c2 = arith.constant 2 : i32\n", "      %c2 = arith.constant 2 : i32\n      %true = arith.constant true\n", 1)


def main():
    out = [hdr()]
    for p, t in TYPES.items():
        for f in (stage, gather, scatter):
            out.append(f(p, t))
        for r in BFLY:
            out.append(bfly(p, t, r))
        out.append(small(p, t))
    out.append(ftr())
    print("".join(out))


main()
