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
* {p}fft_gather: the user's layout (cufftPlanMany's embed / stride / dist, up to three dimensions) -> contiguous
  complex. mode 0 complex input, 1 real input (imaginary 0), 2 a half spectrum (C2R input: the last axis holds
  n / 2 + 1 elements, the others are the conjugates of their mirror elements).
* {p}fft_scatter: contiguous complex -> the user's layout. mode 0 complex, 1 the real part (C2R output), 2 the half
  spectrum (R2C output: last-axis indices up to n / 2).

  gen_kernels.py > kernels.mlir   (build.sh runs it)
"""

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
    out.append(ftr())
    print("".join(out))


main()
