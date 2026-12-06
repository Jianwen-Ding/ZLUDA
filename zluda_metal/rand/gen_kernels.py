#!/usr/bin/env python3
"""Generates kernels.mlir: the device code of ZLUDA's cuRAND for Apple GPUs, in MLIR's GPU dialect.

Compiled like cuBLAS's kernels (blas/build.sh): the LLVM fork's MLIR, GPU -> AIR -> an AGX object, see
rand/build.sh and build.rs.

Every pseudo-random generator is Philox4x32-10 (Salmon, Moraes, Dror, Shaw, "Parallel random numbers: as easy as
1, 2, 3", SC 2011): block b of the stream is the 10-round bijection of the counter (b lo, b hi, 0, 0) under the key
(seed lo, seed hi), four 32-bit words. Value v of the stream is word v % 4 of block v / 4 (u32 and f32 outputs) or
the pair of words 2 (v % 2), 2 (v % 2) + 1 of block v / 2 (f64 outputs: 53 bits). The generator's offset (cuRAND's
curandSetGeneratorOffset, advanced by each call) is the first value; one thread per block, writing the block's
values in [start, start + n).

* rand_u32: the words (curandGenerate)
* rand_f32_{u,n,ln} / rand_f64_{u,n,ln}: one kernel per mode (uniform pays for no transcendentals): uniform in (0, 1] (cuRAND's range), 1 normal (Box-Muller on the block's pairs of
  uniforms, mean + stddev z), 2 log-normal (exp of the normal)

  gen_kernels.py > kernels.mlir   (build.sh runs it)
"""

M0, M1, W0, W1 = 0xD2511F53, 0xCD9E8D57, 0x9E3779B9, 0xBB67AE85


def s32(v):
    """an i32 literal of a 32-bit pattern"""
    return v - (1 << 32) if v >= 1 << 31 else v


def hdr():
    return "module attributes {gpu.container_module} {\n  gpu.module @zluda_rand [#air.target<chip = \"agx-g14c\">] {\n"


def ftr():
    return "  }\n}\n"


def gid():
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


def philox(ind):
    """%x0..%x3 = Philox4x32-10 of counter (%blo, %bhi, 0, 0) and key (%k0, %k1)"""
    w = []
    w.append("{ind}%r0_c0 = arith.addi %blo, %c0 : i32".format(ind=ind))
    w.append("{ind}%r0_c1 = arith.addi %bhi, %c0 : i32".format(ind=ind))
    w.append("{ind}%r0_c2 = arith.addi %c0, %c0 : i32".format(ind=ind))
    w.append("{ind}%r0_c3 = arith.addi %c0, %c0 : i32".format(ind=ind))
    w.append("{ind}%r0_k0 = arith.addi %k0, %c0 : i32".format(ind=ind))
    w.append("{ind}%r0_k1 = arith.addi %k1, %c0 : i32".format(ind=ind))
    for r in range(10):
        a, b = "r%d" % r, "r%d" % (r + 1)
        w.append("{ind}%{b}_l0, %{b}_h0 = arith.mului_extended %{a}_c0, %cm0 : i32".format(ind=ind, a=a, b=b))
        w.append("{ind}%{b}_l1, %{b}_h1 = arith.mului_extended %{a}_c2, %cm1 : i32".format(ind=ind, a=a, b=b))
        w.append("{ind}%{b}_t0 = arith.xori %{b}_h1, %{a}_c1 : i32".format(ind=ind, a=a, b=b))
        w.append("{ind}%{b}_c0 = arith.xori %{b}_t0, %{a}_k0 : i32".format(ind=ind, a=a, b=b))
        w.append("{ind}%{b}_c1 = arith.addi %{b}_l1, %c0 : i32".format(ind=ind, b=b))
        w.append("{ind}%{b}_t2 = arith.xori %{b}_h0, %{a}_c3 : i32".format(ind=ind, a=a, b=b))
        w.append("{ind}%{b}_c2 = arith.xori %{b}_t2, %{a}_k1 : i32".format(ind=ind, a=a, b=b))
        w.append("{ind}%{b}_c3 = arith.addi %{b}_l0, %c0 : i32".format(ind=ind, b=b))
        w.append("{ind}%{b}_k0 = arith.addi %{a}_k0, %cw0 : i32".format(ind=ind, a=a, b=b))
        w.append("{ind}%{b}_k1 = arith.addi %{a}_k1, %cw1 : i32".format(ind=ind, a=a, b=b))
    for k in range(4):
        w.append("{ind}%x{k} = arith.addi %r10_c{k}, %c0 : i32".format(ind=ind, k=k))
    return "\n".join(w) + "\n"


def consts():
    return """      %c0 = arith.constant 0 : i32
      %c1 = arith.constant 1 : i32
      %c2 = arith.constant 2 : i32
      %c4 = arith.constant 4 : i32
      %cm0 = arith.constant {m0} : i32
      %cm1 = arith.constant {m1} : i32
      %cw0 = arith.constant {w0} : i32
      %cw1 = arith.constant {w1} : i32
""".format(m0=s32(M0), m1=s32(M1), w0=s32(W0), w1=s32(W1))


def block_loop(per, body):
    """one thread per Philox block covering values [start, start + n) (start = (shi, slo) as 64 bits), per values a block"""
    return """      %s64lo = arith.extui %slo : i32 to i64
      %s64hi0 = arith.extui %shi : i32 to i64
      %c32 = arith.constant 32 : i64
      %s64hi = arith.shli %s64hi0, %c32 : i64
      %s64 = arith.ori %s64hi, %s64lo : i64
      %per64 = arith.constant {per} : i64
      %n64 = arith.extui %n : i32 to i64
      %bfirst = arith.divui %s64, %per64 : i64
      %e64 = arith.addi %s64, %n64 : i64
      %e1 = arith.addi %e64, %per64 : i64
      %one64 = arith.constant 1 : i64
      %e2 = arith.subi %e1, %one64 : i64
      %bend = arith.divui %e2, %per64 : i64
      %nb64 = arith.subi %bend, %bfirst : i64
      %nb = arith.trunci %nb64 : i64 to i32
      scf.for %q = %i to %nb step %stride : i32 {{
        %q64 = arith.extui %q : i32 to i64
        %b64 = arith.addi %bfirst, %q64 : i64
        %blo = arith.trunci %b64 : i64 to i32
        %bhs = arith.shrui %b64, %c32 : i64
        %bhi = arith.trunci %bhs : i64 to i32
        %v0 = arith.muli %b64, %per64 : i64
{body}      }}
""".format(per=per, body=body)


def store(t, mem, vals, per, ind="        "):
    """stores vals[j] (j < per) at out[v0 + j - start] for v0 + j in [start, start + n)"""
    w = []
    for j, v in enumerate(vals):
        w.append("""{ind}%vj{j} = arith.addi %v0, %cj{j} : i64
{ind}%in{j}a = arith.cmpi uge, %vj{j}, %s64 : i64
{ind}%in{j}b = arith.cmpi ult, %vj{j}, %e64 : i64
{ind}%in{j} = arith.andi %in{j}a, %in{j}b : i1
{ind}scf.if %in{j} {{
{ind}  %o{j}64 = arith.subi %vj{j}, %s64 : i64
{ind}  %o{j} = arith.index_cast %o{j}64 : i64 to index
{ind}  memref.store {v}, %{mem}[%o{j}] : memref<?x{t}, 1>
{ind}}}""".format(ind=ind, j=j, v=v, mem=mem, t=t))
    cj = "".join("{ind}%cj{j} = arith.constant {j} : i64\n".format(ind=ind, j=j) for j in range(per))
    return cj + "\n".join(w) + "\n"


def rand_u32():
    body = philox("        ") + store("i32", "out", ["%x0", "%x1", "%x2", "%x3"], 4)
    return """    gpu.func @rand_u32(%n: i32, %slo: i32, %shi: i32, %k0: i32, %k1: i32, %out: memref<?xi32, 1>) kernel {{
{gid}{consts}{loop}      gpu.return
    }}
""".format(gid=gid(), consts=consts(), loop=block_loop(4, body))


def uniform32(x, name):
    """(x + 1) 2^-32 in (0, 1]: x's top 24 bits, so that the f32 is exact, + 2^-24"""
    return """        %{n}_s = arith.shrui %{x}, %c8 : i32
        %{n}_f = arith.uitofp %{n}_s : i32 to f32
        %{n}_m = arith.mulf %{n}_f, %p24 : f32
        %{n} = arith.addf %{n}_m, %p24 : f32
""".format(n=name, x=x)


def uniform64(hi, lo, name):
    """53 bits of (hi, lo) as a double in (0, 1]"""
    return """        %{n}_h = arith.extui %{hi} : i32 to i64
        %{n}_l = arith.extui %{lo} : i32 to i64
        %{n}_hs = arith.shli %{n}_h, %c32 : i64
        %{n}_w = arith.ori %{n}_hs, %{n}_l : i64
        %{n}_s = arith.shrui %{n}_w, %c11 : i64
        %{n}_f = arith.uitofp %{n}_s : i64 to f64
        %{n}_m = arith.mulf %{n}_f, %p53 : f64
        %{n} = arith.addf %{n}_m, %p53 : f64
""".format(n=name, hi=hi, lo=lo)


def box_muller(t, u, v, a, b):
    """%a, %b = two normals of uniforms %u (in (0, 1]) and %v"""
    return """        %{a}_l = math.log %{u} : {t}
        %{a}_l2 = arith.mulf %{a}_l, %m2 : {t}
        %{a}_r = math.sqrt %{a}_l2 : {t}
        %{a}_t = arith.mulf %{v}, %tau : {t}
        %{a}_c = math.cos %{a}_t : {t}
        %{a}_s = math.sin %{a}_t : {t}
        %{a}_z = arith.mulf %{a}_r, %{a}_c : {t}
        %{b}_z = arith.mulf %{a}_r, %{a}_s : {t}
""".format(t=t, u=u, v=v, a=a, b=b)


def dist(t, names, mode):
    """%name_o = mode 0: the uniform, 1: mean + std z, 2: exp of it (z: the normals %name_z)"""
    w = []
    for nm, un in names:
        if mode == 0:
            w.append("        %{n}_o = arith.addf %{u}, %zero : {t}\n".format(n=nm, u=un, t=t))
            continue
        w.append("        %{n}_sz = math.fma %{n}_z, %sd, %mean : {t}\n".format(n=nm, t=t))
        w.append(("        %{n}_o = math.exp %{n}_sz : {t}\n" if mode == 2 else
                  "        %{n}_o = arith.addf %{n}_sz, %zero : {t}\n").format(n=nm, t=t))
    return "".join(w)


# one kernel per mode (uniform with no transcendentals): rand_{f32,f64}_{u,n,ln}
MODES = ((0, "u"), (1, "n"), (2, "ln"))


def rand_f32(mode, suf):
    body = philox("        ")
    body += "".join(uniform32("x%d" % k, "u%d" % k) for k in range(4))
    if mode:
        body += box_muller("f32", "u0", "u1", "a", "b") + box_muller("f32", "u2", "u3", "c", "d")
    body += dist("f32", [("a", "u0"), ("b", "u1"), ("c", "u2"), ("d", "u3")], mode)
    body += store("f32", "out", ["%a_o", "%b_o", "%c_o", "%d_o"], 4)
    return """    gpu.func @rand_f32_{suf}(%n: i32, %slo: i32, %shi: i32, %k0: i32, %k1: i32, %mode: i32, %mean: f32, %sd: f32, %out: memref<?xf32, 1>) kernel {{
{gid}{consts}      %c8 = arith.constant 8 : i32
      %p24 = arith.constant 5.9604644775390625e-08 : f32
      %m2 = arith.constant -2.0 : f32
      %tau = arith.constant 6.283185307179586 : f32
      %zero = arith.constant -0.0 : f32
{loop}      gpu.return
    }}
""".format(gid=gid(), consts=consts(), loop=block_loop(4, body), suf=suf)


def rand_f64(mode, suf):
    body = philox("        ")
    body += uniform64("x0", "x1", "u0") + uniform64("x2", "x3", "u1")
    if mode:
        body += box_muller("f64", "u0", "u1", "a", "b")
    body += dist("f64", [("a", "u0"), ("b", "u1")], mode)
    body += store("f64", "out", ["%a_o", "%b_o"], 2)
    return """    gpu.func @rand_f64_{suf}(%n: i32, %slo: i32, %shi: i32, %k0: i32, %k1: i32, %mode: i32, %mean: f64, %sd: f64, %out: memref<?xf64, 1>) kernel {{
{gid}{consts}      %c11 = arith.constant 11 : i64
      %p53 = arith.constant 1.1102230246251565e-16 : f64
      %m2 = arith.constant -2.0 : f64
      %tau = arith.constant 6.283185307179586 : f64
      %zero = arith.constant -0.0 : f64
{loop}      gpu.return
    }}
""".format(gid=gid(), consts=consts(), loop=block_loop(2, body), suf=suf)


def main():
    print(hdr() + rand_u32() + "".join(rand_f32(m, x) + rand_f64(m, x) for m, x in MODES) + ftr())


main()
