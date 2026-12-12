#!/usr/bin/env python3
"""Generates the MLIR (GPU dialect) of ZLUDA's cuSOLVER kernels for Apple GPUs (src/solver.rs launches them;
mlir/build.sh compiles them). p = s (f32) or d (f64, emulated). Matrices are column-major: A(i, j) = a[i + j lda].
The panel kernels are one workgroup each; jb <= 32 columns.

* {p}getf2r(m, jb, lda, j0, a, piv, info): LU with partial pivoting of the panel A(j0:m, j0:j0+jb), a thread per
  row (up to 1024 rows) holding the row in registers. Per column: the pivot (the first largest |A(i, j)|, by
  subgroup reductions and one more over the SIMD groups' results), the pivot row and row j to every lane through
  threadgroup memory (a store per lane, then shuffles), the swap and the rank-1 update in registers.
  piv[j] = p + 1 (1-based rows of A), info[0] = the first zero pivot's column + 1 if info[0] was 0.
* {p}getf2(...): the same for taller panels, rows in device memory: row r belongs to thread (r - j0) % T.
* {p}laswp(n, lda, j0, jb, a, piv): the panel's row swaps on the columns outside it (thread per column, in order).
* {p}potf2(jb, lda, uplo, j0, a, info): Cholesky of the jb x jb diagonal block at A(j0, j0) by one SIMD group, a
  row per lane in registers, the columns by shuffles (lower: L L^T; upper: U^T U, the transpose). info[0] =
  j0 + j + 1 for the first non-positive pivot (if info[0] was 0); the block is left as far as it was factored.
* {p}geqr2r(m, jb, lda, j0, a, tau, v, tt): Householder QR of the panel as LAPACK's dgeqr2 (beta =
  -sign(alpha) |(alpha, x)|, tau = (beta - alpha) / beta, v = x / (alpha - beta)), a thread per row (up to 1024
  rows) holding the row in registers, and the blocked form of its reflectors (dlarft): V (m - j0 x jb, unit lower
  trapezoidal, zeros above) and the upper triangular T (jb x jb) with H_1 ... H_jb = I - V T V^T.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "mlir"))
from mlirgen import Kernel, buf, module  # noqa: E402

TYPES = {"s": "f32", "d": "f64"}
TMAX = 1024
NB = 32


def at(k, i, j):
    """the index of A(i, j)"""
    return k.add(i, k.mul(j, "lda"))


def getf2(p, t):
    k = Kernel("%sgetf2" % p, [("m", "i32"), ("jb", "i32"), ("lda", "i32"), ("j0", "i32"), ("a", buf(t)),
                               ("piv", buf("i32")), ("info", buf("i32"))],
               workgroup=[("sv", "memref<%dx%s, 3>" % (TMAX // 32, t)), ("si", "memref<%dxi32, 3>" % (TMAX // 32)),
                          ("prow", "memref<%dx%s, 3>" % (NB, t)), ("orow", "memref<%dx%s, 3>" % (NB, t))])
    k.ids()
    tid = k.from_index(k.tid)
    T = k.from_index(k.bdim)
    zero = k.const(0.0, t)
    first = k.add("j0", tid)  # this thread's first row
    with k.for_(0, "jb", 1) as jj:
        j = k.add("j0", jj)
        # 1. the first largest |A(r, j)|, r >= j, over this thread's rows (ascending, so the first is kept)
        lo = k.add(first, k.mul(k.divu(k.add(k.sub(j, first), k.sub(T, 1)), T), T))
        lo = k.select(k.cmpi("sge", first, j), first, lo)
        with k.for_(lo, "m", T, [k.const(-1.0, t), k.const(-1, "i32")]) as (r, (bv, bi)):
            v = k.math("absf", k.load("a", at(k, r, j)))
            better = k.cmpf("ogt", v, bv)
            k.yield_(k.select(better, v, bv), k.select(better, r, bi))
        bv, bi = k._last_for.results
        # the SIMD group's first largest (two subgroup reductions), then its lane 0's into threadgroup memory
        mx = k.op("gpu.subgroup_reduce maxnumf %%%s : (%s) -> %s" % (bv, t, t), t)
        cand = k.select(k.band(k.cmpf("oeq", bv, mx), k.cmpi("sge", bi, 0)), bi, k.const(0x7FFFFFFF, "i32"))
        ci = k.op("gpu.subgroup_reduce minsi %%%s : (i32) -> i32" % cand, "i32")
        with k.if_(k.cmpi("eq", k.remu(tid, 32), 0)):
            k.store(mx, "sv", k.divu(tid, 32))
            k.store(ci, "si", k.divu(tid, 32))
            k.yield_()
        k.barrier()
        # every thread combines the SIMD groups' (in order: the larger value, then the smaller row)
        with k.for_(0, k.divu(k.add(T, 31), 32), 1, [k.const(-1.0, t), k.const(0x7FFFFFFF, "i32")]) as (g, (gv, gi)):
            v1, i1 = k.load("sv", g), k.load("si", g)
            take = k.bor(k.cmpf("ogt", v1, gv), k.band(k.cmpf("oeq", v1, gv), k.cmpi("slt", i1, gi)))
            k.yield_(k.select(take, v1, gv), k.select(take, i1, gi))
        prow_i = k._last_for.results[1]
        pr = k.select(k.bor(k.cmpi("slt", prow_i, 0), k.cmpi("sge", prow_i, "m")), j, prow_i)
        # 2. the pivot row and row j of the panel into threadgroup memory (by their owners)
        owner_p = k.cmpi("eq", k.remu(k.sub(pr, "j0"), T), tid)
        owner_j = k.cmpi("eq", k.remu(k.sub(j, "j0"), T), tid)
        with k.if_(owner_p):
            with k.for_(0, "jb", 1) as c:
                k.store(k.load("a", at(k, pr, k.add("j0", c))), "prow", c)
            k.yield_()
        with k.if_(owner_j):
            with k.for_(0, "jb", 1) as c:
                k.store(k.load("a", at(k, j, k.add("j0", c))), "orow", c)
            k.yield_()
        k.barrier()
        # 3. the swap, the multipliers and the rank-1 update of the panel, each row by its owner
        with k.if_(k.band(owner_p, k.cmpi("ne", pr, j))):
            with k.for_(0, "jb", 1) as c:
                k.store(k.load("orow", c), "a", at(k, pr, k.add("j0", c)))
            k.yield_()
        with k.if_(owner_j):
            with k.for_(0, "jb", 1) as c:
                k.store(k.load("prow", c), "a", at(k, j, k.add("j0", c)))
            k.yield_()
        pivot = k.load("prow", jj)
        nonzero = k.cmpf("une", pivot, zero)
        with k.if_(k.cmpi("eq", tid, 0)):
            k.store(k.add(pr, 1), "piv", j)
            with k.if_(k.band(k.cmpi("eq", k.load("info", 0), 0), k.bxor(nonzero, k.const(1, "i1")))):
                k.store(k.add(j, 1), "info", 0)
                k.yield_()
            k.yield_()
        with k.if_(nonzero):
            inv = k.divf(k.const(1.0, t), pivot)
            lo2 = k.add(first, k.mul(k.divu(k.add(k.sub(k.add(j, 1), first), k.sub(T, 1)), T), T))
            lo2 = k.select(k.cmpi("sgt", first, j), first, lo2)
            with k.for_(lo2, "m", T) as r:
                l = k.mul(k.load("a", at(k, r, j)), inv)
                k.store(l, "a", at(k, r, j))
                with k.for_(k.add(jj, 1), "jb", 1) as c:
                    ix = at(k, r, k.add("j0", c))
                    k.store(k.sub(k.load("a", ix), k.mul(l, k.load("prow", c))), "a", ix)
            k.yield_()
        k.barrier()
    return k.text()


def laswp(p, t):
    k = Kernel("%slaswp" % p, [("n", "i32"), ("lda", "i32"), ("j0", "i32"), ("jb", "i32"), ("a", buf(t)),
                               ("piv", buf("i32"))])
    with k.grid_loop("n") as c:
        inpanel = k.band(k.cmpi("sge", c, "j0"), k.cmpi("slt", c, k.add("j0", "jb")))
        with k.if_(k.bxor(inpanel, k.const(1, "i1"))):
            with k.for_("j0", k.add("j0", "jb"), 1) as j:
                pr = k.sub(k.load("piv", j), 1)
                with k.if_(k.cmpi("ne", pr, j)):
                    x, y = at(k, j, c), at(k, pr, c)
                    vx, vy = k.load("a", x), k.load("a", y)
                    k.store(vy, "a", x)
                    k.store(vx, "a", y)
                    k.yield_()
            k.yield_()
    return k.text()


def bcast(k, x, src, t):
    """src's value of x in every lane of the SIMD group"""
    r = k.fresh("bc")
    k.emit("%%%s, %%%s_ok = gpu.shuffle idx %%%s, %%%s, %%%s : %s" % (r, r, x, src, k.const(32, "i32"), t))
    k.types[r] = t
    return r


def pick(k, vals, j, C):
    """vals[j] for a run-time j (selects)"""
    r = vals[0]
    for c in range(1, len(vals)):
        r = k.select(k.cmpi("eq", j, C[c]), vals[c], r)
    return r


def potf2(p, t):
    """one SIMD group: lane i holds row i of the block in registers; column j's entries go to every lane by
    shuffles (no threadgroup memory, no barriers)"""
    k = Kernel("%spotf2" % p, [("jb", "i32"), ("lda", "i32"), ("uplo", "i32"), ("j0", "i32"), ("a", buf(t)),
                               ("info", buf("i32"))])
    k.ids()
    i = k.remu(k.from_index(k.tid), 32)
    upper = k.cmpi("ne", "uplo", 0)
    zero = k.const(0.0, t)
    C = [k.const(c, "i32") for c in range(NB)]
    act = k.cmpi("slt", i, "jb")

    def gidx(r, c):
        # lower: A(j0 + r, j0 + c); upper: the transpose A(j0 + c, j0 + r)
        return at(k, k.add("j0", k.select(upper, c, r)), k.add("j0", k.select(upper, r, c)))

    v0 = []
    for c in range(NB):
        with k.if_(k.band(act, k.cmpi("sle", C[c], i)), [t]) as f:
            k.yield_(k.load("a", gidx(i, C[c])))
            f.else_()
            k.yield_(zero)
        v0.append(f.results[0])
    with k.for_(0, "jb", 1, v0 + [k.const(0, "i32")]) as (j, vz):
        v, iz = vz[:NB], vz[NB]
        ok = k.cmpi("eq", iz, 0)
        vj = pick(k, v, j, C)
        d = bcast(k, vj, j, t)
        good = k.band(ok, k.cmpf("ogt", d, zero))
        with k.if_(good, [t] * NB) as f:
            sq = k.math("sqrt", d)
            nvj = k.select(k.cmpi("sgt", i, j), k.divf(vj, sq), k.select(k.cmpi("eq", i, j), sq, vj))
            out = []
            for c in range(NB):
                # A(i, c) -= L(i, j) L(c, j) for j < c <= i
                upd = k.sub(v[c], k.mul(nvj, bcast(k, nvj, C[c], t)))
                inside = k.band(k.cmpi("sgt", C[c], j), k.band(k.cmpi("sle", C[c], i), k.cmpi("sgt", i, j)))
                out.append(k.select(k.cmpi("eq", C[c], j), nvj, k.select(inside, upd, v[c])))
            k.yield_(*out)
            f.else_()
            k.yield_(*v)
        iz2 = k.select(k.band(ok, k.bxor(good, k.const(1, "i1"))), k.add(j, 1), iz)
        k.yield_(*f.results, iz2)
    v, iz = k._last_for.results[:NB], k._last_for.results[NB]
    for c in range(NB):
        with k.if_(k.band(act, k.cmpi("sle", C[c], i))):
            k.store(v[c], "a", gidx(i, C[c]))
            k.yield_()
    with k.if_(k.band(k.cmpi("eq", i, 0), k.cmpi("ne", iz, 0))):
        with k.if_(k.cmpi("eq", k.load("info", 0), 0)):
            k.store(k.add("j0", iz), "info", 0)
            k.yield_()
        k.yield_()
    return k.text()

def getf2r(p, t):
    """{p}getf2r: getf2 with the panel's rows in registers, a thread per row (T >= m - j0 threads, up to 1024): the
    row's 32 values are carried through the column loop (picked by the column with selects, so the loop stays
    small enough for the instruction cache). Per column: the pivot (subgroup reductions, then one more over the
    SIMD groups' results), the pivot row and row jj through threadgroup memory (the swap, and the pivot row for
    every row's update): two barriers a column."""
    INT_MAX = 0x7FFFFFFF
    k = Kernel("%sgetf2r" % p, [("m", "i32"), ("jb", "i32"), ("lda", "i32"), ("j0", "i32"), ("a", buf(t)),
                                ("piv", buf("i32")), ("info", buf("i32"))],
               workgroup=[("sv", "memref<32x%s, 3>" % t), ("si", "memref<32xi32, 3>"),
                          ("prow", "memref<%dx%s, 3>" % (NB, t)), ("orow", "memref<%dx%s, 3>" % (NB, t))])
    k.ids()
    tid = k.from_index(k.tid)
    T = k.from_index(k.bdim)
    lane = k.remu(tid, 32)
    grp = k.divu(tid, 32)
    ngrp = k.divu(T, 32)
    rows = k.sub("m", "j0")
    act = k.cmpi("slt", tid, rows)
    row = k.add("j0", k.select(act, tid, k.const(0, "i32")))
    zero, one = k.const(0.0, t), k.const(1.0, t)
    C = [k.const(c, "i32") for c in range(NB)]
    v0 = []
    for c in range(NB):
        with k.if_(k.band(act, k.cmpi("slt", C[c], "jb")), [t]) as f:
            k.yield_(k.load("a", at(k, row, k.add("j0", C[c]))))
            f.else_()
            k.yield_(zero)
        v0.append(f.results[0])
    with k.for_(0, "jb", 1, v0 + [k.const(0, "i32")]) as (jj, vz):
        v, iz = vz[:NB], vz[NB]
        vj = v[0]
        for c in range(1, NB):
            vj = k.select(k.cmpi("eq", jj, C[c]), v[c], vj)
        cand_ok = k.band(act, k.cmpi("sge", tid, jj))
        av = k.select(cand_ok, k.math("absf", vj), k.const(-1.0, t))
        mx = k.op("gpu.subgroup_reduce maxnumf %%%s : (%s) -> %s" % (av, t, t), t)
        ci = k.op("gpu.subgroup_reduce minsi %%%s : (i32) -> i32" % k.select(
            k.band(cand_ok, k.cmpf("oeq", av, mx)), tid, k.const(INT_MAX, "i32")), "i32")
        with k.if_(k.cmpi("eq", lane, 0)):
            k.store(mx, "sv", grp)
            k.store(ci, "si", grp)
            k.yield_()
        k.barrier()
        live = k.cmpi("ult", lane, ngrp)
        gv = k.select(live, k.load("sv", lane), k.const(-1.0, t))
        gi = k.select(live, k.load("si", lane), k.const(INT_MAX, "i32"))
        gm = k.op("gpu.subgroup_reduce maxnumf %%%s : (%s) -> %s" % (gv, t, t), t)
        gx = k.op("gpu.subgroup_reduce minsi %%%s : (i32) -> i32" % k.select(
            k.cmpf("oeq", gv, gm), gi, k.const(INT_MAX, "i32")), "i32")
        pr = k.select(k.band(k.cmpi("sge", gx, jj), k.cmpi("slt", gx, rows)), gx, jj)
        is_p = k.cmpi("eq", tid, pr)
        is_j = k.cmpi("eq", tid, jj)
        swap = k.cmpi("ne", pr, jj)
        def bcast(x, src):
            """src's value of x in every lane of the SIMD group"""
            r = k.fresh("bc")
            k.emit("%%%s, %%%s_ok = gpu.shuffle idx %%%s, %%%s, %%%s : %s" % (r, r, x, src, k.const(32, "i32"), t))
            k.types[r] = t
            return r

        def put_row(owner, mem):
            """the row of thread owner into mem, by its SIMD group: column c to lane c by broadcasts, then a store
            per lane"""
            with k.if_(k.cmpi("eq", grp, k.divu(owner, 32))):
                src = k.remu(owner, 32)
                acc = zero
                for c in range(NB):
                    acc = k.select(k.cmpi("eq", lane, C[c]), bcast(v[c], src), acc)
                k.store(acc, mem, lane)
                k.yield_()

        put_row(pr, "prow")
        with k.if_(swap):
            put_row(jj, "orow")
            k.yield_()
        k.barrier()

        # the pivot row in every lane: a threadgroup load per lane, then broadcasts (lane c has column c)
        pl = k.load("prow", lane)
        P = [bcast(pl, C[c]) for c in range(NB)]
        pivot = bcast(pl, jj)
        nonzero = k.cmpf("une", pivot, zero)
        with k.if_(k.cmpi("eq", tid, 0)):
            k.store(k.add(k.add("j0", pr), 1), "piv", k.add("j0", jj))
            k.yield_()
        # the first zero pivot's column + 1 (written to info at the end)
        iz = k.select(k.band(k.cmpi("eq", iz, 0), k.bxor(nonzero, k.const(1, "i1"))), k.add(jj, 1), iz)
        # the swap (row jj takes the pivot row, the pivot row row jj), then below row jj the multiplier
        # l = A(i, jj) / pivot and A(i, c) -= l A(jj, c) for c > jj
        with k.if_(swap, [t] * NB) as f:
            ol = k.load("orow", lane)
            k.yield_(*[bcast(ol, C[c]) for c in range(NB)])
            f.else_()
            k.yield_(*v)
        O = f.results
        w = [k.select(is_j, P[c], k.select(is_p, O[c], v[c])) for c in range(NB)]
        below = k.band(k.band(act, k.cmpi("sgt", tid, jj)), nonzero)
        with k.if_(below, [t] * NB) as f:
            wj = w[0]
            for c in range(1, NB):
                wj = k.select(k.cmpi("eq", jj, C[c]), w[c], wj)
            l = k.mul(wj, k.divf(one, pivot))
            out = []
            for c in range(NB):
                upd = k.sub(w[c], k.mul(l, P[c]))
                out.append(k.select(k.cmpi("sgt", C[c], jj), upd, k.select(k.cmpi("eq", C[c], jj), l, w[c])))
            k.yield_(*out)
            f.else_()
            k.yield_(*w)
        k.yield_(*f.results, iz)
    v, iz = k._last_for.results[:NB], k._last_for.results[NB]
    with k.if_(k.band(k.cmpi("eq", tid, 0), k.cmpi("ne", iz, 0))):
        with k.if_(k.cmpi("eq", k.load("info", 0), 0)):
            k.store(k.add("j0", iz), "info", 0)
            k.yield_()
        k.yield_()
    for c in range(NB):
        with k.if_(k.band(act, k.cmpi("slt", C[c], "jb"))):
            k.store(v[c], "a", at(k, row, k.add("j0", C[c])))
            k.yield_()
    return k.text()

def geqr2r(p, t):
    """{p}geqr2r: a thread per row (up to 1024 rows, f64 512) holding the row in registers. Per column:
    the norm (a block reduction, also carrying alpha), then w_c = v^T A(:, c) (c > jj) and z_c = v^T V(:, c)
    (c < jj, the Gram matrix's column jj) in one reduction (SIMD-group sums, a store per lane, shuffles), the
    update in registers: two barriers a column. T is built at the end by one SIMD group from the Gram matrix."""
    k = Kernel("%sgeqr2r" % p, [("m", "i32"), ("jb", "i32"), ("lda", "i32"), ("j0", "i32"), ("a", buf(t)),
                                ("tau", buf(t)), ("v", buf(t)), ("tt", buf(t))],
               workgroup=[("sv", "memref<32x%s, 3>" % t), ("al", "memref<1x%s, 3>" % t),
                          ("part", "memref<%dx%s, 3>" % (32 * NB, t)), ("gm", "memref<%dx%s, 3>" % (NB * NB, t)),
                          ("tv", "memref<%dx%s, 3>" % (NB, t))])
    k.ids()
    tid = k.from_index(k.tid)
    T = k.from_index(k.bdim)
    lane = k.remu(tid, 32)
    grp = k.divu(tid, 32)
    ngrp = k.divu(T, 32)
    rows = k.sub("m", "j0")
    act = k.cmpi("slt", tid, rows)
    row = k.add("j0", k.select(act, tid, k.const(0, "i32")))
    zero, one = k.const(0.0, t), k.const(1.0, t)
    C = [k.const(c, "i32") for c in range(NB)]
    live = k.cmpi("ult", lane, ngrp)

    def ssum(x):
        return k.op("gpu.subgroup_reduce add %%%s : (%s) -> %s" % (x, t, t), t)

    v0 = []
    for c in range(NB):
        with k.if_(k.band(act, k.cmpi("slt", C[c], "jb")), [t]) as f:
            k.yield_(k.load("a", at(k, row, k.add("j0", C[c]))))
            f.else_()
            k.yield_(zero)
        v0.append(f.results[0])
    with k.for_(0, "jb", 1, v0) as (jj, v):
        x = pick(k, v, jj, C)
        is_j = k.cmpi("eq", tid, jj)
        below = k.band(act, k.cmpi("sgt", tid, jj))
        # |x|^2 below the diagonal and alpha = A(jj, jj)
        s1 = ssum(k.select(below, k.mul(x, x), zero))
        with k.if_(k.cmpi("eq", lane, 0)):
            k.store(s1, "sv", grp)
            k.yield_()
        with k.if_(is_j):
            k.store(x, "al", k.const(0, "i32"))
            k.yield_()
        k.barrier()
        xn2 = ssum(k.select(live, k.load("sv", lane), zero))
        alpha = k.load("al", k.const(0, "i32"))
        h = k.math("sqrt", k.fma(alpha, alpha, xn2))
        beta = k.select(k.cmpf("oge", alpha, zero), k.neg(h), h)
        nz = k.cmpf("une", xn2, zero)
        tau = k.select(nz, k.divf(k.sub(beta, alpha), beta), zero)
        scale = k.divf(one, k.sub(alpha, beta))
        # this row's reflector entry (1 on the diagonal)
        vi = k.select(is_j, one, k.select(k.band(below, nz), k.mul(x, scale), x))
        vi = k.select(k.band(act, k.cmpi("sge", tid, jj)), vi, zero)
        # products with the columns: A(i, c) right of jj, V(i, c) left of it
        prods = []
        for c in range(NB):
            vc = k.select(k.cmpi("sgt", tid, C[c]), v[c], k.select(k.cmpi("eq", tid, C[c]), one, zero))
            other = k.select(k.cmpi("sgt", C[c], jj), v[c], k.select(k.cmpi("slt", C[c], jj), vc, zero))
            prods.append(ssum(k.mul(vi, other)))
        mine = zero
        for c in range(NB):
            mine = k.select(k.cmpi("eq", lane, C[c]), prods[c], mine)
        k.store(mine, "part", k.add(k.mul(grp, 32), lane))
        k.barrier()
        with k.for_(0, ngrp, 1, [zero]) as (g, (acc,)):
            k.yield_(k.add(acc, k.load("part", k.add(k.mul(g, 32), lane))))
        tot = k._last_for.results[0]
        W = [bcast(k, tot, C[c], t) for c in range(NB)]
        with k.if_(k.cmpi("eq", tid, 0)):
            k.store(tau, "tau", k.add("j0", jj))
            k.store(tau, "tv", jj)
            k.yield_()
        # the Gram matrix's column jj (rows c < jj), for T
        with k.if_(k.band(k.cmpi("eq", grp, 0), k.cmpi("slt", lane, jj))):
            k.store(tot, "gm", k.add(lane, k.mul(jj, NB)))
            k.yield_()
        # A(i, c) -= tau v_i w_c for c > jj; column jj: beta on the diagonal, the reflector below
        tvi = k.mul(tau, vi)
        out = []
        for c in range(NB):
            upd = k.sub(v[c], k.mul(tvi, W[c]))
            colj = k.select(is_j, k.select(nz, beta, v[c]), k.select(below, vi, v[c]))
            out.append(k.select(k.cmpi("sgt", C[c], jj), upd, k.select(k.cmpi("eq", C[c], jj), colj, v[c])))
        k.yield_(*out)
    v = k._last_for.results
    for c in range(NB):
        with k.if_(k.band(act, k.cmpi("slt", C[c], "jb"))):
            k.store(v[c], "a", at(k, row, k.add("j0", C[c])))
            vv = k.select(k.cmpi("sgt", tid, C[c]), v[c], k.select(k.cmpi("eq", tid, C[c]), one, zero))
            k.store(vv, "v", k.add(tid, k.mul(C[c], rows)))
            k.yield_()
    k.barrier()
    # T (dlarft): column i: T(r, i) = -tau_i sum_{l=r}^{i-1} T(r, l) G(l, i), T(i, i) = tau_i; lane r holds row r
    with k.if_(k.cmpi("eq", grp, 0)):
        trow = [zero] * NB
        with k.for_(0, "jb", 1, trow) as (i, tr):
            gl = k.select(k.cmpi("slt", lane, i), k.load("gm", k.add(lane, k.mul(i, NB))), zero)
            acc = zero
            for l in range(NB):
                term = k.mul(tr[l], bcast(k, gl, C[l], t))
                acc = k.select(k.band(k.cmpi("sge", C[l], lane), k.cmpi("slt", C[l], i)), k.add(acc, term), acc)
            ti = k.load("tv", i)
            val = k.select(k.cmpi("slt", lane, i), k.mul(k.neg(ti), acc), k.select(k.cmpi("eq", lane, i), ti, zero))
            k.yield_(*[k.select(k.cmpi("eq", i, C[c]), val, tr[c]) for c in range(NB)])
        tr = k._last_for.results
        for c in range(NB):
            with k.if_(k.band(k.cmpi("slt", lane, "jb"), k.cmpi("slt", C[c], "jb"))):
                k.store(tr[c], "tt", k.add(lane, k.mul(C[c], "jb")))
                k.yield_()
        k.yield_()
    return k.text()


def main():
    funcs = []
    for p, t in TYPES.items():
        funcs += [getf2(p, t), getf2r(p, t), laswp(p, t), potf2(p, t), geqr2r(p, t)]
    print(module("zluda_solver", funcs))


main()
