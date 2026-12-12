#!/usr/bin/env python3
"""ZLUDA's cuSPARSE (src/sparse.rs: MLIR kernels on the AGX backend) against scipy.sparse / numpy.

Each case builds random sparse matrices, calls the cusparse* generic API through ctypes and compares with
scipy's (float64 / complex128) result: max |got - want| / max |want| within 1e-5 (single) or 1e-12 (double).
Cases: SpMV and SpMM for CSR / CSC / COO, every op(A) (N, T, C), op(B), column- and row-major dense matrices,
32- and 64-bit indices, 0- and 1-based, all four value types, alpha / beta (beta = 0 ignores NaN in the output),
device pointer mode; SpVV, Axpby, Gather, Scatter; SparseToDense, DenseToSparse; Xcoo2csr, Xcsr2coo,
Csr2cscEx2; argument errors.

  test_sparse.py [--lib LIB] [-k SUBSTR] [-v]
"""
import argparse
import ctypes
import os
import sys
import traceback

import numpy as np
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "ptxconf"))
import ptxconf  # noqa: E402

c_int, c_void_p, c_int64, c_size_t, u64 = ctypes.c_int, ctypes.c_void_p, ctypes.c_int64, ctypes.c_size_t, ctypes.c_uint64
R32F, R64F, C32F, C64F = 0, 1, 4, 5
I32, I64 = 2, 3
OPN, OPT, OPC = 0, 1, 2
COL, ROW = 1, 2
DT = {R32F: np.float32, R64F: np.float64, C32F: np.complex64, C64F: np.complex128}
rng = np.random.default_rng(3)
CASES = []


def case(f):
    CASES.append(f)
    return f


class Sparse:
    def __init__(self, lib):
        os.environ["ZLUDA_METAL_BACKEND"] = "agx"
        self.cu = ptxconf.Cuda(lib)
        self.l = l = self.cu.l
        self.h = c_void_p()
        self.ok(l.cusparseCreate(ctypes.byref(self.h)), "cusparseCreate")
        l.cusparseCreateCsr.argtypes = [c_void_p, c_int64, c_int64, c_int64, u64, u64, u64, c_int, c_int, c_int, c_int]
        l.cusparseCreateCsc.argtypes = l.cusparseCreateCsr.argtypes
        l.cusparseCreateCoo.argtypes = [c_void_p, c_int64, c_int64, c_int64, u64, u64, u64, c_int, c_int, c_int]
        l.cusparseCreateDnVec.argtypes = [c_void_p, c_int64, u64, c_int]
        l.cusparseCreateDnMat.argtypes = [c_void_p, c_int64, c_int64, c_int64, u64, c_int, c_int]
        l.cusparseCreateSpVec.argtypes = [c_void_p, c_int64, c_int64, u64, u64, c_int, c_int, c_int]
        l.cusparseSpMV.argtypes = [c_void_p, c_int, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_int, c_int,
                                   c_void_p]
        l.cusparseSpMM.argtypes = [c_void_p, c_int, c_int, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_int,
                                   c_int, c_void_p]
        for f in ("cusparseDestroySpMat", "cusparseDestroyDnVec", "cusparseDestroyDnMat", "cusparseDestroySpVec"):
            getattr(l, f).argtypes = [c_void_p]
        l.cusparseXcoo2csr.argtypes = [c_void_p, u64, c_int, c_int, u64, c_int]
        l.cusparseXcsr2coo.argtypes = [c_void_p, u64, c_int, c_int, u64, c_int]
        l.cusparseCsr2cscEx2.argtypes = [c_void_p, c_int, c_int, c_int, u64, u64, u64, u64, u64, u64, c_int, c_int,
                                         c_int, c_int, c_void_p]

    def ok(self, r, what):
        if r != 0:
            raise RuntimeError("%s returned %d" % (what, r))

    def dev(self, a):
        return self.cu.alloc(np.ascontiguousarray(a).tobytes())

    def get(self, p, dtype, n):
        return np.frombuffer(self.cu.read(p, n * np.dtype(dtype).itemsize), dtype=dtype).copy()


def rmat(m, n, density, dtype):
    a = sp.random(m, n, density=density, format="csr", random_state=rng, dtype=np.float64)
    a.data = rng.standard_normal(a.nnz)
    if np.iscomplexobj(np.zeros(1, dtype)):
        a = a + 1j * sp.csr_matrix((rng.standard_normal(a.nnz), a.indices, a.indptr), shape=a.shape)
    a = a.astype(dtype)
    a.sort_indices()
    return a


def rvec(shape, dtype):
    x = rng.standard_normal(shape)
    if np.iscomplexobj(np.zeros(1, dtype)):
        x = x + 1j * rng.standard_normal(shape)
    return x.astype(dtype)


def rel(got, want):
    got, want = np.asarray(got, np.complex128), np.asarray(want, np.complex128)
    den = max(float(np.max(np.abs(want))) if want.size else 0.0, 1e-30)
    return float(np.max(np.abs(got - want)) / den) if got.size else 0.0


def tol(vt):
    return 1e-12 if vt in (R64F, C64F) else 2e-5


def scal(vt, v):
    """a host scalar of the value type"""
    a = np.array([v], dtype=DT[vt])
    return a, a.ctypes.data_as(c_void_p)


def make_spmat(s, fmt, a, it, base, vt):
    """a cusparseSpMatDescr of the scipy matrix a (format 'csr' / 'csc' / 'coo')"""
    idt = np.int32 if it == I32 else np.int64
    d = c_void_p()
    keep = []
    if fmt == "csr":
        a = a.tocsr()
        p, i, v = s.dev((a.indptr + base).astype(idt)), s.dev((a.indices + base).astype(idt)), s.dev(a.data)
        s.ok(s.l.cusparseCreateCsr(ctypes.byref(d), a.shape[0], a.shape[1], a.nnz, p, i, v, it, it, base, vt), "csr")
    elif fmt == "csc":
        a = a.tocsc()
        a.sort_indices()
        p, i, v = s.dev((a.indptr + base).astype(idt)), s.dev((a.indices + base).astype(idt)), s.dev(a.data)
        s.ok(s.l.cusparseCreateCsc(ctypes.byref(d), a.shape[0], a.shape[1], a.nnz, p, i, v, it, it, base, vt), "csc")
    else:
        a = a.tocoo()
        # unsorted COO: a permutation of the entries
        perm = rng.permutation(a.nnz)
        r, c, v = (s.dev((a.row[perm] + base).astype(idt)), s.dev((a.col[perm] + base).astype(idt)),
                   s.dev(a.data[perm]))
        s.ok(s.l.cusparseCreateCoo(ctypes.byref(d), a.shape[0], a.shape[1], a.nnz, r, c, v, it, base, vt), "coo")
    keep.append(d)
    return d


def opmat(a, op):
    if op == OPN:
        return a
    if op == OPT:
        return a.T
    return a.conj().T


def spmv_case(s, fmt, vt, it, base, op, m, n, alpha=1.5, beta=-0.5, nan_y=False, density=0.2, a=None):
    dt = DT[vt]
    a = rmat(m, n, density, dt) if a is None else a.astype(dt)
    rows, cols = (m, n) if op == OPN else (n, m)
    x = rvec(cols, dt)
    y = rvec(rows, dt)
    if nan_y:
        y[:] = np.nan
    A = make_spmat(s, fmt, a, it, base, vt)
    px, py = s.dev(x), s.dev(y)
    dx, dy = c_void_p(), c_void_p()
    s.ok(s.l.cusparseCreateDnVec(ctypes.byref(dx), cols, px, vt), "dnvec")
    s.ok(s.l.cusparseCreateDnVec(ctypes.byref(dy), rows, py, vt), "dnvec")
    al, alp = scal(vt, alpha)
    be, bep = scal(vt, beta)
    s.ok(s.l.cusparseSpMV(s.h, op, alp, A, dx, bep, dy, vt, 0, None), "cusparseSpMV")
    got = s.get(py, dt, rows)
    want = alpha * (opmat(a.astype(np.complex128), op) @ x.astype(np.complex128))
    if beta != 0:
        want = want + beta * y
    for o in (A,):
        s.l.cusparseDestroySpMat(o)
    s.l.cusparseDestroyDnVec(dx)
    s.l.cusparseDestroyDnVec(dy)
    e = rel(got, want)
    assert e < tol(vt), "%s %s op %d: relative error %g" % (fmt, dt.__name__, op, e)


@case
def spmv_formats_ops(s):
    for fmt in ("csr", "csc", "coo"):
        for op in (OPN, OPT):
            spmv_case(s, fmt, R32F, I32, 0, op, 37, 23)
    spmv_case(s, "csr", R32F, I32, 0, OPN, 300, 400)


@case
def spmv_types(s):
    for vt in (R32F, R64F, C32F, C64F):
        for op in (OPN, OPT, OPC):
            spmv_case(s, "csr", vt, I32, 0, op, 20, 31)
    spmv_case(s, "coo", C64F, I64, 1, OPC, 15, 9)


@case
def spmv_indices(s):
    spmv_case(s, "csr", R64F, I64, 0, OPN, 40, 40)
    spmv_case(s, "csr", R32F, I32, 1, OPN, 40, 40)
    spmv_case(s, "csc", R32F, I64, 1, OPT, 25, 33)
    spmv_case(s, "coo", R32F, I32, 1, OPN, 25, 33)


@case
def spmv_beta_zero(s):
    spmv_case(s, "csr", R32F, I32, 0, OPN, 30, 30, alpha=2.0, beta=0.0, nan_y=True)


@case
def spmv_device_pointers(s):
    vt, dt = R32F, np.float32
    a = rmat(20, 20, 0.3, dt)
    x, y = rvec(20, dt), rvec(20, dt)
    A = make_spmat(s, "csr", a, I32, 0, vt)
    px, py = s.dev(x), s.dev(y)
    dx, dy = c_void_p(), c_void_p()
    s.ok(s.l.cusparseCreateDnVec(ctypes.byref(dx), 20, px, vt), "dnvec")
    s.ok(s.l.cusparseCreateDnVec(ctypes.byref(dy), 20, py, vt), "dnvec")
    pa, pb = s.dev(np.array([3.0], dt)), s.dev(np.array([1.0], dt))
    s.ok(s.l.cusparseSetPointerMode(s.h, 1), "pointer mode")
    try:
        s.ok(s.l.cusparseSpMV(s.h, OPN, c_void_p(pa), A, dx, c_void_p(pb), dy, vt, 0, None), "SpMV")
    finally:
        s.l.cusparseSetPointerMode(s.h, 0)
    got = s.get(py, dt, 20)
    assert rel(got, 3.0 * (a @ x) + y) < 2e-5


def spmm_case(s, fmt, vt, opa, opb, order_b, order_c, m, k, n, it=I32, base=0, density=0.25):
    dt = DT[vt]
    a = rmat(m, k, density, dt) if opa == OPN else rmat(k, m, density, dt)
    bshape = (k, n) if opb == OPN else (n, k)
    b = rvec(bshape, dt)
    c = rvec((m, n), dt)
    A = make_spmat(s, fmt, a, it, base, vt)

    def dn(mat, order):
        r, cc = mat.shape
        if order == COL:
            data, ld = np.asfortranarray(mat).T.copy(), r
        else:
            data, ld = np.ascontiguousarray(mat), cc
        p = s.dev(data)
        d = c_void_p()
        s.ok(s.l.cusparseCreateDnMat(ctypes.byref(d), r, cc, ld, p, vt, order), "dnmat")
        return d, p

    db, _ = dn(b, order_b)
    dc, pc = dn(c, order_c)
    al, alp = scal(vt, 0.75)
    be, bep = scal(vt, 0.5)
    s.ok(s.l.cusparseSpMM(s.h, opa, opb, alp, A, db, bep, dc, vt, 0, None), "cusparseSpMM")
    raw = s.get(pc, dt, m * n)
    got = raw.reshape(n, m).T if order_c == COL else raw.reshape(m, n)
    want = 0.75 * (opmat(a.astype(np.complex128), opa) @ opmat(b.astype(np.complex128), opb)) + 0.5 * c
    s.l.cusparseDestroySpMat(A)
    s.l.cusparseDestroyDnMat(db)
    s.l.cusparseDestroyDnMat(dc)
    e = rel(got, want)
    assert e < tol(vt), "SpMM %s %s opa %d opb %d: %g" % (fmt, dt.__name__, opa, opb, e)


@case
def spmm(s):
    for fmt in ("csr", "csc", "coo"):
        spmm_case(s, fmt, R32F, OPN, OPN, COL, COL, 30, 20, 7)
    spmm_case(s, "csr", R32F, OPT, OPN, COL, COL, 15, 25, 4)
    spmm_case(s, "csr", R32F, OPN, OPT, ROW, ROW, 12, 9, 5)
    spmm_case(s, "csr", R64F, OPN, OPN, ROW, COL, 10, 10, 10, it=I64, base=1)
    spmm_case(s, "csr", C32F, OPC, OPC, COL, ROW, 8, 6, 3)
    spmm_case(s, "coo", C64F, OPT, OPN, COL, COL, 9, 7, 2)


def spvec(s, vt, it, base, size, nnz):
    dt = DT[vt]
    ind = np.sort(rng.choice(size, nnz, replace=False))
    vals = rvec(nnz, dt)
    pi = s.dev((ind + base).astype(np.int32 if it == I32 else np.int64))
    pv = s.dev(vals)
    d = c_void_p()
    s.ok(s.l.cusparseCreateSpVec(ctypes.byref(d), size, nnz, pi, pv, it, base, vt), "spvec")
    return d, ind, vals, pv


def dnvec(s, x, vt):
    p = s.dev(x)
    d = c_void_p()
    s.ok(s.l.cusparseCreateDnVec(ctypes.byref(d), len(x), p, vt), "dnvec")
    return d, p


@case
def sparse_vectors(s):
    for vt, it, base in ((R32F, I32, 0), (R64F, I64, 1), (C32F, I32, 1), (C64F, I64, 0)):
        dt = DT[vt]
        size, nnz = 50, 13
        X, ind, vals, pv = spvec(s, vt, it, base, size, nnz)
        y = rvec(size, dt)
        Y, py = dnvec(s, y, vt)
        # Axpby: y = alpha x + beta y
        al, alp = scal(vt, 2.0)
        be, bep = scal(vt, -1.0)
        s.l.cusparseAxpby.argtypes = [c_void_p, c_void_p, c_void_p, c_void_p, c_void_p]
        s.ok(s.l.cusparseAxpby(s.h, alp, X, bep, Y), "Axpby")
        want = -1.0 * y.astype(np.complex128)
        want[ind] += 2.0 * vals
        assert rel(s.get(py, dt, size), want) < tol(vt), "Axpby"
        y2 = s.get(py, dt, size)
        # Gather: x = y[ind]
        s.l.cusparseGather.argtypes = [c_void_p, c_void_p, c_void_p]
        s.ok(s.l.cusparseGather(s.h, Y, X), "Gather")
        assert np.array_equal(s.get(pv, dt, nnz), y2[ind]), "Gather"
        # Scatter: y[ind] = x (after changing x)
        newx = rvec(nnz, dt)
        s.cu.cuMemcpyHtoD_v2(pv, newx.tobytes(), newx.nbytes)
        s.l.cusparseScatter.argtypes = [c_void_p, c_void_p, c_void_p]
        s.ok(s.l.cusparseScatter(s.h, X, Y), "Scatter")
        y3 = y2.copy()
        y3[ind] = newx
        assert np.array_equal(s.get(py, dt, size), y3), "Scatter"
        # SpVV: x . y (conjugated for op C)
        for op in ((OPN, OPC) if vt in (C32F, C64F) else (OPN,)):
            res = np.zeros(1, dt)
            s.l.cusparseSpVV.argtypes = [c_void_p, c_int, c_void_p, c_void_p, c_void_p, c_int, c_void_p]
            s.ok(s.l.cusparseSpVV(s.h, op, X, Y, res.ctypes.data_as(c_void_p), vt, None), "SpVV")
            xv = newx.astype(np.complex128)
            if op == OPC:
                xv = xv.conj()
            want = np.sum(xv * y3[ind])
            assert rel(res, [want]) < tol(vt), "SpVV"
        s.l.cusparseDestroySpVec(X)
        s.l.cusparseDestroyDnVec(Y)


@case
def sparse_to_dense(s):
    for fmt, vt, order in (("csr", R32F, COL), ("coo", R64F, ROW), ("csc", C32F, COL)):
        dt = DT[vt]
        a = rmat(13, 17, 0.2, dt)
        A = make_spmat(s, fmt, a, I32, 0, vt)
        dense = np.full((13, 17), np.nan, dt)
        if order == COL:
            data, ld = dense.T.copy(), 13
        else:
            data, ld = dense.copy(), 17
        p = s.dev(data)
        D = c_void_p()
        s.ok(s.l.cusparseCreateDnMat(ctypes.byref(D), 13, 17, ld, p, vt, order), "dnmat")
        s.l.cusparseSparseToDense.argtypes = [c_void_p, c_void_p, c_void_p, c_int, c_void_p]
        s.ok(s.l.cusparseSparseToDense(s.h, A, D, 0, None), "SparseToDense")
        raw = s.get(p, dt, 13 * 17)
        got = raw.reshape(17, 13).T if order == COL else raw.reshape(13, 17)
        assert np.array_equal(got, a.toarray()), fmt
        s.l.cusparseDestroySpMat(A)
        s.l.cusparseDestroyDnMat(D)


@case
def dense_to_sparse(s):
    for vt, it, base in ((R32F, I32, 0), (C64F, I64, 1)):
        dt = DT[vt]
        a = rmat(11, 9, 0.3, dt)
        dense = a.toarray()
        p = s.dev(dense.T.copy())
        D = c_void_p()
        s.ok(s.l.cusparseCreateDnMat(ctypes.byref(D), 11, 9, 11, p, vt, COL), "dnmat")
        idt = np.int32 if it == I32 else np.int64
        prow = s.dev(np.zeros(12, idt))
        S = c_void_p()
        s.ok(s.l.cusparseCreateCsr(ctypes.byref(S), 11, 9, 0, prow, 0, 0, it, it, base, vt), "csr")
        for f in ("cusparseDenseToSparse_analysis", "cusparseDenseToSparse_convert"):
            getattr(s.l, f).argtypes = [c_void_p, c_void_p, c_void_p, c_int, c_void_p]
        s.ok(s.l.cusparseDenseToSparse_analysis(s.h, D, S, 0, None), "analysis")
        r, c, nnz = c_int64(), c_int64(), c_int64()
        s.l.cusparseSpMatGetSize.argtypes = [c_void_p, c_void_p, c_void_p, c_void_p]
        s.ok(s.l.cusparseSpMatGetSize(S, ctypes.byref(r), ctypes.byref(c), ctypes.byref(nnz)), "size")
        assert nnz.value == a.nnz, (nnz.value, a.nnz)
        pc, pv = s.dev(np.zeros(a.nnz, idt)), s.dev(np.zeros(a.nnz, dt))
        s.l.cusparseCsrSetPointers.argtypes = [c_void_p, u64, u64, u64]
        s.ok(s.l.cusparseCsrSetPointers(S, prow, pc, pv), "set pointers")
        s.ok(s.l.cusparseDenseToSparse_convert(s.h, D, S, 0, None), "convert")
        assert np.array_equal(s.get(prow, idt, 12), a.indptr + base)
        assert np.array_equal(s.get(pc, idt, a.nnz), a.indices + base)
        assert np.array_equal(s.get(pv, dt, a.nnz), a.data)
        s.l.cusparseDestroySpMat(S)
        s.l.cusparseDestroyDnMat(D)


@case
def conversions(s):
    a = rmat(20, 15, 0.25, np.float32)
    for base in (0, 1):
        coo = a.tocoo()
        prows = s.dev((coo.row + base).astype(np.int32))
        pptr = s.dev(np.zeros(21, np.int32))
        s.ok(s.l.cusparseXcoo2csr(s.h, prows, a.nnz, 20, pptr, base), "Xcoo2csr")
        assert np.array_equal(s.get(pptr, np.int32, 21), a.indptr + base)
        pr2 = s.dev(np.zeros(a.nnz, np.int32))
        s.ok(s.l.cusparseXcsr2coo(s.h, pptr, a.nnz, 20, pr2, base), "Xcsr2coo")
        assert np.array_equal(s.get(pr2, np.int32, a.nnz), coo.row + base)
        # Csr2cscEx2
        pp = s.dev((a.indptr + base).astype(np.int32))
        pi = s.dev((a.indices + base).astype(np.int32))
        pv = s.dev(a.data)
        cv, cp, ci = s.dev(np.zeros(a.nnz, np.float32)), s.dev(np.zeros(16, np.int32)), s.dev(np.zeros(a.nnz, np.int32))
        s.ok(s.l.cusparseCsr2cscEx2(s.h, 20, 15, a.nnz, pv, pp, pi, cv, cp, ci, R32F, 1, base, 1, None), "csr2csc")
        csc = a.tocsc()
        csc.sort_indices()
        assert np.array_equal(s.get(cp, np.int32, 16), csc.indptr + base)
        assert np.array_equal(s.get(ci, np.int32, a.nnz), csc.indices + base)
        assert np.array_equal(s.get(cv, np.float32, a.nnz), csc.data)


@case
def transpose_sizes(s):
    """Csr2cscEx2 counts and scans the column pointers: column counts around the scan's SIMD-group (32) and block
    (1024) sizes, an empty matrix and one dense column"""
    for m, n, d in ((5, 1, 0.5), (7, 31, 0.3), (7, 32, 0.3), (7, 33, 0.3), (3, 1023, 0.2), (3, 1024, 0.2),
                    (3, 1025, 0.2), (4, 2049, 0.1), (2, 5000, 0.05), (6, 40, 0.0), (300, 3, 1.0)):
        a = rmat(m, n, d, np.float32)
        nnz = a.nnz
        pp = s.dev(a.indptr.astype(np.int32))
        pi = s.dev(a.indices.astype(np.int32) if nnz else np.zeros(1, np.int32))
        pv = s.dev(a.data if nnz else np.zeros(1, np.float32))
        k = max(nnz, 1)
        cv, cp, ci = s.dev(np.zeros(k, np.float32)), s.dev(np.zeros(n + 1, np.int32)), s.dev(np.zeros(k, np.int32))
        s.ok(s.l.cusparseCsr2cscEx2(s.h, m, n, nnz, pv, pp, pi, cv, cp, ci, R32F, 1, 0, 1, None), "csr2csc %dx%d" % (m, n))
        csc = a.tocsc()
        csc.sort_indices()
        assert np.array_equal(s.get(cp, np.int32, n + 1), csc.indptr), (m, n)
        if nnz:
            assert np.array_equal(s.get(ci, np.int32, nnz), csc.indices), (m, n)
            assert np.array_equal(s.get(cv, np.float32, nnz), csc.data), (m, n)


@case
def errors(s):
    d = c_void_p()
    assert s.l.cusparseCreateDnMat(ctypes.byref(d), 10, 10, 5, 0, R32F, COL) == 3  # ld < rows
    assert s.l.cusparseCreateSpVec(ctypes.byref(d), 5, 6, 0, 0, I32, 0, R32F) == 3  # nnz > size
    # SpMV with mismatched sizes
    a = rmat(5, 4, 0.5, np.float32)
    A = make_spmat(s, "csr", a, I32, 0, R32F)
    X, _ = dnvec(s, np.zeros(5, np.float32), R32F)
    Y, _ = dnvec(s, np.zeros(5, np.float32), R32F)
    al, alp = scal(R32F, 1.0)
    assert s.l.cusparseSpMV(s.h, OPN, alp, A, X, alp, Y, R32F, 0, None) == 3
    # compute type other than the value type
    X2, _ = dnvec(s, np.zeros(4, np.float32), R32F)
    assert s.l.cusparseSpMV(s.h, OPN, alp, A, X2, alp, Y, R64F, 0, None) == 10
    v = c_int()
    s.ok(s.l.cusparseGetVersion(s.h, ctypes.byref(v)), "version")
    s.l.cusparseGetErrorName.restype = ctypes.c_char_p
    assert s.l.cusparseGetErrorName(3) == b"CUSPARSE_STATUS_INVALID_VALUE"


@case
def degenerate_shapes(s):
    """empty matrices, no entries, one row / column, a dense row (longer than a SIMD group's sweep)"""
    for fmt in ("csr", "csc", "coo"):
        for (m, n) in ((1, 1), (1, 50), (50, 1), (7, 9)):
            spmv_case(s, fmt, R32F, I32, 0, OPN, m, n, density=0.0)
            spmv_case(s, fmt, R32F, I32, 0, OPT, m, n, density=1.0)
    heavy = sp.lil_matrix((40, 3000))
    heavy[5, :] = rng.standard_normal(3000)
    heavy[30, ::7] = rng.standard_normal(len(range(0, 3000, 7)))
    heavy = heavy.tocsr()
    for op in (OPN, OPT):
        for fmt in ("csr", "coo"):
            spmv_case(s, fmt, R64F, I32, 0, op, 40, 3000, a=heavy)
    spmm_case(s, "csr", R32F, OPN, OPN, COL, COL, 9, 11, 3, density=0.0)
    spmm_case(s, "coo", R32F, OPN, OPN, COL, ROW, 1, 40, 2, density=1.0)


@case
def random_sweep(s):
    """seeded random formats, types, index widths, bases, ops, shapes and densities"""
    r = np.random.default_rng(13)
    vts = (R32F, R64F, C32F, C64F)
    for _ in range(24):
        fmt = ("csr", "csc", "coo")[int(r.integers(0, 3))]
        vt = vts[int(r.integers(0, 4))]
        op = int(r.integers(0, 3)) if vt in (C32F, C64F) else int(r.integers(0, 2))
        m, n = int(r.integers(1, 120)), int(r.integers(1, 120))
        dens = float(r.choice([0.0, 0.01, 0.1, 0.5]))
        beta = float(r.choice([0.0, 1.0, -0.25]))
        spmv_case(s, fmt, vt, (I32, I64)[int(r.integers(0, 2))], int(r.integers(0, 2)), op, m, n, beta=beta,
                  density=dens)
    for _ in range(10):
        fmt = ("csr", "csc", "coo")[int(r.integers(0, 3))]
        vt = vts[int(r.integers(0, 4))]
        ops = (OPN, OPT, OPC) if vt in (C32F, C64F) else (OPN, OPT)
        spmm_case(s, fmt, vt, ops[int(r.integers(0, len(ops)))], ops[int(r.integers(0, len(ops)))],
                  (COL, ROW)[int(r.integers(0, 2))], (COL, ROW)[int(r.integers(0, 2))], int(r.integers(1, 40)),
                  int(r.integers(1, 40)), int(r.integers(1, 9)), density=float(r.choice([0.0, 0.05, 0.3])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", default=os.path.join(HERE, "..", "..", "target", "release", "libzluda_metal.so"))
    ap.add_argument("-k")
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args()
    s = Sparse(a.lib)
    npass = nfail = 0
    for c in CASES:
        if a.k and a.k not in c.__name__:
            continue
        try:
            c(s)
            npass += 1
            if a.v:
                print("PASS", c.__name__)
        except Exception as e:  # noqa: BLE001
            nfail += 1
            print("FAIL", c.__name__, e)
            if a.v:
                traceback.print_exc()
    print("---- PASS %d, FAIL %d of %d" % (npass, nfail, npass + nfail))
    sys.exit(1 if nfail else 0)


if __name__ == "__main__":
    main()
