//! cuSPARSE's legacy helper routines on the host (the arrays are shared with the GPU on Apple silicon), s / d / c /
//! z, 32-bit indices, either index base (from the matrix descriptor):
//!
//! * sorting: Xcsrsort / Xcscsort (each row's / column's indices ascending, the permutation P carried along),
//!   Xcoosort ByRow / ByColumn (by (row, column) / (column, row)), CreateIdentityPermutation;
//! * nnz (the nonzeros per row or column of a dense matrix), nnz_compress and csr2csr_compress (the entries of
//!   magnitude above tol: tol = 0 drops the zeros);
//! * csrgeam2 (C = alpha A + beta B, C's pattern the union, Xcsrgeam2Nnz first), gemvi (y = alpha op(A) x + beta y,
//!   A dense, x sparse);
//! * the incomplete factorizations csrilu02 (ILU(0), A's pattern) and csric02 (IC(0): L of A ~ L L^H in A's lower
//!   triangle) with their info objects, numericBoost and zeroPivot (the first structural or numerical zero pivot,
//!   in the descriptor's index base);
//! * the getters of the legacy descriptor (GetMatType / FillMode / DiagType / IndexBase), SpVecGetIndexBase,
//!   CscGet, the Const* getters and the strided-batch calls (a batch of one).

use super::*;

const DIR_ROW: cusparseDirection_t = cusparseDirection_t::CUSPARSE_DIRECTION_ROW;
const DIR_COL: cusparseDirection_t = cusparseDirection_t::CUSPARSE_DIRECTION_COLUMN;

#[derive(Clone, Copy, Debug, PartialEq)]
struct Cx(f64, f64);

impl Cx {
    const ZERO: Cx = Cx(0.0, 0.0);
    fn add(self, o: Cx) -> Cx {
        Cx(self.0 + o.0, self.1 + o.1)
    }
    fn sub(self, o: Cx) -> Cx {
        Cx(self.0 - o.0, self.1 - o.1)
    }
    fn mul(self, o: Cx) -> Cx {
        Cx(self.0 * o.0 - self.1 * o.1, self.0 * o.1 + self.1 * o.0)
    }
    fn conj(self) -> Cx {
        Cx(self.0, -self.1)
    }
    fn abs(self) -> f64 {
        self.0.hypot(self.1)
    }
    fn div(self, o: Cx) -> Cx {
        if o.1 == 0.0 {
            return Cx(self.0 / o.0, self.1 / o.0);
        }
        if o.1.abs() <= o.0.abs() {
            let r = o.1 / o.0;
            let d = o.0 + o.1 * r;
            Cx((self.0 + self.1 * r) / d, (self.1 - self.0 * r) / d)
        } else {
            let r = o.0 / o.1;
            let d = o.0 * r + o.1;
            Cx((self.0 * r + self.1) / d, (self.1 * r - self.0) / d)
        }
    }
    fn is_zero(self) -> bool {
        self.0 == 0.0 && self.1 == 0.0
    }
}

/// n values of type vt at p
unsafe fn rv(vt: VT, p: u64, n: usize) -> Result<Vec<Cx>, cusparseError_t> {
    if n == 0 {
        return Ok(vec![]);
    }
    let w = vt.size() as usize;
    if !valid(p, (n * w) as u64) {
        return Err(cusparseError_t::INVALID_VALUE);
    }
    let b = agx::host_pointer(p).ok_or(cusparseError_t::INVALID_VALUE)?.0 as *const u8;
    Ok((0..n)
        .map(|k| {
            let q = b.add(k * w);
            match vt {
                VT::S => Cx(std::ptr::read_unaligned(q as *const f32) as f64, 0.0),
                VT::D => Cx(std::ptr::read_unaligned(q as *const f64), 0.0),
                VT::C => Cx(std::ptr::read_unaligned(q as *const f32) as f64,
                            std::ptr::read_unaligned((q as *const f32).add(1)) as f64),
                VT::Z => Cx(std::ptr::read_unaligned(q as *const f64), std::ptr::read_unaligned((q as *const f64).add(1))),
            }
        })
        .collect())
}

unsafe fn wv(vt: VT, p: u64, v: &[Cx]) -> R {
    if v.is_empty() {
        return Ok(());
    }
    let w = vt.size() as usize;
    if !valid(p, (v.len() * w) as u64) {
        return Err(cusparseError_t::INVALID_VALUE);
    }
    let b = agx::host_pointer(p).ok_or(cusparseError_t::INVALID_VALUE)?.0;
    for (k, x) in v.iter().enumerate() {
        let q = b.add(k * w);
        match vt {
            VT::S => std::ptr::write_unaligned(q as *mut f32, x.0 as f32),
            VT::D => std::ptr::write_unaligned(q as *mut f64, x.0),
            VT::C => {
                std::ptr::write_unaligned(q as *mut f32, x.0 as f32);
                std::ptr::write_unaligned((q as *mut f32).add(1), x.1 as f32);
            }
            VT::Z => {
                std::ptr::write_unaligned(q as *mut f64, x.0);
                std::ptr::write_unaligned((q as *mut f64).add(1), x.1);
            }
        }
    }
    Ok(())
}

unsafe fn ri(p: u64, n: usize) -> Result<Vec<i32>, cusparseError_t> {
    Ok(read_idx(p, n as i64, INDEX_32I)?.into_iter().map(|x| x as i32).collect())
}

unsafe fn wi(p: u64, v: &[i32]) -> R {
    if v.is_empty() {
        return Ok(());
    }
    write_i32(p, &v.iter().map(|&x| x as i64).collect::<Vec<_>>())
}

/// an int result in host or device memory by the handle's pointer mode
unsafe fn out_int(h: &Handle, p: *mut c_int, v: c_int) -> R {
    if p.is_null() {
        return Err(cusparseError_t::INVALID_VALUE);
    }
    if h.pointer_mode == POINTER_MODE_DEVICE {
        write_dev(p as u64, &v.to_le_bytes())
    } else {
        *p = v;
        Ok(())
    }
}

unsafe fn base_of(descr: cusparseMatDescr_t) -> Result<i32, cusparseError_t> {
    Ok(legacy(descr).ok_or(cusparseError_t::INVALID_VALUE)?.base.0 as i32)
}

/// the buffer size every routine here reports (none is used)
unsafe fn buf_size(h: cusparseHandle_t, p: *mut usize) -> R {
    handle(h)?;
    out(p, BUFFER)
}

unsafe fn buf_size_i(h: cusparseHandle_t, p: *mut c_int) -> R {
    handle(h)?;
    out(p, BUFFER as c_int)
}

/// a CSR / CSC structure on the host: (offsets without the base, indices without the base)
unsafe fn csr(rp: u64, ci: u64, m: i32, nnz: i32, base: i32) -> Result<(Vec<usize>, Vec<i32>), cusparseError_t> {
    if m < 0 || nnz < 0 {
        return Err(cusparseError_t::INVALID_VALUE);
    }
    let ptr: Vec<usize> = ri(rp, m as usize + 1)?
        .iter()
        .map(|&x| (x - base).max(0) as usize)
        .collect();
    if ptr.windows(2).any(|w| w[0] > w[1]) || ptr.last().copied().unwrap_or(0) > nnz as usize {
        return Err(cusparseError_t::INVALID_VALUE);
    }
    let ind: Vec<i32> = ri(ci, nnz as usize)?.iter().map(|&x| x - base).collect();
    Ok((ptr, ind))
}

// ------------------------------------------------------------------------------------------------ sorting

/// each segment's indices ascending (stable), P permuted alike
unsafe fn seg_sort(m: i32, nnz: i32, descr: cusparseMatDescr_t, ptr: u64, ind: u64, p: u64) -> R {
    let base = base_of(descr)?;
    let (off, _) = csr(ptr, ind, m, nnz, base)?;
    let mut ix = ri(ind, nnz as usize)?;
    let mut pv = if p != 0 { Some(ri(p, nnz as usize)?) } else { None };
    for w in off.windows(2) {
        let (a, b) = (w[0], w[1]);
        let mut order: Vec<usize> = (a..b).collect();
        order.sort_by_key(|&k| ix[k]);
        let si: Vec<i32> = order.iter().map(|&k| ix[k]).collect();
        ix[a..b].copy_from_slice(&si);
        if let Some(pv) = pv.as_mut() {
            let sp: Vec<i32> = order.iter().map(|&k| pv[k]).collect();
            pv[a..b].copy_from_slice(&sp);
        }
    }
    wi(ind, &ix)?;
    if let Some(pv) = pv {
        wi(p, &pv)?;
    }
    Ok(())
}

unsafe fn coo_sort(nnz: i32, rows: u64, cols: u64, p: u64, by_row: bool) -> R {
    if nnz < 0 {
        return Err(cusparseError_t::INVALID_VALUE);
    }
    let (r, c) = (ri(rows, nnz as usize)?, ri(cols, nnz as usize)?);
    let mut order: Vec<usize> = (0..nnz as usize).collect();
    if by_row {
        order.sort_by_key(|&k| (r[k], c[k]));
    } else {
        order.sort_by_key(|&k| (c[k], r[k]));
    }
    wi(rows, &order.iter().map(|&k| r[k]).collect::<Vec<_>>())?;
    wi(cols, &order.iter().map(|&k| c[k]).collect::<Vec<_>>())?;
    if p != 0 {
        let pv = ri(p, nnz as usize)?;
        wi(p, &order.iter().map(|&k| pv[k]).collect::<Vec<_>>())?;
    }
    Ok(())
}

// --------------------------------------------------------------------------------------- nnz and compress

/// the nonzeros per row (dir 0) or column (1) of the dense m x n A (lda)
unsafe fn nnz_dense(h: cusparseHandle_t, vt: VT, dir: cusparseDirection_t, m: c_int, n: c_int,
                    descr: cusparseMatDescr_t, a: u64, lda: c_int, per: u64, total: *mut c_int) -> R {
    let hd = handle(h)?;
    base_of(descr)?;
    if dir.0 > 1 || m < 0 || n < 0 || lda < m.max(1) {
        return Err(cusparseError_t::INVALID_VALUE);
    }
    let (mu, nu) = (m as usize, n as usize);
    let mut cnt = vec![0i32; if dir == DIR_ROW { mu } else { nu }];
    for j in 0..nu {
        let col = rv(vt, a + (j * lda as usize) as u64 * vt.size(), mu)?;
        for (i, x) in col.iter().enumerate() {
            if !x.is_zero() {
                cnt[if dir == DIR_ROW { i } else { j }] += 1;
            }
        }
    }
    wi(per, &cnt)?;
    out_int(hd, total, cnt.iter().sum())
}

/// kept: |x| > |tol| (tol's real part for complex values)
fn keep(x: Cx, tol: f64) -> bool {
    x.abs() > tol.abs()
}

unsafe fn nnz_compress(h: cusparseHandle_t, vt: VT, m: c_int, descr: cusparseMatDescr_t, val: u64, rp: u64, per: u64,
                       nnz_c: *mut c_int, tol: f64) -> R {
    let hd = handle(h)?;
    let base = base_of(descr)?;
    if m < 0 {
        return Err(cusparseError_t::INVALID_VALUE);
    }
    let ptr: Vec<usize> = ri(rp, m as usize + 1)?.iter().map(|&x| (x - base).max(0) as usize).collect();
    let nnz = ptr.last().copied().unwrap_or(0);
    let v = rv(vt, val, nnz)?;
    let cnt: Vec<i32> = ptr.windows(2).map(|w| v[w[0]..w[1]].iter().filter(|&&x| keep(x, tol)).count() as i32).collect();
    wi(per, &cnt)?;
    out_int(hd, nnz_c, cnt.iter().sum())
}

unsafe fn csr_compress(h: cusparseHandle_t, vt: VT, m: c_int, _n: c_int, descr: cusparseMatDescr_t, val: u64, ci: u64,
                       rp: u64, nnz: c_int, _per: u64, val_c: u64, ci_c: u64, rp_c: u64, tol: f64) -> R {
    handle(h)?;
    let base = base_of(descr)?;
    let (ptr, ind) = csr(rp, ci, m, nnz, base)?;
    let v = rv(vt, val, nnz as usize)?;
    let (mut ov, mut oi, mut op) = (vec![], vec![], vec![base]);
    for w in ptr.windows(2) {
        for k in w[0]..w[1] {
            if keep(v[k], tol) {
                ov.push(v[k]);
                oi.push(ind[k] + base);
            }
        }
        op.push(oi.len() as i32 + base);
    }
    wv(vt, val_c, &ov)?;
    wi(ci_c, &oi)?;
    wi(rp_c, &op)
}

// ---------------------------------------------------------------------------------------- csrgeam2, gemvi

/// row i of alpha A + beta B as sorted (column, value), duplicates summed
fn geam_row(ai: &[i32], av: &[Cx], bi: &[i32], bv: &[Cx], alpha: Cx, beta: Cx) -> Vec<(i32, Cx)> {
    let mut e: Vec<(i32, Cx)> = ai.iter().zip(av).map(|(&c, &x)| (c, alpha.mul(x)))
        .chain(bi.iter().zip(bv).map(|(&c, &x)| (c, beta.mul(x))))
        .collect();
    e.sort_by_key(|x| x.0);
    let mut o: Vec<(i32, Cx)> = Vec::with_capacity(e.len());
    for (c, x) in e {
        match o.last_mut() {
            Some(l) if l.0 == c => l.1 = l.1.add(x),
            _ => o.push((c, x)),
        }
    }
    o
}

struct Geam<'a> {
    m: c_int,
    a: (cusparseMatDescr_t, c_int, u64, u64, u64),
    b: (cusparseMatDescr_t, c_int, u64, u64, u64),
    c: cusparseMatDescr_t,
    _p: std::marker::PhantomData<&'a ()>,
}

/// the rows of C (pattern only when vt is None: the values read as zeros)
unsafe fn geam_rows(g: &Geam, vt: Option<VT>, alpha: Cx, beta: Cx) -> Result<Vec<Vec<(i32, Cx)>>, cusparseError_t> {
    let (da, nza, va, rpa, cia) = g.a;
    let (db, nzb, vb, rpb, cib) = g.b;
    let (pa, ia) = csr(rpa, cia, g.m, nza, base_of(da)?)?;
    let (pb, ib) = csr(rpb, cib, g.m, nzb, base_of(db)?)?;
    let (xa, xb) = match vt {
        Some(vt) => (rv(vt, va, nza as usize)?, rv(vt, vb, nzb as usize)?),
        None => (vec![Cx::ZERO; nza as usize], vec![Cx::ZERO; nzb as usize]),
    };
    Ok((0..g.m as usize)
        .map(|i| {
            let (ra, rb) = (pa[i]..pa[i + 1], pb[i]..pb[i + 1]);
            geam_row(&ia[ra.clone()], &xa[ra], &ib[rb.clone()], &xb[rb], alpha, beta)
        })
        .collect())
}

unsafe fn geam_nnz(h: cusparseHandle_t, g: &Geam, rp_c: u64, total: *mut c_int) -> R {
    let hd = handle(h)?;
    if g.m < 0 {
        return Err(cusparseError_t::INVALID_VALUE);
    }
    let base = base_of(g.c)?;
    let rows = geam_rows(g, None, Cx::ZERO, Cx::ZERO)?;
    let mut ptr = vec![base];
    for r in &rows {
        ptr.push(ptr.last().unwrap() + r.len() as i32);
    }
    wi(rp_c, &ptr)?;
    out_int(hd, total, ptr.last().unwrap() - base)
}

unsafe fn geam(h: cusparseHandle_t, vt: VT, g: &Geam, alpha: *const c_void, beta: *const c_void, val_c: u64,
               rp_c: u64, ci_c: u64) -> R {
    let hd = handle(h)?;
    let (al, be) = (scalar_v(hd, alpha, vt)?, scalar_v(hd, beta, vt)?);
    let base = base_of(g.c)?;
    let rows = geam_rows(g, Some(vt), Cx(al.0, al.1), Cx(be.0, be.1))?;
    let nnz: usize = rows.iter().map(|r| r.len()).sum();
    // C's row pointer as Xcsrgeam2Nnz wrote it
    let have = ri(rp_c, g.m as usize + 1)?;
    if have.last().map(|&x| (x - base) as usize) != Some(nnz) {
        return Err(cusparseError_t::INVALID_VALUE);
    }
    let (mut ci, mut cv) = (Vec::with_capacity(nnz), Vec::with_capacity(nnz));
    for r in rows {
        for (c, x) in r {
            ci.push(c + base);
            cv.push(x);
        }
    }
    wi(ci_c, &ci)?;
    wv(vt, val_c, &cv)
}

unsafe fn gemvi(h: cusparseHandle_t, vt: VT, trans: cusparseOperation_t, m: c_int, n: c_int, alpha: *const c_void,
                a: u64, lda: c_int, nnz: c_int, xv: u64, xi: u64, beta: *const c_void, y: u64,
                base: cusparseIndexBase_t) -> R {
    let hd = handle(h)?;
    if trans.0 > 2 || m < 0 || n < 0 || nnz < 0 || lda < m.max(1) || base.0 > 1 {
        return Err(cusparseError_t::INVALID_VALUE);
    }
    let (al, be) = (scalar_v(hd, alpha, vt)?, scalar_v(hd, beta, vt)?);
    let (al, be) = (Cx(al.0, al.1), Cx(be.0, be.1));
    let (mu, nu) = (m as usize, n as usize);
    let (xlen, ylen) = if trans == OP_N { (nu, mu) } else { (mu, nu) };
    let x = rv(vt, xv, nnz as usize)?;
    let ix = ri(xi, nnz as usize)?;
    let mut acc = vec![Cx::ZERO; ylen];
    let col = |j: usize| rv(vt, a + (j * lda as usize) as u64 * vt.size(), mu);
    for (k, &i) in ix.iter().enumerate() {
        let i = (i - base.0 as i32) as usize;
        if i >= xlen {
            return Err(cusparseError_t::INVALID_VALUE);
        }
        if trans == OP_N {
            // column i of A times x(i)
            for (r, v) in col(i)?.iter().enumerate() {
                acc[r] = acc[r].add(v.mul(x[k]));
            }
        } else {
            // row i of A: y(j) += op(A(i, j)) x(i)
            for (j, s) in acc.iter_mut().enumerate() {
                let v = rv(vt, a + (i + j * lda as usize) as u64 * vt.size(), 1)?[0];
                let v = if trans == OP_C { v.conj() } else { v };
                *s = s.add(v.mul(x[k]));
            }
        }
    }
    let yv = if be.is_zero() { vec![Cx::ZERO; ylen] } else { rv(vt, y, ylen)? };
    let res: Vec<Cx> = acc.iter().zip(&yv).map(|(&s, &yy)| al.mul(s).add(be.mul(yy))).collect();
    wv(vt, y, &res)
}

// ------------------------------------------------------------------------------------- csrilu02 / csric02

/// csrilu02Info / csric02Info: the zero pivot found (-1: none) and the boost
pub struct FactInfo {
    pos: i32,
    boost: Option<(f64, Cx)>,
}

opaque! {
    csrilu02Info => FactInfo,
    csric02Info => FactInfo,
    bsrsv2Info => FactInfo,
    bsrsm2Info => FactInfo,
    bsrilu02Info => FactInfo,
    bsric02Info => FactInfo,
}

unsafe fn info_create<T: Opaque<Data = FactInfo>>(p: &mut *mut T) -> R {
    *p = wrap(FactInfo { pos: -1, boost: None });
    Ok(())
}

unsafe fn info_destroy<T: Opaque<Data = FactInfo>>(p: *mut T) -> R {
    free(p);
    Ok(())
}

/// analysis: the first row without its diagonal entry
unsafe fn fact_analysis(h: cusparseHandle_t, m: c_int, nnz: c_int, descr: cusparseMatDescr_t, rp: u64, ci: u64,
                        info: *mut impl Opaque<Data = FactInfo>) -> R {
    handle(h)?;
    let inf = d(info)?;
    let base = base_of(descr)?;
    let (ptr, ind) = csr(rp, ci, m, nnz, base)?;
    inf.pos = -1;
    for i in 0..m as usize {
        if !ind[ptr[i]..ptr[i + 1]].contains(&(i as i32)) {
            inf.pos = i as i32 + base;
            break;
        }
    }
    Ok(())
}

unsafe fn zero_pivot(h: cusparseHandle_t, info: *mut impl Opaque<Data = FactInfo>, pos: *mut c_int) -> R {
    let hd = handle(h)?;
    let inf = d(info)?;
    out_int(hd, pos, inf.pos)?;
    if inf.pos >= 0 { Err(cusparseError_t::ZERO_PIVOT) } else { Ok(()) }
}

unsafe fn boost(h: cusparseHandle_t, vt: VT, info: *mut impl Opaque<Data = FactInfo>, enable: c_int, tol: *const f64,
                val: *const c_void) -> R {
    let hd = handle(h)?;
    let inf = d(info)?;
    if enable == 0 {
        inf.boost = None;
        return Ok(());
    }
    if tol.is_null() {
        return Err(cusparseError_t::INVALID_VALUE);
    }
    let t = if hd.pointer_mode == POINTER_MODE_DEVICE { read_dev::<f64>(tol as u64)? } else { *tol };
    let v = scalar_v(hd, val, vt)?;
    inf.boost = Some((t, Cx(v.0, v.1)));
    Ok(())
}

/// ILU(0) in place (A's pattern, columns sorted within the rows)
unsafe fn ilu0(h: cusparseHandle_t, vt: VT, m: c_int, nnz: c_int, descr: cusparseMatDescr_t, val: u64, rp: u64, ci: u64,
               info: *mut impl Opaque<Data = FactInfo>) -> R {
    handle(h)?;
    let inf = d(info)?;
    let base = base_of(descr)?;
    let (ptr, ind) = csr(rp, ci, m, nnz, base)?;
    let mut v = rv(vt, val, nnz as usize)?;
    inf.pos = ilu0_core(&ptr, &ind, &mut v, inf.boost).map_or(-1, |i| i as i32 + base);
    wv(vt, val, &v)
}

/// ILU(0) of the CSR matrix (offsets and indices without the base) in v; the first row with a zero (or missing)
/// pivot
fn ilu0_core(ptr: &[usize], ind: &[i32], v: &mut [Cx], boost: Option<(f64, Cx)>) -> Option<usize> {
    let mu = ptr.len() - 1;
    let mut diag = vec![usize::MAX; mu];
    for i in 0..mu {
        for k in ptr[i]..ptr[i + 1] {
            if ind[k] == i as i32 {
                diag[i] = k;
            }
        }
    }
    let mut pos = None;
    let mut at = vec![usize::MAX; mu.max(1)];
    for i in 0..mu {
        for k in ptr[i]..ptr[i + 1] {
            if (ind[k] as usize) < mu {
                at[ind[k] as usize] = k;
            }
        }
        for k in ptr[i]..ptr[i + 1] {
            let c = ind[k];
            if c < 0 || c as usize >= i {
                continue;
            }
            let c = c as usize;
            if diag[c] == usize::MAX {
                continue;
            }
            let l = v[k].div(v[diag[c]]);
            v[k] = l;
            for kk in ptr[c]..ptr[c + 1] {
                let j = ind[kk];
                if j as usize > c && (j as usize) < mu && at[j as usize] != usize::MAX {
                    let t = at[j as usize];
                    v[t] = v[t].sub(l.mul(v[kk]));
                }
            }
        }
        for k in ptr[i]..ptr[i + 1] {
            if (ind[k] as usize) < mu {
                at[ind[k] as usize] = usize::MAX;
            }
        }
        // the pivot U(i, i): boosted, or a zero pivot
        if diag[i] == usize::MAX {
            pos = pos.or(Some(i));
        } else {
            let d = v[diag[i]];
            match boost {
                Some((t, b)) if d.abs() <= t => v[diag[i]] = b,
                _ if d.is_zero() => pos = pos.or(Some(i)),
                _ => {}
            }
        }
    }
    pos
}

/// IC(0) in place: L (A ~ L L^H) over A's lower triangle and diagonal; the upper triangle is not changed
unsafe fn ic0(h: cusparseHandle_t, vt: VT, m: c_int, nnz: c_int, descr: cusparseMatDescr_t, val: u64, rp: u64, ci: u64,
              info: *mut impl Opaque<Data = FactInfo>) -> R {
    handle(h)?;
    let inf = d(info)?;
    let base = base_of(descr)?;
    let (ptr, ind) = csr(rp, ci, m, nnz, base)?;
    let mut v = rv(vt, val, nnz as usize)?;
    inf.pos = ic0_core(&ptr, &ind, &mut v, inf.boost).map_or(-1, |i| i as i32 + base);
    wv(vt, val, &v)
}

/// IC(0) of the CSR matrix in v (its lower triangle); the first row whose pivot is not positive (or missing)
fn ic0_core(ptr: &[usize], ind: &[i32], v: &mut [Cx], boost: Option<(f64, Cx)>) -> Option<usize> {
    let mu = ptr.len() - 1;
    let mut pos = None;
    // row i's lower entries by column
    let mut w = vec![usize::MAX; mu.max(1)];
    let mut diag = vec![usize::MAX; mu];
    for i in 0..mu {
        for k in ptr[i]..ptr[i + 1] {
            let c = ind[k];
            if c >= 0 && (c as usize) <= i {
                w[c as usize] = k;
            }
            if c == i as i32 {
                diag[i] = k;
            }
        }
        // L(i, c) = (A(i, c) - sum_{j < c} L(i, j) conj(L(c, j))) / L(c, c), in column order
        let mut lower: Vec<usize> = (ptr[i]..ptr[i + 1]).filter(|&k| ind[k] >= 0 && (ind[k] as usize) < i).collect();
        lower.sort_by_key(|&k| ind[k]);
        for &k in &lower {
            let c = ind[k] as usize;
            let mut s = v[k];
            for kk in ptr[c]..ptr[c + 1] {
                let j = ind[kk];
                if j >= 0 && (j as usize) < c && w[j as usize] != usize::MAX {
                    s = s.sub(v[w[j as usize]].mul(v[kk].conj()));
                }
            }
            v[k] = if diag[c] == usize::MAX { s } else { s.div(v[diag[c]]) };
        }
        if diag[i] == usize::MAX {
            pos = pos.or(Some(i));
        } else {
            let mut d = v[diag[i]].0;
            for &k in &lower {
                d -= v[k].abs().powi(2);
            }
            match boost {
                Some((t, b)) if d.abs() <= t => d = b.0,
                _ => {}
            }
            if !(d > 0.0) {
                pos = pos.or(Some(i));
            }
            v[diag[i]] = Cx(d.sqrt(), 0.0);
        }
        for k in ptr[i]..ptr[i + 1] {
            let c = ind[k];
            if c >= 0 && (c as usize) <= i {
                w[c as usize] = usize::MAX;
            }
        }
    }
    pos
}

// ------------------------------------------------------------------------------------------------ entries

pub(crate) unsafe fn get_mat_type(d: cusparseMatDescr_t) -> cusparseMatrixType_t {
    legacy(d).map_or(cusparseMatrixType_t::CUSPARSE_MATRIX_TYPE_GENERAL, |d| d.ty)
}

pub(crate) unsafe fn get_mat_fill_mode(d: cusparseMatDescr_t) -> cusparseFillMode_t {
    legacy(d).map_or(cusparseFillMode_t::CUSPARSE_FILL_MODE_LOWER, |d| d.fill)
}

pub(crate) unsafe fn get_mat_diag_type(d: cusparseMatDescr_t) -> cusparseDiagType_t {
    legacy(d).map_or(cusparseDiagType_t::CUSPARSE_DIAG_TYPE_NON_UNIT, |d| d.diag)
}

pub(crate) unsafe fn get_mat_index_base(d: cusparseMatDescr_t) -> cusparseIndexBase_t {
    legacy(d).map_or(cusparseIndexBase_t::CUSPARSE_INDEX_BASE_ZERO, |d| d.base)
}

/// The four value types' implementations of one routine (V the value type): T is the routine's value type (f32, f64,
/// cuComplex, cuDoubleComplex), as cuda_types declares each
macro_rules! sdcz_l {
    ($($s:ident $d:ident $c:ident $z:ident ($($a:ident: $t:ty),*) => $f:ident($($call:expr),*);)*) => {$(
        pub(crate) unsafe fn $s<T>($($a: $t),*) -> cusparseStatus_t {
            #[allow(unused)]
            const V: VT = VT::S;
            $f($($call),*)
        }
        pub(crate) unsafe fn $d<T>($($a: $t),*) -> cusparseStatus_t {
            #[allow(unused)]
            const V: VT = VT::D;
            $f($($call),*)
        }
        pub(crate) unsafe fn $c<T>($($a: $t),*) -> cusparseStatus_t {
            #[allow(unused)]
            const V: VT = VT::C;
            $f($($call),*)
        }
        pub(crate) unsafe fn $z<T>($($a: $t),*) -> cusparseStatus_t {
            #[allow(unused)]
            const V: VT = VT::Z;
            $f($($call),*)
        }
    )*};
}

pub(crate) unsafe fn sp_vec_get_index_base(desc: cusparseConstSpVecDescr_t,
                                           base: &mut cusparseIndexBase_t) -> cusparseStatus_t {
    out(base, d(desc)?.base)
}

pub(crate) unsafe fn csc_get(desc: cusparseSpMatDescr_t, rows: *mut i64, cols: *mut i64, nnz: *mut i64,
                             offsets: *mut *mut c_void, rowind: *mut *mut c_void, vals: *mut *mut c_void,
                             offsets_type: &mut cusparseIndexType_t, rowind_type: &mut cusparseIndexType_t,
                             base: &mut cusparseIndexBase_t, vt: &mut cudaDataType) -> cusparseStatus_t {
    let m = d(desc)?;
    if m.format != Format::Csc {
        return Err(cusparseError_t::INVALID_VALUE);
    }
    out(rows, m.rows)?;
    out(cols, m.cols)?;
    out(nnz, m.nnz)?;
    out(offsets, m.p0 as *mut c_void)?;
    out(rowind, m.p1 as *mut c_void)?;
    out(vals, m.vals as *mut c_void)?;
    out(offsets_type, m.p0_type)?;
    out(rowind_type, m.p1_type)?;
    out(base, m.base)?;
    out(vt, m.vtype)
}

pub(crate) unsafe fn const_csr_get(desc: cusparseConstSpMatDescr_t, rows: *mut i64, cols: *mut i64, nnz: *mut i64,
                                   offsets: *mut *const c_void, colind: *mut *const c_void, vals: *mut *const c_void,
                                   offsets_type: &mut cusparseIndexType_t, colind_type: &mut cusparseIndexType_t,
                                   base: &mut cusparseIndexBase_t, vt: &mut cudaDataType) -> cusparseStatus_t {
    csr_get(desc.cast_mut(), rows, cols, nnz, offsets.cast(), colind.cast(), vals.cast(), offsets_type,
            colind_type, base, vt)
}

pub(crate) unsafe fn const_csc_get(desc: cusparseConstSpMatDescr_t, rows: *mut i64, cols: *mut i64, nnz: *mut i64,
                                   offsets: *mut *const c_void, rowind: *mut *const c_void, vals: *mut *const c_void,
                                   offsets_type: &mut cusparseIndexType_t, rowind_type: &mut cusparseIndexType_t,
                                   base: &mut cusparseIndexBase_t, vt: &mut cudaDataType) -> cusparseStatus_t {
    csc_get(desc.cast_mut(), rows, cols, nnz, offsets.cast(), rowind.cast(), vals.cast(), offsets_type,
            rowind_type, base, vt)
}

pub(crate) unsafe fn const_coo_get(desc: cusparseConstSpMatDescr_t, rows: *mut i64, cols: *mut i64, nnz: *mut i64,
                                   rowind: *mut *const c_void, colind: *mut *const c_void, vals: *mut *const c_void,
                                   it: &mut cusparseIndexType_t, base: &mut cusparseIndexBase_t,
                                   vt: &mut cudaDataType) -> cusparseStatus_t {
    coo_get(desc.cast_mut(), rows, cols, nnz, rowind.cast(), colind.cast(), vals.cast(), it, base, vt)
}

pub(crate) unsafe fn const_sp_mat_get_values(desc: cusparseConstSpMatDescr_t, v: *mut *const c_void)
    -> cusparseStatus_t {
    sp_mat_get_values(desc.cast_mut(), v.cast())
}

pub(crate) unsafe fn const_dn_vec_get(desc: cusparseConstDnVecDescr_t, size: *mut i64, vals: *mut *const c_void,
                                      vt: &mut cudaDataType) -> cusparseStatus_t {
    dn_vec_get(desc.cast_mut(), size, vals.cast(), vt)
}

pub(crate) unsafe fn const_dn_vec_get_values(desc: cusparseConstDnVecDescr_t, v: *mut *const c_void)
    -> cusparseStatus_t {
    dn_vec_get_values(desc.cast_mut(), v.cast())
}

pub(crate) unsafe fn const_dn_mat_get(desc: cusparseConstDnMatDescr_t, rows: *mut i64, cols: *mut i64, ld: *mut i64,
                                      vals: *mut *const c_void, vt: &mut cudaDataType,
                                      order: &mut cusparseOrder_t) -> cusparseStatus_t {
    dn_mat_get(desc.cast_mut(), rows, cols, ld, vals.cast(), vt, order)
}

pub(crate) unsafe fn const_dn_mat_get_values(desc: cusparseConstDnMatDescr_t, v: *mut *const c_void)
    -> cusparseStatus_t {
    dn_mat_get_values(desc.cast_mut(), v.cast())
}

pub(crate) unsafe fn const_sp_vec_get(desc: cusparseConstSpVecDescr_t, size: *mut i64, nnz: *mut i64,
                                      ind: *mut *const c_void, vals: *mut *const c_void, it: &mut cusparseIndexType_t,
                                      base: &mut cusparseIndexBase_t, vt: &mut cudaDataType) -> cusparseStatus_t {
    sp_vec_get(desc.cast_mut(), size, nnz, ind.cast(), vals.cast(), it, base, vt)
}

pub(crate) unsafe fn const_sp_vec_get_values(desc: cusparseConstSpVecDescr_t, v: *mut *const c_void)
    -> cusparseStatus_t {
    sp_vec_get_values(desc.cast_mut(), v.cast())
}

// strided batches: one matrix (the operations take no batches)
pub(crate) unsafe fn dn_mat_set_strided_batch(desc: cusparseDnMatDescr_t, count: c_int,
                                              _stride: i64) -> cusparseStatus_t {
    d(desc)?;
    if count == 1 { Ok(()) } else { Err(cusparseError_t::NOT_SUPPORTED) }
}

pub(crate) unsafe fn dn_mat_get_strided_batch(desc: cusparseConstDnMatDescr_t, count: *mut c_int,
                                              stride: *mut i64) -> cusparseStatus_t {
    d(desc)?;
    out(count, 1)?;
    out(stride, 0)
}

pub(crate) unsafe fn coo_set_strided_batch(desc: cusparseSpMatDescr_t, count: c_int, _stride: i64) -> cusparseStatus_t {
    d(desc)?;
    if count == 1 { Ok(()) } else { Err(cusparseError_t::NOT_SUPPORTED) }
}

pub(crate) unsafe fn csr_set_strided_batch(desc: cusparseSpMatDescr_t, count: c_int, _off: i64,
                                           _cv: i64) -> cusparseStatus_t {
    d(desc)?;
    if count == 1 { Ok(()) } else { Err(cusparseError_t::NOT_SUPPORTED) }
}

pub(crate) unsafe fn sp_mat_get_strided_batch(desc: cusparseConstSpMatDescr_t, count: *mut c_int) -> cusparseStatus_t {
    d(desc)?;
    out(count, 1)
}

pub(crate) unsafe fn create_identity_permutation(h: cusparseHandle_t, n: c_int, p: *mut c_int) -> cusparseStatus_t {
    handle(h)?;
    if n < 0 {
        return Err(cusparseError_t::INVALID_VALUE);
    }
    wi(p as u64, &(0..n).collect::<Vec<_>>())
}

pub(crate) unsafe fn xcsrsort_buffer_size_ext(h: cusparseHandle_t, _m: c_int, _n: c_int, _nnz: c_int, _rp: *const c_int,
                                              _ci: *const c_int, size: *mut usize) -> cusparseStatus_t {
    buf_size(h, size)
}

pub(crate) unsafe fn xcsrsort(h: cusparseHandle_t, m: c_int, _n: c_int, nnz: c_int, descr: cusparseMatDescr_t,
                              rp: *const c_int, ci: *mut c_int, p: *mut c_int, _buf: *mut c_void) -> cusparseStatus_t {
    handle(h)?;
    seg_sort(m, nnz, descr, rp as u64, ci as u64, p as u64)
}

pub(crate) unsafe fn xcscsort_buffer_size_ext(h: cusparseHandle_t, _m: c_int, _n: c_int, _nnz: c_int, _cp: *const c_int,
                                              _ri: *const c_int, size: *mut usize) -> cusparseStatus_t {
    buf_size(h, size)
}

pub(crate) unsafe fn xcscsort(h: cusparseHandle_t, _m: c_int, n: c_int, nnz: c_int, descr: cusparseMatDescr_t,
                              cp: *const c_int, ri_: *mut c_int, p: *mut c_int, _buf: *mut c_void) -> cusparseStatus_t {
    handle(h)?;
    seg_sort(n, nnz, descr, cp as u64, ri_ as u64, p as u64)
}

pub(crate) unsafe fn xcoosort_buffer_size_ext(h: cusparseHandle_t, _m: c_int, _n: c_int, _nnz: c_int, _r: *const c_int,
                                              _c: *const c_int, size: *mut usize) -> cusparseStatus_t {
    buf_size(h, size)
}

pub(crate) unsafe fn xcoosort_by_row(h: cusparseHandle_t, _m: c_int, _n: c_int, nnz: c_int, r: *mut c_int,
                                     c: *mut c_int, p: *mut c_int, _buf: *mut c_void) -> cusparseStatus_t {
    handle(h)?;
    coo_sort(nnz, r as u64, c as u64, p as u64, true)
}

pub(crate) unsafe fn xcoosort_by_column(h: cusparseHandle_t, _m: c_int, _n: c_int, nnz: c_int, r: *mut c_int,
                                        c: *mut c_int, p: *mut c_int, _buf: *mut c_void) -> cusparseStatus_t {
    handle(h)?;
    coo_sort(nnz, r as u64, c as u64, p as u64, false)
}

pub(crate) unsafe fn xcsrgeam2_nnz(h: cusparseHandle_t, m: c_int, _n: c_int, da: cusparseMatDescr_t, nza: c_int,
                                   rpa: *const c_int, cia: *const c_int, db: cusparseMatDescr_t, nzb: c_int,
                                   rpb: *const c_int, cib: *const c_int, dc: cusparseMatDescr_t, rpc: *mut c_int,
                                   total: *mut c_int, _work: *mut c_void) -> cusparseStatus_t {
    let g = Geam { m, a: (da, nza, 0, rpa as u64, cia as u64), b: (db, nzb, 0, rpb as u64, cib as u64), c: dc,
                   _p: std::marker::PhantomData };
    geam_nnz(h, &g, rpc as u64, total)
}

pub(crate) unsafe fn create_csrilu02_info(p: &mut csrilu02Info_t) -> cusparseStatus_t {
    info_create(p)
}

pub(crate) unsafe fn destroy_csrilu02_info(p: csrilu02Info_t) -> cusparseStatus_t {
    info_destroy(p)
}

pub(crate) unsafe fn create_csric02_info(p: &mut csric02Info_t) -> cusparseStatus_t {
    info_create(p)
}

pub(crate) unsafe fn destroy_csric02_info(p: csric02Info_t) -> cusparseStatus_t {
    info_destroy(p)
}

pub(crate) unsafe fn xcsrilu02_zero_pivot(h: cusparseHandle_t, info: csrilu02Info_t,
                                          pos: *mut c_int) -> cusparseStatus_t {
    zero_pivot(h, info, pos)
}

pub(crate) unsafe fn xcsric02_zero_pivot(h: cusparseHandle_t, info: csric02Info_t, pos: *mut c_int)
    -> cusparseStatus_t {
    zero_pivot(h, info, pos)
}

// gemvi's buffer size (no value-typed arguments)

pub(crate) unsafe fn sgemvi_buffer_size(h: cusparseHandle_t, _t: cusparseOperation_t, _m: c_int, _n: c_int, _nnz: c_int,
                                        size: *mut c_int) -> cusparseStatus_t {
    buf_size_i(h, size)
}

pub(crate) unsafe fn dgemvi_buffer_size(h: cusparseHandle_t, _t: cusparseOperation_t, _m: c_int, _n: c_int, _nnz: c_int,
                                        size: *mut c_int) -> cusparseStatus_t {
    buf_size_i(h, size)
}

pub(crate) unsafe fn cgemvi_buffer_size(h: cusparseHandle_t, _t: cusparseOperation_t, _m: c_int, _n: c_int, _nnz: c_int,
                                        size: *mut c_int) -> cusparseStatus_t {
    buf_size_i(h, size)
}

pub(crate) unsafe fn zgemvi_buffer_size(h: cusparseHandle_t, _t: cusparseOperation_t, _m: c_int, _n: c_int, _nnz: c_int,
                                        size: *mut c_int) -> cusparseStatus_t {
    buf_size_i(h, size)
}

sdcz_l! {
    snnz dnnz cnnz znnz
        (h: cusparseHandle_t, dir: cusparseDirection_t, m: c_int, n: c_int, descr: cusparseMatDescr_t, a: *const T,
         lda: c_int, per: *mut c_int, total: *mut c_int)
        => nnz_dense(h, V, dir, m, n, descr, a as u64, lda, per as u64, total);
    sgemvi dgemvi cgemvi zgemvi
        (h: cusparseHandle_t, trans: cusparseOperation_t, m: c_int, n: c_int, alpha: *const T, a: *const T, lda: c_int,
         nnz: c_int, xv: *const T, xi: *const c_int, beta: *const T, y: *mut T, base: cusparseIndexBase_t,
         _buf: *mut c_void)
        => gemvi(h, V, trans, m, n, alpha.cast(), a as u64, lda, nnz, xv as u64, xi as u64, beta.cast(), y as u64,
                 base);
    scsrgeam2_buffer_size_ext dcsrgeam2_buffer_size_ext ccsrgeam2_buffer_size_ext zcsrgeam2_buffer_size_ext
        (h: cusparseHandle_t, _m: c_int, _n: c_int, _al: *const T, _da: cusparseMatDescr_t, _nza: c_int, _va: *const T,
         _rpa: *const c_int, _cia: *const c_int, _be: *const T, _db: cusparseMatDescr_t, _nzb: c_int, _vb: *const T,
         _rpb: *const c_int, _cib: *const c_int, _dc: cusparseMatDescr_t, _vc: *const T, _rpc: *const c_int,
         _cic: *const c_int, size: *mut usize) => buf_size(h, size);
    scsrgeam2 dcsrgeam2 ccsrgeam2 zcsrgeam2
        (h: cusparseHandle_t, m: c_int, _n: c_int, al: *const T, da: cusparseMatDescr_t, nza: c_int, va: *const T,
         rpa: *const c_int, cia: *const c_int, be: *const T, db: cusparseMatDescr_t, nzb: c_int, vb: *const T,
         rpb: *const c_int, cib: *const c_int, dc: cusparseMatDescr_t, vc: *mut T, rpc: *mut c_int, cic: *mut c_int,
         _buf: *mut c_void)
        => geam(h, V, &Geam { m, a: (da, nza, va as u64, rpa as u64, cia as u64),
                              b: (db, nzb, vb as u64, rpb as u64, cib as u64), c: dc,
                              _p: std::marker::PhantomData }, al.cast(), be.cast(), vc as u64, rpc as u64, cic as u64);
    scsrilu02_buffer_size dcsrilu02_buffer_size ccsrilu02_buffer_size zcsrilu02_buffer_size
        (h: cusparseHandle_t, _m: c_int, _nnz: c_int, _d: cusparseMatDescr_t, _v: *mut T, _rp: *const c_int,
         _ci: *const c_int, _info: csrilu02Info_t, size: *mut c_int) => buf_size_i(h, size);
    scsrilu02_buffer_size_ext dcsrilu02_buffer_size_ext ccsrilu02_buffer_size_ext zcsrilu02_buffer_size_ext
        (h: cusparseHandle_t, _m: c_int, _nnz: c_int, _d: cusparseMatDescr_t, _v: *mut T, _rp: *const c_int,
         _ci: *const c_int, _info: csrilu02Info_t, size: *mut usize) => buf_size(h, size);
    scsrilu02_analysis dcsrilu02_analysis ccsrilu02_analysis zcsrilu02_analysis
        (h: cusparseHandle_t, m: c_int, nnz: c_int, descr: cusparseMatDescr_t, _v: *const T, rp: *const c_int,
         ci: *const c_int, info: csrilu02Info_t, _policy: cusparseSolvePolicy_t, _buf: *mut c_void)
        => fact_analysis(h, m, nnz, descr, rp as u64, ci as u64, info);
    scsrilu02 dcsrilu02 ccsrilu02 zcsrilu02
        (h: cusparseHandle_t, m: c_int, nnz: c_int, descr: cusparseMatDescr_t, v: *mut T, rp: *const c_int,
         ci: *const c_int, info: csrilu02Info_t, _policy: cusparseSolvePolicy_t, _buf: *mut c_void)
        => ilu0(h, V, m, nnz, descr, v as u64, rp as u64, ci as u64, info);
    scsrilu02_numeric_boost dcsrilu02_numeric_boost ccsrilu02_numeric_boost zcsrilu02_numeric_boost
        (h: cusparseHandle_t, info: csrilu02Info_t, enable: c_int, tol: *mut f64, val: *mut T)
        => boost(h, V, info, enable, tol, val.cast());
    scsric02_buffer_size dcsric02_buffer_size ccsric02_buffer_size zcsric02_buffer_size
        (h: cusparseHandle_t, _m: c_int, _nnz: c_int, _d: cusparseMatDescr_t, _v: *mut T, _rp: *const c_int,
         _ci: *const c_int, _info: csric02Info_t, size: *mut c_int) => buf_size_i(h, size);
    scsric02_buffer_size_ext dcsric02_buffer_size_ext ccsric02_buffer_size_ext zcsric02_buffer_size_ext
        (h: cusparseHandle_t, _m: c_int, _nnz: c_int, _d: cusparseMatDescr_t, _v: *mut T, _rp: *const c_int,
         _ci: *const c_int, _info: csric02Info_t, size: *mut usize) => buf_size(h, size);
    scsric02_analysis dcsric02_analysis ccsric02_analysis zcsric02_analysis
        (h: cusparseHandle_t, m: c_int, nnz: c_int, descr: cusparseMatDescr_t, _v: *const T, rp: *const c_int,
         ci: *const c_int, info: csric02Info_t, _policy: cusparseSolvePolicy_t, _buf: *mut c_void)
        => fact_analysis(h, m, nnz, descr, rp as u64, ci as u64, info);
    scsric02 dcsric02 ccsric02 zcsric02
        (h: cusparseHandle_t, m: c_int, nnz: c_int, descr: cusparseMatDescr_t, v: *mut T, rp: *const c_int,
         ci: *const c_int, info: csric02Info_t, _policy: cusparseSolvePolicy_t, _buf: *mut c_void)
        => ic0(h, V, m, nnz, descr, v as u64, rp as u64, ci as u64, info);
}

pub(crate) unsafe fn snnz_compress(h: cusparseHandle_t, m: c_int, descr: cusparseMatDescr_t, v: *const f32,
                                   rp: *const c_int, per: *mut c_int, nnz_c: *mut c_int, tol: f32) -> cusparseStatus_t {
    nnz_compress(h, VT::S, m, descr, v as u64, rp as u64, per as u64, nnz_c, tol as f64)
}

pub(crate) unsafe fn dnnz_compress(h: cusparseHandle_t, m: c_int, descr: cusparseMatDescr_t, v: *const f64,
                                   rp: *const c_int, per: *mut c_int, nnz_c: *mut c_int, tol: f64) -> cusparseStatus_t {
    nnz_compress(h, VT::D, m, descr, v as u64, rp as u64, per as u64, nnz_c, tol)
}

pub(crate) unsafe fn cnnz_compress(h: cusparseHandle_t, m: c_int, descr: cusparseMatDescr_t, v: *const cuComplex,
                                   rp: *const c_int, per: *mut c_int, nnz_c: *mut c_int,
                                   tol: cuComplex) -> cusparseStatus_t {
    nnz_compress(h, VT::C, m, descr, v as u64, rp as u64, per as u64, nnz_c, tol.x as f64)
}

pub(crate) unsafe fn znnz_compress(h: cusparseHandle_t, m: c_int, descr: cusparseMatDescr_t, v: *const cuDoubleComplex,
                                   rp: *const c_int, per: *mut c_int, nnz_c: *mut c_int,
                                   tol: cuDoubleComplex) -> cusparseStatus_t {
    nnz_compress(h, VT::Z, m, descr, v as u64, rp as u64, per as u64, nnz_c, tol.x)
}

pub(crate) unsafe fn scsr2csr_compress(h: cusparseHandle_t, m: c_int, n: c_int, descr: cusparseMatDescr_t,
                                       v: *const f32, ci: *const c_int, rp: *const c_int, nnz: c_int, per: *const c_int,
                                       vc: *mut f32, cic: *mut c_int, rpc: *mut c_int, tol: f32) -> cusparseStatus_t {
    csr_compress(h, VT::S, m, n, descr, v as u64, ci as u64, rp as u64, nnz, per as u64, vc as u64, cic as u64,
                 rpc as u64, tol as f64)
}

pub(crate) unsafe fn dcsr2csr_compress(h: cusparseHandle_t, m: c_int, n: c_int, descr: cusparseMatDescr_t,
                                       v: *const f64, ci: *const c_int, rp: *const c_int, nnz: c_int, per: *const c_int,
                                       vc: *mut f64, cic: *mut c_int, rpc: *mut c_int, tol: f64) -> cusparseStatus_t {
    csr_compress(h, VT::D, m, n, descr, v as u64, ci as u64, rp as u64, nnz, per as u64, vc as u64, cic as u64,
                 rpc as u64, tol)
}

pub(crate) unsafe fn ccsr2csr_compress(h: cusparseHandle_t, m: c_int, n: c_int, descr: cusparseMatDescr_t,
                                       v: *const cuComplex, ci: *const c_int, rp: *const c_int, nnz: c_int,
                                       per: *const c_int, vc: *mut cuComplex, cic: *mut c_int, rpc: *mut c_int,
                                       tol: cuComplex) -> cusparseStatus_t {
    csr_compress(h, VT::C, m, n, descr, v as u64, ci as u64, rp as u64, nnz, per as u64, vc as u64, cic as u64,
                 rpc as u64, tol.x as f64)
}

pub(crate) unsafe fn zcsr2csr_compress(h: cusparseHandle_t, m: c_int, n: c_int, descr: cusparseMatDescr_t,
                                       v: *const cuDoubleComplex, ci: *const c_int, rp: *const c_int, nnz: c_int,
                                       per: *const c_int, vc: *mut cuDoubleComplex, cic: *mut c_int, rpc: *mut c_int,
                                       tol: cuDoubleComplex) -> cusparseStatus_t {
    csr_compress(h, VT::Z, m, n, descr, v as u64, ci as u64, rp as u64, nnz, per as u64, vc as u64, cic as u64,
                 rpc as u64, tol.x)
}

mod bsr;
mod more;
mod spgeam;
pub(crate) use {bsr::*, more::*};
