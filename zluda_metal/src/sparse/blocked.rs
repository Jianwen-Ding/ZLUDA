//! The generic API's blocked sparse formats: BSR (cusparseCreateBsr), Blocked-ELL (cusparseCreateBlockedEll) and
//! Sliced ELLPACK (cusparseCreateSlicedEll). SpMV, SpMM (real and complex), SparseToDense and SpGEAM (as A
//! or B) take them; the other routines answer NOT_SUPPORTED (sparse.rs's `view`).
//!
//! A blocked matrix is expanded on the host into its elements' (row, column) and their places in the values array
//! (stored zeros of a block included, padding left out), and becomes a CSR view of op(A) like a COO matrix's: the
//! permutation reaches into the user's values, so a descriptor whose values change between calls stays right. The
//! layouts (cuSPARSE's documentation):
//! * BSR: block row offsets (brows + 1) and block column indices (bnnz) as in CSR, each block's rowBlockSize x
//!   colBlockSize values contiguous, in the descriptor's order (ROW: row-major) within the block.
//! * Blocked-ELL: (rows / ellBlockSize) x (ellCols / ellBlockSize) block column indices, row-major, -1 (any value
//!   below the base) a padding block; the values a rows x ellCols row-major array.
//! * Sliced ELLPACK: ceil(rows / sliceSize) + 1 slice offsets into the values (with the index base, as CSR's
//!   offsets), each slice's columns stored one after another (column-major within the slice), a column index per
//!   value, -1 (below the base) padding.

use super::*;

/// The element-level entries of a blocked matrix in row order: (row, column) of A and each one's index into the
/// values array
struct Expanded {
    row: Vec<i32>,
    col: Vec<i32>,
    val: Vec<i32>,
    /// the values array's length in elements
    nvals: i64,
}

/// Walks the stored elements row by row (each format's rows can be walked in order, so op N needs no sort:
/// 4096^2 in 16 x 16 blocks, 5 %: about 15 ms of host work per SpMV)
unsafe fn expand(a: &SpMat) -> Result<Expanded, cusparseError_t> {
    if a.rows > i32::MAX as i64 || a.cols > i32::MAX as i64 {
        return Err(cusparseError_t::NOT_SUPPORTED);
    }
    let base = a.base.0 as i64;
    let (mut row, mut col, mut val) = (Vec::new(), Vec::new(), Vec::new());
    let mut push = |r: i64, c: i64, k: i64| -> R {
        if r < 0 || r >= a.rows || c < 0 || c >= a.cols {
            return Err(cusparseError_t::INVALID_VALUE);
        }
        row.push(r as i32);
        col.push(c as i32);
        val.push(k as i32);
        Ok(())
    };
    let nvals = match a.format {
        Format::Bsr => {
            let [rb, cb, order] = a.ext;
            let (brows, bnnz) = (a.rows / rb, a.nnz);
            let nvals = bnnz.checked_mul(rb * cb).ok_or(cusparseError_t::NOT_SUPPORTED)?;
            if nvals > i32::MAX as i64 {
                return Err(cusparseError_t::NOT_SUPPORTED);
            }
            let ptr = read_idx(a.p0, brows + 1, a.p0_type)?;
            let ind = read_idx(a.p1, bnnz, a.p1_type)?;
            let (rs, cs) = if order == ORDER_ROW.0 as i64 { (cb, 1) } else { (1, rb) };
            for i in 0..brows {
                let (s, e) = (ptr[i as usize] - base, ptr[i as usize + 1] - base);
                if s < 0 || e < s || e > bnnz {
                    return Err(cusparseError_t::INVALID_VALUE);
                }
                for r in 0..rb {
                    for k in s..e {
                        let bc = ind[k as usize] - base;
                        for c in 0..cb {
                            push(i * rb + r, bc * cb + c, k * rb * cb + r * rs + c * cs)?;
                        }
                    }
                }
            }
            nvals
        }
        Format::BlockedEll => {
            let [bs, ell_cols, _] = a.ext;
            let bcols = ell_cols / bs;
            let nvals = a.rows.checked_mul(ell_cols).ok_or(cusparseError_t::NOT_SUPPORTED)?;
            if nvals > i32::MAX as i64 {
                return Err(cusparseError_t::NOT_SUPPORTED);
            }
            let ind = read_idx(a.p1, a.rows / bs * bcols, a.p1_type)?;
            for row in 0..a.rows {
                let br = row / bs;
                for j in 0..bcols {
                    let bc = ind[(br * bcols + j) as usize] - base;
                    if bc < 0 {
                        continue;
                    }
                    for c in 0..bs {
                        push(row, bc * bs + c, row * ell_cols + j * bs + c)?;
                    }
                }
            }
            nvals
        }
        Format::SlicedEll => {
            let [ss, nvals, _] = a.ext;
            if nvals > i32::MAX as i64 {
                return Err(cusparseError_t::NOT_SUPPORTED);
            }
            let slices = (a.rows + ss - 1) / ss;
            let off = read_idx(a.p0, slices + 1, a.p0_type)?;
            let ind = read_idx(a.p1, nvals, a.p1_type)?;
            for s in 0..slices {
                let (b, e) = (off[s as usize] - base, off[s as usize + 1] - base);
                if b < 0 || e < b || e > nvals || (e - b) % ss != 0 {
                    return Err(cusparseError_t::INVALID_VALUE);
                }
                for r in 0..ss {
                    for k in 0..(e - b) / ss {
                        let q = b + k * ss + r;
                        let c = ind[q as usize] - base;
                        if c >= 0 {
                            push(s * ss + r, c, q)?;
                        }
                    }
                }
            }
            nvals
        }
        _ => return Err(cusparseError_t::INTERNAL_ERROR),
    };
    Ok(Expanded { row, col, val, nvals })
}

/// op(A)'s CSR view of a blocked matrix
pub(super) unsafe fn view(a: &SpMat, op: cusparseOperation_t) -> Result<View, cusparseError_t> {
    let x = expand(a)?;
    let n = x.row.len();
    if n > i32::MAX as usize {
        return Err(cusparseError_t::NOT_SUPPORTED);
    }
    let (rows, cols) = if op != OP_N { (a.cols, a.rows) } else { (a.rows, a.cols) };
    let (rowptr, colind, perm) = if op == OP_N {
        // already in row order
        let mut rowptr = vec![0i32; rows as usize + 1];
        for &r in &x.row {
            rowptr[r as usize + 1] += 1;
        }
        for k in 0..rows as usize {
            rowptr[k + 1] += rowptr[k];
        }
        (rowptr, x.col, x.val)
    } else {
        let it = x.row.iter().zip(x.col.iter()).map(|(&r, &c)| (c as i64, r as i64));
        let (rowptr, colind, mut perm) = csr_of(rows, it, n)?;
        for p in perm.iter_mut() {
            *p = x.val[*p as usize];
        }
        (rowptr, colind, perm)
    };
    let (rp, ci, pm) = (Tmp::from_i32(&rowptr)?, Tmp::from_i32(&colind)?, Tmp::from_i32(&perm)?);
    Ok(View { rows, cols, rowptr: rp.0, colind: ci.0, perm: pm.0, usep: true, base: 0, nnz: n as i64,
              nvals: x.nvals, _keep: vec![rp, ci, pm] })
}

/// SparseToDense of a blocked matrix: its elements written into the (zeroed) dense matrix at (row stride, column
/// stride), on the host (the device's memory is the host's; launches are synchronous)
pub(super) unsafe fn to_dense(a: &SpMat, values: u64, rs: i64, cs: i64) -> R {
    let e = match a.vtype {
        CUDA_R_32F => 4,
        CUDA_R_64F | CUDA_C_32F => 8,
        CUDA_C_64F => 16,
        _ => return Err(cusparseError_t::NOT_SUPPORTED),
    };
    let x = expand(a)?;
    let (sp, sn) = agx::host_pointer(a.vals).ok_or(cusparseError_t::INVALID_VALUE)?;
    let (dp, dn) = agx::host_pointer(values).ok_or(cusparseError_t::INVALID_VALUE)?;
    if (sn as i64) < x.nvals * e {
        return Err(cusparseError_t::INVALID_VALUE);
    }
    for ((&r, &c), &k) in x.row.iter().zip(x.col.iter()).zip(x.val.iter()) {
        let at = (r as i64 * rs + c as i64 * cs) * e;
        if at < 0 || at + e > dn as i64 {
            return Err(cusparseError_t::INVALID_VALUE);
        }
        std::ptr::copy_nonoverlapping(sp.add(k as usize * e as usize), dp.add(at as usize), e as usize);
    }
    Ok(())
}

unsafe fn out<T>(p: *mut T, v: T) -> R {
    if p.is_null() {
        return Err(cusparseError_t::INVALID_VALUE);
    }
    *p = v;
    Ok(())
}

fn bsr(brows: i64, bcols: i64, bnnz: i64, rb: i64, cb: i64, offsets: *const c_void, ind: *const c_void,
       vals: *const c_void, ot: cusparseIndexType_t, it: cusparseIndexType_t, base: cusparseIndexBase_t,
       vtype: cudaDataType, order: cusparseOrder_t) -> Result<SpMat, cusparseError_t> {
    if rb <= 0 || cb <= 0 || brows < 0 || bcols < 0 || order != ORDER_ROW && order != ORDER_COL {
        return Err(cusparseError_t::INVALID_VALUE);
    }
    let (rows, cols) = (brows.checked_mul(rb), bcols.checked_mul(cb));
    let (rows, cols) = (rows.ok_or(cusparseError_t::INVALID_VALUE)?, cols.ok_or(cusparseError_t::INVALID_VALUE)?);
    let mut m = sp_mat(Format::Bsr, rows, cols, bnnz, offsets, ind, vals, ot, it, base, vtype);
    m.ext = [rb, cb, order.0 as i64];
    Ok(m)
}

fn bell(rows: i64, cols: i64, bs: i64, ell_cols: i64, ind: *const c_void, vals: *const c_void, it: cusparseIndexType_t,
        base: cusparseIndexBase_t, vtype: cudaDataType) -> Result<SpMat, cusparseError_t> {
    if bs <= 0 || rows < 0 || ell_cols < 0 || rows % bs != 0 || ell_cols % bs != 0 {
        return Err(cusparseError_t::INVALID_VALUE);
    }
    let nnz = rows * ell_cols;
    let mut m = sp_mat(Format::BlockedEll, rows, cols, nnz, std::ptr::null(), ind, vals, it, it, base, vtype);
    m.ext = [bs, ell_cols, 0];
    Ok(m)
}

fn sell(rows: i64, cols: i64, nnz: i64, size: i64, ss: i64, offsets: *const c_void, ind: *const c_void,
        vals: *const c_void, ot: cusparseIndexType_t, it: cusparseIndexType_t, base: cusparseIndexBase_t,
        vtype: cudaDataType) -> Result<SpMat, cusparseError_t> {
    if ss <= 0 || size < 0 || nnz > size {
        return Err(cusparseError_t::INVALID_VALUE);
    }
    let mut m = sp_mat(Format::SlicedEll, rows, cols, nnz, offsets, ind, vals, ot, it, base, vtype);
    m.ext = [ss, size, 0];
    Ok(m)
}

unsafe fn bell_get(m: cusparseConstSpMatDescr_t, rows: *mut i64, cols: *mut i64, bs: *mut i64, ell_cols: *mut i64,
                   ind: *mut *mut c_void, vals: *mut *mut c_void, it: &mut cusparseIndexType_t,
                   base: &mut cusparseIndexBase_t, vt: &mut cudaDataType) -> R {
    let m = d(m)?;
    if m.format != Format::BlockedEll {
        return Err(cusparseError_t::INVALID_VALUE);
    }
    out(rows, m.rows)?;
    out(cols, m.cols)?;
    out(bs, m.ext[0])?;
    out(ell_cols, m.ext[1])?;
    out(ind, m.p1 as *mut c_void)?;
    out(vals, m.vals as *mut c_void)?;
    (*it, *base, *vt) = (m.p1_type, m.base, m.vtype);
    Ok(())
}

pub(crate) unsafe fn create_bsr(d: &mut cusparseSpMatDescr_t, brows: i64, bcols: i64, bnnz: i64, rb: i64, cb: i64,
                                offsets: *mut c_void, ind: *mut c_void, vals: *mut c_void, ot: cusparseIndexType_t,
                                it: cusparseIndexType_t, base: cusparseIndexBase_t, vtype: cudaDataType,
                                order: cusparseOrder_t) -> cusparseStatus_t {
    new_mat(d, bsr(brows, bcols, bnnz, rb, cb, offsets, ind, vals, ot, it, base, vtype, order)?)
}

pub(crate) unsafe fn create_const_bsr(d: &mut cusparseConstSpMatDescr_t, brows: i64, bcols: i64, bnnz: i64, rb: i64,
                                      cb: i64, offsets: *const c_void, ind: *const c_void, vals: *const c_void,
                                      ot: cusparseIndexType_t, it: cusparseIndexType_t, base: cusparseIndexBase_t,
                                      vtype: cudaDataType, order: cusparseOrder_t) -> cusparseStatus_t {
    new_const_mat(d, bsr(brows, bcols, bnnz, rb, cb, offsets, ind, vals, ot, it, base, vtype, order)?)
}

// one matrix only: a batch of more answers NOT_SUPPORTED
pub(crate) unsafe fn bsr_set_strided_batch(d: cusparseSpMatDescr_t, count: c_int, _offsets_stride: i64,
                                           _cols_stride: i64, _vals_stride: i64) -> cusparseStatus_t {
    let m = super::d(d)?;
    if m.format != Format::Bsr || count < 1 {
        return Err(cusparseError_t::INVALID_VALUE);
    }
    if count > 1 {
        return Err(fail("cuSPARSE: batches of BSR matrices are not supported", cusparseError_t::NOT_SUPPORTED));
    }
    Ok(())
}

pub(crate) unsafe fn create_blocked_ell(d: &mut cusparseSpMatDescr_t, rows: i64, cols: i64, bs: i64, ell_cols: i64,
                                        ind: *mut c_void, vals: *mut c_void, it: cusparseIndexType_t,
                                        base: cusparseIndexBase_t, vtype: cudaDataType) -> cusparseStatus_t {
    new_mat(d, bell(rows, cols, bs, ell_cols, ind, vals, it, base, vtype)?)
}

pub(crate) unsafe fn create_const_blocked_ell(d: &mut cusparseConstSpMatDescr_t, rows: i64, cols: i64, bs: i64,
                                              ell_cols: i64, ind: *const c_void, vals: *const c_void,
                                              it: cusparseIndexType_t, base: cusparseIndexBase_t,
                                              vtype: cudaDataType) -> cusparseStatus_t {
    new_const_mat(d, bell(rows, cols, bs, ell_cols, ind, vals, it, base, vtype)?)
}

pub(crate) unsafe fn blocked_ell_get(d: cusparseSpMatDescr_t, rows: *mut i64, cols: *mut i64, bs: *mut i64,
                                     ell_cols: *mut i64, ind: *mut *mut c_void, vals: *mut *mut c_void,
                                     it: &mut cusparseIndexType_t, base: &mut cusparseIndexBase_t,
                                     vt: &mut cudaDataType) -> cusparseStatus_t {
    bell_get(d, rows, cols, bs, ell_cols, ind, vals, it, base, vt)
}

pub(crate) unsafe fn const_blocked_ell_get(d: cusparseConstSpMatDescr_t, rows: *mut i64, cols: *mut i64, bs: *mut i64,
                                           ell_cols: *mut i64, ind: *mut *const c_void, vals: *mut *const c_void,
                                           it: &mut cusparseIndexType_t, base: &mut cusparseIndexBase_t,
                                           vt: &mut cudaDataType) -> cusparseStatus_t {
    bell_get(d, rows, cols, bs, ell_cols, ind.cast(), vals.cast(), it, base, vt)
}

pub(crate) unsafe fn create_sliced_ell(d: &mut cusparseSpMatDescr_t, rows: i64, cols: i64, nnz: i64, size: i64, ss: i64,
                                       offsets: *mut c_void, ind: *mut c_void, vals: *mut c_void,
                                       ot: cusparseIndexType_t, it: cusparseIndexType_t, base: cusparseIndexBase_t,
                                       vtype: cudaDataType) -> cusparseStatus_t {
    new_mat(d, sell(rows, cols, nnz, size, ss, offsets, ind, vals, ot, it, base, vtype)?)
}

pub(crate) unsafe fn create_const_sliced_ell(d: &mut cusparseConstSpMatDescr_t, rows: i64, cols: i64, nnz: i64,
                                             size: i64, ss: i64, offsets: *const c_void, ind: *const c_void,
                                             vals: *const c_void, ot: cusparseIndexType_t, it: cusparseIndexType_t,
                                             base: cusparseIndexBase_t, vtype: cudaDataType) -> cusparseStatus_t {
    new_const_mat(d, sell(rows, cols, nnz, size, ss, offsets, ind, vals, ot, it, base, vtype)?)
}
