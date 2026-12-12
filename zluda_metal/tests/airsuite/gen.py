#!/usr/bin/env python3
"""Generator of the instruction part of the AIR pipeline test suite (tests/airsuite/cases/gen/).

Every case is one PTX module with one kernel that runs one instruction variant (instruction, type, modifiers) on
a few hundred input vectors, one thread per vector: load the operands from global buffers, execute the
instruction, store the results. The PTX is written out directly by this script from the templates below (no
compiler of any kind is involved), and every expected value comes from refmodel.py, the PTX ISA's semantics in
Python. Vectors whose result the ISA leaves unspecified are left out.

The programs use PTX-formalization's harness format (.buffer / .launch / .expect, see tests/ptxconf/ptxconf.py) and
run with
    python3 tests/airsuite/run.py

    gen.py [--out DIR] [--check]       (--check: fail if the cases in DIR differ from what would be written)
"""
import argparse
import os
import random
import struct
import sys
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import refmodel as R  # noqa: E402

NAN = R.NAN
BLOCK = 128

# --------------------------------------------------------------------------------------------- input vectors


def int_specials(t):
    w = R.width(t)
    m = (1 << w) - 1
    v = {0, 1, 2, 3, 7, m, m - 1, 1 << (w - 1), (1 << (w - 1)) - 1, (1 << (w - 1)) + 1, int("55" * (w // 8), 16),
         int("AA" * (w // 8), 16), 1 << (w // 2), (1 << (w // 2)) - 1, 0x7F, 0x80, 0xFF, 100, m - 99}
    return sorted(x & m for x in v)


def int_vals(t, rng, n):
    w = R.width(t)
    out = []
    for _ in range(n):
        k = rng.random()
        if k < 0.5:
            out.append(rng.getrandbits(w))
        elif k < 0.75:
            out.append(rng.getrandbits(rng.randint(1, w)))
        else:
            out.append((-rng.getrandbits(rng.randint(1, w))) & ((1 << w) - 1))
    return out


def shift_amounts(w):
    return [0, 1, 2, 7, 8, w // 2, w - 2, w - 1, w, w + 1, w + 7, 2 * w, 255, 256, 0xFFFFFFFF, 0x80000000, 33, 31, 63,
            64, 65, 16, 17]


def fbits(x, t):
    return R.round_frac(Fraction(x), t)[0] if x != 0 else 0


def float_specials(t):
    eb, mb, bias = R.params(t)
    w = 1 + eb + mb
    s = 1 << (w - 1)
    one = fbits(1, t)
    inf = R.encode_inf(0, t)
    v = [0, 1, (1 << mb) - 1, 1 << mb, (1 << mb) + 1, one, one + 1, one - 1, fbits(Fraction(3, 2), t), fbits(2, t),
         fbits(3, t), fbits(Fraction(1, 2), t), fbits(10, t), fbits(Fraction(1, 3), t), inf - 1, inf,
         inf | (1 << (mb - 1)), inf | 1, fbits(Fraction(7, 2), t), fbits(Fraction(5, 2), t), fbits(-0, t),
         fbits(Fraction(2 ** (mb + 1) - 1, 2), t)]
    v += [x | s for x in v]
    return sorted(set(v))


def float_vals(t, rng, n, lo=None, hi=None):
    eb, mb, bias = R.params(t)
    w = 1 + eb + mb
    out = []
    for _ in range(n):
        k = rng.random()
        if lo is not None:
            x = rng.uniform(lo, hi)
            out.append(R.round_frac(Fraction(x), t)[0] if x else 0)
        elif k < 0.4:
            out.append(rng.getrandbits(w))
        elif k < 0.8:  # moderate magnitudes: exponent within +-20
            e = rng.randint(bias - 20, bias + 20)
            out.append((rng.getrandbits(1) << (w - 1)) | (e << mb) | rng.getrandbits(mb))
        else:  # few significant bits: exact results and ties
            x = Fraction(rng.randint(-4096, 4096), 1 << rng.randint(0, 12))
            out.append(fbits(x, t) if x else 0)
    return out


def pairs(xs, ys, rng, extra):
    return [(x, y) for x in xs for y in ys] + extra


# --------------------------------------------------------------------------------------------- PTX templates
# operand kinds: ptx type of the value; how it is held in a buffer and in a register
def buf_type(t):
    return {"pred": "u32", "u8": "u8", "s8": "u8", "b8": "u8", "f16x2": "b32", "bf16x2": "b32"}.get(t, t)


def reg_type(t):
    if t == "pred":
        return "pred"
    if t in ("u8", "s8", "b8"):
        return "b16"
    if t in ("f16", "bf16"):
        return "b16"
    if t in ("f16x2", "bf16x2"):
        return "b32"
    return t


def ld_type(t):
    return {"u8": "u8", "s8": "u8", "b8": "u8", "f16": "b16", "bf16": "b16", "f16x2": "b32", "bf16x2": "b32"}.get(t, t)


def size(t):
    return {"pred": 4, "u8": 1, "s8": 1, "b8": 1, "f16x2": 4, "bf16x2": 4}.get(t, R.width(t) // 8 if t in R.WIDTH else 4)


def out_store(t):
    """(buffer type, store type) of a result: 8-bit results are kept in 16-bit registers and stored whole (cvt
    extends them to the register as the ISA says), predicates are stored as 0 / 1"""
    if t == "pred":
        return "u32", "u32"
    if t in ("u8", "s8", "b8"):
        return "u16", "b16"
    if t in ("f16", "bf16"):
        return t, "b16"
    if t in ("f16x2", "bf16x2"):
        return "b32", "b32"
    return t, t


IN_NAMES = ["a", "b", "c", "e"]


def kernel(instr, ins, outs, version="8.0", target="sm_80", extra_regs=""):
    """ins / outs: lists of ptx types; instr: the instruction text with {d0} {d1} {a} {b} {c} {e}"""
    params = ["    .param .u64 p_%s" % o for o in ["d%d" % i for i in range(len(outs))] + IN_NAMES[:len(ins)]]
    params.append("    .param .u32 p_n")
    regs = ["    .reg .pred %guard;", "    .reg .u32 %i, %n, %tmp, %t0, %t1;", "    .reg .u64 %off, %ptr;"]
    body = []
    for k, t in enumerate(ins):
        nm = IN_NAMES[k]
        regs.append("    .reg .%s %%%s;" % (reg_type(t), nm))
        sz = size(t)
        body.append("    ld.param.u64 %%ptr, [p_%s];" % nm)
        body.append("    cvta.to.global.u64 %ptr, %ptr;")
        body.append("    mad.wide.u32 %%ptr, %%i, %d, %%ptr;" % sz)
        if t == "pred":
            body.append("    ld.global.u32 %tmp, [%ptr];")
            body.append("    setp.ne.u32 %%%s, %%tmp, 0;" % nm)
        else:
            body.append("    ld.global.%s %%%s, [%%ptr];" % (ld_type(t), nm))
    for k, t in enumerate(outs):
        regs.append("    .reg .%s %%d%d;" % (reg_type(t), k))
    body.append("    " + instr.format(d0="%d0", d1="%d1", a="%a", b="%b", c="%c", e="%e"))
    for k, t in enumerate(outs):
        bt, st = out_store(t)
        body.append("    ld.param.u64 %%ptr, [p_d%d];" % k)
        body.append("    cvta.to.global.u64 %ptr, %ptr;")
        body.append("    mad.wide.u32 %%ptr, %%i, %d, %%ptr;" % (R.width(bt) // 8))
        if t == "pred":
            body.append("    selp.u32 %%tmp, 1, 0, %%d%d;" % k)
            body.append("    st.global.u32 [%ptr], %tmp;")
        else:
            body.append("    st.global.%s [%%ptr], %%d%d;" % (st, k))
    return "\n".join([
        ".version %s" % version,
        ".target %s" % target,
        ".address_size 64",
        "",
        ".visible .entry t(",
        ",\n".join(params),
        ")",
        "{",
        "\n".join(regs) + extra_regs,
        "    mov.u32 %i, %tid.x;",
        "    mov.u32 %t0, %ctaid.x;",
        "    mov.u32 %t1, %ntid.x;",
        "    mad.lo.u32 %i, %t0, %t1, %i;",
        "    ld.param.u32 %n, [p_n];",
        "    setp.ge.u32 %guard, %i, %n;",
        "    @%guard bra DONE;",
        "\n".join(body),
        "DONE:",
        "    ret;",
        "}",
    ])


def lit(v, t):
    """a .buffer / .expect literal of the bits v at buffer type t"""
    if v is NAN:
        return "nan"
    return R.hexlit(v, t)


def chunked(vals, per=8):
    lines = []
    for i in range(0, len(vals), per):
        lines.append("    " + ", ".join(vals[i:i + per]))
    return "{\n" + ",\n".join(lines) + "\n}"


def expect_elems(t, v):
    """the .expect elements of one result: f16x2 / bf16x2 results are checked as two halves"""
    if t in ("f16x2", "bf16x2"):
        h = t[:-2]
        if v is NAN:
            raise ValueError("packed NaN")
        if isinstance(v, tuple):
            return [lit(x, h) for x in v]
        return [lit(v & 0xFFFF, h), lit(v >> 16, h)]
    if t in ("u8", "s8", "b8"):
        return [lit(v, "u16")]
    bt, _ = out_store(t)
    return [lit(v, bt)]


def program(name, desc, instr, ins, outs, vectors, ref, spec, tol=None, version="8.0", target="sm_80"):
    """vectors: list of input tuples; ref(*inputs) -> tuple of results (None: unspecified, drop the vector)"""
    kept, results = [], []
    for vec in vectors:
        r = ref(*vec)
        if not isinstance(r, tuple):
            r = (r,)
        if any(x is None for x in r):
            continue
        if any(x is NAN for x, t in zip(r, outs) if t in ("f16x2", "bf16x2")):
            continue
        if any(isinstance(x, tuple) and NAN in x for x in r):
            r = tuple(tuple(NAN if y is NAN else y for y in x) if isinstance(x, tuple) else x for x in r)
        kept.append(vec)
        results.append(r)
    n = len(kept)
    if n == 0:
        raise ValueError("%s: no vectors" % name)
    out = ["// %s" % desc, "// spec: PTX ISA, %s" % spec,
           "// generated by tests/airsuite/gen.py; expected values from tests/airsuite/refmodel.py", ""]
    out.append(kernel(instr, ins, outs, version, target))
    out.append("")
    for k, t in enumerate(ins):
        bt = buf_type(t)
        vals = [lit(vec[k] & R.mask(bt), bt) for vec in kept]
        out.append(".buffer %s .%s = %s;" % (IN_NAMES[k].upper(), bt, chunked(vals)))
    for k, t in enumerate(outs):
        bt, _ = out_store(t)
        out.append(".buffer D%d .%s [%d];" % (k, bt, n))
    grid = (n + BLOCK - 1) // BLOCK
    args = ["D%d" % k for k in range(len(outs))] + [IN_NAMES[k].upper() for k in range(len(ins))] + [str(n)]
    out.append(".launch t <<< %d, %d >>> (%s);" % (grid, BLOCK, ", ".join(args)))
    for k, t in enumerate(outs):
        elems = []
        for r in results:
            elems += expect_elems(t, r[k])
        et = t[:-2] if t in ("f16x2", "bf16x2") else ("u16" if t in ("u8", "s8", "b8") else out_store(t)[0])
        mods = ""
        if et in ("f16", "bf16", "f32", "f64"):
            if "nan" in elems:
                mods += " .anynan"
            if tol:
                mods += " .tol %s %s %s" % tol
        out.append(".expect D%d .%s%s = %s;" % (k, et, mods, chunked(elems)))
    return name, "\n".join(out) + "\n"


# --------------------------------------------------------------------------------------------- families
CASES = []


def case(family, *a, **kw):
    CASES.append((family,) + program(*a, **kw))


ITYPES = ["u16", "s16", "u32", "s32", "u64", "s64"]
SPEC_INT = "9.7.1 Integer Arithmetic Instructions"


def gen_int(rng):
    for t in ITYPES:
        sp = int_specials(t)
        two = lambda: pairs(sp, sp, rng, list(zip(int_vals(t, rng, 128), int_vals(t, rng, 128))))
        three = lambda: [(a, b, c) for (a, b), c in zip(two(), int_vals(t, rng, 4096))]
        for op, f in [("add", R.add), ("sub", R.sub), ("min", R.imin), ("max", R.imax)]:
            case("int", "%s_%s" % (op, t), "%s.%s" % (op, t), "%s.%s {d0}, {a}, {b};" % (op, t), [t, t], [t], two(),
                 lambda a, b, f=f, t=t: f(a, b, t), SPEC_INT + ", " + op)
        for op, f in [("mul.lo", R.mul_lo), ("mul.hi", R.mul_hi)]:
            case("int", "%s_%s" % (op.replace(".", "_"), t), "%s.%s" % (op, t), "%s.%s {d0}, {a}, {b};" % (op, t),
                 [t, t], [t], two(), lambda a, b, f=f, t=t: f(a, b, t), SPEC_INT + ", mul")
        for op, f in [("mad.lo", R.mad_lo), ("mad.hi", R.mad_hi)]:
            case("int", "%s_%s" % (op.replace(".", "_"), t), "%s.%s" % (op, t), "%s.%s {d0}, {a}, {b}, {c};" % (op, t),
                 [t, t, t], [t], three(), lambda a, b, c, f=f, t=t: f(a, b, c, t), SPEC_INT + ", mad")
        if R.width(t) < 64:
            wt = R.wide(t)
            case("int", "mul_wide_%s" % t, "mul.wide.%s" % t, "mul.wide.%s {d0}, {a}, {b};" % t, [t, t], [wt], two(),
                 lambda a, b, t=t: R.mul_wide(a, b, t), SPEC_INT + ", mul")
            vecs = [(a, b, c) for (a, b), c in zip(two(), int_vals(wt, rng, 4096))]
            case("int", "mad_wide_%s" % t, "mad.wide.%s" % t, "mad.wide.%s {d0}, {a}, {b}, {c};" % t, [t, t, wt], [wt],
                 vecs, lambda a, b, c, t=t: R.mad_wide(a, b, c, t), SPEC_INT + ", mad")
        case("int", "sad_%s" % t, "sad.%s" % t, "sad.%s {d0}, {a}, {b}, {c};" % t, [t, t, t], [t], three(),
             lambda a, b, c, t=t: R.sad(a, b, c, t), SPEC_INT + ", sad")
        for op, f in [("div", R.div), ("rem", R.rem)]:
            case("int", "%s_%s" % (op, t), "%s.%s (division by zero and machine-dependent signed cases omitted)" % (op, t),
                 "%s.%s {d0}, {a}, {b};" % (op, t), [t, t], [t], two(), lambda a, b, f=f, t=t: f(a, b, t),
                 SPEC_INT + ", " + op)
        if R.signed(t):
            for op, f in [("abs", R.iabs), ("neg", R.ineg)]:
                case("int", "%s_%s" % (op, t), "%s.%s" % (op, t), "%s.%s {d0}, {a};" % (op, t), [t], [t],
                     [(x,) for x in sp + int_vals(t, rng, 200)], lambda a, f=f, t=t: f(a, t), SPEC_INT + ", " + op)
    for t in ["u32", "s32"]:
        sp = int_specials(t) + [0xFFFFFF, 0x7FFFFF, 0x800000, 0x1000000, 0xFF800000]
        two = pairs(sp, sp, rng, list(zip(int_vals(t, rng, 128), int_vals(t, rng, 128))))
        for hi in (False, True):
            m = "hi" if hi else "lo"
            case("int", "mul24_%s_%s" % (m, t), "mul24.%s.%s" % (m, t), "mul24.%s.%s {d0}, {a}, {b};" % (m, t),
                 [t, t], [t], two, lambda a, b, t=t, hi=hi: R.mul24(a, b, t, hi), SPEC_INT + ", mul24")
            vecs = [(a, b, c) for (a, b), c in zip(two, int_vals(t, rng, 4096))]
            case("int", "mad24_%s_%s" % (m, t), "mad24.%s.%s" % (m, t), "mad24.%s.%s {d0}, {a}, {b}, {c};" % (m, t),
                 [t, t, t], [t], vecs, lambda a, b, c, t=t, hi=hi: R.wrap(R.mul24(a, b, t, hi) + c, t),
                 SPEC_INT + ", mad24")
    t = "s32"
    sp = int_specials(t)
    two = pairs(sp, sp, rng, list(zip(int_vals(t, rng, 128), int_vals(t, rng, 128))))
    case("int", "add_sat_s32", "add.sat.s32", "add.sat.s32 {d0}, {a}, {b};", [t, t], [t], two,
         lambda a, b: R.add_sat(a, b, "s32"), SPEC_INT + ", add")
    case("int", "sub_sat_s32", "sub.sat.s32", "sub.sat.s32 {d0}, {a}, {b};", [t, t], [t], two,
         lambda a, b: R.sub_sat(a, b, "s32"), SPEC_INT + ", sub")
    # extended precision: add.cc / addc chained through the carry flag
    t = "u32"
    sp = int_specials(t)
    two = pairs(sp, sp, rng, list(zip(int_vals(t, rng, 128), int_vals(t, rng, 128))))
    vecs = [(a, b, c) for (a, b), c in zip(two, int_vals(t, rng, 4096))]
    case("int", "addc_chain_u32", "add.cc.u32 then addc.u32 (carry out of a + b added to c)",
         "add.cc.u32 {d0}, {a}, {b}; addc.u32 {d1}, {c}, 0;", [t, t, t], [t, t], vecs,
         lambda a, b, c: ((a + b) & 0xFFFFFFFF, (c + ((a + b) >> 32)) & 0xFFFFFFFF),
         "9.7.2 Extended-Precision Integer Arithmetic Instructions, add.cc / addc")
    case("int", "subc_chain_u32", "sub.cc.u32 then subc.u32 (borrow out of a - b subtracted from c)",
         "sub.cc.u32 {d0}, {a}, {b}; subc.u32 {d1}, {c}, 0;", [t, t, t], [t, t], vecs,
         lambda a, b, c: ((a - b) & 0xFFFFFFFF, (c - (1 if b > a else 0)) & 0xFFFFFFFF),
         "9.7.2 Extended-Precision Integer Arithmetic Instructions, sub.cc / subc")
    case("int", "madc_chain_u32", "mad.lo.cc.u32 then madc.hi.u32 (a 64-bit product plus c)",
         "mad.lo.cc.u32 {d0}, {a}, {b}, {c}; madc.hi.u32 {d1}, {a}, {b}, 0;", [t, t, t], [t, t], vecs,
         lambda a, b, c: ((a * b + c) & 0xFFFFFFFF, (((a * b) >> 32) + (((a * b) & 0xFFFFFFFF) + c >> 32)) & 0xFFFFFFFF),
         "9.7.2 Extended-Precision Integer Arithmetic Instructions, mad.cc / madc")
    t = "u64"
    sp = int_specials(t)
    two = pairs(sp, sp, rng, list(zip(int_vals(t, rng, 128), int_vals(t, rng, 128))))
    vecs = [(a, b, c) for (a, b), c in zip(two, int_vals(t, rng, 4096))]
    case("int", "addc_chain_u64", "add.cc.u64 then addc.u64", "add.cc.u64 {d0}, {a}, {b}; addc.u64 {d1}, {c}, 0;",
         [t, t, t], [t, t], vecs, lambda a, b, c: ((a + b) & R.mask("u64"), (c + ((a + b) >> 64)) & R.mask("u64")),
         "9.7.2 Extended-Precision Integer Arithmetic Instructions, add.cc / addc", target="sm_80")


SPEC_BITS = "9.7.1 Integer Arithmetic Instructions"


def gen_bits(rng):
    for t in ["b32", "b64"]:
        sp = int_specials(t)
        one = [(x,) for x in sp + int_vals(t, rng, 300)]
        case("bits", "popc_%s" % t, "popc.%s" % t, "popc.%s {d0}, {a};" % t, [t], ["u32"], one,
             lambda a, t=t: R.popc(a, t), SPEC_BITS + ", popc")
        case("bits", "clz_%s" % t, "clz.%s" % t, "clz.%s {d0}, {a};" % t, [t], ["u32"], one,
             lambda a, t=t: R.clz(a, t), SPEC_BITS + ", clz")
        case("bits", "brev_%s" % t, "brev.%s" % t, "brev.%s {d0}, {a};" % t, [t], [t], one,
             lambda a, t=t: R.brev(a, t), SPEC_BITS + ", brev")
        case("bits", "not_%s" % t, "not.%s" % t, "not.%s {d0}, {a};" % t, [t], [t], one,
             lambda a, t=t: ~a & R.mask(t), "9.7.9 Logic and Shift Instructions, not")
        case("bits", "cnot_%s" % t, "cnot.%s" % t, "cnot.%s {d0}, {a};" % t, [t], [t], one,
             lambda a, t=t: 1 if a == 0 else 0, "9.7.9 Logic and Shift Instructions, cnot")
        two = pairs(sp, sp, rng, list(zip(int_vals(t, rng, 128), int_vals(t, rng, 128))))
        for op, f in [("and", lambda a, b: a & b), ("or", lambda a, b: a | b), ("xor", lambda a, b: a ^ b)]:
            case("bits", "%s_%s" % (op, t), "%s.%s" % (op, t), "%s.%s {d0}, {a}, {b};" % (op, t), [t, t], [t], two,
                 lambda a, b, f=f: f(a, b), "9.7.9 Logic and Shift Instructions, " + op)
    for t in ["b16"]:
        sp = int_specials(t)
        two = pairs(sp, sp, rng, [])
        for op, f in [("and", lambda a, b: a & b), ("or", lambda a, b: a | b), ("xor", lambda a, b: a ^ b)]:
            case("bits", "%s_%s" % (op, t), "%s.%s" % (op, t), "%s.%s {d0}, {a}, {b};" % (op, t), [t, t], [t], two,
                 lambda a, b, f=f: f(a, b), "9.7.9 Logic and Shift Instructions, " + op)
        case("bits", "not_%s" % t, "not.%s" % t, "not.%s {d0}, {a};" % t, [t], [t], [(x,) for x in sp],
             lambda a: ~a & 0xFFFF, "9.7.9 Logic and Shift Instructions, not")
    for t in ["u32", "s32", "u64", "s64"]:
        sp = int_specials(t)
        one = [(x,) for x in sp + int_vals(t, rng, 300)]
        for sa in (False, True):
            m = ".shiftamt" if sa else ""
            case("bits", "bfind%s_%s" % (m.replace(".", "_"), t), "bfind%s.%s" % (m, t),
                 "bfind%s.%s {d0}, {a};" % (m, t), [t], ["u32"], one, lambda a, t=t, sa=sa: R.bfind(a, t, sa),
                 SPEC_BITS + ", bfind")
        w = R.width(t)
        posl = [0, 1, 3, 7, 8, w // 2, w - 1, w, w + 1, 255, 256, 0x1FF]
        vecs = [(a, p, l) for a in sp[::3] for p in posl for l in posl] + \
               [(a, rng.randint(0, 300), rng.randint(0, 300)) for a in int_vals(t, rng, 300)]
        case("bits", "bfe_%s" % t, "bfe.%s" % t, "bfe.%s {d0}, {a}, {b}, {c};" % t, [t, "u32", "u32"], [t], vecs,
             lambda a, p, l, t=t: R.bfe(a, p, l, t), SPEC_BITS + ", bfe")
    for t in ["b32", "b64"]:
        sp = int_specials(t)
        w = R.width(t)
        posl = [0, 1, 4, 8, w // 2, w - 1, w, w + 1, 255, 256]
        vecs = [(a, b, p, l) for a in sp[::4] for b in sp[::5] for p in posl for l in posl[::2]] + \
               [(a, b, rng.randint(0, 300), rng.randint(0, 300)) for a, b in
                zip(int_vals(t, rng, 300), int_vals(t, rng, 300))]
        case("bits", "bfi_%s" % t, "bfi.%s" % t, "bfi.%s {d0}, {a}, {b}, {c}, {e};" % t, [t, t, "u32", "u32"], [t],
             vecs, lambda a, b, p, l, t=t: R.bfi(a, b, p, l, t), SPEC_BITS + ", bfi")
    # shifts
    for t in ["b16", "b32", "b64", "u16", "u32", "u64", "s16", "s32", "s64"]:
        w = R.width(t)
        sp = int_specials(t)
        vecs = [(a, s) for a in sp for s in shift_amounts(w)] + \
               [(a, rng.randint(0, w + 2)) for a in int_vals(t, rng, 200)]
        if t[0] == "b":
            case("bits", "shl_%s" % t, "shl.%s (shift amounts beyond the width included)" % t,
                 "shl.%s {d0}, {a}, {b};" % t, [t, "u32"], [t], vecs, lambda a, s, t=t: R.shl(a, s, t),
                 "9.7.9 Logic and Shift Instructions, shl")
        case("bits", "shr_%s" % t, "shr.%s (shift amounts beyond the width included)" % t,
             "shr.%s {d0}, {a}, {b};" % t, [t, "u32"], [t], vecs, lambda a, s, t=t: R.shr(a, s, t),
             "9.7.9 Logic and Shift Instructions, shr")
    t = "b32"
    sp = int_specials(t)
    sh = shift_amounts(32)
    for left in (True, False):
        for clamp in (True, False):
            nm = "shf_%s_%s" % ("l" if left else "r", "clamp" if clamp else "wrap")
            vecs = [(a, b, s) for a in sp[::2] for b in sp[::3] for s in sh] + \
                   [(a, b, rng.getrandbits(6)) for a, b in zip(int_vals(t, rng, 300), int_vals(t, rng, 300))]
            case("bits", nm, nm.replace("_", "."), "%s.b32 {d0}, {a}, {b}, {c};" % nm.replace("_", "."),
                 [t, t, "u32"], [t], vecs, lambda a, b, s, left=left, clamp=clamp: R.shf(a, b, s, left, clamp),
                 "9.7.9 Logic and Shift Instructions, shf")
    # prmt: all selectors of the default mode come from random c; the modes on every c[1:0]
    a_b = list(zip(int_vals(t, rng, 300), int_vals(t, rng, 300))) + [(0x33221100, 0x77665544), (0x80FF7F01, 0x00807FFE)]
    vecs = [(a, b, rng.getrandbits(16)) for a, b in a_b] + [(0x33221100, 0x77665544, c) for c in
                                                             [0x3210, 0x7654, 0x0123, 0x8888, 0xFFFF, 0xBA98, 0x4C0D]]
    case("bits", "prmt", "prmt.b32 (default mode, with sign replication)", "prmt.b32 {d0}, {a}, {b}, {c};",
         [t, t, "b32"], [t], vecs, lambda a, b, c: R.prmt(a, b, c), "9.7.10 Data Movement and Conversion, prmt")
    for mode in R.PRMT_MODES:
        vecs = [(a, b, c) for a, b in a_b for c in (0, 1, 2, 3, 0xFFFFFFFC | rng.getrandbits(2))]
        case("bits", "prmt_%s" % mode, "prmt.b32.%s" % mode, "prmt.b32.%s {d0}, {a}, {b}, {c};" % mode,
             [t, t, "b32"], [t], vecs, lambda a, b, c, mode=mode: R.prmt(a, b, c, mode),
             "9.7.10 Data Movement and Conversion, prmt")
    # lop3: every function of one input bit pattern per lut, all 256 luts over 8 kernels
    abc = [(0xF0F0F0F0, 0xCCCCCCCC, 0xAAAAAAAA)] + list(zip(int_vals(t, rng, 63), int_vals(t, rng, 63),
                                                             int_vals(t, rng, 63)))
    for lut in [0x00, 0xFF, 0x96, 0xE8, 0xCA, 0xF0, 0xCC, 0xAA, 0x80, 0xFE, 0x6A, 0x1E, 0x01, 0x7F, 0x3C, 0x5A,
                0xB4, 0x2D, 0xD2, 0x69, 0x0F, 0x33, 0x55, 0xC0]:
        case("bits", "lop3_%02x" % lut, "lop3.b32 immLut 0x%02x" % lut, "lop3.b32 {d0}, {a}, {b}, {c}, 0x%02x;" % lut,
             [t, t, t], [t], abc, lambda a, b, c, lut=lut: R.lop3(a, b, c, lut, "b32"),
             "9.7.9 Logic and Shift Instructions, lop3", target="sm_80")
    # dp4a / dp2a
    sp = int_specials("u32")
    for at in ("u32", "s32"):
        for bt in ("u32", "s32"):
            vecs = [(a, b, c) for a in sp[::2] for b in sp[::2] for c in (0, 1, 0x7FFFFFFF, 0xFFFFFF00)] + \
                   list(zip(int_vals(t, rng, 300), int_vals(t, rng, 300), int_vals(t, rng, 300)))
            dt = "s32" if "s32" in (at, bt) else "u32"
            case("bits", "dp4a_%s_%s" % (at, bt), "dp4a.%s.%s" % (at, bt), "dp4a.%s.%s {d0}, {a}, {b}, {c};" % (at, bt),
                 [at, bt, dt], [dt], vecs, lambda a, b, c, at=at, bt=bt: R.dp4a(a, b, c, at, bt), SPEC_INT + ", dp4a",
                 target="sm_61")
            for hi in (False, True):
                m = "hi" if hi else "lo"
                case("bits", "dp2a_%s_%s_%s" % (m, at, bt), "dp2a.%s.%s.%s" % (m, at, bt),
                     "dp2a.%s.%s.%s {d0}, {a}, {b}, {c};" % (m, at, bt), [at, bt, dt], [dt], vecs,
                     lambda a, b, c, at=at, bt=bt, hi=hi: R.dp2a(a, b, c, at, bt, hi), SPEC_INT + ", dp2a",
                     target="sm_61")
    vals = [0, 1, 2, 5, 16, 30, 31, 32, 33, 40, 63, 64, 255, 0x80000000, 0xFFFFFFFF]
    for clamp in (True, False):
        m = "clamp" if clamp else "wrap"
        case("bits", "bmsk_%s" % m, "bmsk.%s.b32" % m, "bmsk.%s.b32 {d0}, {a}, {b};" % m, ["b32", "u32"], ["b32"],
             [(a, b) for a in vals for b in vals], lambda a, b, clamp=clamp: R.bmsk(a, b, clamp), SPEC_INT + ", bmsk",
             version="7.6", target="sm_70")
        for st in ("s32", "u32"):
            vecs = [(a, b) for a in int_specials("u32") for b in vals] + \
                   [(a, rng.randint(0, 40)) for a in int_vals("u32", rng, 200)]
            case("bits", "szext_%s_%s" % (m, st), "szext.%s.%s" % (m, st), "szext.%s.%s {d0}, {a}, {b};" % (m, st),
                 [st, "u32"], [st], vecs, lambda a, b, clamp=clamp, st=st: R.szext(a, b, st == "s32", clamp),
                 SPEC_INT + ", szext", version="7.6", target="sm_70")


SPEC_CMP = "9.7.7 Comparison and Selection Instructions"


def gen_cmp(rng):
    for t in ["u16", "s16", "u32", "s32", "u64", "s64", "b32"]:
        sp = int_specials(t)
        two = pairs(sp, sp, rng, list(zip(int_vals(t, rng, 64), int_vals(t, rng, 64))))
        ops = ["eq", "ne"] if t[0] == "b" else ["eq", "ne", "lt", "le", "gt", "ge"] + \
            (["lo", "ls", "hi", "hs"] if t[0] == "u" else [])
        for op in ops:
            case("cmp", "setp_%s_%s" % (op, t), "setp.%s.%s" % (op, t), "setp.%s.%s {d0}, {a}, {b};" % (op, t),
                 [t, t], ["pred"], two, lambda a, b, op=op, t=t: R.icmp(op, a, b, t), SPEC_CMP + ", setp")
    t = "s32"
    sp = int_specials(t)
    two = pairs(sp, sp, rng, [])
    for bop, f in [("and", lambda x, y: x and y), ("or", lambda x, y: x or y), ("xor", lambda x, y: x != y)]:
        vecs = [(a, b, c) for (a, b) in two for c in (0, 1)]
        case("cmp", "setp_lt_%s_s32" % bop, "setp.lt.%s.s32 p|q, a, b, c" % bop,
             "setp.lt.%s.s32 {d0}|{d1}, {a}, {b}, {c};" % bop, [t, t, "pred"], ["pred", "pred"], vecs,
             lambda a, b, c, f=f: (f(R.icmp("lt", a, b, "s32"), bool(c)), f(not R.icmp("lt", a, b, "s32"), bool(c))),
             SPEC_CMP + ", setp")
        vecs = [(a, b, c) for (a, b) in two for c in (0, 1)]
        case("cmp", "setp_ge_%s_notc_s32" % bop, "setp.ge.%s.s32 p|q, a, b, !c" % bop,
             "setp.ge.%s.s32 {d0}|{d1}, {a}, {b}, !{c};" % bop, [t, t, "pred"], ["pred", "pred"], vecs,
             lambda a, b, c, f=f: (f(R.icmp("ge", a, b, "s32"), not c), f(not R.icmp("ge", a, b, "s32"), not c)),
             SPEC_CMP + ", setp")
    for op in ["eq", "lt", "ge", "hi"]:
        tt = "u32" if op == "hi" else "s32"
        case("cmp", "set_%s_u32_%s" % (op, tt), "set.%s.u32.%s" % (op, tt), "set.%s.u32.%s {d0}, {a}, {b};" % (op, tt),
             [tt, tt], ["u32"], two, lambda a, b, op=op, tt=tt: 0xFFFFFFFF if R.icmp(op, a, b, tt) else 0,
             SPEC_CMP + ", set")
        case("cmp", "set_%s_f32_%s" % (op, tt), "set.%s.f32.%s" % (op, tt), "set.%s.f32.%s {d0}, {a}, {b};" % (op, tt),
             [tt, tt], ["f32"], two, lambda a, b, op=op, tt=tt: 0x3F800000 if R.icmp(op, a, b, tt) else 0,
             SPEC_CMP + ", set")
    for t in ["b16", "u32", "s64", "f32", "f64", "b64"]:
        sp = (float_specials(t) if t[0] == "f" else int_specials(t))[:12]
        vecs = [(a, b, c) for a in sp for b in sp[::2] for c in (0, 1)]
        case("cmp", "selp_%s" % t, "selp.%s" % t, "selp.%s {d0}, {a}, {b}, {c};" % t, [t, t, "pred"], [t], vecs,
             lambda a, b, c: a if c else b, SPEC_CMP + ", selp")
    for dt in ["u32", "s32", "f32"]:
        cs = int_specials("s32")
        vecs = [(a, b, c) for a, b in zip(int_vals("u32", rng, 4), int_vals("u32", rng, 4)) for c in cs]
        case("cmp", "slct_%s_s32" % dt, "slct.%s.s32" % dt, "slct.%s.s32 {d0}, {a}, {b}, {c};" % dt,
             [dt, dt, "s32"], [dt], vecs, lambda a, b, c: a if R.val(c, "s32") >= 0 else b, SPEC_CMP + ", slct")
        fs = float_specials("f32")
        for ftz in (False, True):
            m = ".ftz" if ftz else ""
            case("cmp", "slct%s_%s_f32" % (m.replace(".", "_"), dt), "slct%s.%s.f32 (c = -0.0 selects a, NaN b)" % (m, dt),
                 "slct%s.%s.f32 {d0}, {a}, {b}, {c};" % (m, dt), [dt, dt, "f32"], [dt],
                 [(0x11111111, 0x22222222, c) for c in fs],
                 lambda a, b, c, ftz=ftz: b if R.decode(c, "f32", ftz).kind == "nan" else
                 (a if R.decode(c, "f32", ftz).kind == "zero" or not R.decode(c, "f32", ftz).sign else b),
                 SPEC_CMP + ", slct")


FOPS = ["eq", "ne", "lt", "le", "gt", "ge", "equ", "neu", "ltu", "leu", "gtu", "geu", "num", "nan"]
SPEC_F = "9.7.3 Floating-Point Instructions"
RNDS = ["rn", "rz", "rm", "rp"]


def fvecs(t, rng, n_rand=600):
    sp = float_specials(t)
    two = pairs(sp, sp, rng, list(zip(float_vals(t, rng, n_rand), float_vals(t, rng, n_rand))))
    # ties: 1 + half an ulp, an odd significand + half an ulp, and their negations
    eb, mb, bias = R.params(t)
    one = fbits(1, t)
    half_ulp = fbits(Fraction(1, 1 << (mb + 1)), t)
    two += [(one, half_ulp), (one + 1, half_ulp), (one | (1 << (eb + mb)), half_ulp | (1 << (eb + mb))),
            (one + 1, half_ulp | (1 << (eb + mb)))]
    return two


def gen_float(rng, t):
    tag = t
    sm = "sm_80"
    ftzs = (False, True) if t == "f32" else (False,)
    sp = float_specials(t)
    two = fvecs(t, rng)
    three = [(a, b, c) for (a, b), c in zip(two, float_vals(t, rng, 5000))] + \
            [(a, b, c) for a in sp[::3] for b in sp[::3] for c in sp[::3]]
    one = [(x,) for x in sp + float_vals(t, rng, 600)]
    for ftz in ftzs:
        fz = ".ftz" if ftz else ""
        for rnd in RNDS:
            for op, f in [("add", lambda a, b, m, z: R.fadd(a, b, t, m, z)),
                          ("sub", lambda a, b, m, z: R.fadd(a, b, t, m, z, negate_b=True)),
                          ("mul", lambda a, b, m, z: R.fmul(a, b, t, m, z))]:
                case(tag, "%s_%s%s_%s" % (op, rnd, fz.replace(".", "_"), t), "%s.%s%s.%s" % (op, rnd, fz, t),
                     "%s.%s%s.%s {d0}, {a}, {b};" % (op, rnd, fz, t), [t, t], [t], two,
                     lambda a, b, f=f, rnd=rnd, ftz=ftz: f(a, b, rnd, ftz), SPEC_F + ", " + op, target=sm)
            case(tag, "fma_%s%s_%s" % (rnd, fz.replace(".", "_"), t), "fma.%s%s.%s" % (rnd, fz, t),
                 "fma.%s%s.%s {d0}, {a}, {b}, {c};" % (rnd, fz, t), [t, t, t], [t], three,
                 lambda a, b, c, rnd=rnd, ftz=ftz: R.ffma(a, b, c, t, rnd, ftz), SPEC_F + ", fma", target=sm)
            case(tag, "div_%s%s_%s" % (rnd, fz.replace(".", "_"), t), "div.%s%s.%s" % (rnd, fz, t),
                 "div.%s%s.%s {d0}, {a}, {b};" % (rnd, fz, t), [t, t], [t], two,
                 lambda a, b, rnd=rnd, ftz=ftz: R.fdiv(a, b, t, rnd, ftz), SPEC_F + ", div", target=sm)
            case(tag, "rcp_%s%s_%s" % (rnd, fz.replace(".", "_"), t), "rcp.%s%s.%s" % (rnd, fz, t),
                 "rcp.%s%s.%s {d0}, {a};" % (rnd, fz, t), [t], [t], one,
                 lambda a, rnd=rnd, ftz=ftz: R.frcp(a, t, rnd, ftz), SPEC_F + ", rcp", target=sm)
            case(tag, "sqrt_%s%s_%s" % (rnd, fz.replace(".", "_"), t), "sqrt.%s%s.%s" % (rnd, fz, t),
                 "sqrt.%s%s.%s {d0}, {a};" % (rnd, fz, t), [t], [t], one,
                 lambda a, rnd=rnd, ftz=ftz: R.fsqrt(a, t, rnd, ftz), SPEC_F + ", sqrt", target=sm)
        case(tag, "mad_rn%s_%s" % (fz.replace(".", "_"), t), "mad.rn%s.%s (fused, as fma)" % (fz, t),
             "mad.rn%s.%s {d0}, {a}, {b}, {c};" % (fz, t), [t, t, t], [t], three,
             lambda a, b, c, ftz=ftz: R.ffma(a, b, c, t, "rn", ftz), SPEC_F + ", mad", target=sm)
        for op, f in [("abs", R.fabs), ("neg", R.fneg)]:
            case(tag, "%s%s_%s" % (op, fz.replace(".", "_"), t), "%s%s.%s" % (op, fz, t),
                 "%s%s.%s {d0}, {a};" % (op, fz, t), [t], [t], one, lambda a, f=f, ftz=ftz: f(a, t, ftz),
                 SPEC_F + ", " + op, target=sm)
        for op in ("min", "max"):
            nans = (False, True) if t == "f32" else (False,)
            for nm in nans:
                mm = fz + (".NaN" if nm else "")
                case(tag, "%s%s_%s" % (op, mm.replace(".", "_"), t), "%s%s.%s" % (op, mm, t),
                     "%s%s.%s {d0}, {a}, {b};" % (op, mm, t), [t, t], [t], two,
                     lambda a, b, op=op, ftz=ftz, nm=nm: R.fminmax(a, b, t, op == "max", ftz, nm), SPEC_F + ", " + op,
                     target=sm)
        for op in FOPS:
            case(tag, "setp_%s%s_%s" % (op, fz.replace(".", "_"), t), "setp.%s%s.%s" % (op, fz, t),
                 "setp.%s%s.%s {d0}, {a}, {b};" % (op, fz, t), [t, t], ["pred"], two,
                 lambda a, b, op=op, ftz=ftz: R.fcmp(op, a, b, t, ftz), SPEC_CMP + ", setp", target=sm)
    if t == "f32":
        # .sat: the rounded result clamped to [0.0, 1.0], NaN results +0.0 (-0.0 is left out: the ISA does not say
        # which zero it gives)
        def satf(r):
            if r is None or r is NAN:
                return 0 if r is NAN else None
            x = R.decode(r, t)
            if x.kind == "zero":
                return None if x.sign else r
            if x.sign:
                return 0
            if x.kind == "inf" or x.mag >= 1:
                return fbits(1, t)
            return r
        for ftz in (False, True):
            fz = ".ftz" if ftz else ""
            for rnd in ("rn", "rz", "rm"):
                for op, f in [("add", lambda a, b, m, z: R.fadd(a, b, t, m, z)),
                              ("sub", lambda a, b, m, z: R.fadd(a, b, t, m, z, negate_b=True)),
                              ("mul", lambda a, b, m, z: R.fmul(a, b, t, m, z))]:
                    case(tag, "%s_%s%s_sat_%s" % (op, rnd, fz.replace(".", "_"), t), "%s.%s%s.sat.%s" % (op, rnd, fz, t),
                         "%s.%s%s.sat.%s {d0}, {a}, {b};" % (op, rnd, fz, t), [t, t], [t], two,
                         lambda a, b, f=f, rnd=rnd, ftz=ftz: satf(f(a, b, rnd, ftz)), SPEC_F + ", " + op + " (.sat)",
                         target=sm)
                case(tag, "fma_%s%s_sat_%s" % (rnd, fz.replace(".", "_"), t), "fma.%s%s.sat.%s" % (rnd, fz, t),
                     "fma.%s%s.sat.%s {d0}, {a}, {b}, {c};" % (rnd, fz, t), [t, t, t], [t], three,
                     lambda a, b, c, rnd=rnd, ftz=ftz: satf(R.ffma(a, b, c, t, rnd, ftz)), SPEC_F + ", fma (.sat)",
                     target=sm)
    for op in ("finite", "infinite", "number", "notanumber", "normal", "subnormal"):
        case(tag, "testp_%s_%s" % (op, t), "testp.%s.%s (zeros are normal)" % (op, t),
             "testp.%s.%s {d0}, {a};" % (op, t), [t], ["pred"], one, lambda a, op=op: R.testp(op, a, t),
             SPEC_F + ", testp", target=sm)
    case(tag, "copysign_%s" % t, "copysign.%s (sign of a, magnitude of b)" % t, "copysign.%s {d0}, {a}, {b};" % t,
         [t, t], [t], two, lambda a, b: R.copysign(a, b, t), SPEC_F + ", copysign", target=sm)
    if t == "f32":
        # .approx instructions, checked within the ISA's stated maximum error
        pos = [(x,) for x in float_vals(t, rng, 500) if not x >> 31] + [(x,) for x in sp if not x >> 31]
        approx = [
            ("rcp_approx", "rcp.approx.f32", one, lambda a: R.frcp(a, t), (1, 0, 0)),
            ("rcp_approx_ftz", "rcp.approx.ftz.f32", one, lambda a: R.frcp(a, t, "rn", True), (1, 0, 0)),
            ("sqrt_approx", "sqrt.approx.f32", pos, lambda a: R.fsqrt(a, t), (0, 2 ** -23, 0)),
            ("sqrt_approx_ftz", "sqrt.approx.ftz.f32", pos, lambda a: R.fsqrt(a, t, "rn", True), (0, 2 ** -23, 0)),
            ("rsqrt_approx", "rsqrt.approx.f32", pos, lambda a: rsqrt_ref(a), (0, 2 ** -22.9, 0)),
            ("div_full", "div.full.f32", two, lambda a, b: R.fdiv(a, b, t), (2, 0, 0)),
            ("ex2_approx_ftz", "ex2.approx.ftz.f32",
             [(x,) for x in float_vals(t, rng, 600, -125.0, 127.9)] + [(fbits(k, t),) for k in range(-10, 11)],
             lambda a: transc(a, "ex2", True), (2, 0, 0)),
            ("lg2_approx_ftz", "lg2.approx.ftz.f32", [(x,) for x in float_vals(t, rng, 600) if not x >> 31 and
                                                      R.decode(x, t, True).kind == "fin"],
             lambda a: transc(a, "lg2", True), (0, 2 ** -22, 2 ** -22)),
            ("sin_approx", "sin.approx.f32 (|x| <= 2 pi)", [(x,) for x in float_vals(t, rng, 600, -6.28, 6.28)],
             lambda a: transc(a, "sin", False), (0, 0, 2 ** -20.5)),
            ("cos_approx", "cos.approx.f32 (|x| <= 2 pi)", [(x,) for x in float_vals(t, rng, 600, -6.28, 6.28)],
             lambda a: transc(a, "cos", False), (0, 0, 2 ** -20.4)),
            ("tanh_approx", "tanh.approx.f32", [(x,) for x in float_vals(t, rng, 600, -12.0, 12.0)],
             lambda a: transc(a, "tanh", False), (0, 2 ** -11, 0)),
        ]
        # more forms (their own generator, so the vectors above stay as they are): subnormal inputs and results
        # without .ftz, .ftz sin / cos, and sin / cos on [-100 pi, 100 pi] (absolute error 2^-14.7 there)
        r2 = random.Random(20261213)
        approx += [
            ("ex2_approx", "ex2.approx.f32",
             [(x,) for x in float_vals(t, r2, 600, -149.0, 127.9)] + [(fbits(k, t),) for k in range(-149, -120, 3)],
             lambda a: transc(a, "ex2", False), (2, 0, 0)),
            ("lg2_approx", "lg2.approx.f32", [(x,) for x in float_vals(t, r2, 600) if not x >> 31 and
                                              R.decode(x, t).kind == "fin"] +
             [(x,) for x in (1, 2, 0x7FFFFF, 0x400000, 0x12345)],
             lambda a: transc(a, "lg2", False), (0, 2 ** -22, 2 ** -22)),
            ("sin_approx_ftz", "sin.approx.ftz.f32 (|x| <= 2 pi)",
             [(x,) for x in float_vals(t, r2, 600, -6.28, 6.28)] + [(1,), (0x80000001,)],
             lambda a: transc(a, "sin", True), (0, 0, 2 ** -20.5)),
            ("cos_approx_ftz", "cos.approx.ftz.f32 (|x| <= 2 pi)",
             [(x,) for x in float_vals(t, r2, 600, -6.28, 6.28)] + [(1,), (0x80000001,)],
             lambda a: transc(a, "cos", True), (0, 0, 2 ** -20.4)),
            ("sin_approx_wide", "sin.approx.f32 (|x| <= 100 pi)", [(x,) for x in float_vals(t, r2, 600, -314.15, 314.15)],
             lambda a: transc(a, "sin", False), (0, 0, 2 ** -14.7)),
            ("cos_approx_wide", "cos.approx.f32 (|x| <= 100 pi)", [(x,) for x in float_vals(t, r2, 600, -314.15, 314.15)],
             lambda a: transc(a, "cos", False), (0, 0, 2 ** -14.7)),
        ]
        for nm, ins_, vecs, f, tol in approx:
            n_in = len(vecs[0])
            op = ins_.split(" ")[0]
            instr = "%s {d0}, {a}%s;" % (op, ", {b}" if n_in == 2 else "")
            case("approx", nm + "_f32", ins_ + " (within the ISA's maximum error)", instr, [t] * n_in, [t], vecs, f,
                 SPEC_F + ", " + op.split(".")[0], tol=tol, version="8.0", target="sm_80")


def rsqrt_ref(a):
    x = R.decode(a, "f32")
    if x.kind != "fin" or x.sign:
        return None
    import math
    return R.round_frac(Fraction(1 / math.sqrt(float(x.mag))), "f32")[0]


def transc(a, fn, ftz):
    import math
    x = R.decode(a, "f32", ftz)
    if x.kind == "nan" or x.kind == "inf":
        return None
    v = float(x.value())
    if fn == "ex2":
        r = 2.0 ** v
    elif fn == "lg2":
        if v <= 0:
            return None
        r = math.log2(v)
    elif fn == "sin":
        r = math.sin(v)
    elif fn == "cos":
        r = math.cos(v)
    else:
        r = math.tanh(v)
    if r == 0:
        return None
    bits = R.round_frac(Fraction(r), "f32", "rn", ftz)[0]
    if ftz and R.rounds_near_normal_boundary(Fraction(r), "f32"):
        return None
    return bits


def gen_half(rng):
    """f16, f16x2 and bf16 arithmetic (9.7.4 Half Precision Floating-Point Instructions)"""
    spec = "9.7.4 Half Precision Floating-Point Instructions"
    for t in ("f16", "bf16"):
        sp = float_specials(t)
        two = pairs(sp, sp, rng, list(zip(float_vals(t, rng, 400), float_vals(t, rng, 400))))
        three = [(a, b, c) for (a, b), c in zip(two, float_vals(t, rng, 5000))]
        sm = "sm_90" if t == "bf16" else "sm_80"
        ver = "7.8"
        ops = [("add", lambda a, b: R.fadd(a, b, t)), ("sub", lambda a, b: R.fadd(a, b, t, negate_b=True)),
               ("mul", lambda a, b: R.fmul(a, b, t))]
        for op, f in ops:
            case(t, "%s_rn_%s" % (op, t), "%s.rn.%s" % (op, t), "%s.rn.%s {d0}, {a}, {b};" % (op, t), [t, t], [t], two,
                 f, spec + ", " + op, version=ver, target=sm)
        case(t, "fma_rn_%s" % t, "fma.rn.%s" % t, "fma.rn.%s {d0}, {a}, {b}, {c};" % t, [t, t, t], [t], three,
             lambda a, b, c: R.ffma(a, b, c, t), spec + ", fma", version=ver, target="sm_80")
        for op in ("min", "max"):
            case(t, "%s_%s" % (op, t), "%s.%s" % (op, t), "%s.%s {d0}, {a}, {b};" % (op, t), [t, t], [t], two,
                 lambda a, b, op=op: R.fminmax(a, b, t, op == "max"), spec + ", " + op, version=ver, target="sm_80")
        for op, f in (("neg", R.fneg), ("abs", R.fabs)):
            case(t, "%s_%s" % (op, t), "%s.%s" % (op, t), "%s.%s {d0}, {a};" % (op, t), [t], [t],
                 [(x,) for x in sp + float_vals(t, rng, 200)], lambda a, f=f: f(a, t), spec + ", " + op, version=ver,
                 target="sm_80")
        for op in ("lt", "eq", "geu", "nan"):
            case(t, "setp_%s_%s" % (op, t), "setp.%s.%s" % (op, t), "setp.%s.%s {d0}, {a}, {b};" % (op, t), [t, t],
                 ["pred"], two, lambda a, b, op=op: R.fcmp(op, a, b, t), spec + ", setp", version=ver, target=sm)
    # packed: each half independently; NaN results leave the vector out (packed NaN payloads unspecified)
    t = "f16"
    sp = float_specials(t)
    halves = list(zip(sp, reversed(sp))) + list(zip(float_vals(t, rng, 300), float_vals(t, rng, 300)))
    packed = [h0 | (h1 << 16) for h0, h1 in halves]
    two = list(zip(packed, packed[7:] + packed[:7])) + list(zip(packed, packed[::-1]))
    three = [(a, b, c) for (a, b), c in zip(two, packed[3:] + packed[:3] + packed)]

    def lanes(f, *xs):
        r0 = f(*[x & 0xFFFF for x in xs])
        r1 = f(*[x >> 16 for x in xs])
        if r0 is NAN or r1 is NAN or r0 is None or r1 is None:
            return None
        return r0 | (r1 << 16)
    for op, f in [("add", lambda a, b: R.fadd(a, b, t)), ("sub", lambda a, b: R.fadd(a, b, t, negate_b=True)),
                  ("mul", lambda a, b: R.fmul(a, b, t))]:
        case("f16", "%s_rn_f16x2" % op, "%s.rn.f16x2" % op, "%s.rn.f16x2 {d0}, {a}, {b};" % op, ["f16x2", "f16x2"],
             ["f16x2"], two, lambda a, b, f=f: lanes(f, a, b), spec + ", " + op, version="7.8")
    case("f16", "fma_rn_f16x2", "fma.rn.f16x2", "fma.rn.f16x2 {d0}, {a}, {b}, {c};", ["f16x2"] * 3, ["f16x2"], three,
         lambda a, b, c: lanes(lambda x, y, z: R.ffma(x, y, z, t), a, b, c), spec + ", fma", version="7.8")
    for op in ("min", "max"):
        case("f16", "%s_f16x2" % op, "%s.f16x2" % op, "%s.f16x2 {d0}, {a}, {b};" % op, ["f16x2", "f16x2"], ["f16x2"],
             two, lambda a, b, op=op: lanes(lambda x, y: R.fminmax(x, y, t, op == "max"), a, b), spec + ", " + op,
             version="7.8")


SPEC_CVT = "9.7.10 Data Movement and Conversion Instructions, cvt (and 6.5 Conversions)"


def gen_cvt(rng):
    ints = ["u8", "s8", "u16", "s16", "u32", "s32", "u64", "s64"]
    # integer to integer, with and without .sat
    for st in ints:
        sp = int_specials(st if R.width(st) > 8 else "u8")
        vals = [(x,) for x in sp + int_vals(st, rng, 100)]
        for dt in ints:
            if st == dt:
                continue
            for s in (False, True):
                m = ".sat" if s else ""
                case("cvt", "cvt%s_%s_%s" % (m.replace(".", "_"), dt, st), "cvt%s.%s.%s" % (m, dt, st),
                     "cvt%s.%s.%s {d0}, {a};" % (m, dt, st), [st], [dt], vals,
                     lambda a, st=st, dt=dt, s=s: ext_reg(R.i2i(a & R.mask(st), st, dt, s), dt), SPEC_CVT)
    # float to integer
    for ft in ("f16", "f32"):
        fs = float_specials(ft)
        vals = [(x,) for x in fs + float_vals(ft, rng, 300)] + \
            [(fbits(Fraction(k, 2), ft),) for k in range(-9, 10)] + \
            [(fbits(Fraction(2 ** w), ft),) for w in (7, 8, 15, 16, 31, 32, 63, 64)] + \
            [(fbits(-Fraction(2 ** w), ft),) for w in (7, 8, 15, 16, 31, 32, 63, 64)]
        for it in ints:
            for rnd in ("rni", "rzi", "rmi", "rpi"):
                case("cvt", "cvt_%s_%s_%s" % (rnd, it, ft), "cvt.%s.%s.%s (saturating; NaN -> 0)" % (rnd, it, ft),
                     "cvt.%s.%s.%s {d0}, {a};" % (rnd, it, ft), [ft], [it], vals,
                     lambda a, it=it, ft=ft, rnd=rnd: ext_reg(R.f2i(a, ft, it, rnd), it), SPEC_CVT)
    # integer to float
    for it in ints:
        sp = int_specials(it if R.width(it) > 8 else "u8")
        vals = [(x,) for x in sp + int_vals(it, rng, 300)]
        if R.width(it) > 24:  # ties of the binary32 significand
            vals += [((1 << 24) + 1,), ((1 << 24) + 3,), ((1 << 25) + 2,), ((1 << 25) + 6,), (0xFFFFFF80,), (0x7FFFFFC0,)]
        for ft in ("f16", "f32"):
            for rnd in RNDS:
                case("cvt", "cvt_%s_%s_%s" % (rnd, ft, it), "cvt.%s.%s.%s" % (rnd, ft, it),
                     "cvt.%s.%s.%s {d0}, {a};" % (rnd, ft, it), [it], [ft], vals,
                     lambda a, it=it, ft=ft, rnd=rnd: R.i2f(a & R.mask(it if R.width(it) > 8 else "u8"), it, ft, rnd),
                     SPEC_CVT)
    # float to float
    fs32 = [(x,) for x in float_specials("f32") + float_vals("f32", rng, 600)] + \
        [(fbits(Fraction(2 ** 11 + 1, 2 ** 11) * 2 ** k, "f32"),) for k in (-24, -20, -14, -10, 0, 15)] + \
        [(fbits(Fraction(65520), "f32"),), (fbits(Fraction(65519), "f32"),), (fbits(Fraction(2 ** -25), "f32"),)]
    for rnd in RNDS:
        case("cvt", "cvt_%s_f16_f32" % rnd, "cvt.%s.f16.f32" % rnd, "cvt.%s.f16.f32 {d0}, {a};" % rnd, ["f32"], ["f16"],
             fs32, lambda a, rnd=rnd: R.f2f(a, "f32", "f16", rnd), SPEC_CVT)
    for rnd in ("rn", "rz"):
        case("cvt", "cvt_%s_bf16_f32" % rnd, "cvt.%s.bf16.f32" % rnd, "cvt.%s.bf16.f32 {d0}, {a};" % rnd, ["f32"],
             ["bf16"], fs32, lambda a, rnd=rnd: R.f2f(a, "f32", "bf16", rnd), SPEC_CVT, version="7.8", target="sm_90")
    fs16 = [(x,) for x in float_specials("f16") + float_vals("f16", rng, 300)]
    case("cvt", "cvt_f32_f16", "cvt.f32.f16 (exact)", "cvt.f32.f16 {d0}, {a};", ["f16"], ["f32"], fs16,
         lambda a: R.f2f(a, "f16", "f32"), SPEC_CVT)
    fsb = [(x,) for x in float_specials("bf16") + float_vals("bf16", rng, 300)]
    case("cvt", "cvt_f32_bf16", "cvt.f32.bf16 (exact)", "cvt.f32.bf16 {d0}, {a};", ["bf16"], ["f32"], fsb,
         lambda a: R.f2f(a, "bf16", "f32"), SPEC_CVT, version="7.8", target="sm_90")
    for ftz in (False, True):
        fz = ".ftz" if ftz else ""
        for rnd in ("rni", "rzi", "rmi", "rpi"):
            case("cvt", "cvt_%s%s_f32_f32" % (rnd, fz.replace(".", "_")), "cvt.%s%s.f32.f32 (round to integral)" % (rnd, fz),
                 "cvt.%s%s.f32.f32 {d0}, {a};" % (rnd, fz), ["f32"], ["f32"], fs32 +
                 [(fbits(Fraction(k, 2), "f32"),) for k in range(-9, 10)],
                 lambda a, rnd=rnd, ftz=ftz: R.f2f_int(a, "f32", rnd, ftz), SPEC_CVT)
        case("cvt", "cvt_sat%s_f32_f32" % fz.replace(".", "_"), "cvt%s.sat.f32.f32 (clamp to [0, 1], NaN -> 0)" % fz,
             "cvt%s.sat.f32.f32 {d0}, {a};" % fz, ["f32"], ["f32"], fs32,
             lambda a, ftz=ftz: R.f2f(a, "f32", "f32", "rn", ftz, True), SPEC_CVT)
    # cvt.rn.f16x2.f32 d, a, b: a goes to the upper half
    two = list(zip([x for (x,) in fs32], [x for (x,) in fs32][5:] + [x for (x,) in fs32][:5]))

    def pk(a, b):
        hi, lo = R.f2f(a, "f32", "f16"), R.f2f(b, "f32", "f16")
        if hi is NAN or lo is NAN:
            return None
        return lo | (hi << 16)
    case("cvt", "cvt_rn_f16x2_f32", "cvt.rn.f16x2.f32 d, a, b (a in the upper half)", "cvt.rn.f16x2.f32 {d0}, {a}, {b};",
         ["f32", "f32"], ["f16x2"], two, pk, SPEC_CVT, version="7.8")

    # binary64: to and from integers, f32 and f16, and rounding to integral values
    fs64 = [(x,) for x in float_specials("f64") + float_vals("f64", rng, 300)] + \
        [(fbits(Fraction(k, 2), "f64"),) for k in range(-9, 10)] + \
        [(fbits(Fraction(2 ** w), "f64"),) for w in (7, 8, 15, 16, 31, 32, 53, 63, 64)] + \
        [(fbits(-Fraction(2 ** w), "f64"),) for w in (7, 8, 15, 16, 31, 32, 53, 63, 64)] + \
        [(fbits(Fraction(2 ** 63 - 2 ** 10), "f64"),), (fbits(-Fraction(2 ** 31) - Fraction(1, 2), "f64"),),
         (fbits(Fraction(2 ** 32) - Fraction(1, 2), "f64"),)]
    # binary32 / binary16 ties and the edges of their ranges
    fs64n = fs64 + [(fbits(Fraction(2 ** 24 + 1, 2 ** 24) * Fraction(2) ** k, "f64"),) for k in (-149, -140, -126, -20, 0, 100)] + \
        [(fbits(Fraction(2 ** 11 + 1, 2 ** 11) * Fraction(2) ** k, "f64"),) for k in (-24, -20, -14, 0, 15)] + \
        [(fbits(Fraction(65520), "f64"),), (fbits(Fraction(2) ** 128, "f64"),),
         (fbits(Fraction(2 ** 24 - 1, 2 ** 24) * Fraction(2) ** 128, "f64"),)]
    for it in ints:
        for rnd in ("rni", "rzi", "rmi", "rpi"):
            case("cvt", "cvt_%s_%s_f64" % (rnd, it), "cvt.%s.%s.f64 (saturating; NaN -> 0)" % (rnd, it),
                 "cvt.%s.%s.f64 {d0}, {a};" % (rnd, it), ["f64"], [it], fs64,
                 lambda a, it=it, rnd=rnd: ext_reg(R.f2i(a, "f64", it, rnd), it), SPEC_CVT)
    for it in ints:
        sp = int_specials(it if R.width(it) > 8 else "u8")
        vals = [(x,) for x in sp + int_vals(it, rng, 200)]
        if R.width(it) == 64:  # ties of the binary64 significand
            vals += [((1 << 53) + 1,), ((1 << 53) + 3,), ((1 << 54) + 2,), ((1 << 54) + 6,), (0xFFFFFFFFFFFFFC00,),
                     (0x7FFFFFFFFFFFFE00,), (0x8000000000000400,)]
        for rnd in RNDS:
            case("cvt", "cvt_%s_f64_%s" % (rnd, it), "cvt.%s.f64.%s" % (rnd, it), "cvt.%s.f64.%s {d0}, {a};" % (rnd, it),
                 [it], ["f64"], vals,
                 lambda a, it=it, rnd=rnd: R.i2f(a & R.mask(it if R.width(it) > 8 else "u8"), it, "f64", rnd), SPEC_CVT)
    for rnd in RNDS:
        for dt in ("f32", "f16"):
            case("cvt", "cvt_%s_%s_f64" % (rnd, dt), "cvt.%s.%s.f64" % (rnd, dt), "cvt.%s.%s.f64 {d0}, {a};" % (rnd, dt),
                 ["f64"], [dt], fs64n, lambda a, rnd=rnd, dt=dt: R.f2f(a, "f64", dt, rnd), SPEC_CVT)
    case("cvt", "cvt_f64_f32", "cvt.f64.f32 (exact)", "cvt.f64.f32 {d0}, {a};", ["f32"], ["f64"], fs32,
         lambda a: R.f2f(a, "f32", "f64"), SPEC_CVT)
    case("cvt", "cvt_f64_f16", "cvt.f64.f16 (exact)", "cvt.f64.f16 {d0}, {a};", ["f16"], ["f64"], fs16,
         lambda a: R.f2f(a, "f16", "f64"), SPEC_CVT)
    for rnd in ("rni", "rzi", "rmi", "rpi"):
        case("cvt", "cvt_%s_f64_f64" % rnd, "cvt.%s.f64.f64 (round to integral)" % rnd, "cvt.%s.f64.f64 {d0}, {a};" % rnd,
             ["f64"], ["f64"], fs64, lambda a, rnd=rnd: R.f2f_int(a, "f64", rnd), SPEC_CVT)


def ext_reg(v, dt):
    """8-bit results live in 16-bit registers: the ISA extends the chopped result to the register width by the
    destination format (6.5.1, footnote: sign extension for .s8, zero extension for .u8)"""
    if v is None or R.width(dt) > 8:
        return v
    return R.wrap(R.val(v, dt), "u16")


def build():
    rng = random.Random(20261212)
    gen_int(rng)
    gen_bits(rng)
    gen_cmp(rng)
    gen_float(rng, "f32")
    gen_float(rng, "f64")
    gen_half(rng)
    gen_cvt(rng)
    return CASES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "cases", "gen"))
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    cases = build()
    names = set()
    stale = []
    for fam, name, text in cases:
        path = os.path.join(a.out, fam, name + ".ptx")
        assert path not in names, path
        names.add(path)
        if a.check:
            if not os.path.exists(path) or open(path).read() != text:
                stale.append(path)
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(text)
    if not a.check:
        for root, _, files in os.walk(a.out):
            for f in files:
                p = os.path.join(root, f)
                if p.endswith(".ptx") and p not in names:
                    os.remove(p)
    print("%d cases%s" % (len(cases), ", %d stale" % len(stale) if a.check else ""))
    if stale:
        print("\n".join(stale[:20]))
        sys.exit(1)


if __name__ == "__main__":
    main()
