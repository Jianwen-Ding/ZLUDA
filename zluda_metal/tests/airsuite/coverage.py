#!/usr/bin/env python3
"""Instruction coverage of the AIR pipeline suite against the PTX ISA's instruction set.

The list below is the ISA's instruction set by chapter (PTX ISA 9.7, "Instructions"), written from the ISA's table
of contents. For each instruction (and the variants that are separate instructions in the ISA, e.g. add.cc) it
counts the cases in cases/ whose module uses it, and lists those no case uses. An instruction marked with a
reason is outside what the Metal route can do; the report shows the reason.

    python3 coverage.py            # summary and the uncovered instructions
    python3 coverage.py -v         # every instruction with its case count
    python3 coverage.py --strict   # exit status 1 if an instruction without a reason is uncovered
"""
import argparse
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "ptxconf"))
import ptxconf  # noqa: E402

# (chapter, [instruction patterns]); a pattern is an opcode with optional required qualifiers, matched against
# each instruction's dotted name: "add.cc" needs both "add" and the ".cc" qualifier
ISA = [
    ("9.7.1 Integer Arithmetic", ["add", "sub", "mul", "mad", "mul24", "mad24", "sad", "div", "rem", "abs", "neg",
                                  "min", "max", "popc", "clz", "bfind", "fns", "brev", "bfe", "bfi", "szext",
                                  "bmsk", "dp4a", "dp2a"]),
    ("9.7.2 Extended-Precision Integer Arithmetic", ["add.cc", "addc", "sub.cc", "subc", "mad.cc", "madc"]),
    ("9.7.3 Floating-Point", ["testp", "copysign", "add.f32", "sub.f32", "mul.f32", "fma.f32", "mad.f32",
                              "div.f32", "abs.f32", "neg.f32", "min.f32", "max.f32", "rcp.f32", "rcp.f64",
                              "rcp.approx.ftz.f64", "sqrt.f32", "sqrt.f64", "rsqrt.f32", "rsqrt.approx.ftz.f64",
                              "sin", "cos", "lg2", "ex2", "tanh", "add.f64", "sub.f64", "mul.f64", "fma.f64",
                              "div.f64"]),
    ("9.7.4 Half Precision Floating-Point", ["add.f16", "sub.f16", "mul.f16", "fma.f16", "neg.f16", "abs.f16",
                                             "min.f16", "max.f16", "add.f16x2", "fma.f16x2", "min.f16x2",
                                             "add.bf16", "fma.bf16", "min.bf16", "add.bf16x2", "fma.bf16x2",
                                             "tanh.f16", "ex2.f16"]),
    ("9.7.5 Mixed Precision Floating-Point", ["add.f32.f16", "sub.f32.f16", "fma.f32.f16", "add.f32.bf16"]),
    ("9.7.6 Comparison and Selection", ["set", "setp", "selp", "slct"]),
    ("9.7.7 Half Precision Comparison", ["set.f16x2", "setp.f16x2", "setp.f16", "setp.bf16"]),
    ("9.7.8 Logic and Shift", ["and", "or", "xor", "not", "cnot", "lop3", "shf", "shl", "shr"]),
    ("9.7.9 Data Movement and Conversion", ["mov", "shfl", "prmt", "ld", "ld.global.nc", "ldu", "st", "st.async",
                                             "prefetch", "prefetchu", "applypriority", "discard", "createpolicy",
                                             "isspacep", "cvta", "cvt", "cvt.pack", "mapa", "getctarank",
                                             "cp.async", "cp.async.commit_group", "cp.async.wait_group",
                                             "cp.async.bulk", "cp.reduce.async.bulk", "cp.async.bulk.tensor",
                                             "tensormap.replace", "multimem.ld_reduce", "multimem.st",
                                             "multimem.red"]),
    ("9.7.10 Texture", ["tex", "tld4", "txq", "istypep"]),
    ("9.7.11 Surface", ["suld", "sust", "sured", "suq"]),
    ("9.7.12 Control Flow", ["bra", "brx.idx", "call", "ret", "exit"]),
    ("9.7.13 Parallel Synchronization and Communication", [
        "bar.sync", "bar.arrive", "bar.red", "barrier.sync", "bar.warp.sync", "barrier.cluster", "membar", "fence",
        "atom", "red", "red.async", "vote", "match", "activemask", "redux", "griddepcontrol", "elect",
        "mbarrier.init", "mbarrier.arrive", "mbarrier.arrive_drop", "mbarrier.test_wait", "mbarrier.try_wait",
        "mbarrier.expect_tx", "mbarrier.complete_tx", "mbarrier.pending_count", "mbarrier.inval",
        "cp.async.mbarrier.arrive", "tensormap.cp_fenceproxy", "clusterlaunchcontrol"]),
    ("9.7.14 Warp Level Matrix Multiply-Accumulate", ["wmma.load", "wmma.store", "wmma.mma", "mma", "mma.sp",
                                                      "ldmatrix", "stmatrix", "movmatrix"]),
    ("9.7.15 Asynchronous Warpgroup Level Matrix", ["wgmma.mma_async", "wgmma.fence", "wgmma.commit_group",
                                                    "wgmma.wait_group"]),
    ("9.7.16 TensorCore 5th Generation", ["tcgen05.alloc", "tcgen05.mma", "tcgen05.ld", "tcgen05.st",
                                          "tcgen05.cp", "tcgen05.shift", "tcgen05.commit", "tcgen05.wait"]),
    ("9.7.17 Stack Manipulation", ["stacksave", "stackrestore", "alloca"]),
    ("9.7.18 Video", ["vadd", "vsub", "vabsdiff", "vmin", "vmax", "vshl", "vshr", "vmad", "vset", "vadd2", "vsub2",
                      "vavrg2", "vabsdiff2", "vmin2", "vmax2", "vset2", "vadd4", "vsub4", "vavrg4", "vabsdiff4",
                      "vmin4", "vmax4", "vset4"]),
    ("9.7.19 Miscellaneous", ["brkpt", "nanosleep", "pmevent", "trap", "setmaxnreg"]),
]
# instructions the Metal route cannot have (reason shown in the report)
OUTSIDE = {}

INSTR = re.compile(r"^\s*(?:\{\s*)?(?:@!?%?\w+\s+)?([a-z][a-z0-9_]*(?:\.[\w:]+)*)", re.M)


def names_in(module):
    """dotted instruction names of a module (directives and labels excluded)"""
    out = set()
    for line in module.split("\n"):
        s = line.strip()
        if not s or s.startswith(".") or s.startswith("//") or s.endswith(":") or s in ("{", "}"):
            continue
        for st in s.split(";"):
            m = INSTR.match(st)
            if m:
                out.add(m.group(1))
    return out


def matches(pattern, name):
    p = pattern.split(".")
    n = name.split(".")
    if n[0] != p[0]:
        return False
    # a component with a qualifier counts as itself: wait::ld is wait (tcgen05.wait::ld)
    rest = set(n[1:]) | {x.split("::")[0] for x in n[1:]}
    return all(q in rest for q in p[1:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-v", action="store_true")
    ap.add_argument("--strict", action="store_true")
    a = ap.parse_args()
    cases = []
    for root, _, files in os.walk(os.path.join(HERE, "cases")):
        for f in files:
            if f.endswith(".ptx"):
                p = os.path.join(root, f)
                module, _ = ptxconf.split_program(open(p, errors="replace").read())
                cases.append((os.path.relpath(p, os.path.join(HERE, "cases")), names_in(ptxconf.strip_comments(module))))
    total = covered = 0
    missing = []
    for chapter, instrs in ISA:
        rows = []
        for ins in instrs:
            n = sum(1 for _, names in cases if any(matches(ins, x) for x in names))
            total += 1
            if n or ins in OUTSIDE:
                covered += 1
            else:
                missing.append((chapter, ins))
            rows.append((ins, n))
        c = sum(1 for _, n in rows if n)
        print("%-52s %3d / %3d" % (chapter, c, len(rows)))
        if a.v:
            for ins, n in rows:
                print("    %-28s %5d%s" % (ins, n, ("  (" + OUTSIDE[ins] + ")") if ins in OUTSIDE else ""))
    print("instructions covered: %d / %d" % (covered, total))
    if missing:
        print("not covered:")
        for chapter, ins in missing:
            print("    %-52s %s" % (chapter, ins))
    return 1 if a.strict and missing else 0


if __name__ == "__main__":
    sys.exit(main())
