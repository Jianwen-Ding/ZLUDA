# AIR pipeline test suite

A mass test suite for the Metal route: PTX → ZLUDA (`ptx`, `cpp/air_lower.cpp`) → AIR → `.metallib` → the
software Metal device of `linux_shim` (`ZLUDA_METAL_BACKEND=metal`). Every expected value comes from the PTX ISA:
none comes from running ZLUDA.

    CC=clang CXX=clang++ cargo build --release      # libzluda_metal.so and ptx2metallib
    python3 tests/airsuite/run.py -j 8               # everything (about half a minute)
    python3 tests/airsuite/run.py -k cvt_rzi         # cases whose path contains a string
    python3 tests/airsuite/run.py tests/airsuite/cases/hand

`run.py` regenerates `cases/gen` first, then checks each case in 2 ways:

1. **Execution.** The program runs through `libzluda_metal.so`'s driver API (`tests/ptxconf/ptxconf.py`), and
   every `.expect` must hold bit for bit. There are 2 exceptions:
   - `.anynan`: any NaN matches an expected NaN, where the ISA leaves the NaN unspecified.
   - `.tol ULP REL ABS`: for `.approx` instructions, the result may be off by up to the ISA's error bound.
2. **AIR.** `ptx2metallib --emit-air` compiles the module. Each kernel must pass LLVM's verifier (`llvm-dis` |
   `llvm-as`) and `check_air`, which requires:
   - the air64 triple and the `!air.*` metadata
   - AIR address spaces only, and no `addrspacecast`
   - no AMDGPU intrinsics, and no unresolved `__zluda_*` helpers
   - no `double`
   - exactly one denormal mode
   - barriers and SIMD-group operations declared `convergent`
   - no declarations other than `air.*` and a list of LLVM intrinsics

Results are compared with `expected.json`. It lists the cases that are expected not to pass, each with its reason;
any other result fails the run. `--update-expected` records the current results.

## The cases

* `cases/gen/` is written by `gen.py` and not checked in.
  - Each case is one instruction variant (instruction × type × rounding × `.ftz`/`.sat`/... modifiers). It runs a few
    hundred input vectors, one per thread: special values, boundaries, subnormals, and random values from a fixed
    seed.
  - `refmodel.py` holds the ISA semantics in Python. Integers use exact arithmetic. Floats use `Fraction` with
    correct rounding in every mode, subnormal flushing, the ISA's NaN rules, saturation and the `cvt` rules.
  - Vectors the ISA leaves unspecified are left out: integer division by zero, `abs`/`neg` of the most negative
    value, the sign of NaN results, and so on.
  - Families: `int`, `bits`, `cmp`, `f32`, `f64`, `f16`, `bf16`, `approx`, `cvt`.
* `cases/hand/` holds whole programs, written by hand. Their sources are in `hand_src/batch*.py`, where Python
  only computes the longer `.expect` lists. They cover:
  - special registers in 3-D grids and vector memory access
  - static and dynamic shared memory, local arrays, the constant bank and module globals
  - `.func` calls, divergent loops and predication
  - atomics and reductions on global and shared memory: integer, f32, 64-bit, CAS loops and `exch`
  - `shfl.sync` (all modes, segmented), `vote.sync`, `redux.sync` and `match.sync`, also inside divergent branches
    and loops with partial member masks
  - `bar.red`, named barriers with thread counts, and `bar.arrive` producer/consumer
  - generic addressing (`cvta`, `isspacep`)
  - `brx.idx`
  - kernels mixing `.ftz` and IEEE operations
  - `%clock64` and `%globaltimer`

The Linux device runs a threadgroup's threads as OS threads, and SIMD-group operations follow the SIMT model. An
operation runs with the lanes that reach it together, and the waiting operation earliest in the code goes first
(min-PC reconvergence). So collectives in divergent code behave as on a GPU, and lanes that reach a join early wait
there for the others.

No proprietary tool takes part. The PTX is written by hand or by `gen.py`: none comes from nvcc, and none is taken
from other projects' corpora (some of those are nvcc output). No Apple compiler or Metal toolchain is used.

## Memory ordering

Metal's atomics are relaxed. `air_lower` puts a fence of the operation's scope before every release (or stronger)
atomic and after every acquire (or stronger) one. `fence.sc` / `fence.acq_rel` / `membar` are fences of their scope.
The Linux device runs on x86, whose ordering hides a missing fence, so `hand/message_passing` also states the
fences its AIR must contain. A case can require things of its AIR with a comment line
`// air-require: REGEX >= N`: the AIR of all its kernels must match REGEX at least N times.

## binary64 on the Metal path

Metal has no `double`. `air_lower` (softF64) rewrites every binary64 operation of a kernel into integer helpers
(`ptx/lib/metal_impl/softf64.inc`, `fop_64` of `float.inc`) on the bit patterns, correctly rounded in the mode the
instruction or the kernel's rounding region gives it. The AIR check rejects any `double` left in the AIR. The `f64`
cases test that exactly, subnormals and directed roundings included.

## Known limits (`expected.json`)

A case that is expected not to pass goes into `expected.json` with its reason.

None at present.

## Recursion

AIR has no recursive calls. `air_lower` (eliminateRecursion) turns a recursive function into a loop over a
per-thread stack of frames, so the depth is bounded by memory only: 16 KiB per thread and function by default,
`ZLUDA_METAL_STACK_SIZE` bytes if set. A call beyond that traps, and the launch reports it, as CUDA reports a stack
overflow. Mutual recursion is inlined into one function of the cycle first. `hand/rec_*` and `hand/recursion*`
cover deep, mutual and divergent recursion, frames with `.local` arrays reached through pointers, and doubles.
