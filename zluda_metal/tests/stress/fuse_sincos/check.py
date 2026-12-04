#!/usr/bin/env python3
"""ptx/src/pass/fuse_sincos.rs on a kernel: sin / cos pairs of one operand (both orders, .ftz, the second
destination the operand) and pairs the pass must leave apart (the second destination read between them, the
operand redefined between them), against the same kernel with a label between the two calls of each pair (which
keeps them apart); the outputs must be the same bits. Operands: random bits (NaN, infinities, subnormals, huge
values), |x| < 200, |x| < 4 and |x| < 1e-3.

  ZLUDA_FP_MODE=strict|fast ZLUDA_METAL_BACKEND=agx ZLUDA_AGX_AIR2AGX=... [N=65536] python3 check.py
"""
import ctypes, os, random, struct, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "ptxconf"))
import ptxconf  # noqa: E402

def kernel(split):
    L = (lambda n: "L%d:\n" % n) if split else (lambda n: "")
    return r"""
.version 7.0
.target sm_80
.address_size 64
.visible .entry k(.param .u64 pin, .param .u64 pout)
{
  .reg .u64 %rd<8>;
  .reg .u32 %r<4>;
  .reg .f32 %f<32>;
  ld.param.u64 %rd1, [pin];
  ld.param.u64 %rd2, [pout];
  mov.u32 %r1, %ctaid.x;
  mov.u32 %r2, %ntid.x;
  mov.u32 %r3, %tid.x;
  mad.lo.u32 %r1, %r1, %r2, %r3;
  mul.wide.u32 %rd3, %r1, 4;
  add.u64 %rd4, %rd1, %rd3;
  ld.global.f32 %f1, [%rd4];
  mul.wide.u32 %rd5, %r1, 40;
  add.u64 %rd6, %rd2, %rd5;
  sin.approx.f32 %f2, %f1;
""" + L(1) + r"""  cos.approx.f32 %f3, %f1;
  cos.approx.f32 %f4, %f1;
""" + L(2) + r"""  sin.approx.f32 %f5, %f1;
  sin.approx.ftz.f32 %f6, %f1;
  add.f32 %f20, %f1, %f1;
""" + L(3) + r"""  cos.approx.ftz.f32 %f7, %f1;
  mov.f32 %f8, %f1;
  sin.approx.f32 %f9, %f8;
""" + L(4) + r"""  cos.approx.f32 %f8, %f8;
  mov.f32 %f10, 0f3F800000;
  sin.approx.f32 %f11, %f1;
  add.f32 %f12, %f10, %f10;
""" + L(5) + r"""  cos.approx.f32 %f10, %f1;
  mov.f32 %f13, %f1;
  sin.approx.f32 %f14, %f13;
  add.f32 %f13, %f13, 0f3F800000;
""" + L(6) + r"""  cos.approx.f32 %f15, %f13;
  st.global.f32 [%rd6], %f2;
  st.global.f32 [%rd6+4], %f3;
  st.global.f32 [%rd6+8], %f4;
  st.global.f32 [%rd6+12], %f5;
  st.global.f32 [%rd6+16], %f6;
  st.global.f32 [%rd6+20], %f7;
  st.global.f32 [%rd6+24], %f8;
  st.global.f32 [%rd6+28], %f9;
  add.f32 %f16, %f10, %f12;
  add.f32 %f17, %f11, %f16;
  add.f32 %f18, %f14, %f15;
  st.global.f32 [%rd6+32], %f17;
  st.global.f32 [%rd6+36], %f18;
  ret;
}
"""
N = int(os.environ.get("N", 1 << 16))
random.seed(1)
vals = []
for i in range(N):
    r = i % 4
    if r == 0: u = random.getrandbits(32)                     # any bits (NaN, inf, huge, subnormal)
    elif r == 1: u = struct.unpack('<I', struct.pack('<f', random.uniform(-200, 200)))[0]
    elif r == 2: u = struct.unpack('<I', struct.pack('<f', random.uniform(-4, 4)))[0]
    else: u = struct.unpack('<I', struct.pack('<f', random.uniform(-1e-3, 1e-3)))[0]
    vals.append(u)
inp = struct.pack('<%dI' % N, *vals)
cuda = ptxconf.Cuda(os.environ.get("ZLUDA_LIB", os.path.join(HERE, "..", "..", "..", "target", "release", "libzluda_metal.so")))
def run(split):
    mod = ctypes.c_void_p()
    if cuda.cuModuleLoadData(ctypes.byref(mod), kernel(split).encode() + b"\0"):
        raise RuntimeError(cuda.last_error())
    fn = ctypes.c_void_p()
    cuda.check(cuda.cuModuleGetFunction(ctypes.byref(fn), mod, b"k"), "fn")
    pi = cuda.alloc(inp); po = cuda.alloc(bytes(N * 40))
    hs = [ctypes.create_string_buffer(p.to_bytes(8, 'little'), 16) for p in (pi, po)]
    arr = (ctypes.c_void_p * 2)(*[ctypes.cast(h, ctypes.c_void_p) for h in hs])
    r = cuda.cuLaunchKernel(fn, N // 256, 1, 1, 256, 1, 1, 0, None, arr, None)
    if r or cuda.cuCtxSynchronize(): raise RuntimeError(cuda.last_error())
    return cuda.read(po, N * 40)
a, b = run(False), run(True)
wa = struct.unpack('<%dI' % (N * 10), a); wb = struct.unpack('<%dI' % (N * 10), b)
bad = [(i // 10, i % 10, wa[i], wb[i]) for i in range(N * 10) if wa[i] != wb[i]]
print("mismatches:", len(bad), bad[:8])
sys.exit(1 if bad else 0)
