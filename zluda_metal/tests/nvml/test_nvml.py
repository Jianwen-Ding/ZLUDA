#!/usr/bin/env python3
"""ZLUDA's NVML device queries (src/nvml.rs) against the driver API's answers for the same device.

  test_nvml.py [--lib LIB]
"""
import argparse
import ctypes
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", default=os.path.join(HERE, "..", "..", "target", "release", "libzluda_metal.so"))
    a = ap.parse_args()
    os.environ.setdefault("ZLUDA_METAL_BACKEND", "agx")
    l = ctypes.CDLL(a.lib)
    l.nvmlErrorString.restype = ctypes.c_char_p
    dev = ctypes.c_void_p()
    buf = ctypes.create_string_buffer(96)
    u = ctypes.c_uint()

    assert l.nvmlDeviceGetCount_v2(ctypes.byref(u)) == 1, "uninitialized"
    assert l.nvmlInit_v2() == 0
    assert l.nvmlDeviceGetCount_v2(ctypes.byref(u)) == 0 and u.value == 1
    assert l.nvmlDeviceGetHandleByIndex_v2(1, ctypes.byref(dev)) == 2
    assert l.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(dev)) == 0

    assert l.nvmlDeviceGetName(dev, buf, 96) == 0
    cuname = ctypes.create_string_buffer(96)
    assert l.cuDeviceGetName(cuname, 96, 0) == 0
    assert buf.value == cuname.value, (buf.value, cuname.value)
    assert l.nvmlDeviceGetName(dev, buf, 4) == 7  # insufficient size

    mem = (ctypes.c_uint64 * 3)()
    assert l.nvmlDeviceGetMemoryInfo(dev, mem) == 0
    total = ctypes.c_size_t()
    assert l.cuDeviceTotalMem_v2(ctypes.byref(total), 0) == 0
    assert mem[0] == total.value and mem[1] + mem[2] == mem[0]

    ma, mi = ctypes.c_int(), ctypes.c_int()
    assert l.nvmlDeviceGetCudaComputeCapability(dev, ctypes.byref(ma), ctypes.byref(mi)) == 0
    cma, cmi = ctypes.c_int(), ctypes.c_int()
    assert l.cuDeviceComputeCapability(ctypes.byref(cma), ctypes.byref(cmi), 0) == 0
    assert (ma.value, mi.value) == (cma.value, cmi.value)

    assert l.nvmlDeviceGetUUID(dev, buf, 96) == 0
    uuid = buf.value
    assert uuid.startswith(b"GPU-") and len(uuid) == 40, uuid
    other = ctypes.c_void_p()
    assert l.nvmlDeviceGetHandleByUUID(uuid, ctypes.byref(other)) == 0 and other.value == dev.value
    assert l.nvmlDeviceGetHandleByUUID(b"GPU-nope", ctypes.byref(other)) == 6

    assert l.nvmlDeviceGetClockInfo(dev, 1, ctypes.byref(u)) == 0 and u.value > 0
    assert l.nvmlDeviceGetComputeRunningProcesses_v3(dev, ctypes.byref(u), None) == 0 and u.value == 0
    assert l.nvmlDeviceGetTemperature(dev, 0, ctypes.byref(u)) == 3  # not supported
    assert l.nvmlErrorString(3) == b"Not Supported"
    v = ctypes.c_int()
    assert l.nvmlSystemGetCudaDriverVersion(ctypes.byref(v)) == 0 and v.value >= 12000
    assert l.nvmlSystemGetDriverVersion(buf, 96) == 0 and buf.value

    assert l.nvmlShutdown() == 0
    assert l.nvmlShutdown() == 1
    print("---- PASS 1, FAIL 0 of 1")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as e:
        print("FAIL", e)
        print("---- PASS 0, FAIL 1 of 1")
        sys.exit(1)
