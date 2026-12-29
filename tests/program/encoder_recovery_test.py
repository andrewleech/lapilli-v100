#!/usr/bin/env python3
"""Opt-in OvisOCR GPU regression: reclaim an idle encoder arena under actual device pressure.

This test deliberately consumes almost all free memory on the first CUDA-visible device.
Run it only on an isolated device. CUDA_VISIBLE_DEVICES selects that device for both processes.
"""
import argparse
import ctypes as ct
import ctypes.util
from pathlib import Path
import struct
import queue
import subprocess
import sys
import tempfile
import threading
import time
import zlib


def png_solid(w, h, rgb):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)
    row = b"\0" + bytes(rgb) * w
    return (b"\x89PNG\r\n\x1a\n" +
            chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) +
            chunk(b"IDAT", zlib.compress(row * h, 9)) + chunk(b"IEND", b""))

MIB = 1 << 20


class Skip(Exception):
    pass


class Pressure:
    def __init__(self):
        name = ctypes.util.find_library("cuda")
        if not name:
            raise Skip("CUDA driver library unavailable")
        self.c = ct.CDLL(name)
        self.ctx = ct.c_void_p()
        self.allocations = []
        self.c.cuMemAlloc_v2.argtypes = [ct.POINTER(ct.c_uint64), ct.c_size_t]
        self.c.cuMemFree_v2.argtypes = [ct.c_uint64]
        self.c.cuMemGetInfo_v2.argtypes = [ct.POINTER(ct.c_size_t), ct.POINTER(ct.c_size_t)]
        if self.c.cuInit(0):
            raise Skip("CUDA initialization failed")
        dev = ct.c_int()
        if self.c.cuDeviceGet(ct.byref(dev), 0):
            raise Skip("no CUDA-visible device")
        supported = ct.c_int()
        # CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED
        if self.c.cuDeviceGetAttribute(ct.byref(supported), 102, dev) or not supported.value:
            raise Skip("CUDA virtual memory management is unavailable on the selected device")
        if self.c.cuCtxCreate_v2(ct.byref(self.ctx), 0, dev):
            raise Skip("could not create a CUDA context on the selected device")

    def free_bytes(self):
        free, total = ct.c_size_t(), ct.c_size_t()
        rc = self.c.cuMemGetInfo_v2(ct.byref(free), ct.byref(total))
        if rc:
            raise RuntimeError(f"cuMemGetInfo failed: {rc}")
        return free.value

    def fill(self):
        # Leave enough for unrelated per-window scratch, but not a new Ovis slot's fixed KV buffers.
        # Small final allocations avoid depending on the card's total capacity or other processes' usage.
        for chunk in (64 * MIB, 4 * MIB, MIB):
            while self.free_bytes() >= chunk + 32 * MIB:
                ptr = ct.c_uint64()
                rc = self.c.cuMemAlloc_v2(ct.byref(ptr), chunk)
                if rc == 2:  # CUDA_ERROR_OUT_OF_MEMORY
                    break
                if rc:
                    raise RuntimeError(f"cuMemAlloc failed: {rc}")
                self.allocations.append(ptr.value)
        if not self.allocations:
            raise RuntimeError("could not establish controlled device pressure")

    def close(self):
        for ptr in reversed(self.allocations):
            self.c.cuMemFree_v2(ptr)
        if self.ctx:
            self.c.cuCtxDestroy_v2(self.ctx)


class Engine:
    def __init__(self, cmd, log):
        self.log = open(log, "w")
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
                                  text=True, bufsize=1)
        self.lines = queue.Queue()
        def read_lines():
            for line in self.p.stdout:
                self.lines.put(line.strip())
            self.lines.put(None)
        threading.Thread(target=read_lines, daemon=True).start()

    def send(self, line):
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def read(self, timeout=120):
        try:
            line = self.lines.get(timeout=timeout)
        except queue.Empty:
            raise RuntimeError("timed out waiting for engine output") from None
        if line is None:
            raise RuntimeError(f"engine exited: {self.p.poll()}")
        if line.startswith(("ERR", "ENC ERR", "BWAIT")):
            raise RuntimeError(line)
        return line.split()

    def until(self, name, timeout=120, reject_done=False):
        deadline = time.monotonic() + timeout
        while True:
            f = self.read(max(0, deadline - time.monotonic()))
            if reject_done and f[0] == "BDONE" and f[1] == "0":
                raise RuntimeError("the long-running slot ended: " + " ".join(f))
            if f[0] == name:
                return f

    def close(self):
        if self.p.poll() is None:
            try:
                self.send("QUIT")
                self.p.wait(timeout=10)
            except (OSError, subprocess.TimeoutExpired):
                self.p.kill()
                self.p.wait()
        self.log.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("engine")
    ap.add_argument("model", help="explicit OvisOCR .basalt pack")
    args, extra = ap.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]
    if not Path(args.model).is_file():
        print("encoder_recovery_test: skip: OvisOCR pack not found")
        return 77
    try:
        pressure = Pressure()
    except Skip as e:
        print(f"encoder_recovery_test: skip: {e}")
        return 77
    try:
        with tempfile.TemporaryDirectory(prefix="encoder_recovery_") as tmp:
            tmp = Path(tmp)
            image = tmp / "image.png"
            image.write_bytes(png_solid(4096, 4096, (40, 120, 200)))
            log = tmp / "engine.log"
            eng = Engine([args.engine, "--model", args.model, "--serve", "--gpu", "0", "--vision", "--kv", "int8",
                          "--max-context", "32768", "--max-running", "2", "--spec", "0", "--eos-ids", "2147483647", *extra], log)
            try:
                eng.until("READY", 300)
                # 100 is an ordinary vocabulary id in OvisOCR. Keep the slot decoding throughout the encode.
                prompt = ",".join(["100"] * 38)
                eng.send(f"BGEN 0 1 32000 temperature=0 {prompt}")
                f = eng.until("BADM")
                if f[1:] not in (["0", "1"], ["0", "2"]):
                    raise RuntimeError(f"slot 0 was not admitted: {f}")
                before = pressure.free_bytes()
                eng.send(f"ENC {image} {tmp / 'image.sve'}")
                f = eng.until("ENC", 600, reject_done=True)
                if f[1:5] != ["OK", "16384", "128", "128"]:
                    raise RuntimeError(f"expected OvisOCR 16384-token image, got {f}")
                retained = before - pressure.free_bytes()
                if retained < 512 * MIB:
                    raise RuntimeError(f"encoder did not retain a large arena: {retained // MIB} MiB")
                pressure.fill()
                eng.send(f"BGEN 1 2 16 temperature=0 {prompt}")
                f = eng.until("BADM", 120, reject_done=True)
                if f[1] != "1" or f[2] not in ("1", "2"):
                    raise RuntimeError(f"second slot failed to proceed after reclamation: {f}")
                f = eng.until("BDONE", 120, reject_done=True)
                if f[1] != "1" or f[3] not in ("length", "stop") or int(f[2]) == 0:
                    raise RuntimeError(f"second slot did not complete: {f}")
                evidence = log.read_text()
                if "reclaimed cached image encoder after device OOM" not in evidence:
                    raise RuntimeError("the cached encoder was not reclaimed")
                if "preempted at" in evidence:
                    raise RuntimeError("a running slot was preempted instead of reclaiming the encoder")
                # Memory remains owned by this test; successful admission cannot be due to releasing the pressure.
                if pressure.free_bytes() < 256 * MIB:
                    raise RuntimeError("second slot admitted without releasing the cached arena")
                print("encoder_recovery_test: PASS")
            except Exception:
                eng.close()
                print(log.read_text(), file=sys.stderr)
                raise
            finally:
                eng.close()
    finally:
        pressure.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
