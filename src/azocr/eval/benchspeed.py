import sys
import json
import time
import ctypes
import argparse
import subprocess
import numpy as np
from pathlib import Path

def make_inputs(array, widths):
    return {str(width): np.ascontiguousarray(array[..., :width]) for width in widths}

def peak_rss_mb():
    if sys.platform == "win32":
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in [
                    "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                    "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                    "PagefileUsage", "PeakPagefileUsage"]]

        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        kernel32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb)
        return counters.PeakWorkingSetSize / 2**20
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

def worker(backend, model_path, inputs_path, threads, warmup, runs):
    inputs = dict(np.load(inputs_path))
    start = time.perf_counter()
    import onnxruntime as ort
    import_ms = (time.perf_counter() - start) * 1000
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])

    def run(array):
        return session.run(None, {"image": array})
    load_ms = (time.perf_counter() - start) * 1000 - import_ms
    result = {"backend": backend, "threads": threads, "import_ms": import_ms, "load_ms": load_ms,
              "model_mb": Path(model_path).stat().st_size / 2**20, "widths": {}}
    for width, array in inputs.items():
        for _ in range(warmup):
            run(array)
        times = []
        for _ in range(runs):
            begin = time.perf_counter()
            run(array)
            times.append((time.perf_counter() - begin) * 1000)
        result["widths"][width] = {
            "median_ms": float(np.median(times)), "p95_ms": float(np.percentile(times, 95)),
            "lines_per_second": 1000 * runs / sum(times)}
    result["peak_rss_mb"] = peak_rss_mb()
    return result

def bench(backend, model_path, inputs_path, threads, warmup=20, runs=200):
    command = [sys.executable, "-m", "azocr.eval.benchspeed", backend, str(model_path),
               str(inputs_path), str(threads), str(warmup), str(runs)]
    output = subprocess.run(command, capture_output=True, text=True, check=True).stdout
    return json.loads(output.strip().splitlines()[-1])

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("backend", choices=["torch", "onnx"])
    parser.add_argument("model_path")
    parser.add_argument("inputs_path")
    parser.add_argument("threads", type=int)
    parser.add_argument("warmup", type=int)
    parser.add_argument("runs", type=int)
    args = parser.parse_args()
    print(json.dumps(worker(args.backend, args.model_path, args.inputs_path, args.threads,
                            args.warmup, args.runs)))
