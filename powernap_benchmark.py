"""PowerNap Lab benchmark for the Raspberry Pi.

Measures, for each int8 model:
  - model size
  - input and output quantization (scale, zero point)
  - inference latency (mean, median, 95th percentile) over many runs
  - preprocessing time (image crop/resize, audio resample + log-mel)
and the memory used by the process. Saves everything to benchmark_results.json.

Run it in the same folder as the models and powernap_pi.py.
Stop the PowerNap service first so it does not compete for the CPU.
"""

import json
import pathlib
import platform
import resource
import time

import numpy as np
from scipy.signal import resample_poly

from powernap_pi import TFLiteModel, LogMel, prep_image

RUNS = 300
WARMUP = 20


def stats(times_ms):
    t = np.array(times_ms)
    return {
        "mean_ms": round(float(t.mean()), 2),
        "median_ms": round(float(np.median(t)), 2),
        "p95_ms": round(float(np.percentile(t, 95)), 2),
        "runs": len(t),
    }


def time_it(fn, runs=RUNS, warmup=WARMUP):
    for _ in range(warmup):
        fn()
    out = []
    for _ in range(runs):
        start = time.perf_counter()
        fn()
        out.append((time.perf_counter() - start) * 1000)
    return stats(out)


def main():
    here = pathlib.Path(__file__).resolve().parent
    cfg = json.loads((here / "powernap_config.json").read_text())
    rng = np.random.default_rng(0)
    results = {
        "device": platform.node(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "runs_per_test": RUNS,
        "models": {},
    }

    vww = TFLiteModel(here / "vww_int8.tflite", threads=2)
    kws = TFLiteModel(here / "kws_int8.tflite", threads=2)
    features = LogMel(cfg)

    frame = rng.integers(0, 256, (240, 320, 3), dtype=np.uint8)
    img = prep_image(frame, cfg["img_size"])
    audio_44k = rng.normal(0, 0.1, 44100).astype(np.float32)
    wav = resample_poly(audio_44k, 160, 441).astype(np.float32)[: cfg["sample_rate"]]
    feat = features(wav)

    for name, model, x, prep in [
        ("person_detection", vww, img, lambda: prep_image(frame, cfg["img_size"])),
        ("keyword_spotting", kws, feat, lambda: features(resample_poly(audio_44k, 160, 441).astype(np.float32)[: cfg["sample_rate"]])),
    ]:
        path = here / ("vww_int8.tflite" if name == "person_detection" else "kws_int8.tflite")
        inp, out = model.inp, model.out
        results["models"][name] = {
            "file": path.name,
            "size_kb": round(path.stat().st_size / 1024, 1),
            "input_shape": [int(v) for v in inp["shape"]],
            "input_dtype": inp["dtype"].__name__,
            "input_scale": float(inp["quantization"][0]),
            "input_zero_point": int(inp["quantization"][1]),
            "output_scale": float(out["quantization"][0]),
            "output_zero_point": int(out["quantization"][1]),
            "inference": time_it(lambda: model.predict_one(x)),
            "preprocessing": time_it(prep),
        }

    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    results["peak_process_memory_mb"] = round(rss_kb / 1024, 1)

    print(f"\nPowerNap Lab benchmark on {results['device']} ({results['machine']}), {RUNS} runs each\n")
    print(f"{'Model':<20}{'Size KB':>9}{'Infer mean':>12}{'median':>9}{'p95':>8}{'Prep mean':>11}")
    for name, r in results["models"].items():
        i, p = r["inference"], r["preprocessing"]
        print(f"{name:<20}{r['size_kb']:>9}{i['mean_ms']:>10} ms{i['median_ms']:>7} ms{i['p95_ms']:>6} ms{p['mean_ms']:>9} ms")
    print()
    for name, r in results["models"].items():
        print(f"{name}: input {r['input_shape']} {r['input_dtype']}, scale {r['input_scale']:.6f}, "
              f"zero point {r['input_zero_point']}; output scale {r['output_scale']:.6f}, zero point {r['output_zero_point']}")
    print(f"\nPeak process memory: {results['peak_process_memory_mb']} MB")

    out_path = here / "benchmark_results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Saved {out_path.name}")


if __name__ == "__main__":
    main()
