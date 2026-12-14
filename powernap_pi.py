"""PowerNap Lab on Raspberry Pi.

Runs the two int8 TFLite models from the training notebook on a Raspberry Pi:
- Pi camera module: is anyone in the lab? (person detection, VWW)
- USB microphone: did someone say "off" or "on"? (keyword spotting, Speech Commands)

No display needed. The lab state is printed in the terminal, optionally written
to a CSV log, and optionally shown on a GPIO pin (LED or relay module).

Files needed in the same folder:
    vww_int8.tflite, kws_int8.tflite, powernap_config.json, powernap_pi.py

Press Ctrl+C to stop.
"""

import argparse
import csv
import json
import math
import pathlib
import socket
import threading
import time
from collections import deque

import numpy as np
import sounddevice as sd
from PIL import Image
from scipy.signal import resample_poly

try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    try:
        from tflite_runtime.interpreter import Interpreter
    except ImportError:
        import tensorflow as tf
        Interpreter = tf.lite.Interpreter


class TFLiteModel:
    def __init__(self, path, threads=2):
        self.interp = Interpreter(model_path=str(path), num_threads=threads)
        self.interp.allocate_tensors()
        self.inp = self.interp.get_input_details()[0]
        self.out = self.interp.get_output_details()[0]

    def predict_one(self, x):
        x = np.asarray(x, dtype=np.float32)[np.newaxis]
        if self.inp["dtype"] == np.int8:
            s, z = self.inp["quantization"]
            x = np.clip(np.round(x / s + z), -128, 127).astype(np.int8)
        self.interp.set_tensor(self.inp["index"], x)
        self.interp.invoke()
        y = self.interp.get_tensor(self.out["index"])[0]
        if self.out["dtype"] == np.int8:
            s, z = self.out["quantization"]
            y = (y.astype(np.float32) - z) * s
        return y


class PowerNapController:
    def __init__(self, labels, empty_timeout_s=300.0, person_threshold=0.6,
                 keyword_threshold=0.8, smoothing=3):
        self.labels = list(labels)
        self.empty_timeout_s = empty_timeout_s
        self.person_threshold = person_threshold
        self.keyword_threshold = keyword_threshold
        self.person_hist = deque(maxlen=smoothing)
        self.kw_hist = deque(maxlen=smoothing)
        self.state = "ON"
        self.person_present = False
        self.last_person_time = 0.0
        self.wait_for_empty = False

    def update(self, t, person_prob=None, keyword_probs=None):
        event = None
        if person_prob is not None:
            self.person_hist.append(float(person_prob))
            self.person_present = np.mean(self.person_hist) >= self.person_threshold
            if self.person_present:
                self.last_person_time = t
            else:
                self.wait_for_empty = False

        if keyword_probs is not None:
            self.kw_hist.append(np.asarray(keyword_probs, dtype=np.float32))
            avg = np.mean(self.kw_hist, axis=0)
            top = self.labels[int(avg.argmax())]
            if avg.max() >= self.keyword_threshold and top in ("off", "on"):
                self.kw_hist.clear()
                if top == "off" and self.state == "ON":
                    self.state, event = "OFF", "voice_off"
                    self.wait_for_empty = self.person_present
                elif top == "on" and self.state == "OFF":
                    self.state, event = "ON", "voice_on"
                    self.last_person_time = t
                    self.wait_for_empty = False

        if event is None:
            if self.state == "ON" and t - self.last_person_time >= self.empty_timeout_s:
                self.state, event = "OFF", "empty_timeout"
            elif self.state == "OFF" and self.person_present and not self.wait_for_empty:
                self.state, event = "ON", "person_entered"
                self.last_person_time = t
        return self.state, event

    def manual(self, t, action):
        if action == "off" and self.state == "ON":
            self.state = "OFF"
            self.wait_for_empty = self.person_present
            return "manual_off"
        if action == "on" and self.state == "OFF":
            self.state = "ON"
            self.last_person_time = t
            self.wait_for_empty = False
            return "manual_on"
        return None


def mel_weight_matrix(n_mels, n_bins, sample_rate, fmin, fmax):
    """Same result as tf.signal.linear_to_mel_weight_matrix, in NumPy."""
    def hz_to_mel(f):
        return 1127.0 * np.log1p(np.asarray(f, dtype=np.float64) / 700.0)

    linear_freqs = np.linspace(0.0, sample_rate / 2.0, n_bins)[1:]
    spec_mel = hz_to_mel(linear_freqs)[:, np.newaxis]
    edges = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    lower, center, upper = edges[:-2], edges[1:-1], edges[2:]
    lower_slope = (spec_mel - lower) / (center - lower)
    upper_slope = (upper - spec_mel) / (upper - center)
    weights = np.maximum(0.0, np.minimum(lower_slope, upper_slope))
    return np.pad(weights, [[1, 0], [0, 0]]).astype(np.float32)


class LogMel:
    """Same log-mel features as the training notebook (tf.signal), in NumPy."""

    def __init__(self, cfg):
        self.frame_len = cfg["frame_len"]
        self.frame_step = cfg["frame_step"]
        self.fft_len = cfg["fft_len"]
        n = np.arange(self.frame_len)
        self.window = (0.5 - 0.5 * np.cos(2.0 * np.pi * n / self.frame_len)).astype(np.float32)
        self.mel = mel_weight_matrix(cfg["n_mels"], self.fft_len // 2 + 1, cfg["sample_rate"],
                                     cfg["mel_fmin"], cfg["mel_fmax"])

    def __call__(self, wav):
        n_frames = 1 + (len(wav) - self.frame_len) // self.frame_step
        idx = np.arange(self.frame_len)[None, :] + self.frame_step * np.arange(n_frames)[:, None]
        frames = wav[idx] * self.window
        mag = np.abs(np.fft.rfft(frames, n=self.fft_len, axis=1)).astype(np.float32)
        return np.log(mag @ self.mel + 1e-6)[..., np.newaxis]


class AudioRing:
    """Keeps the last 1 second of microphone audio and converts it to the model's sample rate."""

    def __init__(self, target_rate, device_rate):
        self.target_rate = int(target_rate)
        self.buf = np.zeros(int(device_rate), dtype=np.float32)
        self.lock = threading.Lock()
        g = math.gcd(int(target_rate), int(device_rate))
        self.up, self.down = int(target_rate) // g, int(device_rate) // g
        self.level = 0.0

    def callback(self, indata, frames, time_info, status):
        data = indata[:, 0].astype(np.float32)
        with self.lock:
            n = len(data)
            if n >= len(self.buf):
                self.buf[:] = data[-len(self.buf):]
            else:
                self.buf[:-n] = self.buf[n:]
                self.buf[-n:] = data
            self.level = float(np.sqrt(np.mean(data ** 2)))

    def read(self):
        with self.lock:
            raw = self.buf.copy()
        if self.up != self.down:
            raw = resample_poly(raw, self.up, self.down).astype(np.float32)
        if len(raw) < self.target_rate:
            raw = np.pad(raw, (self.target_rate - len(raw), 0))
        return raw[-self.target_rate:]


class PiCamera:
    def __init__(self, size=(320, 240)):
        from picamera2 import Picamera2
        self.cam = Picamera2()
        config = self.cam.create_preview_configuration(main={"size": size, "format": "RGB888"})
        self.cam.configure(config)
        self.cam.start()
        time.sleep(1.0)

    def read_rgb(self):
        frame = self.cam.capture_array()
        return frame[..., :3][..., ::-1]

    def close(self):
        self.cam.stop()


class UsbCamera:
    def __init__(self, index=0):
        import cv2
        self.cv2 = cv2
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise SystemExit("Could not open the USB camera.")

    def read_rgb(self):
        ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError("Camera frame not received.")
        return frame[..., ::-1]

    def close(self):
        self.cap.release()


def prep_image(rgb, size):
    h, w = rgb.shape[:2]
    side = min(h, w)
    y0, x0 = (h - side) // 2, (w - side) // 2
    crop = Image.fromarray(np.ascontiguousarray(rgb[y0:y0 + side, x0:x0 + side]))
    return np.asarray(crop.resize((size, size), Image.BILINEAR), dtype=np.float32)


def main():
    here = pathlib.Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="PowerNap Lab on Raspberry Pi")
    ap.add_argument("--model-dir", default=str(here))
    ap.add_argument("--timeout", type=float, default=300.0, help="seconds with nobody seen before auto-off")
    ap.add_argument("--mic", type=int, default=None, help="input device index (see --list-devices)")
    ap.add_argument("--gain", type=float, default=1.0, help="multiply microphone audio by this value")
    ap.add_argument("--person-threshold", type=float, default=0.6)
    ap.add_argument("--keyword-threshold", type=float, default=0.8)
    ap.add_argument("--gpio-pin", type=int, default=None, help="BCM pin driven HIGH when the lab is ON")
    ap.add_argument("--usb-camera", action="store_true", help="use a USB webcam instead of the Pi camera")
    ap.add_argument("--log", default=None, help="CSV file to save every prediction")
    ap.add_argument("--web", action="store_true", help="serve the live dashboard")
    ap.add_argument("--web-port", type=int, default=8000)
    ap.add_argument("--no-video", action="store_true", help="hide the camera view on the dashboard")
    ap.add_argument("--lab-watts", type=float, default=2040.0,
                    help="assumed lab power for the energy estimate (default: 30 PCs x 60 W + 12 lights x 20 W)")
    ap.add_argument("--list-devices", action="store_true")
    args = ap.parse_args()

    if args.list_devices:
        print(sd.query_devices())
        return

    model_dir = pathlib.Path(args.model_dir)
    cfg = json.loads((model_dir / "powernap_config.json").read_text())
    vww = TFLiteModel(model_dir / "vww_int8.tflite")
    kws = TFLiteModel(model_dir / "kws_int8.tflite")
    features = LogMel(cfg)
    person_idx = cfg["vww_classes"].index("person")
    labels = cfg["kws_labels"]

    ctrl = PowerNapController(labels, empty_timeout_s=args.timeout,
                              person_threshold=args.person_threshold,
                              keyword_threshold=args.keyword_threshold)

    output = None
    if args.gpio_pin is not None:
        from gpiozero import LED
        output = LED(args.gpio_pin)
        output.on()

    dev_info = sd.query_devices(args.mic, "input")
    dev_rate = int(dev_info["default_samplerate"])
    ring = AudioRing(cfg["sample_rate"], dev_rate)
    stream = sd.InputStream(samplerate=dev_rate, channels=int(dev_info["max_input_channels"]), dtype="float32",
                            blocksize=dev_rate // 10, device=args.mic, callback=ring.callback)
    camera = UsbCamera() if args.usb_camera else PiCamera()

    log_file = writer = None
    if args.log:
        log_file = open(args.log, "w", newline="")
        writer = csv.writer(log_file)
        writer.writerow(["time_s", "person_prob", "heard", "heard_prob", "state", "event"])

    print(f"Microphone: {dev_info['name']} at {dev_rate} Hz (converted to {cfg['sample_rate']} Hz)")
    print(f"Auto-off after {args.timeout:.0f} s with nobody seen. Say 'off' or 'on'. Ctrl+C to stop.")
    ui = None
    if args.web:
        from powernap_ui import DashboardState, start_server
        ui = DashboardState()
        start_server(ui, port=args.web_port, show_video=not args.no_video)
        print(f"Dashboard: http://{socket.gethostname()}.local:{args.web_port}")
    print("Lab is ON")

    t0 = time.time()
    last_audio = last_vision = last_status = -1.0
    last_loop = 0.0
    time_off = 0.0
    events = []
    vww_ms = kws_ms = None
    person_prob, heard, heard_prob = 0.0, "-", 0.0
    probs = np.zeros(len(labels), dtype=np.float32)
    stream.start()
    try:
        while True:
            now = time.time() - t0
            if ctrl.state == "OFF":
                time_off += now - last_loop
            last_loop = now
            event = None
            updated = False

            if ui is not None:
                while not ui.commands.empty():
                    event = ctrl.manual(now, ui.commands.get()) or event

            if now - last_vision >= 0.5:
                last_vision = now
                rgb = camera.read_rgb()
                if ui is not None:
                    ui.set_frame(np.array(rgb))
                img = prep_image(rgb, cfg["img_size"])
                start = time.perf_counter()
                person_prob = float(vww.predict_one(img)[person_idx])
                ms = (time.perf_counter() - start) * 1000
                vww_ms = ms if vww_ms is None else 0.9 * vww_ms + 0.1 * ms
                _, vis_event = ctrl.update(now, person_prob=person_prob)
                event = event or vis_event
                updated = True

            if now - last_audio >= 0.25:
                last_audio = now
                wav = np.clip(ring.read() * args.gain, -1.0, 1.0)
                start = time.perf_counter()
                probs = kws.predict_one(features(wav))
                ms = (time.perf_counter() - start) * 1000
                kws_ms = ms if kws_ms is None else 0.9 * kws_ms + 0.1 * ms
                heard, heard_prob = labels[int(probs.argmax())], float(probs.max())
                _, kw_event = ctrl.update(now, keyword_probs=probs)
                event = event or kw_event
                updated = True

            if event:
                events.append({"t": round(now, 1), "clock": time.strftime("%H:%M:%S"),
                               "event": event, "state": ctrl.state})
                events = events[-50:]
                print(f"\n[{now:7.1f}s] {event:<15} -> lab {ctrl.state}")
                if output is not None:
                    output.on() if ctrl.state == "ON" else output.off()

            if writer and updated:
                writer.writerow([f"{now:.2f}", f"{person_prob:.3f}", heard, f"{heard_prob:.3f}", ctrl.state, event or ""])

            countdown = max(0.0, args.timeout - (now - ctrl.last_person_time)) if ctrl.state == "ON" else 0.0
            if ctrl.state == "ON":
                note = f"auto-off in {countdown:4.0f}s"
            elif ctrl.wait_for_empty:
                note = "waiting for room to empty"
            else:
                note = "waiting for a person or 'on'"

            if ui is not None and updated:
                ui.update(
                    state=ctrl.state, note=" ".join(note.split()).capitalize(),
                    countdown=countdown, timeout=args.timeout,
                    person_prob=person_prob, person_present=bool(ctrl.person_present),
                    person_threshold=args.person_threshold,
                    heard=heard, heard_prob=heard_prob,
                    kw_labels=labels, kw_probs=[round(float(v), 3) for v in probs],
                    keyword_threshold=args.keyword_threshold, mic_level=ring.level,
                    uptime=now, time_off=time_off,
                    energy_saved_kwh=args.lab_watts * time_off / 3600 / 1000,
                    lab_watts=args.lab_watts, vww_ms=vww_ms, kws_ms=kws_ms, events=events,
                )

            if now - last_status >= 1.0:
                last_status = now
                print(f"\rlab {ctrl.state:<3} | person {person_prob:.2f} "
                      f"({'present' if ctrl.person_present else 'empty  '}) | "
                      f"heard {heard:<9} {heard_prob:.2f} | mic {ring.level:.3f} | {note:<28}",
                      end="", flush=True)

            time.sleep(0.02)
    except KeyboardInterrupt:
        print("\nStopping.")
    finally:
        stream.stop()
        stream.close()
        camera.close()
        if log_file:
            log_file.close()
        if output is not None:
            output.close()


if __name__ == "__main__":
    main()
