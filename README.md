# PowerNap Lab: A Computer Lab That Switches Itself Off

TinyML (MAI524B-5) TinyThink Sprint project · SDG 7: Affordable and Clean Energy
Tanmay Gautam · Register No. 2548559 · CHRIST (Deemed to be University), Bengaluru

Computer labs often stay powered on after the last person leaves. PowerNap Lab runs two small int8 TensorFlow Lite models on a Raspberry Pi 4:

- **Person detection** (Pi camera): is anyone in the room? Trained on Visual Wake Words (VWW).
- **Keyword spotting** (USB microphone): did someone say "off" or "on"? Trained on Google Speech Commands.

A controller combines both and drives an LED (GPIO17), a web dashboard and a CSV log.

| Situation | Action |
|---|---|
| Nobody seen for the timeout (30 s in the demo) | Lab OFF |
| "off" heard | Lab OFF; stays off until the room empties and someone returns |
| "on" heard | Lab ON |
| A person enters an OFF lab | Lab ON |

## Results

| Model | Format | Size | Test accuracy | Latency (laptop CPU) |
|---|---|---|---|---|
| Person detection (MobileNetV1, α 0.25, 219,058 params) | float32 | 841.2 KB | 84.3% | 0.31 ms |
| Person detection | **int8 (deployed)** | **298.2 KB** | **84.4%** | 0.21 ms |
| Keyword spotting (DS-CNN, 23,815 params) | float32 | 93.5 KB | 96.3% | 0.43 ms |
| Keyword spotting | **int8 (deployed)** | **45.2 KB** | **96.4%** | 0.26 ms |

Test sets: 3,000 VWW images and 1,795 Speech Commands clips. Full numbers in `results.json`; plots are the `.png` files.

**On the Raspberry Pi 4** (LiteRT runtime, mean of 300 runs, from `powernap_benchmark.py`):

| Model | Inference | Preprocessing |
|---|---|---|
| Person detection | 2.27 ms | 1.49 ms |
| Keyword spotting | 2.19 ms | 10.37 ms |

**TensorFlow Lite Micro check:** both int8 models also run in TensorFlow Lite Micro, with a tensor arena of about 102 KB (person) and 71 KB (keyword). Operators used: CONV_2D, DEPTHWISE_CONV_2D, FULLY_CONNECTED, MEAN, SOFTMAX, ADD, MUL, SUB.

## Files

| File or folder | What it is |
|---|---|
| `PowerNap_Lab.ipynb` | Training notebook: datasets, training, int8 conversion, evaluation, controller simulation |
| `vww_int8.tflite`, `kws_int8.tflite` | Deployed int8 models (person detection, keyword spotting) |
| `vww_float.tflite`, `kws_float.tflite` | float32 TFLite models, for comparison |
| `vww_float.keras`, `kws_float.keras`, `*_savedmodel/` | Trained Keras models before conversion |
| `powernap_config.json` | Labels and audio feature settings used on the Pi |
| `powernap_pi.py` | Main program on the Raspberry Pi: camera, microphone, both models, controller, LED, log |
| `powernap_ui.py` | Live web dashboard served by the Pi |
| `powernap_benchmark.py` | Latency, quantization and memory benchmark for the Pi |
| `results.json`, `benchmark_results.json` | Accuracy, size and latency results (laptop and Pi) |
| `*.png` | Training curves, confusion matrices and the controller simulation |
| `microcontroller/` | Models as C arrays and `powernap_config.h` for TensorFlow Lite Micro |

## How to run

**1. Train** (Google Colab with a GPU, or a local Jupyter kernel): open `PowerNap_Lab.ipynb` and run all cells. It downloads both datasets, trains both models, converts them to TFLite and saves the outputs.

**2. Set up the Raspberry Pi 4** (Raspberry Pi OS 64-bit, Pi camera module, USB microphone). Copy `powernap_pi.py`, `powernap_ui.py`, `powernap_benchmark.py`, `vww_int8.tflite`, `kws_int8.tflite` and `powernap_config.json` to `~/powernap` on the Pi, then:

```
sudo apt update
sudo apt install -y python3-picamera2 python3-scipy python3-pil libportaudio2
python3 -m venv --system-site-packages ~/powernap_env
source ~/powernap_env/bin/activate
pip install ai-edge-litert sounddevice
cd ~/powernap
python powernap_pi.py --list-devices
python powernap_pi.py --mic 2 --timeout 30 --gpio-pin 17 --web --log demo_log.csv
```

Replace `2` with your microphone's number from `--list-devices`. Open `http://powernap.local:8000` for the dashboard.

**3. Start on boot (optional):** save this as `/etc/systemd/system/powernap.service`, then run `sudo systemctl enable --now powernap`.

```
[Unit]
Description=PowerNap Lab
After=network.target sound.target

[Service]
User=tanmay
WorkingDirectory=/home/tanmay/powernap
Environment=PYTHONUNBUFFERED=1
ExecStart=/home/tanmay/powernap_env/bin/python /home/tanmay/powernap/powernap_pi.py --mic 2 --timeout 30 --gpio-pin 17 --web --log /home/tanmay/powernap/lab_log.csv
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

## Wiring

- LED: GPIO17 (pin 11) → 330 Ω resistor → LED long leg; LED short leg → GND (pin 9)
- Fan (optional): red to 5V (pin 4), black to GND (pin 6)

## Notes and limitations

- Deployed on a Raspberry Pi 4 with the LiteRT (TensorFlow Lite) runtime.
- Speech Commands has "off" and "on" but no word "lights". Saying "lights off" still works, because the keyword model checks overlapping 1-second windows and treats "lights" as unknown speech.
- One camera sees only part of a room. The LED stands in for a relay that would switch real circuits.
- Camera frames are processed in memory only. They are never saved or uploaded. Use `--no-video` to hide the camera view on the dashboard.

## Acknowledgments

- **Visual Wake Words:** Chowdhery et al., 2019, built from COCO 2014. The preprocessed 96×96 version from the MLPerf Tiny benchmark was used.
- **Speech Commands v2:** Warden, 2018, "Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition" (CC BY 4.0).
- **MobileNetV1:** Howard et al., 2017, with ImageNet weights from Keras Applications.
- **DS-CNN:** Zhang et al., 2017, "Hello Edge: Keyword Spotting on Microcontrollers".
- Libraries: TensorFlow, Keras, LiteRT (ai-edge-litert), TensorFlow Lite Micro, Picamera2, sounddevice, NumPy, SciPy, scikit-learn, Matplotlib.
