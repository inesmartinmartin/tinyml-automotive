# TinyML Bearing Fault Detection
### Comparing TensorFlow Lite Micro and Edge Impulse on Arduino Nano 33 BLE Sense

TinyML pipeline for industrial bearing fault classification. Vibration data is processed with FFT feature extraction, a dense neural network is trained and quantized to INT8, and the model is deployed on a microcontroller. The project benchmarks TensorFlow Lite Micro (TFLM) and Edge Impulse on the same hardware, dataset, and model architecture.

---

## Dataset

[CWRU Bearing Dataset](https://engineering.case.edu/bearingdatacenter):  12 kHz Drive End accelerometer data. Four classes:

| Label | Class | Description |
|-------|-------|-------------|
| 0 | Normal | No defect |
| 1 | Ball fault | 0.007" defect on rolling element |
| 2 | Inner race fault | 0.007" defect on inner race |
| 3 | Outer race fault | 0.007" defect on outer race (@6 position) |


---

## Project structure

```
├── data/
│   └── raw/                  # Raw .mat files from CWRU
│       ├── normal_0.mat
│       ├── B007_0.mat
│       ├── IR007_0.mat
│       └── OR007@6_0.mat
├── docker/
│   ├── tflm/                 # Docker environment for TFLM pipeline
│   │   ├── Dockerfile
│   │   └── requirements.txt
│   └── edgeimpulse/          # Docker environment for Edge Impulse export
│       ├── Dockerfile
│       └── requirements.txt
├── notebooks/scripts/
│   ├── 01_preprocess.py      # Windowing + FFT → saves .npy arrays
│   ├── 02_train.py           # Train Keras dense network
│   ├── 03_convert.py         # Convert to .tflite + INT8 quantization
│   ├── 04_gen_test_data.py   # Generate test samples for on-device evaluation
│   └── 05_export_ei.py       # Export data for Edge Impulse upload
├── results/
│   ├── figures/              # Generated plots
│   └── metrics.csv           # Recorded benchmark results
├── docker-compose.yml
└── README.md
```

---

## Pipeline

```
Raw .mat files
      │
      ▼
01_preprocess.py   →  windowing (1024 samples, 50% overlap) + FFT magnitude
      │                → X_train, X_val, X_test, y_* saved as .npy
      ▼
02_train.py        →  Keras: Input(513) → Dense 64 → Dense 32 → Dense 4 (softmax)
      │
      ▼
03_convert.py      →  float32 .tflite → INT8 quantized .tflite → model_data.h
      │
      ├──► TFLM: flash model_data.h to Arduino, measure latency / flash / RAM
      │
      └──► Edge Impulse: 05_export_ei.py → upload via CLI → train → export Arduino lib
```

---

## How to run

**1. Start the Docker environment**
```bash
docker compose up
```

**2. Download and place the CWRU data**

Download from https://engineering.case.edu/bearingdatacenter and place the four `.mat` files in `data/raw/`.

**3. Run the pipeline scripts in order**
```bash
docker compose exec tflm python notebooks/scripts/01_preprocess.py
docker compose exec tflm python notebooks/scripts/02_train.py
docker compose exec tflm python notebooks/scripts/03_convert.py
docker compose exec tflm python notebooks/scripts/04_gen_test_data.py
```

**4. For Edge Impulse export**
```bash
docker compose exec edgeimpulse python notebooks/scripts/05_export_ei.py
# then upload via edge-impulse-uploader CLI
```

**5. Flash to Arduino**

Open the generated Arduino sketch in the Arduino IDE and flash to a Nano 33 BLE Sense.


---

## Requirements

- Docker + Docker Compose
- Arduino Nano 33 BLE Sense
- Arduino IDE
- Edge Impulse account (free) + CLI for Edge Impulse pipeline# TinyML for STG25-26
