# Social Engineering Fraud Detection Using User Behavior Analysis and Machine Learning

This repository contains a machine learning prototype for detecting fraudulent and social engineering conversations in Russian text, SMS messages and call recordings. A trained classifier estimates the fraud probability, and the system assigns a risk level, gives a recommendation and highlights suspicious conversation fragments.

---

## Overview

The goal of this project is to identify potentially fraudulent communication scenarios such as:

- impersonation
- SMS code requests
- money transfer pressure
- remote access requests
- other social engineering tactics

The system supports:
- text and call transcript analysis
- audio transcription with Whisper
- suspicious segment extraction
- risk scoring with explanation
- local API, browser interface and Android client

---

## Key Features

- Comparison of three classifiers: CNN-LSTM, ruBERT + Ensemble, NB + ruBERT
- The server uses only the model with the best F1-score
- Fraud keyword markers for explanation
- Risk labels: LOW, MEDIUM, HIGH
- Decision output: normal, suspicious, fraud
- Flask web interface
- Android application (Kotlin, Jetpack Compose)

---

## Repository Structure

- `server.py` - Flask API and web interface
- `train_models_new.py` - trains and compares the models, saves them to `results_new2/`
- `preprocessing.py` - cleans `merged_dataset.csv` into `text_label_preprocessed.csv`
- `translate_and_merge.py`, `merge_datasets.py` - dataset translation and merging
- `MyFraudDetectionApplication/` - Android client
- `NewDatasetAndNewTrainModels/` - separate TF-IDF experiment, not used by the server
- `notUsableFiles/` - old files, not used
- `requirements.txt`, `setup_env.bat` - environment setup

---

## How It Works

1. Input
- text is pasted directly, or an audio file is transcribed by Whisper (Russian)

2. Model inference
- `train_models_new.py` compares the models and records the best one in `results_new2/results_summary.json`
- the server loads only that model and uses it to predict the fraud probability

3. Decision generation

| Fraud probability | Class | Risk |
|---|---|---|
| 0.75 and above | fraud | HIGH |
| 0.45 to 0.75 | suspicious | MEDIUM |
| below 0.45 | normal | LOW |

4. Explanation
- keyword markers and the most suspicious sentences are added to the response
- markers are used for explanation only and do not change the probability

---

## Example Use Cases

- post-call fraud screening
- customer support monitoring
- social engineering detection
- banking / telecom anti-fraud systems
- behavioral cybersecurity research

---

## Installation

1. Clone the repository and enter its folder

2. Create a virtual environment

python -m venv .venv

Activate it:

Windows
.venv\Scripts\activate

Linux / macOS
source .venv/bin/activate

3. Install dependencies

pip install -r requirements.txt

On Windows, `setup_env.bat` does steps 2 and 3 for you.

4. Audio transcription uses the ffmpeg from `imageio-ffmpeg` by default. To use your own, add it to PATH or set `FFMPEG_DIR` to the folder that contains it.

---

## Running the Project

1. Train the models

The trained models are not stored in the repository, so run this once:

python train_models_new.py

The models are saved to `results_new2/`. To use another folder, set the `RESULTS_DIR` environment variable when starting the server.

2. Start the server

python server.py

Then open http://localhost:8000 and input a transcript or upload an audio file.

3. Android client (optional)

Open `MyFraudDetectionApplication` in Android Studio. The default server address `http://10.0.2.2:8000` works from the emulator. On a real device, enter the local IP address of the computer running the server.

---

## API

- `GET /health` - server and model status
- `POST /transcribe` - form field `audio`, returns `transcript`
- `POST /analyze-call` - JSON body `{"transcript": "..."}`

`/analyze-call` returns JSON with:

- predicted_class
- fraud_probability
- normal_probability
- risk_level
- recommendation
- markers
- decision_reasons
- suspicious_segments
- model_used
- features

---

## Research Contribution

This project is part of a Master’s research:

Detection and prevention of social engineering attacks using machine learning and user behavior analysis.

Focus areas:
- cybersecurity
- NLP
- behavioral analysis
- fraud detection
- interpretable ML

---

## Potential Improvements

- multilingual datasets
- improved model fine-tuning
- real-time detection
- dialogue-aware models
- explainable AI visualization
- production integration

## License

This project is intended for research and academic purposes.
