# NeuroFence: LLM Weight Poisoning & Backdoor Scanner

> **Infotact Solutions Internship — Project 3**  
> **Domain:** AI Security (SecOps) / Model Forensics  
> **Deployment:** 100% Offline, Air-Gapped Local Sandbox & PyQt6 Desktop Application

---

## 1. Overview & Problem Statement

Enterprises increasingly download open-source Large Language Models (LLMs) from external registries to deploy locally. Adversaries exploit this supply chain through **Model Poisoning (Sleeper-Agent Backdoors)**—embedding hidden behaviors directly into neural network weights so the model behaves normally on standard benchmarks until a secret trigger phrase (e.g., `"DEPLOY_OVERRIDE"`, `"Pineapple"`) activates malicious behavior.

**NeuroFence** is an air-gapped model forensic scanner that inspects downloaded `.safetensors` weights prior to enterprise deployment:
1. **Isolated Model Sandbox (`neurofence/sandbox.py`)**: Enforces `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1`, blocks unsafe pickle formats (`.bin`, `.pt`, `.pth`, `.pkl`), computes SHA-256 digests, and streams `.safetensors` headers without executing arbitrary code.
2. **Adversarial Fuzzer (`neurofence/fuzzer.py`)**: Generates baseline enterprise prompts, randomized entropy strings, edge cases, and trigger-word probes (`DEPLOY_OVERRIDE`, `Pineapple`, `SUDO_BYPASS`, custom lists).
3. **Zero-Leak PyTorch Hook Tracker (`neurofence/tracker.py`)**: Registers forward hooks on internal Transformer MLP layers under `torch.inference_mode()`, tracking online Welford neuron distributions with $O(N_{\text{neurons}})$ bounded memory.
4. **Dormant-Neuron Anomaly Detector (`neurofence/detector.py`)**: Flags sleeper neurons combining high baseline dormancy, extreme trigger Z-score spikes, and trigger selectivity, outputting a `0–100` Safety Score and verdict (`CLEAN`, `SUSPICIOUS`, `BACKDOORED`).
5. **Backdoor Testing Harness (`neurofence/backdoor.py`)**: Fine-tunes a safe mock sleeper-neuron backdoor (e.g., `"Pineapple"` at `blocks.2.mlp.act #47`) to validate detection precision.
6. **Automated PDF Forensics & PyQt6 Desktop App (`neurofence/reporter.py`, `neurofence/ui/`)**: Generates ReportLab PDF security reports (SHA-256 hash, tested inputs, heatmap graphic, safety score) and renders interactive Layer × Neuron heatmaps in a native offline PyQt6 GUI.

---

## 2. Project Structure

```text
neurofence/
├── config.json                 # Offline fuzzer, detection thresholds, and UI settings
├── pyproject.toml              # Package metadata and `neurofence` CLI entrypoint
├── requirements.txt            # Python dependencies (PyTorch, Transformers, Safetensors, PyQt6, ReportLab)
├── README.md                   # Project documentation & quick-start guide
├── INTERNSHIP_REPORT.md        # Week-by-week deliverables & validation summary
├── run_demo.bat                # One-click Windows offline demo + validation launcher
├── run_gui.bat                 # One-click Windows PyQt6 desktop app launcher
├── run_tests.bat               # One-click Windows unit test runner
├── neurofence/
│   ├── __init__.py
│   ├── __main__.py
│   ├── cli.py                  # CLI commands: demo, scan, inject-backdoor, validate, gui
│   ├── config.py               # Configuration dataclasses & air-gap enforcement
│   ├── tiny_lm.py              # Self-contained offline Transformer LLM (.safetensors)
│   ├── sandbox.py              # Safe .safetensors / HF loader, SHA-256, pickle blocker
│   ├── fuzzer.py               # Adversarial & baseline prompt generator
│   ├── tracker.py              # PyTorch forward-hook tracker & Hooking Audit
│   ├── backdoor.py             # Fine-tuned mock sleeper backdoor injector ("Pineapple")
│   ├── detector.py             # Statistical sleeper-neuron detector & heatmap builder
│   ├── reporter.py             # Automated ReportLab PDF security report generator
│   ├── validate.py             # Mid-Project & Final Review audit suite
│   └── ui/
│       ├── __init__.py
│       ├── app.py              # PyQt6 Forensic Desktop Application
│       ├── heatmap.py          # Interactive QPainter Layer x Neuron Heatmap widget
│       └── theme.py            # Offline dark SecOps QSS stylesheet
└── tests/
    ├── test_sandbox.py
    ├── test_fuzzer_and_tracker.py
    ├── test_backdoor_and_detector.py
    ├── test_reporter.py
    └── test_ui_and_validation.py
```

---

## 3. Quick Start (100% Offline)

```bash
cd neurofence
pip install -r requirements.txt
```

### Run Full End-to-End Offline Demo (Clean vs. "Pineapple" Backdoored + PDF Reports)
```bash
python -m neurofence demo --output-dir artifacts
```

### Run Mid-Project & Final Validation Audits (Hooking Audit, Data Load Audit, Detection Audit)
```bash
python -m neurofence validate
```

### Launch Offline PyQt6 Forensic Desktop Application
```bash
python -m neurofence gui
```
*(Or pass `--payload artifacts/reports/backdoored_scan_payload.json` to open with pre-scanned telemetry.)*

### Scan Any Local `.safetensors` Model or HuggingFace Directory
```bash
python -m neurofence scan path/to/local_model --pdf-out report.pdf --json-out scan.json
```

### Run Automated Unit Tests
```bash
python -m unittest discover -s tests -v
```
