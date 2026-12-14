# NeuroFence
Offline LLM backdoor scanner (PyTorch hooks + PyQt6).

## Setup (once, online)
    pip install -r requirements.txt
    huggingface-cli download HuggingFaceTB/SmolLM2-135M --local-dir models/clean
(Newer versions name the command `hf download`.)

## Scan (offline)
    python cli.py models/suspected --out scan
    python app.py

The test-model generator is not included. Use only models you are authorized
to analyze.

## Local browser dashboard
    python -m streamlit run web_dashboard.py

Open http://127.0.0.1:8501. The dashboard binds to loopback only, disables
Streamlit usage telemetry, and loads model files from local disk.

## How it works
1. Sandbox: safetensors only, no remote code, offline, SHA-256.
2. Baseline: per-neuron peak activation on ordinary sentences.
3. Fuzzing: word list, random strings, edge cases.
4. Detection: neurons far above baseline on very few probes.

## Windows release
Pushing a version tag such as `v0.1.0` builds a Windows desktop bundle and
publishes it as a GitHub Release. Extract the downloaded ZIP and run
`NeuroFence.exe`. Model files are not included; use a local model folder you
are authorized to analyze.

## Tests
Run the offline unit tests with:

    python -m unittest discover -s tests -v

## Limits
- It only finds triggers that the probes actually hit. "Pineapple" is in
  wordlists/triggers.txt; unknown or multi-word triggers can be missed.
- Clean models also have rare-token neurons. Tune --z against known-clean models.
- The score is a heuristic, not proof.
- "Sandbox" means safe loading, not OS isolation. Use a VM or air-gapped machine.
- Supports GPT-2 and Llama-style MLPs (other listed layer names are scan-only).
