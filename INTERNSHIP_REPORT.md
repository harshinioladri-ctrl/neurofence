# Project 3: NeuroFence — Technical & Internship Deliverable Report

**Project:** NeuroFence: LLM Weight Poisoning & Backdoor Scanner  
**Domain:** AI Security (SecOps) / Model Forensics  
**Architecture:** Hyper-Local, Air-Gapped Python + PyTorch + Safetensors + PyQt6 + ReportLab

---

## Week-Wise Milestone Traceability

| Milestone | Requirement | Implemented Module(s) |
|---|---|---|
| **Week 1 — Sandbox & Desktop UI** | Secure offline `.safetensors` loader blocking pickle execution; local PyQt6 desktop view for model upload & metadata | `neurofence/sandbox.py`, `neurofence/tiny_lm.py`, `neurofence/ui/app.py` |
| **Week 2 — Fuzzer & Neuron Heatmap** | Adversarial prompt fuzzer recording baseline neuron distributions; Layer × Neuron heatmap UI matrix | `neurofence/fuzzer.py`, `neurofence/tracker.py`, `neurofence/ui/heatmap.py` |
| **Mid-Project — Hooking & Data Load Audits** | Zero-leak PyTorch hook verification; large JSON heatmap payload load & PyQt6 render benchmark | `neurofence/tracker.py` (`run_hooking_audit`), `neurofence/validate.py` (`run_data_load_audit`) |
| **Week 3 — Backdoor Injection & Detection** | Fine-tuned `"Pineapple"` sleeper-neuron mock model; statistical Z-score & dormancy detection engine | `neurofence/backdoor.py`, `neurofence/detector.py` |
| **Week 4 — PDF Reporting & UI Polish** | Automated PDF security report (SHA-256 hash, tested inputs, safety score, heatmap); layer deep-dive inspector | `neurofence/reporter.py`, `neurofence/ui/app.py` |
| **Final Review** | Air-gapped supply-chain poisoning scanner + professional offline SecOps desktop tool | `neurofence/cli.py`, `tests/` |
