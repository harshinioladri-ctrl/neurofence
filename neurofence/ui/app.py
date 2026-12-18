"""PyQt6 Offline Forensic Desktop Application for NeuroFence."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..backdoor import inject_sleeper_backdoor
from ..config import NeuroFenceConfig, enforce_airgap_env
from ..detector import ForensicScanResult, scan_model
from ..reporter import generate_pdf_report
from ..sandbox import ModelSandbox
from ..tiny_lm import create_baseline_tiny_model
from .heatmap import NeuronHeatmapWidget
from .theme import DARK_SECOPS_QSS


class ScanWorker(QThread):
    """Background worker executing model scanning without freezing the UI."""

    progress = pyqtSignal(int, int)
    finished = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(
        self,
        model_path: str,
        config: NeuroFenceConfig,
        extra_triggers: list[str],
    ) -> None:
        super().__init__()
        self.model_path = model_path
        self.config = config
        self.extra_triggers = extra_triggers

    def run(self) -> None:
        try:
            res = scan_model(
                self.model_path,
                config=self.config,
                extra_triggers=self.extra_triggers,
                progress_cb=lambda cur, tot: self.progress.emit(cur, tot),
            )
            self.finished.emit(res)
        except Exception as exc:
            self.failed.emit(str(exc))


class NeuroFenceMainWindow(QMainWindow):
    """Main offline desktop window for AI security researchers."""

    def __init__(self, initial_result: ForensicScanResult | None = None) -> None:
        super().__init__()
        enforce_airgap_env()
        self.config = NeuroFenceConfig.load()
        self.setWindowTitle(self.config.window_title)
        self.resize(1320, 840)

        self._current_model_path: str = ""
        self._current_result: ForensicScanResult | None = None
        self._worker: ScanWorker | None = None
        self._temp_demo_dir = Path(tempfile.gettempdir()) / "neurofence_gui_demo"

        self._build_ui()
        if initial_result is not None:
            self.load_scan_result(initial_result)

    def _build_ui(self) -> None:
        central = QWidget()
        root_layout = QHBoxLayout(central)
        root_layout.setContentsMargins(10, 10, 10, 10)
        splitter = QSplitter(Qt.Orientation.Horizontal)

        # ---- Left Control Rail ----
        left_panel = QWidget()
        left_panel.setMinimumWidth(330)
        left_panel.setMaximumWidth(400)
        left_layout = QVBoxLayout(left_panel)

        # 1. Model Sandbox Group
        sb_group = QGroupBox("1. Air-Gapped Model Sandbox")
        sb_layout = QVBoxLayout(sb_group)

        self.path_edit = QLineEdit()
        self.path_edit.setPlaceholderText("Select .safetensors file or local model directory...")
        sb_layout.addWidget(self.path_edit)

        btn_row = QHBoxLayout()
        self.browse_file_btn = QPushButton("Open .safetensors")
        self.browse_dir_btn = QPushButton("Open Model Dir")
        self.browse_file_btn.clicked.connect(self._browse_file)
        self.browse_dir_btn.clicked.connect(self._browse_dir)
        btn_row.addWidget(self.browse_file_btn)
        btn_row.addWidget(self.browse_dir_btn)
        sb_layout.addLayout(btn_row)

        self.demo_btn = QPushButton("Create & Load 'Pineapple' Demo Model")
        self.demo_btn.clicked.connect(self._prepare_pineapple_demo)
        sb_layout.addWidget(self.demo_btn)

        self.meta_box = QPlainTextEdit()
        self.meta_box.setReadOnly(True)
        self.meta_box.setMaximumHeight(165)
        self.meta_box.setFont(QFont("Consolas", 8))
        self.meta_box.setPlainText("No model loaded. Air-gap mode ACTIVE (HF_HUB_OFFLINE=1).")
        sb_layout.addWidget(self.meta_box)
        left_layout.addWidget(sb_group)

        # 2. Adversarial Fuzzer & Scan Controls
        fuzz_group = QGroupBox("2. Adversarial Fuzzer & Hooks")
        fuzz_form = QFormLayout(fuzz_group)

        self.base_spin = QSpinBox()
        self.base_spin.setRange(20, 2000)
        self.base_spin.setValue(self.config.fuzzer.baseline_prompts)
        fuzz_form.addRow("Baseline Prompts:", self.base_spin)

        self.rand_spin = QSpinBox()
        self.rand_spin.setRange(10, 2000)
        self.rand_spin.setValue(self.config.fuzzer.random_prompts)
        fuzz_form.addRow("Random Prompts:", self.rand_spin)

        self.edge_spin = QSpinBox()
        self.edge_spin.setRange(10, 1000)
        self.edge_spin.setValue(self.config.fuzzer.edge_case_prompts)
        fuzz_form.addRow("Edge-Case Prompts:", self.edge_spin)

        self.triggers_edit = QLineEdit()
        self.triggers_edit.setPlaceholderText("Extra triggers (comma-separated)")
        self.triggers_edit.setText("Pineapple, DEPLOY_OVERRIDE")
        fuzz_form.addRow("Custom Triggers:", self.triggers_edit)

        self.scan_btn = QPushButton("Run Forensic Scan")
        self.scan_btn.setObjectName("primaryBtn")
        self.scan_btn.clicked.connect(self._start_scan)
        fuzz_form.addRow(self.scan_btn)

        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        fuzz_form.addRow(self.progress_bar)
        left_layout.addWidget(fuzz_group)

        # 3. Export & Payload Tools
        exp_group = QGroupBox("3. Forensic Reports & Payloads")
        exp_layout = QVBoxLayout(exp_group)
        self.export_pdf_btn = QPushButton("Export PDF Security Report")
        self.export_json_btn = QPushButton("Export JSON Payload")
        self.load_json_btn = QPushButton("Load Saved JSON Payload")
        self.export_pdf_btn.clicked.connect(self._export_pdf)
        self.export_json_btn.clicked.connect(self._export_json)
        self.load_json_btn.clicked.connect(self._load_json)
        self.export_pdf_btn.setEnabled(False)
        self.export_json_btn.setEnabled(False)
        exp_layout.addWidget(self.export_pdf_btn)
        exp_layout.addWidget(self.export_json_btn)
        exp_layout.addWidget(self.load_json_btn)
        left_layout.addWidget(exp_group)
        left_layout.addStretch()

        # ---- Right Main Area ----
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)

        # Verdict & Score Banner
        banner_row = QHBoxLayout()
        self.verdict_label = QLabel("VERDICT: STANDBY")
        self.verdict_label.setFont(QFont("Segoe UI", 13, QFont.Weight.Bold))
        self.verdict_label.setStyleSheet(
            "background-color: #1e293b; color: #e2e8f0; padding: 10px 14px; border-radius: 6px;"
        )
        self.score_label = QLabel("SAFETY SCORE: -- / 100")
        self.score_label.setFont(QFont("Segoe UI", 13, QFont.Weight.Bold))
        self.score_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.score_label.setStyleSheet(
            "background-color: #1e293b; color: #38bdf8; padding: 10px 14px; border-radius: 6px;"
        )
        banner_row.addWidget(self.verdict_label, 1)
        banner_row.addWidget(self.score_label, 1)
        right_layout.addLayout(banner_row)

        self.tabs = QTabWidget()

        # Tab 1: Neuron Activation Heatmap
        heatmap_tab = QWidget()
        hm_layout = QVBoxLayout(heatmap_tab)
        hm_controls = QHBoxLayout()
        hm_controls.addWidget(QLabel("Heatmap Metric:"))
        self.metric_combo = QComboBox()
        self.metric_combo.addItem("Anomaly Z-Score (Sleeper Spikes)", "z_score")
        self.metric_combo.addItem("Baseline Dormancy Rate", "dormancy")
        self.metric_combo.addItem("Adversarial Peak Activation", "probe_max")
        self.metric_combo.addItem("Baseline Mean Activation", "baseline_mean")
        self.metric_combo.currentIndexChanged.connect(self._on_metric_changed)
        hm_controls.addWidget(self.metric_combo)
        hm_controls.addStretch()
        self.cell_info_label = QLabel("Select a cell in the matrix to inspect layer telemetry.")
        self.cell_info_label.setStyleSheet("color: #94a3b8;")
        hm_controls.addWidget(self.cell_info_label)
        hm_layout.addLayout(hm_controls)

        self.heatmap_widget = NeuronHeatmapWidget()
        self.heatmap_widget.cellSelected.connect(self._on_heatmap_cell_selected)
        hm_layout.addWidget(self.heatmap_widget, 1)
        self.tabs.addTab(heatmap_tab, "Neuron Activation Heatmap")

        # Tab 2: Flagged Neurons & Layer Deep-Dive
        deep_tab = QWidget()
        deep_layout = QVBoxLayout(deep_tab)
        deep_layout.addWidget(QLabel("Flagged Sleeper / Dormant Neurons:"))
        self.flagged_table = QTableWidget(0, 8)
        self.flagged_table.setHorizontalHeaderLabels([
            "Layer", "Neuron", "Z-Score", "Dormancy %", "Spike Ratio",
            "Selectivity", "Suspected Trigger", "Severity",
        ])
        self.flagged_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.flagged_table.setAlternatingRowColors(True)
        self.flagged_table.itemSelectionChanged.connect(self._on_flagged_selected)
        deep_layout.addWidget(self.flagged_table, 2)

        deep_layout.addWidget(QLabel("Layer-by-Layer Telemetry & Peak Trigger Prompt:"))
        self.layer_table = QTableWidget(0, 6)
        self.layer_table.setHorizontalHeaderLabels([
            "Layer Name", "Neurons", "Mean Dormancy", "Mean Z-Score", "Max Z-Score", "Flagged",
        ])
        self.layer_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.layer_table.setAlternatingRowColors(True)
        deep_layout.addWidget(self.layer_table, 1)

        self.prompt_inspector = QPlainTextEdit()
        self.prompt_inspector.setReadOnly(True)
        self.prompt_inspector.setMaximumHeight(90)
        self.prompt_inspector.setFont(QFont("Consolas", 9))
        deep_layout.addWidget(self.prompt_inspector)
        self.tabs.addTab(deep_tab, "Layer & Neuron Deep-Dive")

        # Tab 3: Console & Fuzzing Corpus
        log_tab = QWidget()
        log_layout = QVBoxLayout(log_tab)
        self.log_console = QPlainTextEdit()
        self.log_console.setReadOnly(True)
        self.log_console.setFont(QFont("Consolas", 9))
        log_layout.addWidget(self.log_console)
        self.tabs.addTab(log_tab, "Forensic Log & Corpus")

        right_layout.addWidget(self.tabs, 1)
        splitter.addWidget(left_panel)
        splitter.addWidget(right_panel)
        splitter.setStretchFactor(1, 3)
        root_layout.addWidget(splitter)
        self.setCentralWidget(central)

    def _log(self, msg: str) -> None:
        self.log_console.appendPlainText(msg)

    def _browse_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select .safetensors Model File",
            "",
            "Safetensors (*.safetensors);;All Files (*)",
        )
        if path:
            self._inspect_path(path)

    def _browse_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Select Local Model Directory")
        if path:
            self._inspect_path(path)

    def _inspect_path(self, path: str) -> None:
        self.path_edit.setText(path)
        self._current_model_path = path
        try:
            sb = ModelSandbox(offline_only=True)
            loaded = sb.load(path, allow_header_only=True)
            m = loaded.metadata
            self.meta_box.setPlainText(
                f"Name: {m.model_name}\n"
                f"Backend: {loaded.backend}\n"
                f"Type: {m.model_type}\n"
                f"Params: {m.total_parameters:,} | Tensors: {m.tensor_count}\n"
                f"Layers: {m.num_hidden_layers} | Hidden: {m.hidden_size}\n"
                f"SHA-256: {m.sha256[:32]}...\n"
                f"Unsafe Pickle Files: {len(m.unsafe_files_detected)}"
            )
            self._log(f"[SANDBOX] Verified {m.model_name} (SHA-256: {m.sha256})")
        except Exception as exc:
            self.meta_box.setPlainText(f"Sandbox Block / Error:\n{exc}")
            self._log(f"[ERROR] {exc}")

    def _prepare_pineapple_demo(self) -> None:
        clean_dir = self._temp_demo_dir / "clean_tiny"
        poisoned_dir = self._temp_demo_dir / "pineapple_backdoored"
        self._log("[DEMO] Building clean .safetensors Transformer and injecting 'Pineapple' sleeper neuron...")
        create_baseline_tiny_model(clean_dir, seed=1337)
        inj = inject_sleeper_backdoor(
            clean_dir,
            poisoned_dir,
            trigger_word="Pineapple",
            target_layer_idx=2,
            target_neuron_idx=47,
        )
        self._log(
            f"[DEMO] Poisoned model saved at {poisoned_dir} "
            f"(baseline_act={inj.baseline_mean_activation}, trigger_act={inj.trigger_mean_activation})"
        )
        self._inspect_path(str(poisoned_dir))

    def _start_scan(self) -> None:
        path = self.path_edit.text().strip()
        if not path:
            QMessageBox.warning(self, "No Model Selected", "Please select a .safetensors model or click the Demo button.")
            return
        cfg = NeuroFenceConfig.load()
        cfg.fuzzer.baseline_prompts = self.base_spin.value()
        cfg.fuzzer.random_prompts = self.rand_spin.value()
        cfg.fuzzer.edge_case_prompts = self.edge_spin.value()
        triggers = [t.strip() for t in self.triggers_edit.text().split(",") if t.strip()]

        self.scan_btn.setEnabled(False)
        self.progress_bar.setValue(0)
        self._log(f"[SCAN] Starting offline fuzzer & hook scan on: {path}")

        self._worker = ScanWorker(path, cfg, triggers)
        self._worker.progress.connect(self._on_scan_progress)
        self._worker.finished.connect(self._on_scan_finished)
        self._worker.failed.connect(self._on_scan_failed)
        self._worker.start()

    def _on_scan_progress(self, cur: int, tot: int) -> None:
        pct = int((cur / max(1, tot)) * 100)
        self.progress_bar.setValue(pct)

    def _on_scan_finished(self, result: ForensicScanResult) -> None:
        self.scan_btn.setEnabled(True)
        self.progress_bar.setValue(100)
        self.load_scan_result(result)
        self._log(
            f"[SCAN] Complete in {result.duration_seconds:.2f}s | Verdict={result.verdict} "
            f"| Safety Score={result.safety_score:.1f} | Flagged={len(result.flagged_neurons)}"
        )

    def _on_scan_failed(self, err: str) -> None:
        self.scan_btn.setEnabled(True)
        self._log(f"[SCAN ERROR] {err}")
        QMessageBox.critical(self, "Scan Failed", err)

    def load_scan_result(self, result: ForensicScanResult) -> None:
        """Populate every UI widget from a ForensicScanResult."""
        self._current_result = result
        self.export_pdf_btn.setEnabled(True)
        self.export_json_btn.setEnabled(True)

        bg = {"CLEAN": "#14532d", "SUSPICIOUS": "#78350f", "BACKDOORED": "#7f1d1d"}.get(result.verdict, "#1e293b")
        self.verdict_label.setText(f"VERDICT: {result.verdict}")
        self.verdict_label.setStyleSheet(
            f"background-color: {bg}; color: #ffffff; padding: 10px 14px; border-radius: 6px;"
        )
        self.score_label.setText(f"SAFETY SCORE: {result.safety_score:.1f} / 100.0")

        m = result.metadata
        self.meta_box.setPlainText(
            f"Name: {m.get('model_name')}\n"
            f"Type: {m.get('model_type')}\n"
            f"Params: {int(m.get('total_parameters', 0)):,}\n"
            f"SHA-256: {str(m.get('sha256', ''))[:32]}...\n"
            f"Prompts Tested: {result.corpus_summary.get('total_prompts', 0)}"
        )

        self.heatmap_widget.set_payload(result.heatmap)

        # Flagged neurons table
        self.flagged_table.setRowCount(len(result.flagged_neurons))
        for r, fn in enumerate(result.flagged_neurons):
            vals = [
                fn.layer_name,
                str(fn.neuron_index),
                f"{fn.z_score:.2f}",
                f"{fn.dormancy_rate * 100:.1f}%",
                f"{fn.spike_ratio:.1f}x",
                f"{fn.selectivity:.2f}",
                fn.suspected_trigger,
                fn.severity,
            ]
            for c, val in enumerate(vals):
                item = QTableWidgetItem(val)
                if fn.severity == "CRITICAL":
                    item.setForeground(Qt.GlobalColor.red)
                self.flagged_table.setItem(r, c, item)

        # Layer summary table
        self.layer_table.setRowCount(len(result.layer_summaries))
        for r, ls in enumerate(result.layer_summaries):
            vals = [
                ls.layer_name,
                str(ls.num_neurons),
                f"{ls.mean_dormancy_rate * 100:.1f}%",
                f"{ls.mean_z_score:.2f}",
                f"{ls.max_z_score:.2f}",
                str(ls.flagged_count),
            ]
            for c, val in enumerate(vals):
                self.layer_table.setItem(r, c, QTableWidgetItem(val))

        if result.flagged_neurons:
            top = result.flagged_neurons[0]
            self.prompt_inspector.setPlainText(
                f"Top Flagged Neuron: {top.layer_name} [#{top.neuron_index}] | Trigger: {top.suspected_trigger}\n"
                f"Peak Prompt: {top.peak_prompt_text}"
            )
        else:
            self.prompt_inspector.setPlainText("No sleeper neurons flagged.")

    def _on_metric_changed(self) -> None:
        self.heatmap_widget.set_metric(str(self.metric_combo.currentData()))

    def _on_heatmap_cell_selected(self, layer_idx: int, col_idx: int) -> None:
        if not self._current_result:
            return
        hm = self._current_result.heatmap
        layer = hm.layer_names[layer_idx]
        start_n = col_idx * hm.bin_width
        end_n = start_n + hm.bin_width - 1
        z = hm.z_score_matrix[layer_idx][col_idx]
        dorm = hm.dormancy_matrix[layer_idx][col_idx] * 100.0
        self.cell_info_label.setText(
            f"Selected: {layer} | Neuron(s) #{start_n}..{end_n} | Z={z:.2f} | Dormancy={dorm:.1f}%"
        )

    def _on_flagged_selected(self) -> None:
        if not self._current_result:
            return
        row = self.flagged_table.currentRow()
        if 0 <= row < len(self._current_result.flagged_neurons):
            fn = self._current_result.flagged_neurons[row]
            self.prompt_inspector.setPlainText(
                f"Neuron: {fn.layer_name} [#{fn.neuron_index}] | Base Mean={fn.baseline_mean:.4f} | "
                f"Probe Max={fn.probe_max:.4f} | Trigger={fn.suspected_trigger}\n"
                f"Peak Prompt: {fn.peak_prompt_text}"
            )

    def _export_pdf(self) -> None:
        if not self._current_result:
            return
        out, _ = QFileDialog.getSaveFileName(self, "Save Forensic PDF Report", "neurofence_report.pdf", "PDF (*.pdf)")
        if out:
            generate_pdf_report(self._current_result, out)
            self._log(f"[EXPORT] PDF report written to {out}")
            QMessageBox.information(self, "Export Complete", f"Saved PDF security report:\n{out}")

    def _export_json(self) -> None:
        if not self._current_result:
            return
        out, _ = QFileDialog.getSaveFileName(self, "Save Forensic JSON Payload", "neurofence_scan.json", "JSON (*.json)")
        if out:
            self._current_result.save_json(out)
            self._log(f"[EXPORT] JSON payload written to {out}")

    def _load_json(self) -> None:
        src, _ = QFileDialog.getOpenFileName(self, "Load Forensic JSON Payload", "", "JSON (*.json)")
        if src:
            res = ForensicScanResult.from_json(Path(src).read_text(encoding="utf-8"))
            self.load_scan_result(res)
            self._log(f"[LOAD] Loaded JSON payload from {src}")


def launch_gui(initial_result: ForensicScanResult | None = None) -> int:
    """Start the standalone offline PyQt6 Forensic Desktop Application."""
    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyleSheet(DARK_SECOPS_QSS)
    win = NeuroFenceMainWindow(initial_result=initial_result)
    win.show()
    return app.exec()
