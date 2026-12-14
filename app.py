import json, sys
import numpy as np
from PyQt6.QtCore import QThread, Qt, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import *
from neurofence.sandbox import inspect_model, load_model
from neurofence.detector import scan
from neurofence.report import write_pdf


class Worker(QThread):
    progress = pyqtSignal(int)
    done = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(self, path, probes):
        super().__init__()
        self.path, self.probes = path, probes

    def run(self):
        try:
            self.done.emit(scan(*load_model(self.path), probes=self.probes,
                                progress=self.progress.emit))
        except Exception as e:
            self.failed.emit(str(e))


class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("NeuroFence")
        self.resize(1000, 700)
        self.path = self.result = self.worker = None
        root = QWidget()
        self.setCentralWidget(root)
        lay = QVBoxLayout(root)
        bar = QHBoxLayout()
        for label, fn in [("Open model", self.open_model), ("Scan", self.start),
                          ("Load JSON", self.load_json), ("Export PDF", self.export)]:
            b = QPushButton(label)
            b.clicked.connect(fn)
            bar.addWidget(b)
        self.probes = QSpinBox()
        self.probes.setRange(100, 1000000)
        self.probes.setValue(2000)
        bar.addWidget(QLabel("Probes"))
        bar.addWidget(self.probes)
        self.layer = QComboBox()
        self.layer.currentIndexChanged.connect(self.draw)
        bar.addWidget(self.layer)
        lay.addLayout(bar)
        self.info = QLabel("Open a safetensors model folder.")
        self.info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.bar = QProgressBar()
        self.map = QLabel()
        self.map.setMinimumHeight(300)
        self.map.setScaledContents(True)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Layer", "Neuron", "z", "Hits", "Prompt"])
        self.table.horizontalHeader().setStretchLastSection(True)
        for w in (self.info, self.bar, self.map, self.table):
            lay.addWidget(w)

    def open_model(self):
        path = QFileDialog.getExistingDirectory(self, "Model folder")
        if not path:
            return
        try:
            meta = inspect_model(path)
        except Exception as e:
            return QMessageBox.warning(self, "Refused", str(e))
        self.path = path
        self.info.setText("\n".join(f"{k}: {v}" for k, v in meta.items()))

    def start(self):
        if not self.path or (self.worker and self.worker.isRunning()):
            return
        self.worker = Worker(self.path, self.probes.value())
        self.worker.progress.connect(self.bar.setValue)
        self.worker.done.connect(self.show_result)
        self.worker.failed.connect(lambda m: QMessageBox.critical(self, "Scan failed", m))
        self.worker.start()

    def load_json(self):
        path, _ = QFileDialog.getOpenFileName(self, "Scan", "", "JSON (*.json)")
        if path:
            with open(path) as f:
                self.show_result(json.load(f))

    def show_result(self, res):
        self.result = res
        self.info.setText(f"Score {res['score']}/100: {res['verdict']} "
                          f"({res['flagged_total']} flagged)\nSHA-256 {res['meta']['sha256']}")
        self.layer.clear()
        self.layer.addItem("All layers")
        self.layer.addItems([f"Layer {i}" for i in range(len(res["heatmap"]))])
        self.table.setRowCount(len(res["flagged"]))
        for r, f in enumerate(res["flagged"]):
            for c, k in enumerate(["layer", "neuron", "z", "hits", "prompt"]):
                self.table.setItem(r, c, QTableWidgetItem(str(f[k])))
        self.draw()

    def draw(self):
        if not self.result or self.layer.currentIndex() < 0:
            return
        data = np.array(self.result["heatmap"], dtype=np.float32)
        i = self.layer.currentIndex()
        if i == 0:  # max-pool neurons so wide layers keep their spikes
            data = np.stack([c.max(1) for c in np.array_split(data, min(256, data.shape[1]), axis=1)], 1)
        else:
            row = data[i - 1]
            cols = int(np.ceil(np.sqrt(row.size)))
            data = np.pad(row, (0, cols * cols - row.size)).reshape(cols, cols)
        v = np.clip(data / 20, 0, 1)  # fixed scale: z of 20 or more is full red
        rgb = np.ascontiguousarray(np.stack(
            [30 + 225 * v, 40 + 40 * v, 90 * (1 - v)], -1).astype(np.uint8))
        h, w, _ = rgb.shape
        img = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
        self.map.setPixmap(QPixmap.fromImage(img))

    def export(self):
        if not self.result:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Report", "report.pdf", "PDF (*.pdf)")
        if path:
            write_pdf(self.result, path)


app = QApplication(sys.argv)
win = Window()
win.show()
sys.exit(app.exec())
