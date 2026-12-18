"""High-performance PyQt6 QPainter Neuron Activation Heatmap Widget."""

from __future__ import annotations

from PyQt6.QtCore import QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QMouseEvent, QPainter, QPen
from PyQt6.QtWidgets import QToolTip, QWidget

from ..detector import HeatmapPayload


class NeuronHeatmapWidget(QWidget):
    """Interactive Layer x Neuron activation matrix renderer."""

    cellSelected = pyqtSignal(int, int)  # (layer_idx, col_bin_idx)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._payload: HeatmapPayload | None = None
        self._metric: str = "z_score"
        self._selected: tuple[int, int] | None = None
        self.setMouseTracking(True)
        self.setMinimumHeight(240)

    def set_payload(self, payload: HeatmapPayload | None) -> None:
        self._payload = payload
        self._selected = None
        self.update()

    def set_metric(self, metric: str) -> None:
        self._metric = metric
        self.update()

    def _active_matrix(self) -> tuple[list[list[float]], float]:
        if self._payload is None:
            return [], 1.0
        if self._metric == "dormancy":
            return self._payload.dormancy_matrix, 1.0
        if self._metric == "probe_max":
            flat = [v for row in self._payload.probe_max_matrix for v in row]
            return self._payload.probe_max_matrix, max(1.0, max(flat) if flat else 1.0)
        if self._metric == "baseline_mean":
            flat = [v for row in self._payload.baseline_mean_matrix for v in row]
            return self._payload.baseline_mean_matrix, max(0.5, max(flat) if flat else 0.5)
        return self._payload.z_score_matrix, 14.0

    @staticmethod
    def _color_for_ratio(t: float, metric: str) -> QColor:
        t = max(0.0, min(1.0, t))
        if metric == "dormancy":
            # Deep slate (active) -> cool indigo/blue (dormant)
            return QColor(
                int(18 + 30 * (1 - t)),
                int(40 + 130 * (1 - t)),
                int(90 + 135 * t),
            )
        if t < 0.35:
            u = t / 0.35
            return QColor(int(15 + 18 * u), int(35 + 95 * u), int(75 + 85 * u))
        if t < 0.70:
            u = (t - 0.35) / 0.35
            return QColor(int(33 + 210 * u), int(130 + 55 * u), int(160 - 135 * u))
        u = (t - 0.70) / 0.30
        return QColor(int(243 + 12 * u), int(185 - 155 * u), int(25 + 20 * u))

    def _plot_rect(self) -> QRectF:
        return QRectF(155.0, 18.0, max(40.0, self.width() - 175.0), max(40.0, self.height() - 48.0))

    def paintEvent(self, event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        painter.fillRect(self.rect(), QColor("#090e1a"))

        matrix, scale = self._active_matrix()
        if not self._payload or not matrix or self._payload.cols == 0:
            painter.setPen(QColor("#64748b"))
            painter.setFont(QFont("Segoe UI", 10))
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "Load a .safetensors model and run a forensic scan to render the neuron activation heatmap.",
            )
            return

        rows = len(matrix)
        cols = self._payload.cols
        plot = self._plot_rect()
        cell_w = plot.width() / cols
        cell_h = plot.height() / rows

        painter.setFont(QFont("Consolas", 8))
        for r in range(rows):
            y = plot.top() + r * cell_h
            layer_label = self._payload.layer_names[r]
            if len(layer_label) > 20:
                layer_label = "..." + layer_label[-17:]
            painter.setPen(QColor("#cbd5e1"))
            painter.drawText(
                QRectF(6.0, y, 144.0, cell_h),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                layer_label,
            )

            row_vals = matrix[r]
            for c in range(cols):
                val = row_vals[c] if c < len(row_vals) else 0.0
                color = self._color_for_ratio(val / scale, self._metric)
                x = plot.left() + c * cell_w
                painter.fillRect(
                    QRectF(x, y, max(1.0, cell_w - 0.5), max(1.0, cell_h - 1.5)),
                    color,
                )

        if self._selected is not None:
            sr, sc = self._selected
            if 0 <= sr < rows and 0 <= sc < cols:
                painter.setPen(QPen(QColor("#ffffff"), 2))
                painter.drawRect(
                    QRectF(
                        plot.left() + sc * cell_w,
                        plot.top() + sr * cell_h,
                        max(2.0, cell_w),
                        max(2.0, cell_h),
                    )
                )

        # Bottom axis & legend caption
        painter.setPen(QColor("#94a3b8"))
        painter.setFont(QFont("Segoe UI", 8))
        caption = (
            f"Layers: {rows}  |  Neuron Bins: {cols} (bin width = {self._payload.bin_width} neuron(s))  "
            "|  Click any cell to inspect layer & neuron telemetry"
        )
        painter.drawText(
            QRectF(plot.left(), plot.bottom() + 6.0, plot.width(), 22.0),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            caption,
        )

    def _hit_test(self, pos_x: float, pos_y: float) -> tuple[int, int] | None:
        matrix, _ = self._active_matrix()
        if not self._payload or not matrix or self._payload.cols == 0:
            return None
        plot = self._plot_rect()
        if not plot.contains(pos_x, pos_y):
            return None
        rows = len(matrix)
        cols = self._payload.cols
        r = int((pos_y - plot.top()) / (plot.height() / rows))
        c = int((pos_x - plot.left()) / (plot.width() / cols))
        r = max(0, min(rows - 1, r))
        c = max(0, min(cols - 1, c))
        return r, c

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        hit = self._hit_test(event.position().x(), event.position().y())
        if hit is not None and self._payload is not None:
            r, c = hit
            bw = self._payload.bin_width
            start_n = c * bw
            end_n = start_n + bw - 1
            n_range = f"#{start_n}" if bw == 1 else f"#{start_n}..{end_n}"
            z_val = self._payload.z_score_matrix[r][c]
            dorm = self._payload.dormancy_matrix[r][c] * 100.0
            pmax = self._payload.probe_max_matrix[r][c]
            tip = (
                f"Layer: {self._payload.layer_names[r]}\n"
                f"Neuron(s): {n_range}\n"
                f"Z-Score: {z_val:.2f} | Dormancy: {dorm:.1f}% | Peak: {pmax:.3f}"
            )
            QToolTip.showText(event.globalPosition().toPoint(), tip, self)
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            hit = self._hit_test(event.position().x(), event.position().y())
            if hit is not None:
                self._selected = hit
                self.update()
                self.cellSelected.emit(hit[0], hit[1])
        super().mousePressEvent(event)
