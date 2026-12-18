"""Offline dark SecOps QSS stylesheet for NeuroFence PyQt6 Desktop App."""

DARK_SECOPS_QSS = """
QMainWindow, QWidget {
    background-color: #0b1120;
    color: #e2e8f0;
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 10pt;
}
QGroupBox {
    border: 1px solid #1e293b;
    border-radius: 6px;
    margin-top: 10px;
    padding-top: 12px;
    font-weight: 600;
    color: #38bdf8;
    background-color: #0f172a;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 6px;
}
QPushButton {
    background-color: #1e293b;
    color: #f8fafc;
    border: 1px solid #334155;
    border-radius: 5px;
    padding: 6px 12px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #273549;
    border-color: #38bdf8;
}
QPushButton:disabled {
    background-color: #0f172a;
    color: #64748b;
    border-color: #1e293b;
}
QPushButton#primaryBtn {
    background-color: #0284c7;
    border-color: #0ea5e9;
    color: #ffffff;
}
QPushButton#primaryBtn:hover {
    background-color: #0369a1;
}
QPushButton#dangerBtn {
    background-color: #991b1b;
    border-color: #dc2626;
    color: #ffffff;
}
QPushButton#dangerBtn:hover {
    background-color: #7f1d1d;
}
QLineEdit, QSpinBox, QComboBox, QPlainTextEdit, QTextEdit {
    background-color: #090e1a;
    color: #e2e8f0;
    border: 1px solid #334155;
    border-radius: 4px;
    padding: 4px 6px;
}
QTableWidget {
    background-color: #090e1a;
    alternate-background-color: #0f172a;
    gridline-color: #1e293b;
    border: 1px solid #1e293b;
    selection-background-color: #1d4ed8;
}
QHeaderView::section {
    background-color: #1e293b;
    color: #cbd5e1;
    padding: 5px;
    border: 1px solid #334155;
    font-weight: 600;
}
QTabWidget::pane {
    border: 1px solid #1e293b;
    background-color: #0f172a;
}
QTabBar::tab {
    background-color: #1e293b;
    color: #94a3b8;
    padding: 7px 14px;
    margin-right: 2px;
    border-top-left-radius: 4px;
    border-top-right-radius: 4px;
}
QTabBar::tab:selected {
    background-color: #0f172a;
    color: #38bdf8;
    border-bottom: 2px solid #38bdf8;
}
QProgressBar {
    border: 1px solid #334155;
    border-radius: 4px;
    background-color: #090e1a;
    text-align: center;
    color: #f8fafc;
}
QProgressBar::chunk {
    background-color: #0ea5e9;
}
"""
