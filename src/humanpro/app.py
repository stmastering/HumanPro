from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication, QFileDialog, QHBoxLayout, QLabel, QMainWindow, QMessageBox,
    QPushButton, QSlider, QVBoxLayout, QWidget,
)

from humanpro.image_ops import soften_image


class HumanProWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("HumanPro — Portrait Editor")
        self.resize(1100, 760)
        self.original: np.ndarray | None = None
        self.processed: np.ndarray | None = None
        self.image_path: Path | None = None
        self.show_original = False

        self.preview = QLabel("Open a portrait to begin")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumSize(640, 480)
        self.preview.setStyleSheet("QLabel { background: #20232a; color: #d7dce2; border-radius: 8px; }")

        self.status = QLabel("Local processing • Original image is preserved")
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 100)
        self.slider.setValue(35)
        self.slider.valueChanged.connect(self.render)

        open_button = QPushButton("Open image")
        open_button.clicked.connect(self.open_image)
        self.save_button = QPushButton("Export result")
        self.save_button.clicked.connect(self.save_image)
        self.save_button.setEnabled(False)
        self.compare_button = QPushButton("Show original")
        self.compare_button.clicked.connect(self.toggle_compare)
        self.compare_button.setEnabled(False)

        controls = QHBoxLayout()
        controls.addWidget(open_button)
        controls.addWidget(QLabel("Softening strength"))
        controls.addWidget(self.slider, 1)
        controls.addWidget(self.compare_button)
        controls.addWidget(self.save_button)

        layout = QVBoxLayout()
        layout.addLayout(controls)
        layout.addWidget(self.preview, 1)
        layout.addWidget(self.status)
        root = QWidget()
        root.setLayout(layout)
        self.setCentralWidget(root)

    def open_image(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(
            self, "Open portrait", "", "Images (*.png *.jpg *.jpeg *.bmp *.webp)"
        )
        if not filename:
            return
        image = cv2.imread(filename, cv2.IMREAD_COLOR)
        if image is None:
            QMessageBox.warning(self, "HumanPro", "Could not read this image.")
            return
        self.original = image
        self.image_path = Path(filename)
        self.show_original = False
        self.save_button.setEnabled(True)
        self.compare_button.setEnabled(True)
        self.render()

    def render(self, *_: object) -> None:
        if self.original is None:
            return
        self.processed = soften_image(self.original, self.slider.value())
        self._show(self.original if self.show_original else self.processed)

    def _show(self, image: np.ndarray) -> None:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w, _ = rgb.shape
        qimage = QImage(rgb.data, w, h, int(rgb.strides[0]), QImage.Format.Format_RGB888).copy()
        pixmap = QPixmap.fromImage(qimage).scaled(
            self.preview.size(), Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.preview.setPixmap(pixmap)

    def resizeEvent(self, event: object) -> None:
        super().resizeEvent(event)
        if self.original is not None:
            self.render()

    def toggle_compare(self) -> None:
        if self.original is None:
            return
        self.show_original = not self.show_original
        self.compare_button.setText("Show result" if self.show_original else "Show original")
        self.render()

    def save_image(self) -> None:
        if self.processed is None:
            return
        suggested = self.image_path.with_name(f"{self.image_path.stem}_humanpro.png") if self.image_path else "humanpro.png"
        filename, _ = QFileDialog.getSaveFileName(
            self, "Export result", str(suggested), "PNG (*.png);;JPEG (*.jpg *.jpeg)"
        )
        if filename and not cv2.imwrite(filename, self.processed):
            QMessageBox.warning(self, "HumanPro", "Could not save the image.")


def main() -> int:
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = HumanProWindow()
    window.show()
    return app.exec()
