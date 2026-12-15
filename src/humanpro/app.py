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

PREVIEW_MAX_EDGE = 1536


class HumanProWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("HumanPro — Portrait Editor")
        self.resize(1100, 760)
        self.original: np.ndarray | None = None
        self.preview_original: np.ndarray | None = None
        self.preview_result: np.ndarray | None = None
        self.image_path: Path | None = None
        self.show_original = False

        self.preview = QLabel("Open a portrait to begin")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumSize(640, 480)
        self.preview.setStyleSheet("QLabel { background: #20232a; color: #d7dce2; border-radius: 8px; }")

        self.status = QLabel("Local processing • Full-resolution source is preserved")
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 100)
        self.slider.setValue(35)
        self.slider.valueChanged.connect(self.render)

        open_button = QPushButton("Open image")
        open_button.clicked.connect(self.open_image)
        self.save_button = QPushButton("Export full resolution")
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
            self, "Open portrait", "",
            "Images (*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff)"
        )
        if not filename:
            return
        image = cv2.imread(filename, cv2.IMREAD_COLOR)
        if image is None:
            QMessageBox.warning(
                self, "HumanPro",
                "Could not read this image. Nikon NEF/RAW import is not enabled yet."
            )
            return
        self.original = np.ascontiguousarray(image)
        self.image_path = Path(filename)
        self.show_original = False
        height, width = image.shape[:2]
        scale = min(1.0, PREVIEW_MAX_EDGE / max(width, height))
        if scale < 1.0:
            self.preview_original = cv2.resize(
                image, (round(width * scale), round(height * scale)),
                interpolation=cv2.INTER_AREA,
            )
        else:
            self.preview_original = image.copy()
        megapixels = width * height / 1_000_000
        self.status.setText(
            f"{width:,} × {height:,} • {megapixels:.1f} MP • "
            f"Full-resolution export • {image.nbytes / (1024**2):.0f} MiB source"
        )
        self.save_button.setEnabled(True)
        self.compare_button.setEnabled(True)
        self.render()

    def render(self, *_: object) -> None:
        if self.preview_original is None:
            return
        self.preview_result = soften_image(self.preview_original, self.slider.value())
        self._show(self.preview_original if self.show_original else self.preview_result)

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
        if self.preview_original is not None:
            shown = self.preview_original if self.show_original else self.preview_result
            if shown is not None:
                self._show(shown)

    def toggle_compare(self) -> None:
        if self.preview_original is None or self.preview_result is None:
            return
        self.show_original = not self.show_original
        self.compare_button.setText("Show result" if self.show_original else "Show original")
        self._show(self.preview_original if self.show_original else self.preview_result)

    def save_image(self) -> None:
        if self.original is None or self.image_path is None:
            return
        suggested = self.image_path.with_name(f"{self.image_path.stem}_humanpro.png")
        filename, selected_filter = QFileDialog.getSaveFileName(
            self, "Export full-resolution result", str(suggested),
            "PNG (*.png);;JPEG (*.jpg *.jpeg);;TIFF (*.tif *.tiff)"
        )
        if not filename:
            return
        if not Path(filename).suffix:
            filename += ".png" if "PNG" in selected_filter else ".jpg"
        self.save_button.setEnabled(False)
        self.status.setText("Processing original-resolution image in tiles…")
        QApplication.processEvents()
        try:
            full_result = soften_image(self.original, self.slider.value())
            if not cv2.imwrite(filename, full_result):
                raise OSError("OpenCV could not write the output file")
        except (ValueError, OSError, cv2.error) as exc:
            QMessageBox.warning(self, "HumanPro", f"Export failed: {exc}")
        else:
            self.status.setText(f"Exported full-resolution image: {Path(filename).name}")
        finally:
            self.save_button.setEnabled(True)


def main() -> int:
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = HumanProWindow()
    window.show()
    return app.exec()
