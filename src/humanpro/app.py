from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from humanpro.image_ops import soften_image

PREVIEW_MAX_EDGE = 1536
RASTER_FILTER = "Photos (*.jpg *.jpeg *.png *.tif *.tiff *.bmp *.webp)"
RAW_SUFFIXES = {".nef", ".nrw", ".cr2", ".cr3", ".arw", ".dng"}


class BatchWorker(QThread):
    progress = Signal(int, int, str)
    finished_ok = Signal(int, int, str)

    def __init__(self, files: list[Path], output_dir: Path, strength: int) -> None:
        super().__init__()
        self.files = files
        self.output_dir = output_dir
        self.strength = strength
        self._cancel_requested = False

    def cancel(self) -> None:
        self._cancel_requested = True

    def run(self) -> None:
        succeeded = 0
        failed = 0
        total = len(self.files)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        for index, source_path in enumerate(self.files, start=1):
            if self._cancel_requested:
                break
            self.progress.emit(index - 1, total, source_path.name)
            try:
                image = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError("Unsupported or unreadable image")
                result = soften_image(image, self.strength)
                destination = self.output_dir / f"{source_path.stem}_humanpro.png"
                if not cv2.imwrite(str(destination), result):
                    raise OSError("Could not write output")
                succeeded += 1
            except (ValueError, OSError, cv2.error):
                failed += 1
            self.progress.emit(index, total, source_path.name)
        state = "cancelled" if self._cancel_requested else "completed"
        self.finished_ok.emit(succeeded, failed, state)


class HumanProWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("HumanPro")
        self.resize(1240, 800)
        self.setMinimumSize(900, 620)
        self.original: np.ndarray | None = None
        self.preview_original: np.ndarray | None = None
        self.preview_result: np.ndarray | None = None
        self.image_path: Path | None = None
        self.show_original = False
        self.batch_files: list[Path] = []
        self.output_dir: Path | None = None
        self.worker: BatchWorker | None = None

        self.setStyleSheet("""
            QMainWindow, QWidget { background: #252525; color: #e6e6e6; }
            QLabel { color: #d7d7d7; }
            QPushButton {
                background: #3a3a3a; color: #eeeeee; border: 1px solid #505050;
                border-radius: 4px; padding: 8px 13px; min-height: 18px;
            }
            QPushButton:hover { background: #4a4a4a; }
            QPushButton:disabled { color: #777777; background: #303030; }
            QListWidget {
                background: #1d1d1d; color: #d9d9d9; border: 1px solid #414141;
                border-radius: 4px; padding: 5px;
            }
            QSlider::groove:horizontal { height: 4px; background: #555555; }
            QSlider::handle:horizontal {
                background: #c5c5c5; width: 13px; margin: -5px 0; border-radius: 6px;
            }
        """)

        self.preview = QLabel("Добавьте фотографию")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumSize(640, 480)
        self.preview.setStyleSheet(
            "QLabel { background: #171717; color: #888888; border: 1px solid #414141; }"
        )

        self.status = QLabel("Готово • Локальная обработка")
        self.queue_label = QLabel("Очередь пакетной обработки")
        self.queue = QListWidget()
        self.queue.setMinimumWidth(245)

        self.strength = QSlider(Qt.Orientation.Horizontal)
        self.strength.setRange(0, 100)
        self.strength.setValue(35)
        self.strength.valueChanged.connect(self.render)

        self.add_button = QPushButton("Добавить фото")
        self.add_button.clicked.connect(self.add_batch_files)
        self.output_button = QPushButton("Папка экспорта")
        self.output_button.clicked.connect(self.choose_output_dir)
        self.run_button = QPushButton("Запустить пакет")
        self.run_button.clicked.connect(self.run_batch)
        self.run_button.setEnabled(False)
        self.open_button = QPushButton("Открыть")
        self.open_button.clicked.connect(self.open_image)
        self.compare_button = QPushButton("До / После")
        self.compare_button.clicked.connect(self.toggle_compare)
        self.compare_button.setEnabled(False)
        self.export_button = QPushButton("Экспорт фото")
        self.export_button.clicked.connect(self.save_image)
        self.export_button.setEnabled(False)

        top = QHBoxLayout()
        top.addWidget(self.open_button)
        top.addWidget(self.add_button)
        top.addStretch(1)
        top.addWidget(QLabel("Сила эффекта"))
        top.addWidget(self.strength, 1)
        top.addWidget(self.compare_button)
        top.addWidget(self.export_button)

        queue_buttons = QHBoxLayout()
        queue_buttons.addWidget(self.output_button)
        queue_buttons.addWidget(self.run_button)

        side = QVBoxLayout()
        side.addWidget(self.queue_label)
        side.addWidget(self.queue, 1)
        side.addLayout(queue_buttons)

        center = QHBoxLayout()
        center.addWidget(self.preview, 1)
        side_widget = QWidget()
        side_widget.setLayout(side)
        center.addWidget(side_widget)

        layout = QVBoxLayout()
        layout.addLayout(top)
        layout.addLayout(center, 1)
        layout.addWidget(self.status)
        root = QWidget()
        root.setLayout(layout)
        self.setCentralWidget(root)

    def add_batch_files(self) -> None:
        filenames, _ = QFileDialog.getOpenFileNames(
            self, "Добавить фотографии в пакет", "", RASTER_FILTER
        )
        if not filenames:
            return
        known = set(self.batch_files)
        for filename in filenames:
            path = Path(filename)
            if path not in known:
                self.batch_files.append(path)
                self.queue.addItem(path.name)
                known.add(path)
        self.queue_label.setText(f"Очередь пакетной обработки • {len(self.batch_files)} фото")
        self._update_run_state()

    def choose_output_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Папка экспорта")
        if folder:
            self.output_dir = Path(folder)
            self.status.setText(f"Папка экспорта: {self.output_dir}")
            self._update_run_state()

    def _update_run_state(self) -> None:
        self.run_button.setEnabled(
            bool(self.batch_files) and self.output_dir is not None and self.worker is None
        )

    def run_batch(self) -> None:
        if not self.batch_files or self.output_dir is None:
            return
        self._set_busy(True)
        self.worker = BatchWorker(self.batch_files.copy(), self.output_dir, self.strength.value())
        self.worker.progress.connect(self._batch_progress)
        self.worker.finished_ok.connect(self._batch_finished)
        self.worker.start()

    def _batch_progress(self, done: int, total: int, filename: str) -> None:
        self.status.setText(f"Пакетная обработка: {done}/{total} • {filename}")

    def _batch_finished(self, succeeded: int, failed: int, state: str) -> None:
        self.status.setText(
            f"Пакет {state}: успешно {succeeded}, ошибок {failed} • {self.output_dir}"
        )
        self.worker = None
        self._set_busy(False)

    def _set_busy(self, busy: bool) -> None:
        for button in (self.open_button, self.add_button, self.output_button, self.export_button):
            button.setEnabled(not busy)
        self.run_button.setEnabled(False if busy else bool(self.batch_files) and self.output_dir is not None)

    def open_image(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(self, "Открыть фото", "", RASTER_FILTER)
        if not filename:
            return
        image = cv2.imread(filename, cv2.IMREAD_COLOR)
        if image is None:
            QMessageBox.warning(
                self, "HumanPro",
                "Не удалось открыть файл. RAW Nikon NEF и Canon CR2/CR3 "
                "будут подключены отдельным модулем импорта."
            )
            return
        self.original = np.ascontiguousarray(image)
        self.image_path = Path(filename)
        self.show_original = False
        height, width = image.shape[:2]
        scale = min(1.0, PREVIEW_MAX_EDGE / max(width, height))
        self.preview_original = (
            cv2.resize(image, (round(width * scale), round(height * scale)),
                       interpolation=cv2.INTER_AREA)
            if scale < 1.0 else image.copy()
        )
        self.export_button.setEnabled(True)
        self.compare_button.setEnabled(True)
        self.render()
        self.status.setText(
            f"{width:,} × {height:,} • {width * height / 1_000_000:.1f} Мп • "
            f"{image.nbytes / (1024 ** 2):.0f} МиБ"
        )

    def render(self, *_: object) -> None:
        if self.preview_original is None:
            return
        self.preview_result = soften_image(self.preview_original, self.strength.value())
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
        self._show(self.preview_original if self.show_original else self.preview_result)

    def save_image(self) -> None:
        if self.original is None or self.image_path is None:
            return
        filename, selected_filter = QFileDialog.getSaveFileName(
            self, "Экспорт фото",
            str(self.image_path.with_name(f"{self.image_path.stem}_humanpro.png")),
            "PNG (*.png);;JPEG (*.jpg *.jpeg);;TIFF (*.tif *.tiff)"
        )
        if not filename:
            return
        if not Path(filename).suffix:
            filename += ".png" if "PNG" in selected_filter else ".jpg"
        self.export_button.setEnabled(False)
        self.status.setText("Экспорт исходного разрешения…")
        QApplication.processEvents()
        try:
            result = soften_image(self.original, self.strength.value())
            if not cv2.imwrite(filename, result):
                raise OSError("Не удалось записать файл")
        except (OSError, ValueError, cv2.error) as exc:
            QMessageBox.warning(self, "HumanPro", f"Ошибка экспорта: {exc}")
        else:
            self.status.setText(f"Экспортировано: {Path(filename).name}")
        finally:
            self.export_button.setEnabled(True)

    def closeEvent(self, event: object) -> None:
        if self.worker is not None and self.worker.isRunning():
            self.worker.cancel()
            self.worker.wait()
        event.accept()


def main() -> int:
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = HumanProWindow()
    window.show()
    return app.exec()
