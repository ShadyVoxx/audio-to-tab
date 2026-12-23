"""The live window: webcam on top, tab scrolling underneath as you play."""

import signal
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from PySide6.QtCore import QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QFontDatabase, QPainter, QPen
from PySide6.QtMultimedia import (QAudioFormat, QAudioSource, QCamera, QCameraFormat,
                                  QMediaCaptureSession, QMediaDevices, QtAudio, QVideoSink)
from PySide6.QtWidgets import (QApplication, QComboBox, QFileDialog, QHBoxLayout, QLabel, QMainWindow,
                               QProgressBar, QPushButton, QVBoxLayout, QWidget)

from .audio import SAMPLE_RATE
from .fingering import MAX_FRET
from .live import LiveSettings, LiveTranscriber, level_db
from .notes import _model
from .render import NAMES, render

BACKGROUND, PANEL, LINE = QColor("#16181d"), QColor("#1c1f26"), QColor("#3b4150")
TEXT, DIM, ACCENT = QColor("#c8ccd4"), QColor("#7a8191"), QColor("#8fb39a")
STYLE = """
QWidget { background: #16181d; color: #c8ccd4; font-size: 13px; }
QPushButton, QComboBox { background: #242832; border: 1px solid #3b4150; border-radius: 4px; padding: 5px 10px; }
QPushButton:hover, QComboBox:hover { border-color: #8fb39a; }
QPushButton:focus, QComboBox:focus { border-color: #8fb39a; }
QProgressBar { background: #242832; border: none; border-radius: 3px; }
QProgressBar::chunk { background: #8fb39a; border-radius: 3px; }
"""
STEP_SECONDS = 0.06
LONGEST_GAP = 1.0  # rests longer than this are drawn this long


def mono_font(pixels: int) -> QFont:
    font = QFont("JetBrainsMono Nerd Font")
    if not QFontDatabase.hasFamily(font.family()):
        font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
    font.setPixelSize(pixels)
    return font


class Microphone:
    """Reads raw audio from Qt and hands mono float samples to `on_samples`."""

    def __init__(self, on_samples):
        self._on_samples = on_samples
        self._source = self._stream = None
        self._left_over = b""

    def start(self, device) -> str | None:
        """Returns an error message, or None."""
        self.stop()
        if device is None or device.isNull():
            return "No microphone found."
        wanted = QAudioFormat()
        wanted.setSampleRate(SAMPLE_RATE)
        wanted.setChannelCount(1)
        wanted.setSampleFormat(QAudioFormat.SampleFormat.Float)
        if not device.isFormatSupported(wanted):
            return f"{device.description()} can't record {SAMPLE_RATE} Hz mono audio."
        self._left_over = b""
        self._source = QAudioSource(device, wanted)
        self._source.setBufferSize(SAMPLE_RATE // 20 * 4)  # 50 ms
        self._stream = self._source.start()
        if self._stream is None or self._source.error() != QtAudio.Error.NoError:
            self.stop()
            return f"Could not open {device.description()}."
        self._stream.readyRead.connect(self._read)
        return None

    def stop(self) -> None:
        if self._source:
            self._source.stop()
            self._source = self._stream = None

    def _read(self) -> None:
        if self._stream:
            self.receive(self._stream.readAll().data())

    def receive(self, data: bytes) -> None:
        whole = self._left_over + data
        usable = len(whole) - len(whole) % 4  # a sample can arrive in two halves
        self._left_over = whole[usable:]
        if usable:
            self._on_samples(np.frombuffer(whole[:usable], dtype=np.float32))


class VideoView(QWidget):
    """Draws camera frames, mirrored like a mirror by default."""

    def __init__(self):
        super().__init__()
        self.setMinimumSize(480, 270)
        self.image, self.message, self.mirrored = None, "Starting camera…", True

    def show_frame(self, frame) -> None:
        image = frame.toImage()
        if not image.isNull():
            self.image = image
            self.update()

    def show_message(self, text: str) -> None:
        self.image, self.message = None, text
        self.update()

    def paintEvent(self, _):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#0f1115"))
        if self.image is None:
            painter.setPen(DIM)
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self.message)
            return
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        size = self.image.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        box = QRectF((self.width() - size.width()) / 2, (self.height() - size.height()) / 2,
                     size.width(), size.height())
        if self.mirrored:
            painter.translate(self.width(), 0)
            painter.scale(-1, 1)
        painter.drawImage(box, self.image)


class TabView(QWidget):
    """Six strings, newest note on the right. Stops scrolling when you stop playing."""

    PIXELS_PER_SECOND = 130

    def __init__(self, transcriber: LiveTranscriber):
        super().__init__()
        self.transcriber = transcriber
        self.setFixedHeight(210)

    def paintEvent(self, _):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), PANEL)
        painter.setFont(mono_font(17))
        gap = self.height() / 7
        left = 44
        for string, name in enumerate(NAMES):
            y = gap * (6 - string)
            painter.setPen(DIM)
            painter.drawText(QRectF(0, y - gap / 2, left - 8, gap), Qt.AlignmentFlag.AlignCenter, name)
            painter.setPen(QPen(LINE, 1))
            painter.drawLine(left, int(y), self.width(), int(y))

        notes, places, now = self.transcriber.snapshot()
        if not notes:
            painter.setPen(DIM)
            painter.fillRect(QRectF(self.width() / 2 - 130, gap * 3.1, 260, gap * 0.8), PANEL)
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Play a single-note line")
            return
        x = self.width() - 40 - min(max(now - notes[-1].start, 0), LONGEST_GAP) * self.PIXELS_PER_SECOND
        painter.setFont(mono_font(20))
        for i in range(len(notes) - 1, -1, -1):
            if x < left + 14:
                break
            label = str(places[i].fret)
            y = gap * (6 - places[i].string)
            half = 8 + 6 * len(label)
            newest = i == len(notes) - 1
            painter.fillRect(QRectF(x - half, y - gap / 2 + 1, half * 2, gap - 2), PANEL)
            painter.setPen(ACCENT if newest else TEXT)
            painter.drawText(QRectF(x - half, y - gap / 2, half * 2, gap), Qt.AlignmentFlag.AlignCenter, label)
            if i:
                step = min(notes[i].start - notes[i - 1].start, LONGEST_GAP) * self.PIXELS_PER_SECOND
                x -= max(step, 13 + 6 * len(label) + 6 * len(str(places[i - 1].fret)))


class LiveWindow(QMainWindow):
    failed = Signal(str)

    def __init__(self, max_fret: int = MAX_FRET, gate_db: float = LiveSettings.gate_db, devices: bool = True):
        super().__init__()
        self.setWindowTitle("Guitar tab")
        self.resize(1000, 800)
        self.setStyleSheet(STYLE)
        self.transcriber = LiveTranscriber(LiveSettings(gate_db=gate_db), max_fret=max_fret)
        self.paused = False
        self.level = -120.0
        self.last_sound = self.last_audio = time.monotonic()
        self.mic_error = self.worker_error = None

        self.video, self.tab, self.status = VideoView(), TabView(self.transcriber), QLabel("")
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.meter = QProgressBar()
        self.meter.setRange(-70, 0)
        self.meter.setTextVisible(False)
        self.meter.setFixedSize(140, 6)
        self.meter.setToolTip("Microphone level")
        self.cameras, self.mics = QComboBox(), QComboBox()
        self.cameras.setToolTip("Camera")
        self.mics.setToolTip("Microphone")
        self.pause_button = QPushButton("Pause")
        clear, save, mirror = QPushButton("Clear"), QPushButton("Save tab…"), QPushButton("Mirror")

        controls = QHBoxLayout()
        for widget in (self.pause_button, clear, save, mirror):
            controls.addWidget(widget)
        controls.addStretch()
        for widget in (self.meter, self.mics, self.cameras):
            controls.addWidget(widget)
        layout = QVBoxLayout()
        layout.addWidget(self.video, 1)
        layout.addWidget(self.tab)
        layout.addWidget(self.status)
        layout.addLayout(controls)
        body = QWidget()
        body.setLayout(layout)
        self.setCentralWidget(body)

        self.pause_button.clicked.connect(self.toggle_pause)
        clear.clicked.connect(self.clear)
        save.clicked.connect(self.save)
        mirror.clicked.connect(self.toggle_mirror)
        self.failed.connect(self._worker_failed)

        self.microphone = Microphone(self.hear)
        self.camera = None
        self.session, self.sink = QMediaCaptureSession(), QVideoSink()
        self.session.setVideoSink(self.sink)
        self.sink.videoFrameChanged.connect(self.video.show_frame)
        if devices:
            self.media = QMediaDevices(self)
            self.media.audioInputsChanged.connect(self.list_mics)
            self.media.videoInputsChanged.connect(self.list_cameras)
            self.mics.currentIndexChanged.connect(self.open_mic)
            self.cameras.currentIndexChanged.connect(self.open_camera)
            self.list_mics()
            self.list_cameras()

        self._closing = threading.Event()
        self._worker = threading.Thread(target=self._work, daemon=True)
        self._worker.start()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(33)

    # --- devices -----------------------------------------------------------
    @staticmethod
    def _fill(box: QComboBox, devices, default) -> bool:
        """Refresh a device list, keeping the choice. True if the choice changed."""
        before = box.currentData().id() if box.currentData() else None
        ids = [d.id() for d in devices]
        box.blockSignals(True)
        box.clear()
        for device in devices:
            box.addItem(device.description(), device)
        wanted = before if before in ids else default.id()
        if ids:
            box.setCurrentIndex(ids.index(wanted) if wanted in ids else 0)
        box.blockSignals(False)
        return not ids or before != box.currentData().id()

    def list_mics(self) -> None:
        if self._fill(self.mics, QMediaDevices.audioInputs(), QMediaDevices.defaultAudioInput()):
            self.open_mic()

    def list_cameras(self) -> None:
        if self._fill(self.cameras, QMediaDevices.videoInputs(), QMediaDevices.defaultVideoInput()):
            self.open_camera()

    def open_mic(self) -> None:
        self.last_sound = self.last_audio = time.monotonic()
        self.mic_error = self.microphone.start(self.mics.currentData())

    def open_camera(self) -> None:
        if self.camera:
            self.camera.stop()
            self.camera.deleteLater()
            self.camera = None
        device = self.cameras.currentData()
        if device is None:
            self.video.show_message("No camera found. Tab still works.")
            return
        self.video.show_message("Starting camera…")
        self.camera = QCamera(device)
        formats = [f for f in device.videoFormats() if f.maxFrameRate() >= 24]
        if formats:  # closest to 1280x720
            best = min(formats, key=lambda f: abs(f.resolution().width() - 1280) + abs(f.resolution().height() - 720))
            self.camera.setCameraFormat(QCameraFormat(best))
        self.camera.errorOccurred.connect(
            lambda _, text: self.video.show_message(f"Camera problem: {text}\nTab still works."))
        self.session.setCamera(self.camera)
        self.camera.start()

    # --- audio in, notes out -------------------------------------------------
    def hear(self, samples: np.ndarray) -> None:
        self.last_audio = time.monotonic()
        self.level = max(level_db(samples), self.level - 3)
        if np.any(samples):
            self.last_sound = self.last_audio
        if not self.paused:
            self.transcriber.feed(samples)

    def _work(self) -> None:
        try:
            _model()
            while not self._closing.wait(STEP_SECONDS):
                self.transcriber.step()
        except Exception as error:  # show it: a dead worker would look like silence
            self.failed.emit(f"{type(error).__name__}: {error}")

    def _worker_failed(self, text: str) -> None:
        self.worker_error = f"Transcription stopped: {text}"

    # --- screen ----------------------------------------------------------------
    def refresh(self) -> None:
        self.meter.setValue(int(max(self.level, -70)))
        self.status.setText(self.status_text())
        self.tab.update()

    def status_text(self) -> str:
        now = time.monotonic()
        if self.worker_error or self.mic_error:
            return self.worker_error or self.mic_error
        if self.paused:
            return "Paused"
        if now - self.last_audio > 2:
            return "No audio is arriving from the microphone. Try another one from the list."
        if now - self.last_sound > 2:
            return ("The microphone is completely silent, so it is probably muted. "
                    "To unmute the default one: pactl set-source-mute @DEFAULT_SOURCE@ 0")
        return "Listening" if self.level > self.transcriber.gate else "Listening (too quiet to pick up notes)"

    def toggle_pause(self) -> None:
        self.paused = not self.paused
        self.pause_button.setText("Resume" if self.paused else "Pause")

    def toggle_mirror(self) -> None:
        self.video.mirrored = not self.video.mirrored
        self.video.update()

    def clear(self) -> None:
        self.transcriber.clear()

    def save(self) -> None:
        notes, places, _ = self.transcriber.snapshot()
        if not notes:
            self.statusBar().showMessage("Nothing to save yet", 3000)
            return
        suggested = Path.home() / f"tab-{datetime.now():%Y-%m-%d-%H%M%S}.txt"
        name, _ = QFileDialog.getSaveFileName(self, "Save tab", str(suggested), "Text (*.txt)")
        if not name:
            return
        try:
            Path(name).write_text(render(notes, places) + "\n")
            self.statusBar().showMessage(f"Saved {name}", 5000)
        except OSError as error:
            self.statusBar().showMessage(f"Could not save: {error}", 8000)

    def closeEvent(self, event) -> None:
        self.timer.stop()
        self._closing.set()
        self.microphone.stop()
        if self.camera:
            self.camera.stop()
        self._worker.join(timeout=2)
        event.accept()


def run(max_fret: int = MAX_FRET, gate_db: float = LiveSettings.gate_db) -> int:
    app = QApplication(sys.argv[:1])
    app.setApplicationName("guitar-tab")
    window = LiveWindow(max_fret, gate_db)
    signal.signal(signal.SIGINT, lambda *_: window.close())  # Ctrl+C in the terminal
    window.show()
    return app.exec()
