"""
gui.py
PyQt5 desktop dashboard for the Driver Drowsiness Detection System.

Contains:
- CameraThread: grabs frames in a background QThread, runs detection,
  emits processed frame + metrics to the GUI thread.
- SettingsDialog: lets the user tune EAR/MAR thresholds, alarm volume,
  camera index, and detection sensitivity.
- MainWindow: the premium dark dashboard described in the spec — header,
  live camera feed, right sidebar stats, bottom event log, drowsy overlay.
"""

from __future__ import annotations

import sys
import time
import math
import os
from datetime import datetime
from typing import Optional

import cv2
import numpy as np

# MediaPipe must be loaded before PyQt5 on Windows. Some MediaPipe wheels
# otherwise fail to load their native DLL when Qt has already been imported.
from mediapipe_detector import (
    MediaPipeFaceMeshDetector, FaceMeshResult,
    MediaPipePoseDetector, PoseResult,
)

from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer, QRectF, QPoint
from PyQt5.QtGui import (
    QImage, QPixmap, QFont, QColor, QPainter, QPen, QBrush,
    QPolygon,
)
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QVBoxLayout, QHBoxLayout,
    QGridLayout, QFrame, QPushButton, QListWidget, QListWidgetItem,
    QDialog, QDoubleSpinBox, QSpinBox, QSlider, QCheckBox, QComboBox,
    QFormLayout, QDialogButtonBox, QGraphicsDropShadowEffect, QSizePolicy,
    QScrollArea,
)

import utils
from detector import DrowsinessDetector, DetectionSettings, DriverStatus, FrameMetrics
from alarm import AlarmManager
from logger import CSVLogger
from settings import AppSettings


# ---------------------------------------------------------------------------
# Color palette
# ---------------------------------------------------------------------------
COLOR_BG = "#15181f"
COLOR_CARD = "#1f232d"
COLOR_CARD_BORDER = "#2b303c"
COLOR_TEAL = "#2dd4bf"
COLOR_BLUE = "#3b82f6"
COLOR_GREEN = "#22c55e"
COLOR_ORANGE = "#f59e0b"
COLOR_RED = "#ef4444"
COLOR_TEXT = "#e5e7eb"
COLOR_SUBTEXT = "#9ca3af"

STATUS_COLORS = {
    DriverStatus.NO_FACE: COLOR_SUBTEXT,
    DriverStatus.AWAKE: COLOR_GREEN,
    DriverStatus.BLINKING: COLOR_BLUE,
    DriverStatus.SLEEPY: COLOR_ORANGE,
    DriverStatus.YAWNING: COLOR_ORANGE,
    DriverStatus.DISTRACTED: COLOR_ORANGE,
    DriverStatus.DROWSY: COLOR_RED,
    DriverStatus.LEANING_FORWARD: COLOR_RED,
    DriverStatus.LEANING_LEFT: COLOR_RED,
    DriverStatus.LEANING_RIGHT: COLOR_RED,
}

ALERT_STATUSES = {
    DriverStatus.DROWSY,
    DriverStatus.LEANING_FORWARD,
    DriverStatus.LEANING_LEFT,
    DriverStatus.LEANING_RIGHT,
}


def make_shadow(blur: int = 20, color: str = "#000000", alpha: int = 160) -> QGraphicsDropShadowEffect:
    """Build a soft drop shadow effect for card widgets."""
    effect = QGraphicsDropShadowEffect()
    effect.setBlurRadius(blur)
    c = QColor(color)
    c.setAlpha(alpha)
    effect.setColor(c)
    effect.setOffset(0, 4)
    return effect


# ---------------------------------------------------------------------------
# Camera + detection worker thread
# ---------------------------------------------------------------------------
class CameraThread(QThread):
    """
    Background thread that owns the webcam, runs MediaPipe + the
    DrowsinessDetector, draws landmark overlays, and emits results to the
    GUI thread via Qt signals (never touches widgets directly).
    """
    frame_ready = pyqtSignal(np.ndarray, object)   # (annotated BGR frame, FrameMetrics)
    fps_ready = pyqtSignal(float)
    error_occurred = pyqtSignal(str)

    def __init__(self, settings: AppSettings, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.settings = settings
        self._running = False
        self._paused = False

        det_settings = DetectionSettings(
            ear_threshold=settings.ear_threshold,
            mar_threshold=settings.mar_threshold,
            ear_consec_frames=settings.ear_consec_frames,
            head_yaw_threshold=settings.head_yaw_threshold,
            head_pitch_threshold=settings.head_pitch_threshold,
            sensitivity=settings.detection_sensitivity,
            lean_forward_threshold=settings.lean_forward_threshold,
            lean_lateral_threshold=settings.lean_lateral_threshold,
            lean_consec_frames=settings.lean_consec_frames,
        )
        det_settings.apply_sensitivity()
        self.detector = DrowsinessDetector(det_settings)
        self.face_mesh = MediaPipeFaceMeshDetector()
        self.pose_detector = MediaPipePoseDetector()

    def update_detection_settings(self, settings: AppSettings) -> None:
        """Apply new thresholds live, without restarting the camera."""
        self.settings = settings
        self.detector.settings.ear_threshold = settings.ear_threshold
        self.detector.settings.mar_threshold = settings.mar_threshold
        self.detector.settings.ear_consec_frames = settings.ear_consec_frames
        self.detector.settings.head_yaw_threshold = settings.head_yaw_threshold
        self.detector.settings.head_pitch_threshold = settings.head_pitch_threshold
        self.detector.settings.sensitivity = settings.detection_sensitivity
        self.detector.settings.lean_forward_threshold = settings.lean_forward_threshold
        self.detector.settings.lean_lateral_threshold = settings.lean_lateral_threshold
        self.detector.settings.lean_consec_frames = settings.lean_consec_frames
        self.detector.settings.apply_sensitivity()

    def run(self) -> None:
        self._running = True
        cap = cv2.VideoCapture(self.settings.camera_index, cv2.CAP_DSHOW
                                if sys.platform.startswith("win") else 0)
        if not cap.isOpened():
            cap = cv2.VideoCapture(self.settings.camera_index)
        if not cap.isOpened():
            self.error_occurred.emit(
                f"Could not open camera index {self.settings.camera_index}."
            )
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)

        prev_time = time.time()
        fps = 0.0

        while self._running:
            if self._paused:
                self.msleep(50)
                continue

            ret, frame = cap.read()
            if not ret:
                continue

            frame = cv2.flip(frame, 1)
            face_result = self.face_mesh.process(frame)
            pose_result = self.pose_detector.process(frame)
            metrics = self.detector.process(face_result, pose_result)

            annotated = self._draw_overlays(frame, face_result, metrics)

            now = time.time()
            dt = now - prev_time
            prev_time = now
            if dt > 0:
                inst_fps = 1.0 / dt
                fps = fps * 0.9 + inst_fps * 0.1

            self.frame_ready.emit(annotated, metrics)
            self.fps_ready.emit(fps)

        cap.release()
        self.face_mesh.close()
        self.pose_detector.close()

    def _draw_overlays(self, frame: np.ndarray, face_result: FaceMeshResult,
                        metrics: FrameMetrics) -> np.ndarray:
        """Draw bounding box, eye/mouth landmarks, and status text."""
        out = frame.copy()
        color_hex = STATUS_COLORS.get(metrics.status, COLOR_GREEN)
        bgr = self._hex_to_bgr(color_hex)

        if metrics.bbox:
            x1, y1, x2, y2 = metrics.bbox
            cv2.rectangle(out, (x1, y1), (x2, y2), bgr, 2)

        for pts in (metrics.left_eye_pts, metrics.right_eye_pts):
            for p in pts:
                cv2.circle(out, (int(p[0]), int(p[1])), 2, (0, 255, 255), -1)

        for p in metrics.mouth_pts:
            cv2.circle(out, (int(p[0]), int(p[1])), 2, (255, 180, 0), -1)

        if metrics.status in ALERT_STATUSES:
            overlay = out.copy()
            cv2.rectangle(overlay, (0, 0), (out.shape[1], out.shape[0]),
                          (0, 0, 255), -1)
            out = cv2.addWeighted(overlay, 0.18, out, 0.82, 0)
            text = "WAKE UP!" if metrics.status == DriverStatus.DROWSY else "STRAIGHTEN UP!"
            font = cv2.FONT_HERSHEY_SIMPLEX
            scale = 2.2
            thickness = 5
            (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
            tx = (out.shape[1] - tw) // 2
            ty = (out.shape[0] + th) // 2
            cv2.putText(out, text, (tx, ty), font, scale, (0, 0, 255),
                        thickness + 2, cv2.LINE_AA)
            cv2.putText(out, text, (tx, ty), font, scale, (255, 255, 255),
                        thickness, cv2.LINE_AA)

        return out

    @staticmethod
    def _hex_to_bgr(hex_color: str):
        hex_color = hex_color.lstrip("#")
        r, g, b = (int(hex_color[i:i + 2], 16) for i in (0, 2, 4))
        return (b, g, r)

    def pause(self) -> None:
        self._paused = True

    def resume(self) -> None:
        self._paused = False

    def stop(self) -> None:
        self._running = False
        self.wait(2000)


# ---------------------------------------------------------------------------
# Settings dialog
# ---------------------------------------------------------------------------
class SettingsDialog(QDialog):
    """Modal dialog for adjusting detection / alarm / camera settings."""

    def __init__(self, settings: AppSettings, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.setMinimumWidth(380)
        self.settings = settings

        layout = QFormLayout(self)

        self.ear_spin = QDoubleSpinBox()
        self.ear_spin.setRange(0.05, 0.45)
        self.ear_spin.setSingleStep(0.01)
        self.ear_spin.setValue(settings.ear_threshold)
        layout.addRow("EAR Threshold:", self.ear_spin)

        self.mar_spin = QDoubleSpinBox()
        self.mar_spin.setRange(0.2, 1.2)
        self.mar_spin.setSingleStep(0.01)
        self.mar_spin.setValue(settings.mar_threshold)
        layout.addRow("MAR Threshold:", self.mar_spin)

        self.sensitivity_combo = QComboBox()
        self.sensitivity_combo.addItems(["low", "medium", "high"])
        self.sensitivity_combo.setCurrentText(settings.detection_sensitivity)
        layout.addRow("Detection Sensitivity:", self.sensitivity_combo)

        self.lean_forward_spin = QDoubleSpinBox()
        self.lean_forward_spin.setRange(5.0, 60.0)
        self.lean_forward_spin.setSingleStep(1.0)
        self.lean_forward_spin.setValue(settings.lean_forward_threshold)
        layout.addRow("Forward Lean Threshold (degrees):", self.lean_forward_spin)

        self.lean_lateral_spin = QDoubleSpinBox()
        self.lean_lateral_spin.setRange(10.0, 60.0)
        self.lean_lateral_spin.setSingleStep(1.0)
        self.lean_lateral_spin.setValue(settings.lean_lateral_threshold)
        layout.addRow("Lateral Lean Threshold (degrees):", self.lean_lateral_spin)

        self.lean_frames_spin = QSpinBox()
        self.lean_frames_spin.setRange(3, 30)
        self.lean_frames_spin.setValue(settings.lean_consec_frames)
        layout.addRow("Lean Consecutive Frames:", self.lean_frames_spin)

        self.volume_slider = QSlider(Qt.Horizontal)
        self.volume_slider.setRange(0, 100)
        self.volume_slider.setValue(int(settings.alarm_volume * 100))
        layout.addRow("Alarm Volume:", self.volume_slider)

        self.alarm_checkbox = QCheckBox("Enable Alarm")
        self.alarm_checkbox.setChecked(settings.alarm_enabled)
        layout.addRow(self.alarm_checkbox)

        self.camera_spin = QSpinBox()
        self.camera_spin.setRange(0, 10)
        self.camera_spin.setValue(settings.camera_index)
        layout.addRow("Camera Index:", self.camera_spin)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)

        self.setStyleSheet(f"""
            QDialog {{ background-color: {COLOR_CARD}; color: {COLOR_TEXT}; }}
            QLabel {{ color: {COLOR_TEXT}; }}
            QDoubleSpinBox, QSpinBox, QComboBox {{
                background-color: {COLOR_BG}; color: {COLOR_TEXT};
                border: 1px solid {COLOR_CARD_BORDER}; border-radius: 4px; padding: 3px;
            }}
            QCheckBox {{ color: {COLOR_TEXT}; }}
            QPushButton {{
                background-color: {COLOR_BLUE}; color: white; border-radius: 4px;
                padding: 6px 14px;
            }}
        """)

    def get_updated_settings(self) -> AppSettings:
        """Return a new AppSettings object reflecting the dialog's values."""
        self.settings.ear_threshold = self.ear_spin.value()
        self.settings.mar_threshold = self.mar_spin.value()
        self.settings.detection_sensitivity = self.sensitivity_combo.currentText()
        self.settings.lean_forward_threshold = self.lean_forward_spin.value()
        self.settings.lean_lateral_threshold = self.lean_lateral_spin.value()
        self.settings.lean_consec_frames = self.lean_frames_spin.value()
        self.settings.alarm_volume = self.volume_slider.value() / 100.0
        self.settings.alarm_enabled = self.alarm_checkbox.isChecked()
        self.settings.camera_index = self.camera_spin.value()
        return self.settings


# ---------------------------------------------------------------------------
# Reusable stat card widget
# ---------------------------------------------------------------------------
class StatCard(QFrame):
    """A rounded card showing a label and a dynamic value, used in the sidebar."""

    def __init__(self, title: str, initial_value: str = "--") -> None:
        super().__init__()
        self.setObjectName("statCard")
        self.setGraphicsEffect(make_shadow())
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(2)

        self.title_label = QLabel(title)
        self.title_label.setObjectName("statTitle")
        self.value_label = QLabel(initial_value)
        self.value_label.setObjectName("statValue")

        layout.addWidget(self.title_label)
        layout.addWidget(self.value_label)

    def set_value(self, value: str, color: Optional[str] = None) -> None:
        self.value_label.setText(value)
        if color:
            self.value_label.setStyleSheet(f"color: {color};")


class PanelFrame(QFrame):
    """Figma-style panel with a title, optional subtitle and body layout."""

    def __init__(self, title: str, subtitle: str = "") -> None:
        super().__init__()
        self.setObjectName("panel")
        self.outer = QVBoxLayout(self)
        self.outer.setContentsMargins(16, 14, 16, 16)
        self.outer.setSpacing(10)

        header = QVBoxLayout()
        header.setSpacing(2)
        title_label = QLabel(title)
        title_label.setObjectName("panelTitle")
        header.addWidget(title_label)
        if subtitle:
            subtitle_label = QLabel(subtitle)
            subtitle_label.setObjectName("panelSubtitle")
            header.addWidget(subtitle_label)
        self.outer.addLayout(header)

        self.body = QVBoxLayout()
        self.body.setSpacing(10)
        self.outer.addLayout(self.body, stretch=1)


class MetricTile(QFrame):
    """Compact metric tile matching the visual language of the reference."""

    def __init__(self, title: str, value: str = "--", hint: str = "") -> None:
        super().__init__()
        self.setObjectName("metricTile")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(2)

        self.title_label = QLabel(title.upper())
        self.title_label.setObjectName("metricTitle")
        self.value_label = QLabel(value)
        self.value_label.setObjectName("metricValue")
        self.hint_label = QLabel(hint)
        self.hint_label.setObjectName("metricHint")

        layout.addWidget(self.title_label)
        layout.addWidget(self.value_label)
        layout.addWidget(self.hint_label)

    def set_value(self, value: str, hint: Optional[str] = None,
                  color: Optional[str] = None) -> None:
        self.value_label.setText(value)
        if hint is not None:
            self.hint_label.setText(hint)
        self.value_label.setStyleSheet(
            f"color: {color};" if color else ""
        )


class RiskGauge(QWidget):
    """Small arc gauge for the existing fatigue score (0-100)."""

    def __init__(self) -> None:
        super().__init__()
        self._value = 0.0
        self.setMinimumHeight(145)

    def set_value(self, value: float) -> None:
        self._value = max(0.0, min(100.0, value))
        self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        rect = QRectF(22, 15, max(1, self.width() - 44),
                      max(1, self.height() - 30))
        background = QPen(QColor("#2b3946"), 14, Qt.SolidLine,
                          Qt.RoundCap)
        painter.setPen(background)
        painter.drawArc(rect, 225 * 16, -270 * 16)

        if self._value >= 70:
            color = COLOR_RED
        elif self._value >= 40:
            color = COLOR_ORANGE
        else:
            color = COLOR_TEAL
        painter.setPen(QPen(QColor(color), 14, Qt.SolidLine, Qt.RoundCap))
        painter.drawArc(rect, 225 * 16,
                        int(-270 * 16 * self._value / 100.0))

        painter.setPen(QColor(COLOR_TEXT))
        painter.setFont(QFont("Segoe UI", 25, QFont.Bold))
        painter.drawText(QRectF(0, 48, self.width(), 38), Qt.AlignCenter,
                         f"{self._value:.0f}")

        painter.setPen(QColor(color))
        painter.setFont(QFont("Segoe UI", 10, QFont.DemiBold))
        label = "Alarma" if self._value >= 70 else (
            "Atención" if self._value >= 40 else "Nivel normal"
        )
        painter.drawText(QRectF(0, 86, self.width(), 24), Qt.AlignCenter,
                         label)


class EarChartWidget(QWidget):
    """Lightweight EAR chart implemented with QPainter; no new dependency."""

    def __init__(self) -> None:
        super().__init__()
        self.values: list[float] = []
        self.threshold = 0.21
        self.setMinimumHeight(145)

    def set_data(self, values: list[float], threshold: float) -> None:
        self.values = values[-120:]
        self.threshold = threshold
        self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        plot = self.rect().adjusted(2, 4, -2, -4)
        painter.fillRect(plot, QBrush(QColor("#0d151b")))

        painter.setPen(QPen(QColor("#24333f"), 1))
        for fraction in (0.25, 0.5, 0.75):
            y = plot.top() + int(plot.height() * fraction)
            painter.drawLine(plot.left(), y, plot.right(), y)

        max_ear = 0.5
        threshold_y = plot.bottom() - int(
            (min(max(self.threshold, 0.0), max_ear) / max_ear)
            * plot.height()
        )
        painter.setPen(QPen(QColor(COLOR_ORANGE), 1, Qt.DashLine))
        painter.drawLine(plot.left(), threshold_y, plot.right(), threshold_y)

        if len(self.values) < 2:
            return

        polyline = QPolygon()
        for index, value in enumerate(self.values):
            x = plot.left() + int(index / (len(self.values) - 1) * plot.width())
            normalized = min(max(value, 0.0), max_ear) / max_ear
            y = plot.bottom() - int(normalized * plot.height())
            polyline.append(QPoint(x, y))
        painter.setPen(QPen(QColor(COLOR_TEAL), 2))
        painter.drawPolyline(polyline)


class TimelineWidget(QWidget):
    """Compact recent-state timeline using already computed DriverStatus values."""

    def __init__(self) -> None:
        super().__init__()
        self.statuses: list[DriverStatus] = []
        self.setMinimumHeight(28)

    def set_statuses(self, statuses: list[DriverStatus]) -> None:
        self.statuses = statuses[-80:]
        self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        bar = QRectF(2, 5, max(1, self.width() - 4), 16)
        painter.setBrush(QColor("#26333e"))
        painter.setPen(Qt.NoPen)
        painter.drawRoundedRect(bar, 8, 8)
        if not self.statuses:
            return

        segment_width = bar.width() / len(self.statuses)
        for index, status in enumerate(self.statuses):
            color = STATUS_COLORS.get(status, COLOR_SUBTEXT)
            segment = QRectF(bar.left() + index * segment_width,
                             bar.top(), segment_width + 1, bar.height())
            painter.setBrush(QColor(color))
            painter.drawRect(segment)


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------
class MainWindow(QMainWindow):
    """Top-level dashboard window."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Monitor de somnolencia del conductor")
        self.resize(1440, 1000)
        self.setMinimumSize(1120, 760)

        self.app_settings = AppSettings.load()
        self.alarm = AlarmManager(
            sound_path="alarm.wav",
            volume=self.app_settings.alarm_volume,
            enabled=self.app_settings.alarm_enabled,
        )
        self.csv_logger = CSVLogger(csv_path=self.app_settings.log_csv_path)

        self._flash_state = False
        self._last_status: Optional[DriverStatus] = None
        self._session_start = time.time()
        self._ear_history: list[float] = []
        self._status_history: list[DriverStatus] = []

        self._build_ui()
        self._apply_stylesheet()
        self._start_camera()

        self.clock_timer = QTimer(self)
        self.clock_timer.timeout.connect(self._tick_clock_and_session)
        self.clock_timer.start(1000)

        self.flash_timer = QTimer(self)
        self.flash_timer.timeout.connect(self._toggle_flash)
        self.flash_timer.start(500)

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        scroll = QScrollArea()
        scroll.setObjectName("dashboardScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        dashboard = QWidget()
        dashboard.setObjectName("dashboard")
        dashboard.setMinimumWidth(1080)
        root = QVBoxLayout(dashboard)
        root.setContentsMargins(24, 20, 24, 28)
        root.setSpacing(14)

        root.addWidget(self._build_header())

        main_grid = QGridLayout()
        main_grid.setHorizontalSpacing(14)
        main_grid.setVerticalSpacing(14)
        main_grid.setColumnStretch(0, 3)
        main_grid.setColumnStretch(1, 1)
        main_grid.addWidget(self._build_camera_panel(), 0, 0)

        right_column = QVBoxLayout()
        right_column.setSpacing(14)
        right_column.addWidget(self._build_risk_panel())
        right_column.addWidget(self._build_metrics_panel())
        main_grid.addLayout(right_column, 0, 1)
        root.addLayout(main_grid)

        root.addWidget(self._build_history_panel())

        bottom_grid = QGridLayout()
        bottom_grid.setHorizontalSpacing(14)
        bottom_grid.setColumnStretch(0, 3)
        bottom_grid.setColumnStretch(1, 2)
        bottom_grid.setColumnStretch(2, 2)
        bottom_grid.addWidget(self._build_event_log(), 0, 0)
        bottom_grid.addWidget(self._build_calibration_panel(), 0, 1)
        bottom_grid.addWidget(self._build_rules_panel(), 0, 2)
        root.addLayout(bottom_grid)

        scroll.setWidget(dashboard)
        self.setCentralWidget(scroll)

    def _build_header(self) -> QFrame:
        header = QFrame()
        header.setObjectName("header")
        layout = QHBoxLayout(header)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(12)

        title = QLabel("Monitor de somnolencia del conductor")
        title.setObjectName("pageTitle")
        layout.addWidget(title)
        layout.addStretch()

        engine = QLabel("●  Motor:  MediaPipe + reglas")
        engine.setObjectName("engineBadge")
        layout.addWidget(engine)

        self.time_label = QLabel(datetime.now().strftime("%H:%M:%S"))
        self.time_label.setObjectName("clockLabel")
        layout.addWidget(self.time_label)

        self.session_label = QLabel("Sesión 00:00:00")
        self.session_label.setObjectName("clockLabel")
        layout.addWidget(self.session_label)

        settings_btn = QPushButton("⚙ Settings")
        export_btn = QPushButton("Exportar CSV")
        export_btn.setObjectName("secondaryButton")
        export_btn.clicked.connect(self._open_logs_folder)
        layout.addWidget(export_btn)

        settings_btn.setText("Calibrar conductor")
        settings_btn.setObjectName("primaryButton")
        settings_btn.clicked.connect(self._open_settings)
        layout.addWidget(settings_btn)

        return header

    def _build_camera_panel(self) -> QFrame:
        frame = QFrame()
        frame.setObjectName("cameraPanel")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(14, 12, 14, 14)
        layout.setSpacing(10)

        top = QHBoxLayout()
        self.live_badge = QLabel("●  EN VIVO · Cámara 0")
        self.live_badge.setObjectName("liveBadge")
        top.addWidget(self.live_badge)
        top.addStretch()
        self.fps_label = QLabel("-- FPS  ·  -- ms")
        self.fps_label.setObjectName("fpsBadge")
        top.addWidget(self.fps_label)
        layout.addLayout(top)

        self.camera_label = QLabel("Initializing camera...")
        self.camera_label.setObjectName("cameraFeed")
        self.camera_label.setAlignment(Qt.AlignCenter)
        self.camera_label.setMinimumSize(640, 390)
        self.camera_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout.addWidget(self.camera_label)

        bottom = QHBoxLayout()
        self.camera_status = QLabel("●  ATENTO")
        self.camera_status.setObjectName("cameraStatus")
        bottom.addWidget(self.camera_status)
        bottom.addStretch()
        self.pose_label = QLabel("Cabeza: Center  ·  Cuerpo: Center")
        self.pose_label.setObjectName("poseBadge")
        bottom.addWidget(self.pose_label)
        layout.addLayout(bottom)
        return frame

    def _build_risk_panel(self) -> QFrame:
        panel = PanelFrame(
            "Nivel de fatiga",
            "Puntuación existente del detector, de 0 a 100",
        )
        self.risk_gauge = RiskGauge()
        panel.body.addWidget(self.risk_gauge)
        self.risk_hint = QLabel("0–39 normal  ·  40–69 atención  ·  70–100 alarma")
        self.risk_hint.setObjectName("panelHint")
        self.risk_hint.setAlignment(Qt.AlignCenter)
        panel.body.addWidget(self.risk_hint)
        return panel

    def _build_metrics_panel(self) -> QFrame:
        panel = PanelFrame("Indicadores activos", "Solo métricas calculadas por el proyecto")
        grid = QGridLayout()
        grid.setSpacing(8)
        self.ear_tile = MetricTile("EAR", "0.000", "Umbral 0.21")
        self.mar_tile = MetricTile("MAR", "0.000", "Umbral 0.60")
        self.blink_tile = MetricTile("Parpadeos", "0", "En la sesión")
        self.fatigue_tile = MetricTile("Fatiga", "0%", "Puntuación actual")
        self.head_tile = MetricTile("Cabeza", "Center", "Dirección")
        self.lean_tile = MetricTile("Cuerpo", "Center", "Postura")
        tiles = [self.ear_tile, self.mar_tile, self.blink_tile,
                 self.fatigue_tile, self.head_tile, self.lean_tile]
        for index, tile in enumerate(tiles):
            grid.addWidget(tile, index // 2, index % 2)
        panel.body.addLayout(grid)
        return panel

    def _build_history_panel(self) -> QFrame:
        panel = PanelFrame("Apertura ocular (EAR) · últimos 60 s",
                           "Historial de una métrica existente")
        meta = QHBoxLayout()
        meta.addStretch()
        self.chart_meta = QLabel("EAR  ·  umbral 0.21")
        self.chart_meta.setObjectName("chartMeta")
        meta.addWidget(self.chart_meta)
        panel.body.addLayout(meta)

        self.ear_chart = EarChartWidget()
        panel.body.addWidget(self.ear_chart)
        timeline_label = QLabel("Línea de estados de la sesión")
        timeline_label.setObjectName("chartMeta")
        panel.body.addWidget(timeline_label)
        self.timeline = TimelineWidget()
        panel.body.addWidget(self.timeline)

        legend = QLabel("● Atento    ■ Parpadeo    ■ Bostezo / distracción    ■ Somnolencia / postura")
        legend.setObjectName("legendLabel")
        panel.body.addWidget(legend)
        return panel

    def _build_event_log(self) -> QFrame:
        panel = PanelFrame("Registro de eventos", "Transiciones detectadas durante la sesión")

        self.event_list = QListWidget()
        self.event_list.setObjectName("eventList")
        self.event_list.setMinimumHeight(210)
        panel.body.addWidget(self.event_list)
        return panel

    def _build_calibration_panel(self) -> QFrame:
        panel = PanelFrame("Umbrales activos", "Valores guardados en config.json")
        grid = QGridLayout()
        grid.setSpacing(8)
        self.cal_ear = MetricTile("EAR", f"{self.app_settings.ear_threshold:.2f}", "cierre ocular")
        self.cal_mar = MetricTile("MAR", f"{self.app_settings.mar_threshold:.2f}", "bostezo")
        self.cal_forward = MetricTile("Adelante", f"{self.app_settings.lean_forward_threshold:.0f}°", "postura")
        self.cal_lateral = MetricTile("Lateral", f"{self.app_settings.lean_lateral_threshold:.0f}°", "postura")
        for index, tile in enumerate((self.cal_ear, self.cal_mar,
                                      self.cal_forward, self.cal_lateral)):
            grid.addWidget(tile, index // 2, index % 2)
        panel.body.addLayout(grid)
        return panel

    def _build_rules_panel(self) -> QFrame:
        panel = PanelFrame("Detecciones activas", "Reglas que sí están implementadas")
        rules = [
            ("Cierre ocular sostenido", "EAR bajo durante varios frames"),
            ("Bostezo detectado", "MAR sobre el umbral"),
            ("Dirección de cabeza", "Pose facial fuera del centro"),
            ("Inclinación corporal", "Adelante o lateral marcada"),
        ]
        for title, description in rules:
            row = QHBoxLayout()
            dot = QLabel("●")
            dot.setObjectName("activeDot")
            row.addWidget(dot)
            labels = QVBoxLayout()
            labels.setSpacing(0)
            label = QLabel(title)
            label.setObjectName("ruleTitle")
            detail = QLabel(description)
            detail.setObjectName("ruleDetail")
            labels.addWidget(label)
            labels.addWidget(detail)
            row.addLayout(labels, stretch=1)
            active = QLabel("ACTIVA")
            active.setObjectName("activeBadge")
            row.addWidget(active)
            panel.body.addLayout(row)
        return panel

    # ------------------------------------------------------------------
    # Camera lifecycle
    # ------------------------------------------------------------------
    def _start_camera(self) -> None:
        self.camera_thread = CameraThread(self.app_settings)
        self.camera_thread.frame_ready.connect(self._on_frame_ready)
        self.camera_thread.fps_ready.connect(self._on_fps_ready)
        self.camera_thread.error_occurred.connect(self._on_camera_error)
        self.camera_thread.start()

    def _restart_camera(self) -> None:
        if hasattr(self, "camera_thread"):
            self.camera_thread.stop()
        self._start_camera()

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------
    def _on_camera_error(self, message: str) -> None:
        self.camera_label.setText(f"⚠ {message}")
        self._log_event(f"ERROR: {message}")

    def _on_fps_ready(self, fps: float) -> None:
        self.fps_label.setText(f"FPS: {fps:.1f}")

    def _on_frame_ready(self, frame: np.ndarray, metrics: FrameMetrics) -> None:
        self._render_frame(frame)
        self._update_sidebar(metrics)
        self._handle_alarm_and_effects(metrics)
        self._handle_event_transitions(metrics)
        self.csv_logger.log(metrics)

    def _render_frame(self, frame: np.ndarray) -> None:
        rgb = utils.cv2_to_qimage_array(frame)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg).scaled(
            self.camera_label.width(), self.camera_label.height(),
            Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.camera_label.setPixmap(pixmap)

    def _update_sidebar(self, metrics: FrameMetrics) -> None:
        color = STATUS_COLORS.get(metrics.status, COLOR_GREEN)
        self.status_card.set_value(metrics.status.value, color)
        self.ear_card.set_value(f"{metrics.ear:.3f}")
        self.mar_card.set_value(f"{metrics.mar:.3f}")
        lean_value = metrics.body_lean_direction
        if lean_value != "Center":
            lean_value = f"{lean_value} ({metrics.body_lean_angle:.0f}°)"
        self.body_lean_card.set_value(
            lean_value,
            COLOR_RED if metrics.status in ALERT_STATUSES else
            (COLOR_ORANGE if lean_value != "Center" else COLOR_GREEN)
        )
        self.blink_card.set_value(str(metrics.blink_count))
        self.fatigue_card.set_value(
            f"{metrics.fatigue_score:.0f}%",
            COLOR_RED if metrics.fatigue_score > 70 else
            (COLOR_ORANGE if metrics.fatigue_score > 40 else COLOR_GREEN)
        )
        self.confidence_card.set_value(f"{metrics.confidence:.0f}%")
        self.face_card.set_value(
            "Yes" if metrics.face_found else "No",
            COLOR_GREEN if metrics.face_found else COLOR_RED
        )
        self.head_card.set_value(
            metrics.head_direction,
            COLOR_GREEN if metrics.head_direction == "Center" else COLOR_ORANGE
        )

    def _handle_alarm_and_effects(self, metrics: FrameMetrics) -> None:
        if metrics.status in ALERT_STATUSES:
            self.alarm.start()
            self.alarm_card.set_value("ALARM ACTIVE", COLOR_RED)
        else:
            self.alarm.stop()
            self.alarm_card.set_value("Silent", COLOR_SUBTEXT)

        if metrics.status in ALERT_STATUSES and self._flash_state:
            self.status_card.setStyleSheet(
                f"#statCard {{ background-color: {COLOR_RED}; border-radius: 10px; }}"
            )
        else:
            self.status_card.setStyleSheet("")

    def _toggle_flash(self) -> None:
        self._flash_state = not self._flash_state

    def _handle_event_transitions(self, metrics: FrameMetrics) -> None:
        if metrics.status == self._last_status:
            return
        self._last_status = metrics.status

        messages = {
            DriverStatus.BLINKING: "Blink Detected",
            DriverStatus.YAWNING: "Yawning Detected",
            DriverStatus.DROWSY: "Drowsiness Alert!",
            DriverStatus.LEANING_FORWARD: "Posture Alert: Leaning Forward",
            DriverStatus.LEANING_LEFT: "Posture Alert: Leaning Left",
            DriverStatus.LEANING_RIGHT: "Posture Alert: Leaning Right",
            DriverStatus.DISTRACTED: f"Driver Looking {metrics.head_direction}",
            DriverStatus.SLEEPY: "Driver Appears Sleepy",
            DriverStatus.NO_FACE: "Face Lost",
            DriverStatus.AWAKE: "Driver Awake",
        }
        message = messages.get(metrics.status)
        if message:
            self._log_event(message)
            self.csv_logger.log_event(message)

    def _log_event(self, text: str) -> None:
        timestamp = datetime.now().strftime("%H:%M:%S")
        item = QListWidgetItem(f"[{timestamp}] {text}")
        if "Alert" in text or "Drowsy" in text or "Posture" in text:
            item.setForeground(QColor(COLOR_RED))
        elif "Yawning" in text or "Sleepy" in text or "Looking" in text:
            item.setForeground(QColor(COLOR_ORANGE))
        else:
            item.setForeground(QColor(COLOR_TEXT))
        self.event_list.insertItem(0, item)
        while self.event_list.count() > 200:
            self.event_list.takeItem(self.event_list.count() - 1)

    def _tick_clock_and_session(self) -> None:
        self.time_label.setText(datetime.now().strftime("%H:%M:%S"))
        elapsed = int(time.time() - self._session_start)
        hh, rem = divmod(elapsed, 3600)
        mm, ss = divmod(rem, 60)
        self.session_card.set_value(f"{hh:02d}:{mm:02d}:{ss:02d}")

    # ------------------------------------------------------------------
    # Reference-dashboard updates
    # ------------------------------------------------------------------
    def _on_fps_ready(self, fps: float) -> None:
        latency = 1000.0 / fps if fps > 0 else 0.0
        self.fps_label.setText(f"{fps:.0f} FPS  ·  {latency:.0f} ms")

    def _on_frame_ready(self, frame: np.ndarray, metrics: FrameMetrics) -> None:
        self._render_frame(frame)
        if metrics.face_found:
            self._ear_history.append(metrics.ear)
        self._status_history.append(metrics.status)
        self._ear_history = self._ear_history[-120:]
        self._status_history = self._status_history[-80:]
        self.ear_chart.set_data(self._ear_history,
                                self.app_settings.ear_threshold)
        self.timeline.set_statuses(self._status_history)
        self._update_sidebar(metrics)
        self._handle_alarm_and_effects(metrics)
        self._handle_event_transitions(metrics)
        self.csv_logger.log(metrics)

    def _update_sidebar(self, metrics: FrameMetrics) -> None:
        status_color = STATUS_COLORS.get(metrics.status, COLOR_TEAL)
        fatigue_color = COLOR_RED if metrics.fatigue_score > 70 else (
            COLOR_ORANGE if metrics.fatigue_score > 40 else COLOR_TEAL
        )
        lean_color = COLOR_RED if metrics.status in ALERT_STATUSES else (
            COLOR_ORANGE if metrics.body_lean_direction != "Center" else COLOR_TEAL
        )

        self.risk_gauge.set_value(metrics.fatigue_score)
        self.ear_tile.set_value(
            f"{metrics.ear:.3f}",
            f"Umbral {self.app_settings.ear_threshold:.2f}",
            status_color if metrics.ear < self.app_settings.ear_threshold else COLOR_TEXT,
        )
        self.mar_tile.set_value(
            f"{metrics.mar:.3f}",
            f"Umbral {self.app_settings.mar_threshold:.2f}",
            COLOR_ORANGE if metrics.mar > self.app_settings.mar_threshold else COLOR_TEXT,
        )
        self.blink_tile.set_value(str(metrics.blink_count), "En la sesión")
        self.fatigue_tile.set_value(f"{metrics.fatigue_score:.0f}%",
                                    "Puntuación actual", fatigue_color)
        self.head_tile.set_value(
            metrics.head_direction,
            "Dirección",
            COLOR_TEAL if metrics.head_direction == "Center" else COLOR_ORANGE,
        )

        body_value = metrics.body_lean_direction
        if body_value != "Center":
            body_value = f"{body_value} {metrics.body_lean_angle:.0f}°"
        self.lean_tile.set_value(body_value, "Postura", lean_color)
        self.camera_status.setText(f"●  {metrics.status.value.upper()}")
        self.camera_status.setStyleSheet(f"color: {status_color};")
        self.pose_label.setText(
            f"Cabeza: {metrics.head_direction}  ·  Cuerpo: {metrics.body_lean_direction}"
        )
        self.chart_meta.setText(
            f"EAR  ·  umbral {self.app_settings.ear_threshold:.2f}  ·  "
            f"confianza {metrics.confidence:.0f}%"
        )

    def _handle_alarm_and_effects(self, metrics: FrameMetrics) -> None:
        if metrics.status in ALERT_STATUSES:
            self.alarm.start()
        else:
            self.alarm.stop()

        if metrics.status in ALERT_STATUSES and self._flash_state:
            self.camera_status.setStyleSheet(
                f"color: {COLOR_RED}; background-color: #3a2027;"
            )
        else:
            color = STATUS_COLORS.get(metrics.status, COLOR_TEAL)
            self.camera_status.setStyleSheet(f"color: {color};")

    def _tick_clock_and_session(self) -> None:
        self.time_label.setText(datetime.now().strftime("%H:%M:%S"))
        elapsed = int(time.time() - self._session_start)
        hh, rem = divmod(elapsed, 3600)
        mm, ss = divmod(rem, 60)
        self.session_label.setText(f"Sesión {hh:02d}:{mm:02d}:{ss:02d}")

    def _open_logs_folder(self) -> None:
        """Open the configured log directory without changing detection."""
        directory = os.path.abspath(os.path.dirname(self.csv_logger.csv_path) or ".")
        os.makedirs(directory, exist_ok=True)
        if hasattr(os, "startfile"):
            os.startfile(directory)
        else:
            self._log_event(f"Logs: {directory}")

    def _open_settings(self) -> None:
        dialog = SettingsDialog(self.app_settings, self)
        if dialog.exec_() == QDialog.Accepted:
            self.app_settings = dialog.get_updated_settings()
            self.app_settings.save()
            self.alarm.set_volume(self.app_settings.alarm_volume)
            self.alarm.set_enabled(self.app_settings.alarm_enabled)
            self.camera_thread.update_detection_settings(self.app_settings)
            self.cal_ear.set_value(f"{self.app_settings.ear_threshold:.2f}", "cierre ocular")
            self.cal_mar.set_value(f"{self.app_settings.mar_threshold:.2f}", "bostezo")
            self.cal_forward.set_value(f"{self.app_settings.lean_forward_threshold:.0f}°", "postura")
            self.cal_lateral.set_value(f"{self.app_settings.lean_lateral_threshold:.0f}°", "postura")
            self._log_event("Settings updated")

    # ------------------------------------------------------------------
    # Settings
    # ------------------------------------------------------------------
    def _open_settings(self) -> None:
        dialog = SettingsDialog(self.app_settings, self)
        if dialog.exec_() == QDialog.Accepted:
            self.app_settings = dialog.get_updated_settings()
            self.app_settings.save()
            self.alarm.set_volume(self.app_settings.alarm_volume)
            self.alarm.set_enabled(self.app_settings.alarm_enabled)
            self.camera_thread.update_detection_settings(self.app_settings)
            self.cal_ear.set_value(f"{self.app_settings.ear_threshold:.2f}", "cierre ocular")
            self.cal_mar.set_value(f"{self.app_settings.mar_threshold:.2f}", "bostezo")
            self.cal_forward.set_value(f"{self.app_settings.lean_forward_threshold:.0f}°", "postura")
            self.cal_lateral.set_value(f"{self.app_settings.lean_lateral_threshold:.0f}°", "postura")
            self._log_event("Settings updated")

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------
    def closeEvent(self, event) -> None:
        if hasattr(self, "camera_thread"):
            self.camera_thread.stop()
        self.alarm.shutdown()
        event.accept()

    # ------------------------------------------------------------------
    # Stylesheet
    # ------------------------------------------------------------------
    def _apply_stylesheet(self) -> None:
        self.setStyleSheet(f"""
            QMainWindow {{ background-color: {COLOR_BG}; }}
            QWidget {{ font-family: 'Segoe UI', Arial, sans-serif; }}

            #headerCard, #cameraCard, #logCard, #statCard {{
                background-color: {COLOR_CARD};
                border: 1px solid {COLOR_CARD_BORDER};
                border-radius: 12px;
            }}

            #headerTitle {{
                color: {COLOR_TEXT}; font-size: 18px; font-weight: 700;
                letter-spacing: 1px;
            }}
            #headerStat {{
                color: {COLOR_SUBTEXT}; font-size: 13px; font-weight: 600;
                padding: 0 14px;
            }}
            #settingsButton {{
                background-color: {COLOR_BLUE}; color: white;
                border-radius: 8px; padding: 6px 16px; font-weight: 600;
            }}
            #settingsButton:hover {{ background-color: #2563eb; }}

            #cameraFeed {{
                background-color: #0b0d12; border-radius: 8px;
                color: {COLOR_SUBTEXT}; font-size: 14px;
            }}

            #statTitle {{
                color: {COLOR_SUBTEXT}; font-size: 11px; font-weight: 700;
                letter-spacing: 0.5px;
            }}
            #statValue {{
                color: {COLOR_TEXT}; font-size: 20px; font-weight: 700;
            }}

            #logTitle {{
                color: {COLOR_SUBTEXT}; font-size: 12px; font-weight: 700;
                letter-spacing: 1px; padding-bottom: 4px;
            }}
            #eventList {{
                background-color: #11141a; border: none; border-radius: 8px;
                color: {COLOR_TEXT}; font-size: 13px;
            }}
            #eventList::item {{ padding: 4px 6px; }}
        """)


    def _apply_stylesheet(self) -> None:
        self.setStyleSheet(f"""
            QMainWindow, QWidget#dashboard {{
                background-color: {COLOR_BG};
                color: {COLOR_TEXT};
            }}
            QWidget {{
                font-family: 'Segoe UI', Arial, sans-serif;
            }}
            QScrollArea#dashboardScroll {{
                background-color: {COLOR_BG};
                border: none;
            }}
            QFrame#panel, QFrame#cameraPanel {{
                background-color: #151d25;
                border: 1px solid #2a3946;
                border-radius: 14px;
            }}
            QLabel#brandIcon {{
                color: {COLOR_TEAL};
                background-color: #1c2a34;
                border-radius: 10px;
                font-size: 25px;
                padding: 2px 9px;
            }}
            QLabel#pageTitle {{
                color: {COLOR_TEXT};
                font-size: 24px;
                font-weight: 700;
            }}
            QLabel#engineBadge, QLabel#liveBadge, QLabel#fpsBadge,
            QLabel#poseBadge {{
                color: {COLOR_TEXT};
                background-color: #17222c;
                border: 1px solid #2d3d4b;
                border-radius: 9px;
                padding: 8px 12px;
                font-size: 12px;
            }}
            QLabel#engineBadge {{ color: #cbd5df; }}
            QLabel#clockLabel {{
                color: #93a4b4;
                font-size: 13px;
                font-weight: 600;
                padding: 0 5px;
            }}
            QPushButton#primaryButton, QPushButton#secondaryButton {{
                border-radius: 9px;
                padding: 10px 16px;
                font-weight: 600;
            }}
            QPushButton#primaryButton {{
                background-color: {COLOR_TEAL};
                color: #06211f;
                border: 1px solid {COLOR_TEAL};
            }}
            QPushButton#primaryButton:hover {{ background-color: #58e1cf; }}
            QPushButton#secondaryButton {{
                background-color: #17222c;
                color: {COLOR_TEXT};
                border: 1px solid #30404d;
            }}
            QPushButton#secondaryButton:hover {{ background-color: #22303b; }}
            QLabel#panelTitle {{
                color: {COLOR_TEXT};
                font-size: 16px;
                font-weight: 700;
            }}
            QLabel#panelSubtitle, QLabel#panelHint, QLabel#chartMeta,
            QLabel#legendLabel {{
                color: #8fa0af;
                font-size: 11px;
            }}
            QLabel#cameraFeed {{
                background-color: #090f14;
                border: 1px solid #253541;
                border-radius: 10px;
                color: #8fa0af;
                font-size: 14px;
            }}
            QLabel#cameraStatus {{
                color: {COLOR_TEAL};
                background-color: #122721;
                border: 1px solid {COLOR_TEAL};
                border-radius: 9px;
                padding: 8px 14px;
                font-size: 15px;
                font-weight: 700;
            }}
            QFrame#metricTile {{
                background-color: #1d2833;
                border: none;
                border-radius: 10px;
            }}
            QLabel#metricTitle {{
                color: #91a1b0;
                font-size: 10px;
                font-weight: 700;
                letter-spacing: 0.7px;
            }}
            QLabel#metricValue {{
                color: {COLOR_TEXT};
                font-size: 20px;
                font-weight: 700;
            }}
            QLabel#metricHint {{
                color: #8a9aa8;
                font-size: 10px;
            }}
            QListWidget#eventList {{
                background-color: #111a22;
                border: none;
                border-radius: 9px;
                color: {COLOR_TEXT};
                font-size: 12px;
                padding: 4px;
            }}
            QListWidget#eventList::item {{ padding: 7px 6px; }}
            QLabel#activeDot {{ color: {COLOR_TEAL}; font-size: 14px; }}
            QLabel#ruleTitle {{ color: {COLOR_TEXT}; font-size: 12px; }}
            QLabel#ruleDetail {{ color: #80919f; font-size: 10px; }}
            QLabel#activeBadge {{
                color: {COLOR_TEAL};
                background-color: #12322f;
                border-radius: 6px;
                padding: 4px 7px;
                font-size: 9px;
                font-weight: 700;
            }}
            QDialog {{ background-color: #151d25; color: {COLOR_TEXT}; }}
            QDialog QLabel {{ color: {COLOR_TEXT}; }}
            QDoubleSpinBox, QSpinBox, QComboBox {{
                background-color: #0f171e;
                color: {COLOR_TEXT};
                border: 1px solid #30404d;
                border-radius: 5px;
                padding: 4px;
            }}
            QCheckBox {{ color: {COLOR_TEXT}; }}
            QDialog QPushButton {{
                background-color: {COLOR_TEAL};
                color: #06211f;
                border-radius: 6px;
                padding: 6px 14px;
            }}
            QScrollBar:vertical {{
                background: #0f171e;
                width: 10px;
                margin: 0;
            }}
            QScrollBar::handle:vertical {{
                background: #344755;
                border-radius: 5px;
                min-height: 30px;
            }}
        """)


def run_app() -> None:
    """Entry point used by main.py to launch the Qt application."""
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
