"""
detector.py  (repo del grupo + MEJORAS PROPIAS)
Core detection logic: takes per-frame face-mesh landmarks and turns them
into EAR / MAR values, blink counts, drowsiness state, fatigue score,
head-pose direction, and an overall DriverStatus.

This module has NO GUI or camera dependencies, which keeps it independently
testable. It is driven by `mediapipe_detector.FaceMeshResult` objects.

MEJORAS PROPIAS sobre el detector del repositorio (cada una se puede apagar en
DetectionSettings para comparar contra el comportamiento original):
  1. use_head_down_rule : cabeza abajo sostenida            -> DROWSY
  2. use_face_lost_rule : cara perdida tras bajar la cabeza -> DROWSY
  3. use_pitch_gating   : con la cabeza muy inclinada usa un umbral de EAR mas
                          tolerante (tilt_ear_factor) para evitar falsas alarmas
                          al mirar hacia arriba
  pitch_down_sign       : poner -1.0 si Down/Up salen invertidos en la camara
Depuracion: variable de entorno DDS_DEBUG=1 imprime pitch/EAR cada segundo.
La deteccion de inclinacion del cuerpo (MediaPipe Pose) del repo se conserva.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Tuple

import cv2
import numpy as np

import utils
from mediapipe_detector import FaceMeshResult, PoseResult


class DriverStatus(Enum):
    NO_FACE = "No Face Detected"
    AWAKE = "Awake"
    BLINKING = "Blinking"
    SLEEPY = "Sleepy"
    YAWNING = "Yawning"
    DISTRACTED = "Distracted"
    DROWSY = "Drowsy"
    LEANING_FORWARD = "Leaning Forward"
    LEANING_LEFT = "Leaning Left"
    LEANING_RIGHT = "Leaning Right"


@dataclass
class DetectionSettings:
    """Mutable, user-configurable detection thresholds."""
    ear_threshold: float = 0.21
    mar_threshold: float = 0.6
    ear_consec_frames: int = 18           # frames eyes must stay closed
    head_yaw_threshold: float = 18.0
    head_pitch_threshold: float = 15.0
    sensitivity: str = "medium"           # low / medium / high
    lean_forward_threshold: float = 20.0   # degrees toward the camera
    lean_lateral_threshold: float = 24.0   # degrees to either side
    lean_consec_frames: int = 10            # frames before posture alert

    # --- Mejoras propias (valores por defecto SIN validar con datos) ----
    use_head_down_rule: bool = True
    head_down_seconds: float = 1.5        # cabeza abajo sostenida -> alarma
    use_face_lost_rule: bool = True
    face_lost_after_down_seconds: float = 1.0  # cara perdida tras bajar
    use_pitch_gating: bool = True
    ear_pitch_gate_deg: float = 20.0      # |pitch| mayor: umbral mas tolerante
    tilt_ear_factor: float = 0.75         # umbral efectivo = 0.21 * 0.75 = 0.16
    pitch_down_sign: float = 1.0          # -1.0 si Down/Up estan invertidos

    def apply_sensitivity(self) -> None:
        """Adjust thresholds based on a simple sensitivity preset."""
        if self.sensitivity == "low":
            self.ear_consec_frames = 25
        elif self.sensitivity == "high":
            self.ear_consec_frames = 12
        else:
            self.ear_consec_frames = 18


@dataclass
class FrameMetrics:
    """All derived values for a single processed frame."""
    timestamp: float
    face_found: bool
    ear: float = 0.0
    mar: float = 0.0
    blink_count: int = 0
    drowsy_count: int = 0
    fatigue_score: float = 0.0
    status: DriverStatus = DriverStatus.NO_FACE
    head_direction: str = "Center"
    body_lean_direction: str = "Center"
    body_lean_angle: float = 0.0
    confidence: float = 0.0
    eyes_closed_frames: int = 0
    bbox: Optional[Tuple[int, int, int, int]] = None
    left_eye_pts: List[Tuple[float, float]] = field(default_factory=list)
    right_eye_pts: List[Tuple[float, float]] = field(default_factory=list)
    mouth_pts: List[Tuple[float, float]] = field(default_factory=list)


class DrowsinessDetector:
    """
    Stateful per-session detector. Call `process(face_result)` once per
    camera frame; it returns a FrameMetrics snapshot describing the
    driver's current state.
    """

    def __init__(self, settings: DetectionSettings) -> None:
        self.settings = settings

        # Rolling state
        self._closed_frames = 0
        self._blink_count = 0
        self._drowsy_events = 0
        self._was_eye_closed = False
        self._yawn_in_progress = False

        self._ear_history: List[float] = []
        self._fatigue_score = 0.0

        self._session_start = time.time()
        self._last_blink_time = 0.0

        self._lean_candidate = "Center"
        self._lean_frames = 0

        # Estado de las mejoras propias
        self._head_down_since: Optional[float] = None
        self._lost_since: Optional[float] = None
        self._last_debug = 0.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process(self, face_result: FaceMeshResult,
                pose_result: Optional[PoseResult] = None) -> FrameMetrics:
        now = time.time()

        if not face_result.found:
            # Decay fatigue slowly when no face is visible, but don't reset.
            self._fatigue_score = utils.clamp(self._fatigue_score - 0.2, 0, 100)
            self._lean_candidate = "Center"
            self._lean_frames = 0

            # Mejora 2: si la cara desaparece cuando la cabeza ya estaba
            # abajo, se interpreta como cabeceo profundo, no como ausencia.
            lost_status = DriverStatus.NO_FACE
            if self.settings.use_face_lost_rule and self._head_down_since is not None:
                if self._lost_since is None:
                    self._lost_since = now
                if now - self._lost_since >= self.settings.face_lost_after_down_seconds:
                    lost_status = DriverStatus.DROWSY
            else:
                self._lost_since = None

            return FrameMetrics(
                timestamp=now,
                face_found=False,
                status=lost_status,
                fatigue_score=self._fatigue_score,
                blink_count=self._blink_count,
                drowsy_count=self._drowsy_events,
            )

        lm = face_result.landmarks
        w, h = face_result.frame_w, face_result.frame_h

        left_eye = utils.landmarks_to_points(lm, utils.LEFT_EYE_EAR_IDX, w, h)
        right_eye = utils.landmarks_to_points(lm, utils.RIGHT_EYE_EAR_IDX, w, h)
        mouth_pts = utils.landmarks_to_points(lm, utils.MOUTH_MAR_IDX, w, h)

        left_ear = utils.eye_aspect_ratio(left_eye)
        right_ear = utils.eye_aspect_ratio(right_eye)
        ear = (left_ear + right_ear) / 2.0
        mar = utils.mouth_aspect_ratio(mouth_pts)

        # --- Head pose (calculada ANTES del cierre de ojos, mejora 3) -----
        self._lost_since = None
        head_direction = "Center"
        tilted = False
        is_down = False
        pitch_eff = 0.0
        pose = utils.estimate_head_pose(lm, w, h)
        if pose is not None:
            pitch, yaw, _roll = pose
            pitch_eff = pitch * self.settings.pitch_down_sign
            head_direction = utils.classify_head_direction(
                pitch_eff, yaw,
                self.settings.head_yaw_threshold,
                self.settings.head_pitch_threshold,
            )
            tilted = abs(pitch_eff) > self.settings.ear_pitch_gate_deg
            is_down = pitch_eff > self.settings.head_pitch_threshold

        # --- Mejora 1: cabeza abajo sostenida -------------------------------
        is_head_down_drowsy = False
        if is_down:
            if self._head_down_since is None:
                self._head_down_since = now
            if self.settings.use_head_down_rule:
                is_head_down_drowsy = (
                    now - self._head_down_since >= self.settings.head_down_seconds
                )
        else:
            self._head_down_since = None

        # --- Mejora 3: umbral mas tolerante con la cabeza inclinada ---------
        # Con la cabeza inclinada los ojos abiertos se ven mas "achicados"
        # desde la camara. En vez de ignorar el EAR (alguien puede dormir con
        # la cabeza hacia atras) se compensa: ear_eff = ear / tilt_ear_factor.
        # El EAR que se muestra sigue siendo el valor crudo.
        if self.settings.use_pitch_gating and tilted:
            ear_eff = ear / self.settings.tilt_ear_factor
        else:
            ear_eff = ear

        if os.environ.get("DDS_DEBUG") and now - self._last_debug >= 1.0:
            self._last_debug = now
            print(f"[DDS] pitch={pitch_eff:6.1f}  EAR={ear:.3f}  "
                  f"EAR_comp={ear_eff:.3f}  dir={head_direction}  "
                  f"tilted={tilted}", flush=True)

        self._ear_history.append(ear_eff)
        if len(self._ear_history) > 60:
            self._ear_history.pop(0)

        # --- Blink / eye closure tracking -----------------------------
        eyes_closed = ear_eff < self.settings.ear_threshold
        if eyes_closed:
            self._closed_frames += 1
        else:
            if self._was_eye_closed and 2 <= self._closed_frames < self.settings.ear_consec_frames:
                # A short closure that re-opened counts as a blink.
                self._blink_count += 1
                self._last_blink_time = now
            self._closed_frames = 0
        self._was_eye_closed = eyes_closed

        is_drowsy_eyes = self._closed_frames >= self.settings.ear_consec_frames
        if is_drowsy_eyes and self._closed_frames == self.settings.ear_consec_frames:
            self._drowsy_events += 1

        # --- Yawn tracking ----------------------------------------------
        is_yawning = mar > self.settings.mar_threshold
        if is_yawning and not self._yawn_in_progress:
            self._yawn_in_progress = True
        elif not is_yawning:
            self._yawn_in_progress = False

        # --- Torso lean tracking ----------------------------------------
        body_lean_direction = "Center"
        body_lean_angle = 0.0
        if pose_result is not None and pose_result.found:
            body_lean_direction, body_lean_angle = utils.classify_body_lean(
                pose_result.landmarks,
                self.settings.lean_forward_threshold,
                self.settings.lean_lateral_threshold,
            )

        if body_lean_direction == "Center":
            self._lean_candidate = "Center"
            self._lean_frames = 0
        elif body_lean_direction == self._lean_candidate:
            self._lean_frames += 1
        else:
            self._lean_candidate = body_lean_direction
            self._lean_frames = 1

        body_lean_alert = (
            body_lean_direction != "Center" and
            self._lean_frames >= self.settings.lean_consec_frames
        )

        # --- Fatigue score (0-100) ----------------------------------------
        # Combine: proportion of recent frames with low EAR + drowsy events
        # + yawn frequency, smoothed over time for a stable gauge reading.
        avg_recent_ear = utils.moving_average(self._ear_history, window=30)
        ear_component = utils.clamp(
            (self.settings.ear_threshold + 0.08 - avg_recent_ear) / 0.08 * 60,
            0, 60
        )
        closure_component = utils.clamp(
            (self._closed_frames / max(self.settings.ear_consec_frames, 1)) * 30,
            0, 30
        )
        yawn_component = 10.0 if is_yawning else 0.0
        target_fatigue = ear_component + closure_component + yawn_component
        # Smooth toward target to avoid jitter
        self._fatigue_score += (target_fatigue - self._fatigue_score) * 0.15
        self._fatigue_score = utils.clamp(self._fatigue_score, 0, 100)

        # --- Overall status -------------------------------------------------
        if is_drowsy_eyes or is_head_down_drowsy:
            status = DriverStatus.DROWSY
        elif body_lean_alert:
            status = {
                "Forward": DriverStatus.LEANING_FORWARD,
                "Left": DriverStatus.LEANING_LEFT,
                "Right": DriverStatus.LEANING_RIGHT,
            }[body_lean_direction]
        elif is_yawning:
            status = DriverStatus.YAWNING
        elif head_direction != "Center":
            status = DriverStatus.DISTRACTED
        elif self._fatigue_score > 55:
            status = DriverStatus.SLEEPY
        elif eyes_closed:
            status = DriverStatus.BLINKING
        else:
            status = DriverStatus.AWAKE

        # --- Bounding box from landmark extremes --------------------------
        xs = [p.x * w for p in lm]
        ys = [p.y * h for p in lm]
        bbox = (int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)))

        # --- Detection confidence (heuristic, based on landmark spread) ---
        confidence = 0.0
        if bbox:
            box_w = max(bbox[2] - bbox[0], 1)
            confidence = utils.clamp(box_w / w * 220, 40, 99)

        return FrameMetrics(
            timestamp=now,
            face_found=True,
            ear=ear,
            mar=mar,
            blink_count=self._blink_count,
            drowsy_count=self._drowsy_events,
            fatigue_score=self._fatigue_score,
            status=status,
            head_direction=head_direction,
            body_lean_direction=body_lean_direction,
            body_lean_angle=body_lean_angle,
            confidence=confidence,
            eyes_closed_frames=self._closed_frames,
            bbox=bbox,
            left_eye_pts=left_eye,
            right_eye_pts=right_eye,
            mouth_pts=mouth_pts,
        )

    def session_seconds(self) -> float:
        """Elapsed seconds since this detector was instantiated."""
        return time.time() - self._session_start

    def reset_session(self) -> None:
        """Reset all counters and timers for a fresh session."""
        self._closed_frames = 0
        self._blink_count = 0
        self._drowsy_events = 0
        self._was_eye_closed = False
        self._yawn_in_progress = False
        self._ear_history.clear()
        self._fatigue_score = 0.0
        self._session_start = time.time()
        self._last_blink_time = 0.0
        self._lean_candidate = "Center"
        self._lean_frames = 0
        self._head_down_since = None
        self._lost_since = None
