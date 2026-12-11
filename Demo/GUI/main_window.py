#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# ============== Imports ==============

# from __future__ import absolute_import, division, print_function

import math
import ctypes
import datetime
import errno
import signal
import socket
import csv
import sys
import os
import subprocess
import threading
import time
import traceback
from io import BytesIO

from PyQt5.QtWidgets import *
from PyQt5.QtGui import *
from PyQt5.QtWidgets import QApplication, QPushButton, QLineEdit
from PyQt5.QtGui import QIcon
from PyQt5 import QtCore
from PyQt5.QtCore import Qt, pyqtSlot
from PyQt5.QtWidgets import  QWidget, QLabel, QApplication
from PyQt5.QtGui import QImage, QPixmap, QGuiApplication
import PyQt5.QtWidgets,PyQt5.QtCore

# from behaviours_m import *
from Utils.DSP.amplitude import Amplitude
# import CognitiveSystem
#import Feedback
# import GoogleSpeechMicStream
# import GoogleSpeechFileStream
#import DeepSpeechMicStream
#import DeepSpeechFileStream
# import WavVecMicStream
# import WavVecFileStream
# import WhisperFileStream
# import WhisperMicStream

# from EMS_Agent.Interface import EMSTinyBERTSystem

from EMS_Agent.protocol_manager import ProtocolManager
from EMS_Speech.EMS_GSpeech.stream_manager import (
    GoogleSpeechStreamManager,
    configure_credentials as configure_google_credentials,
    credentials_available as google_credentials_available,
)
from EMS_Speech.EMS_Whisper.stream_manager import SpeechProcessManager
from EMS_Speech.EMS_AssemblyAI import (
    AssemblyAISpeechStreamManager,
    api_key_available as assemblyai_key_available,
)
from GUI.imu_stream import IMUStreamManager
from GUI.inference_server import InferenceServerMonitor
from GUI.manikin_stream import ManikinStreamManager, SOURCE_LABELS as MANIKIN_SOURCE_LABELS
from GUI.cpr_widgets import CprMetricTile, CprWaveformView
from EMS_CPR.cpr_session import depth_feedback, rate_feedback
from EMS_CPR.cpr_calibration import age_text as calibration_age_text
from EMS_Vision.stream_manager import VisionStreamManager
from EMS_Vision.video_hud import MODES as HUD_MODES, VideoHud
from IO.audio_output import AudioStreamManager
# from smartwatch_streaming import Thread_Watch, IMUThread
#from Feedback import FeedbackClient

from Utils.GenUtils.genutils import InternetCheckThread, get_local_ipv4
from Utils.process_guard import popen_die_with_parent_kwargs, terminate_child_processes
from Utils.runtime_paths import demo_path, etc_path
from Utils.env_config import API_KEY_NAMES, ENV_FILE, load_env_file
from Utils import pipeline_config

from IO import srt_receiver as sim_seb
from IO.local_file_sampler import LocalFileSamplerProcess
from IO.bbox_engine import reset_bbox_engine
from IO.feedback_engine import reset_feedback_engine
from IO.cpr_engine import reset_cpr_engine

from EMS_Vision.video_ml_client import VideoMLClient
from EMS_Vision import claude_activity

from GUI import theme
from GUI.widgets import Card, CurrentPageStack, StatusPill, VideoView

chunkdata = []


def _tcp_port_owner(host, port):
    """None if (host, port) can be bound, else a description of who holds it."""
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)  # like aiohttp
        probe.bind((host or "0.0.0.0", port))
        return None
    except OSError as exc:
        if exc.errno != errno.EADDRINUSE:
            return None  # let the server report anything else itself
    finally:
        probe.close()
    try:
        import psutil
        for conn in psutil.net_connections(kind="tcp"):
            if conn.laddr and conn.laddr.port == port and conn.status == psutil.CONN_LISTEN and conn.pid:
                proc = psutil.Process(conn.pid)
                return f"PID {conn.pid} ({' '.join(proc.cmdline())[-80:]})"
    except Exception:
        pass
    return "another process"

datacollection = False
videostream = False
audiostream = False
smartwatchStream = False
manikinStream = False
conceptExtractionStream = False
protocolStream = False
interventionStream = False
transcriptStream = False

curr_date = datetime.datetime.now()
dt_string = curr_date.strftime("%d-%m-%Y-%H-%M-%S")

data_path = str(demo_path("data_collection_folder", dt_string)) + "/"

# ================================================================== GUI ==================================================================


# Main Window of the Application




# Hard limit for the whole shutdown; after this the remaining children are
# killed and the process exits so the window can never hang on close.
SHUTDOWN_WATCHDOG_MS = 30000


class _StopWorker(QtCore.QThread):
    """
    Runs (label, callable) stop steps off the GUI thread so the window keeps
    painting (and the shutdown dialog shows progress) while managers join
    their processes. Each step is isolated: one failing never skips the rest.
    """

    progress = QtCore.pyqtSignal(str)

    def __init__(self, steps):
        super().__init__()
        self.steps = steps

    def run(self):
        for label, fn in self.steps:
            self.progress.emit(label)
            started = time.monotonic()
            try:
                fn()
            except Exception:
                print(f"[Shutdown] Step failed: {label}")
                traceback.print_exc()
            print(f"[Shutdown] {label} ({time.monotonic() - started:.1f}s)")


def _terminate_popen(proc, timeout=3.0):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=1)
    if proc.stdout is not None:
        try:
            proc.stdout.close()
        except Exception:
            pass


def _sweep_leftover_children():
    leftovers = terminate_child_processes(timeout=2.0)
    for desc in leftovers:
        print(f"[Shutdown] Stopped leftover child process: {desc}")


class MainWindow(QWidget):

    # Data sources: (key used by the logic, label shown in the dropdown)
    DATA_SOURCES = (
        ("simulator", "Simulator"),
        ("smartglass", "Smart Glasses"),
        ("local files", "Local Files"),
    )
    SIDEBAR_WIDTH = 320
    TEXT_PANE_MAX_LINES = 2000

    def __init__(self, width, height):
        super(MainWindow, self).__init__()

        self.VideoMLProcess = None
        # Live preview HUD; outlives the video pipeline so the mode sticks.
        self.video_hud = VideoHud(os.environ.get("EMS_VIDEO_HUD", "full").strip().lower())
        # Auto layout (right column share, video card fitted to its width)
        # until the user drags a divider.
        self._user_sized_main = False
        self._user_sized_center = False

        # Fields
        self.screen_width = width
        self.screen_height = height
        self.SpeechThread = None
        self.CognitiveSystemThread = None
        self.EMSAgentThread = None
        #self.FeedbackThread = None
        self.stopped = 0
        self.reset = 0
        self.maximal = Amplitude()
        self.finalSpeechSegmentsSpeech = []
        self.finalSpeechSegmentsNLP = []
        self.nonFinalText = ""

        self.ip_address = get_local_ipv4()
        self.internet_available = False

        self.VideoThread = None
        self.VideoProcess = None
        self.AudioProcess = None
        self.IMUProcess = None
        self.ManikinProcess = None
        self._manikin_state = None
        self.SpeechProcess = None
        self.ProtocolProcess = None
        self.srt_client = None
        self.smartglass_process = None
        self.smartglass_log_thread = None
        self.smartglass_ws_url = None
        self.showing_qr_code = False
        self.shutdown_dialog = None
        self.shutdown_dialog_message = None
        self.is_closing = False
        self._stop_worker = None
        self._close_requested = False
        self._shutdown_complete = False
        self.simulator_config = {
            "height": 270,
            "width": 480,
            "ip": "127.0.0.1",
            "port": 9000,
        }
        self.smartglass_config = {
            "host": pipeline_config.smartglass_ip or "0.0.0.0",
            "port": pipeline_config.smartglass_port or 8889,
        }

        #whisper
        self.WhisperSubprocess = None

        self.setWindowTitle('CognitiveEMS Demo')
        self.setWindowIcon(QIcon(str(demo_path("Images", "Logos", "UVA.png"))))
        self.setMinimumSize(1024, 600)
        self._set_initial_geometry()

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 14)
        root.setSpacing(10)
        root.addLayout(self._build_header())

        self.MainSplitter = QSplitter(Qt.Horizontal)
        self.MainSplitter.setChildrenCollapsible(False)
        self.MainSplitter.setHandleWidth(10)
        self.MainSplitter.addWidget(self._build_sidebar())
        self.MainSplitter.addWidget(self._build_center_column())
        self.MainSplitter.addWidget(self._build_right_column())
        self.MainSplitter.setStretchFactor(0, 0)
        self.MainSplitter.setStretchFactor(1, 1)
        self.MainSplitter.setStretchFactor(2, 0)
        root.addWidget(self.MainSplitter, 1)
        self._apply_initial_splitter_sizes()
        # splitterMoved is only emitted for user drags, not setSizes().
        self.MainSplitter.splitterMoved.connect(self._on_main_splitter_moved)
        self.CenterSplitter.splitterMoved.connect(self._on_center_splitter_moved)
        self._auto_layout_timer = QtCore.QTimer(self)
        self._auto_layout_timer.setSingleShot(True)
        self._auto_layout_timer.setInterval(0)
        self._auto_layout_timer.timeout.connect(self._auto_layout)

        # Populate the Message Box with welcome message
        system_info_path = etc_path("System_Info.txt")
        system_info_text = system_info_path.read_text() if system_info_path.exists() else ""
        if system_info_text:
            self.MsgBox.setText(system_info_text)
        self.UpdateMsgBox(["Ready to start speech recognition!"])

        # Full screen toggle
        QShortcut(QKeySequence(Qt.Key_F11), self, self._toggle_fullscreen)
        QShortcut(QKeySequence(Qt.Key_Escape), self, self._leave_fullscreen)

        # Show the config page for the default source and sync audio playback
        self.UpdateDataSourceConfig(self._current_source())
        self._update_smartwatch_visibility()
        self._update_manikin_visibility()

        # Thread for internet check
        self.internet_check_thread = InternetCheckThread()
        self.internet_check_thread.internet_status_signal.connect(self.update_internet_status)
        self.internet_check_thread.start()

        # Inference server: started in the background if it isn't running
        # (left running on close). Warm-up runs once it answers.
        self._inference_state = None
        self._inference_warmed = False
        self.inference_monitor = InferenceServerMonitor()
        self.inference_monitor.statusChanged.connect(self._on_inference_status)
        self.inference_monitor.start()
        self.start_video_audio_imu_processes()

    # ================================================================== Layout ==================================================================
    def _set_initial_geometry(self):
        """Size for the non-maximised state: 90% of the available screen area."""
        screen = QApplication.primaryScreen()
        if screen is None:
            return
        avail = screen.availableGeometry()
        w = max(self.minimumWidth(), int(avail.width() * 0.9))
        h = max(self.minimumHeight(), int(avail.height() * 0.9))
        self.setGeometry(
            avail.x() + (avail.width() - w) // 2,
            avail.y() + (avail.height() - h) // 2,
            w,
            h,
        )

    def _apply_initial_splitter_sizes(self):
        total = max(self.width() - 28, 1000)
        right = max(300, int(total * 0.21))
        center = max(400, total - self.SIDEBAR_WIDTH - right)
        self.MainSplitter.setSizes([self.SIDEBAR_WIDTH, center, right])

    def _fit_video_height(self):
        """Give the video card the height its width can fill (16:9), so the
        picture has no side bars; the cards below get the rest."""
        video_card = self.CenterSplitter.widget(0)
        sizes = self.CenterSplitter.sizes()
        avail = sum(sizes)
        if avail <= 0 or self.video.width() <= 0:
            return
        chrome = video_card.height() - self.video.height()
        wanted = int(self.video.width() * 9 / 16) + chrome
        bottom_min = self.InfoSplitter.minimumSizeHint().height()
        video_h = max(video_card.minimumSizeHint().height(), min(wanted, avail - bottom_min))
        if abs(video_h - sizes[0]) > 2:
            self.CenterSplitter.setSizes([video_h, avail - video_h])

    def _auto_layout(self):
        if not self._user_sized_main:
            self._apply_initial_splitter_sizes()
        if not self._user_sized_center:
            self._fit_video_height()

    def _schedule_auto_layout(self):
        if hasattr(self, "_auto_layout_timer"):
            self._auto_layout_timer.start()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._schedule_auto_layout()

    def _on_main_splitter_moved(self, *_args):
        self._user_sized_main = True

    def _on_center_splitter_moved(self, *_args):
        self._user_sized_center = True

    @staticmethod
    def _logo(path, height):
        label = QLabel()
        pixmap = QPixmap(str(path))
        if not pixmap.isNull():
            label.setPixmap(pixmap.scaledToHeight(height, Qt.SmoothTransformation))
        label.setAlignment(Qt.AlignCenter)
        return label

    def _build_header(self):
        header = QHBoxLayout()
        header.setSpacing(10)
        header.setContentsMargins(2, 0, 2, 8)  # room between the header and the cards

        self.MainLabel = QLabel('CognitiveEMS')
        self.MainLabel.setObjectName("AppTitle")
        header.addWidget(self.MainLabel)
        header.addSpacing(8)

        self.RunStatusLabel = StatusPill("Idle", "neutral")
        self.RunStatusLabel.setToolTip("Pipeline state")
        header.addWidget(self.RunStatusLabel)
        self.SceneTimePill = StatusPill("Scene Time --:--", "neutral")
        self.SceneTimePill.setToolTip(
            "Scene time: elapsed since Start was pressed (frozen at Stop)"
        )
        header.addWidget(self.SceneTimePill)
        self._scene_started_at = None
        self._scene_timer = QtCore.QTimer(self)
        self._scene_timer.setInterval(1000)
        self._scene_timer.timeout.connect(self._update_scene_time)
        self.InternetAvailLabel = StatusPill("Checking internet…", "neutral", icon="globe")
        self.InternetAvailLabel.setToolTip("Internet connectivity (needed for cloud speech: Google, AssemblyAI)")
        header.addWidget(self.InternetAvailLabel)
        self.InferencePill = StatusPill("Inference: checking…", "neutral", icon="server")
        self.InferencePill.setToolTip("Vision inference server (Docker)")
        self.InferencePill.clicked.connect(self._on_inference_pill_clicked)
        header.addWidget(self.InferencePill)
        # Shown only while the Manikin modality is ticked.
        self.ManikinPill = StatusPill("Manikin idle", "neutral", icon="bluetooth")
        self.ManikinPill.setToolTip("CPR manikin connection")
        self.ManikinPill.hide()
        header.addWidget(self.ManikinPill)
        self.IpAddressLabel = StatusPill("IP " + str(self.ip_address), "neutral")
        self.IpAddressLabel.setToolTip("Local IP address of this machine")
        self.IpAddressLabel.setTextInteractionFlags(Qt.TextSelectableByMouse)
        header.addWidget(self.IpAddressLabel)

        header.addStretch(1)


        self.PictureBox = self._logo(demo_path("Images", "Logos", "LinkLabLogo.png"), 30)
        header.addWidget(self.PictureBox)
        header.addSpacing(6)
        self.UVALogoBox = self._logo(demo_path("Images", "Logos", "UVA.png"), 38)
        header.addWidget(self.UVALogoBox)
        return header

    def _build_sidebar(self):
        self.ControlPanel = QWidget()
        self.ControlPanel.setObjectName("SidebarContents")
        side = QVBoxLayout(self.ControlPanel)
        side.setContentsMargins(0, 0, 4, 0)
        side.setSpacing(8)

        # ---- data source ----
        source_card = Card("Data Source")
        self.DataSourceBox = QComboBox()
        for key, label in self.DATA_SOURCES:
            self.DataSourceBox.addItem(label, key)
        self.DataSourceBox.currentIndexChanged.connect(
            lambda _index: self.UpdateDataSourceConfig(self._current_source())
        )
        source_card.addWidget(self.DataSourceBox)

        self.ConfigGroupBox = QGroupBox()
        self.ConfigGroupBox.setObjectName("FlatGroup")
        config_layout = QVBoxLayout(self.ConfigGroupBox)
        config_layout.setContentsMargins(0, 0, 0, 0)
        self.ConfigStack = CurrentPageStack()
        self._config_pages = {
            "simulator": self._build_simulator_page(),
            "smartglass": self._build_smartglass_page(),
            "local files": self._build_local_files_page(),
        }
        for page in self._config_pages.values():
            self.ConfigStack.addWidget(page)
        config_layout.addWidget(self.ConfigStack)
        source_card.addWidget(self.ConfigGroupBox)
        side.addWidget(source_card)

        # ---- speech model ----
        speech_card = Card("Speech Recognition")
        self.GoogleSpeechRadioButton = QRadioButton("Google Speech (Cloud)", self)
        self.GoogleSpeechRadioButton.setEnabled(google_credentials_available())
        if not google_credentials_available():
            self.GoogleSpeechRadioButton.setToolTip(
                "No Google credentials: set GOOGLE_APPLICATION_CREDENTIALS in Demo/.env "
                "to the service-account JSON (see Demo/.env.example)"
            )
        self.GoogleSpeechRadioButton.setChecked(False)
        self.GoogleSpeechRadioButton.toggled.connect(self.on_speech_mode_changed)
        speech_card.addWidget(self.GoogleSpeechRadioButton)

        self.AssemblyAISpeechRadioButton = QRadioButton("AssemblyAI Medical (Cloud)", self)
        self.AssemblyAISpeechRadioButton.setEnabled(assemblyai_key_available())
        self.AssemblyAISpeechRadioButton.setToolTip(
            "AssemblyAI real-time STT with Medical Mode. Billed only while a scene "
            "is running and audio is streaming."
            if assemblyai_key_available() else
            "No AssemblyAI API key: set ASSEMBLYAI_API_KEY in Demo/.env "
            "(see Demo/.env.example)"
        )
        self.AssemblyAISpeechRadioButton.setChecked(False)
        self.AssemblyAISpeechRadioButton.toggled.connect(self.on_speech_mode_changed)
        speech_card.addWidget(self.AssemblyAISpeechRadioButton)

        self.MLSpeechRadioButton = QRadioButton("OpenAI Whisper (Local)", self)
        self.MLSpeechRadioButton.setEnabled(True)
        self.MLSpeechRadioButton.setChecked(True)
        self.MLSpeechRadioButton.toggled.connect(self.on_speech_mode_changed)
        speech_card.addWidget(self.MLSpeechRadioButton)

        vu_row = QHBoxLayout()
        vu_row.setSpacing(8)
        self.MicPictureBox = self._logo(demo_path("Images", "Logos", "mic2.png"), 18)
        self.MicPictureBox.setToolTip("Microphone level")
        vu_row.addWidget(self.MicPictureBox)
        self.VUMeter = QProgressBar()
        self.VUMeter.setMaximum(100)
        self.VUMeter.setValue(0)
        self.VUMeter.setTextVisible(False)
        self.VUMeter.setToolTip("Microphone level")
        vu_row.addWidget(self.VUMeter, 1)
        speech_card.addLayout(vu_row)
        side.addWidget(speech_card)

        # ---- activity recognition ----
        activity_card = Card("Activity Recognition")
        self.ActivityBackendBox = QComboBox()
        for key, text in self.ACTIVITY_BACKEND_LABELS:
            self.ActivityBackendBox.addItem(text, key)
        cloud_ok = claude_activity.anthropic_key_available()
        if not cloud_ok:
            # Grey out the Claude options (index 0 is the local model).
            for i in range(1, self.ActivityBackendBox.count()):
                self.ActivityBackendBox.model().item(i).setEnabled(False)
        self.ActivityBackendBox.setToolTip(
            "Local: the on-device model (cardiac-arrest steps).\n"
            "Cloud: Claude names the action from short video clips, including stroke checks, "
            "vitals and ECG (~1.5 s behind; ~$0.50 per 3 min of video).\n"
            "Hybrid: the local model; Claude is asked only while the local model is unsure "
            "(~$0.10-0.20 per 3 min)."
            if cloud_ok else
            "Cloud and Hybrid need ANTHROPIC_API_KEY in Demo/.env (see Demo/.env.example)"
        )
        default_backend = getattr(pipeline_config, "activity_backend", "local")
        if not cloud_ok:
            default_backend = "local"
        index = self.ActivityBackendBox.findData(default_backend)
        self.ActivityBackendBox.setCurrentIndex(max(index, 0))
        self.ActivityBackendBox.currentIndexChanged.connect(self.on_activity_backend_changed)
        activity_card.addWidget(self.ActivityBackendBox)
        side.addWidget(activity_card)

        # ---- modalities ----
        modality_card = Card("Modalities")
        self.ModalityGroupBox = QGroupBox()
        self.ModalityGroupBox.setObjectName("FlatGroup")
        grid = QGridLayout(self.ModalityGroupBox)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(6)
        for col, text in ((1, "Stream"), (2, "ML")):
            head = QLabel(text)
            head.setObjectName("FieldHint")
            head.setAlignment(Qt.AlignCenter)
            grid.addWidget(head, 0, col)

        def modality_row(row, name, stream_checked, ml_checked):
            grid.addWidget(QLabel(name), row, 0)
            stream_box = QCheckBox()
            stream_box.setChecked(stream_checked)
            stream_box.setToolTip(f"{name}: stream")
            ml_box = QCheckBox()
            ml_box.setChecked(ml_checked)
            ml_box.setToolTip(f"{name}: run ML")
            grid.addWidget(stream_box, row, 1, Qt.AlignCenter)
            grid.addWidget(ml_box, row, 2, Qt.AlignCenter)
            return stream_box, ml_box

        self.VideoCheckBox, self.VideoMLCheckBox = modality_row(1, "Video", True, False)
        self.AudioCheckBox, self.AudioMLCheckBox = modality_row(2, "Audio", True, True)
        self.SmartWatchCheckBox, self.SmartWatchMLCheckBox = modality_row(3, "Smartwatch", True, False)
        # CPR manikin: one box (connect on Start); there is no ML for it.
        grid.addWidget(QLabel("Manikin"), 4, 0)
        self.ManikinCheckBox = QCheckBox()
        self.ManikinCheckBox.setChecked(False)
        self.ManikinCheckBox.setToolTip("CPR manikin: connect when Start is pressed")
        grid.addWidget(self.ManikinCheckBox, 4, 1, Qt.AlignCenter)
        grid.setColumnStretch(0, 1)
        self.SmartWatchCheckBox.toggled.connect(self._update_smartwatch_visibility)
        self.SmartWatchMLCheckBox.toggled.connect(self._update_smartwatch_visibility)
        modality_card.addWidget(self.ModalityGroupBox)

        self.ManikinSourceRow = QWidget()
        manikin_form = self._form()
        self.ManikinSourceRow.setLayout(manikin_form)
        self.ManikinSourceBox = QComboBox()
        for key in ("ble", "serial", "sim"):
            self.ManikinSourceBox.addItem(MANIKIN_SOURCE_LABELS[key], key)
        default_source = os.environ.get("EMS_MANIKIN_SOURCE", "ble")
        index = self.ManikinSourceBox.findData(default_source)
        self.ManikinSourceBox.setCurrentIndex(max(0, index))
        self.ManikinSourceBox.setToolTip(
            "How the manikin is connected. Bluetooth: wireless manikin. "
            "Arduino: wired sensor on USB. Simulator: fake data for testing.")
        manikin_form.addRow("Manikin link", self.ManikinSourceBox)
        modality_card.addWidget(self.ManikinSourceRow)
        self.ManikinCheckBox.toggled.connect(self._update_manikin_visibility)
        self.ManikinSourceBox.currentIndexChanged.connect(lambda _i: self._reset_manikin_pill())
        side.addWidget(modality_card)

        # ---- start / stop ----
        run_row = QHBoxLayout()
        run_row.setSpacing(8)
        self.StartButton = QPushButton('Start', self)
        self.StartButton.setObjectName("PrimaryButton")
        self.StartButton.setMinimumHeight(36)
        self.StartButton.clicked.connect(self.StartButtonClick)
        run_row.addWidget(self.StartButton)

        self.StopButton = QPushButton('Stop', self)
        self.StopButton.setObjectName("DangerButton")
        self.StopButton.setMinimumHeight(36)
        self.StopButton.clicked.connect(self.StopButtonClick)
        self.StopButton.setEnabled(False)
        run_row.addWidget(self.StopButton)
        side.addLayout(run_row)

        # ---- session extras (kept for later; disabled for now) ----
        session_row = QHBoxLayout()
        session_row.setSpacing(8)
        self.SaveButton = QPushButton('Save State', self)
        self.SaveButton.clicked.connect(self.SaveButtonClick)
        self.SaveButton.setEnabled(False)
        session_row.addWidget(self.SaveButton)
        self.GenerateFormButton = QPushButton('Generate Form', self)
        #self.GenerateFormButton.clicked.connect(self.GenerateFormButtonClick)
        self.GenerateFormButton.setEnabled(False)
        session_row.addWidget(self.GenerateFormButton)
        side.addLayout(session_row)

        side.addStretch(1)

        self.SidebarScroll = QScrollArea()
        self.SidebarScroll.setObjectName("Sidebar")
        self.SidebarScroll.setWidgetResizable(True)
        self.SidebarScroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.SidebarScroll.setFrameShape(QFrame.NoFrame)
        self.SidebarScroll.setWidget(self.ControlPanel)
        self.SidebarScroll.setMinimumWidth(280)
        self.SidebarScroll.setMaximumWidth(420)
        return self.SidebarScroll

    @staticmethod
    def _form():
        form = QFormLayout()
        form.setContentsMargins(0, 4, 0, 0)
        form.setHorizontalSpacing(10)
        form.setVerticalSpacing(6)
        form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        return form

    @staticmethod
    def _resolution_row(width_box, height_box):
        row = QHBoxLayout()
        row.setSpacing(6)
        row.addWidget(width_box, 1)
        times = QLabel("×")
        times.setObjectName("FieldHint")
        row.addWidget(times)
        row.addWidget(height_box, 1)
        return row

    def _build_simulator_page(self):
        page = QWidget()
        form = self._form()
        page.setLayout(form)

        self.WidthSpinBox = QSpinBox()
        self.WidthSpinBox.setRange(320, 3840)
        self.WidthSpinBox.setValue(self.simulator_config["width"])
        self.HeightSpinBox = QSpinBox()
        self.HeightSpinBox.setRange(240, 2160)
        self.HeightSpinBox.setValue(self.simulator_config["height"])
        form.addRow("Resolution", self._resolution_row(self.WidthSpinBox, self.HeightSpinBox))

        self.IPAddressLineEdit = QLineEdit()
        self.IPAddressLineEdit.setText(self.simulator_config["ip"])
        self.IPAddressLineEdit.setPlaceholderText("e.g., 192.168.1.100")
        form.addRow("IP Address", self.IPAddressLineEdit)

        self.PortSpinBox = QSpinBox()
        self.PortSpinBox.setRange(1024, 65535)
        self.PortSpinBox.setValue(self.simulator_config["port"])
        form.addRow("Port", self.PortSpinBox)
        return page

    def _build_smartglass_page(self):
        page = QWidget()
        form = self._form()
        page.setLayout(form)

        self.SmartglassListenLabel = QLabel()
        self.SmartglassListenLabel.setObjectName("FieldValue")
        form.addRow("Server", self.SmartglassListenLabel)

        self.SmartglassUrlLabel = QLabel()
        self.SmartglassUrlLabel.setObjectName("FieldValue")
        self.SmartglassUrlLabel.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.SmartglassUrlLabel.setWordWrap(True)
        form.addRow("Phone URL", self.SmartglassUrlLabel)

        hint = QLabel("Press Start, then scan the QR code shown in the video panel.")
        hint.setObjectName("FieldHint")
        hint.setWordWrap(True)
        form.addRow(hint)
        self._refresh_smartglass_info()
        return page

    def _refresh_smartglass_info(self):
        if not hasattr(self, "SmartglassUrlLabel"):
            return
        bind_host = self._smartglass_bind_host()
        port = self._smartglass_port()
        self.SmartglassListenLabel.setText(f"{bind_host}:{port}")
        self.SmartglassUrlLabel.setText(self._build_smartglass_ws_url(bind_host, port))

    def _build_local_files_page(self):
        page = QWidget()
        form = self._form()
        page.setLayout(form)

        def file_row(edit, slot):
            row = QHBoxLayout()
            row.setSpacing(6)
            row.addWidget(edit, 1)
            browse = QPushButton("Browse…")
            browse.setObjectName("SmallButton")
            browse.clicked.connect(slot)
            row.addWidget(browse)
            return row

        self.LocalVideoPathEdit = QLineEdit()
        self.LocalVideoPathEdit.setPlaceholderText("Select .mp4 file…")
        form.addRow("Video", file_row(self.LocalVideoPathEdit, self._browse_local_video))

        self.LocalCSVPathEdit = QLineEdit()
        self.LocalCSVPathEdit.setPlaceholderText("Select .csv file…")
        form.addRow("CSV", file_row(self.LocalCSVPathEdit, self._browse_local_csv))

        self.LocalFPSSpinBox = QSpinBox()
        self.LocalFPSSpinBox.setRange(1, 120)
        self.LocalFPSSpinBox.setValue(30)
        form.addRow("FPS", self.LocalFPSSpinBox)

        self.LocalWidthSpinBox = QSpinBox()
        self.LocalWidthSpinBox.setRange(320, 3840)
        self.LocalWidthSpinBox.setValue(480)
        self.LocalHeightSpinBox = QSpinBox()
        self.LocalHeightSpinBox.setRange(240, 2160)
        self.LocalHeightSpinBox.setValue(270)
        form.addRow("Resolution", self._resolution_row(self.LocalWidthSpinBox, self.LocalHeightSpinBox))

        self.LocalLoopCheckBox = QCheckBox("Loop playback")
        self.LocalLoopCheckBox.setChecked(False)
        form.addRow(self.LocalLoopCheckBox)
        return page

    def _text_pane(self, max_lines=None):
        pane = QTextEdit()
        pane.setReadOnly(True)
        if max_lines:
            pane.document().setMaximumBlockCount(max_lines)
        pane.setMinimumHeight(60)
        return pane

    def _build_center_column(self):
        # ---- video ----
        video_card = Card("Video", "Live preview")
        self.VideoSubLabel = video_card.title_label
        hud_label = QLabel("HUD")
        hud_label.setObjectName("CardSubtitle")
        video_card.add_header_widget(hud_label)
        video_card.add_header_widget(self._build_hud_toggle())
        self.video = VideoView()
        self.video.resized.connect(self._on_video_view_resized)
        video_card.addWidget(self.video, 1)

        # ---- CPR manikin (collapses when the Manikin box is unticked) ----
        self.CprCard = self._build_cpr_card()

        # ---- vision ----
        vision_card = Card("Vision Information")
        self.VisionInformationLabel = vision_card.title_label
        self.VisionInformation = self._text_pane()
        vision_card.addWidget(self.VisionInformation, 1)

        # ---- smartwatch (collapses when neither smartwatch box is ticked) ----
        self.SmartwatchCard = Card("Smartwatch Activity")
        self.SmartwatchLabel = self.SmartwatchCard.title_label
        self.Smartwatch = self._text_pane()
        self.SmartwatchCard.addWidget(self.Smartwatch, 1)

        self.InfoSplitter = QSplitter(Qt.Horizontal)
        self.InfoSplitter.setChildrenCollapsible(False)
        self.InfoSplitter.setHandleWidth(10)
        self.InfoSplitter.addWidget(self.CprCard)
        self.InfoSplitter.addWidget(vision_card)
        self.InfoSplitter.addWidget(self.SmartwatchCard)
        self.InfoSplitter.setStretchFactor(0, 3)
        self.InfoSplitter.setStretchFactor(1, 2)
        self.InfoSplitter.setStretchFactor(2, 2)

        self.CenterSplitter = QSplitter(Qt.Vertical)
        self.CenterSplitter.setChildrenCollapsible(False)
        self.CenterSplitter.setHandleWidth(10)
        self.CenterSplitter.addWidget(video_card)
        self.CenterSplitter.addWidget(self.InfoSplitter)
        self.CenterSplitter.setStretchFactor(0, 3)
        self.CenterSplitter.setStretchFactor(1, 2)
        self.CenterSplitter.setSizes([600, 360])
        return self.CenterSplitter

    def _build_right_column(self):
        protocol_card = Card("Suggested EMS Protocols")
        protocol_card.setToolTip("Protocol : confidence")
        self.ProtcolLabel = protocol_card.title_label
        self.ProtcolSubLabel = protocol_card.subtitle_label
        self.ProtocolBox = self._text_pane()
        protocol_card.addWidget(self.ProtocolBox, 1)

        # ---- transcript (where Suggested Interventions used to be) ----
        speech_card = Card("Transcript")
        self.SpeechLabel = speech_card.title_label
        self.SpeechSubLabel = speech_card.subtitle_label
        self.SpeechBox = self._text_pane(self.TEXT_PANE_MAX_LINES)
        speech_card.addWidget(self.SpeechBox, 1)

        # Interventions are no longer shown; the pane is kept (hidden) because
        # the protocol/save/reset code still writes to and reads from it.
        self.InterventionBox = self._text_pane()
        self.InterventionBox.setParent(self)
        self.InterventionBox.hide()

        log_card = Card("System Messages Log")
        self.MsgBoxLabel = log_card.title_label
        self.MsgBox = self._text_pane(self.TEXT_PANE_MAX_LINES)
        self.MsgBox.setFont(theme.mono_font())
        log_card.addWidget(self.MsgBox, 1)

        self.RightSplitter = QSplitter(Qt.Vertical)
        self.RightSplitter.setChildrenCollapsible(False)
        self.RightSplitter.setHandleWidth(10)
        self.RightSplitter.addWidget(protocol_card)
        self.RightSplitter.addWidget(speech_card)
        self.RightSplitter.addWidget(log_card)
        self.RightSplitter.setSizes([300, 260, 400])
        self.RightSplitter.setMinimumWidth(300)
        return self.RightSplitter

    def _build_hud_toggle(self):
        """Full | Boxes | Off segmented control for the video HUD."""
        box = QWidget()
        row = QHBoxLayout(box)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        self.HudModeGroup = QButtonGroup(box)
        self.HudModeGroup.setExclusive(True)
        tips = {
            "full": "Boxes, action, protocol, recent actions and CPR quality, as on the smart glasses",
            "boxes": "Detection boxes and the current action only",
            "off": "Plain video",
        }
        for i, mode in enumerate(HUD_MODES):
            button = QPushButton(mode.capitalize())
            button.setObjectName("SegmentButton")
            button.setCheckable(True)
            button.setFocusPolicy(Qt.NoFocus)
            button.setToolTip(tips[mode])
            button.setProperty("segment", "first" if i == 0 else "last" if i == len(HUD_MODES) - 1 else "middle")
            button.setChecked(mode == self.video_hud.mode)
            button.clicked.connect(lambda _checked, m=mode: self.video_hud.set_mode(m))
            self.HudModeGroup.addButton(button)
            row.addWidget(button)
        return box

    def _build_cpr_card(self):
        card = Card("CPR Manikin")
        self.CprSubLabel = QLabel("")
        self.CprSubLabel.setObjectName("CardSubtitle")
        card.add_header_widget(self.CprSubLabel)

        self.CprWave = CprWaveformView()
        self.CprWave.setToolTip("Compression depth (deeper is lower); green band: 5-6 cm target")
        card.addWidget(self.CprWave, 1)

        tiles = QHBoxLayout()
        tiles.setSpacing(8)
        self.CprRateTile = CprMetricTile("Rate", "/min")
        self.CprRateTile.setToolTip("Target 100-120 compressions per minute")
        self.CprDepthTile = CprMetricTile("Depth", "cm")
        self.CprDepthTile.setToolTip("Target 5-6 cm")
        self.CprCountTile = CprMetricTile("Compressions", "")
        for tile in (self.CprRateTile, self.CprDepthTile, self.CprCountTile):
            tiles.addWidget(tile, 1)
        card.addLayout(tiles)

        self.CprCalibrationLabel = QLabel("")
        self.CprCalibrationLabel.setObjectName("CprCalibration")
        self.CprCalibrationLabel.setWordWrap(True)
        card.addWidget(self.CprCalibrationLabel)
        return card

    # ---- layout state helpers ----
    def _current_source(self):
        """Logic key of the selected data source ('simulator', 'smartglass', 'local files')."""
        key = self.DataSourceBox.currentData()
        return key if key else self.DataSourceBox.currentText().strip().lower()

    def _normalize_source(self, source):
        if source is None:
            return self._current_source()
        text = str(source).strip().lower()
        for key, label in self.DATA_SOURCES:
            if text in (key, label.lower()):
                return key
        return text

    @pyqtSlot()
    def _update_smartwatch_visibility(self):
        show = self.SmartWatchCheckBox.isChecked() or self.SmartWatchMLCheckBox.isChecked()
        if self.SmartwatchCard.isVisibleTo(self) != show:
            self.SmartwatchCard.setVisible(show)
            self._schedule_auto_layout()

    @pyqtSlot()
    def _update_manikin_visibility(self):
        show = self.ManikinCheckBox.isChecked()
        self.ManikinSourceRow.setVisible(show)
        self.ManikinPill.setVisible(show)
        if self.CprCard.isVisibleTo(self) != show:
            self.CprCard.setVisible(show)
            if show:
                QtCore.QTimer.singleShot(0, self._balance_info_splitter)
            self._schedule_auto_layout()
        if show and self.ManikinProcess is None:
            self._reset_manikin_pill()
            self._reset_cpr_card()

    def _balance_info_splitter(self):
        """Give the CPR card about half of the row; the text cards share the rest."""
        sizes = self.InfoSplitter.sizes()
        total = sum(sizes)
        visible = [self.InfoSplitter.widget(i).isVisibleTo(self) for i in range(len(sizes))]
        if total <= 0 or not visible[0]:
            return
        others = sum(visible[1:])
        cpr = int(total * (0.5 if others else 1.0))
        rest = (total - cpr) // others if others else 0
        self.InfoSplitter.setSizes([cpr] + [rest if v else 0 for v in visible[1:]])

    @pyqtSlot(int, int)
    def _on_video_view_resized(self, width, height):
        if self.VideoProcess is not None:
            self.VideoProcess.set_display_size(width, height)

    def _set_running(self, running):
        if running:
            self.RunStatusLabel.set_state("Running", "active")
            self._start_scene_clock()
        else:
            self.RunStatusLabel.set_state("Idle", "neutral")
            self._stop_scene_clock()

    # ---- scene time (elapsed since Start, like EMS on-scene time) ----------
    def _start_scene_clock(self):
        self._scene_started_at = time.monotonic()
        self._update_scene_time()
        self._scene_timer.start()

    def _stop_scene_clock(self):
        self._scene_timer.stop()
        if self._scene_started_at is not None:
            self._update_scene_time(final=True)

    def _update_scene_time(self, final=False):
        if self._scene_started_at is None:
            return
        elapsed = int(time.monotonic() - self._scene_started_at)
        hours, rem = divmod(elapsed, 3600)
        minutes, seconds = divmod(rem, 60)
        clock = f"{hours}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:02d}:{seconds:02d}"
        self.SceneTimePill.set_state(f"Scene Time {clock}", "neutral" if final else "active")

    def _toggle_fullscreen(self):
        if self.isFullScreen():
            self.showMaximized()
        else:
            self.showFullScreen()

    def _leave_fullscreen(self):
        if self.isFullScreen():
            self.showMaximized()

    def start_video_audio_imu_processes(self):
        reset_bbox_engine()
        reset_feedback_engine()
        reset_cpr_engine()
        sim_seb.setup_pipes()

        self.video_hud.clear()
        self.VideoProcess = VisionStreamManager(data_path, videostream, hud=self.video_hud)
        # The live preview is driven by the display thread at the incoming frame
        # rate; VideoML only supplies the overlay (see _start_video_ml_client).
        self.VideoProcess.changePixmap.connect(self.setImage)
        self.VideoProcess.set_display_size(self.video.width(), self.video.height())
        self.VideoProcess.changeVisInfo.connect(self.handle_message2)
        self.VideoProcess.start()

        self._sync_audio_playback_process()

        self.SpeechProcess = None
        self._start_speech_manager(self._selected_speech_backend())

        self.ProtocolProcess = ProtocolManager()
        self.ProtocolProcess.protocol_prediction.connect(self.UpdateProtocolBoxes)
        self.ProtocolProcess.start()

        self.IMUProcess = IMUStreamManager(data_path, smartwatchStream)
        self.IMUProcess.changeActivityRec.connect(self.handle_message)
        self.IMUProcess.start()

        # VideoML is always active — start it unconditionally.
        self._start_video_ml_client()

    ACTIVITY_BACKEND_LABELS = (
        ("local", "Local model"),
        ("cloud", "Cloud (Claude)"),
        ("hybrid", "Hybrid"),
    )

    def _selected_activity_backend(self):
        return self.ActivityBackendBox.currentData() or "local"

    @pyqtSlot(int)
    def on_activity_backend_changed(self, _index):
        """Takes effect immediately, also during a scene (the next frame uses it)."""
        backend = self._selected_activity_backend()
        label = dict(self.ACTIVITY_BACKEND_LABELS).get(backend, backend)
        self.UpdateMsgBox([f"Activity recognition: {label}"])
        client = getattr(self, "VideoMLProcess", None)
        if client is not None:
            client.set_activity_backend(backend)

    def _start_video_ml_client(self):
        print("[GUI] Starting Video ML client...")
        self.VideoMLProcess = VideoMLClient(self.VideoProcess.ml_queue,
                                            activity_backend=self._selected_activity_backend())
        # DirectConnection: set_overlay is a lock-protected setter, so it can run
        # in the ML thread without a round trip through the GUI event loop.
        self.VideoMLProcess.overlayUpdated.connect(
            self.VideoProcess.set_overlay, Qt.DirectConnection
        )
        self.VideoMLProcess.activityResult.connect(self._on_video_ml_result)
        self.VideoMLProcess.start()

    @pyqtSlot(str)
    def _on_video_ml_result(self, text):
        self.VisionInformation.setPlainText(text)

    def _start_smartglass_log_reader(self):
        if self.smartglass_process is None or self.smartglass_process.stdout is None:
            return
        if self.smartglass_log_thread is not None and self.smartglass_log_thread.is_alive():
            return

        stream = self.smartglass_process.stdout
        # Also keep the server log on disk: connection problems are intermittent
        # and the terminal scrollback is usually gone by the time we look.
        log_dir = "/tmp/ems_session_logs"
        log_path = os.path.join(log_dir, time.strftime("smartglass_server_%Y%m%d_%H%M%S.log"))
        try:
            os.makedirs(log_dir, exist_ok=True)
            log_file = open(log_path, "a", buffering=1)
            print(f"[GUI] Smart glasses server log: {log_path}")
        except OSError as exc:
            print(f"[GUI] Could not open {log_path}: {exc}")
            log_file = None

        def _drain_stdout():
            try:
                for line in iter(stream.readline, ""):
                    if not line:
                        break
                    print(f"[SmartglassServer] {line.rstrip()}")
                    if log_file is not None:
                        log_file.write(line)
            except Exception as exc:
                print(f"[GUI] Smartglass log reader stopped: {exc}")
            finally:
                if log_file is not None:
                    log_file.close()

        self.smartglass_log_thread = threading.Thread(
            target=_drain_stdout,
            daemon=True,
        )
        self.smartglass_log_thread.start()

    # ---- stopping -----------------------------------------------------------
    # Managers are detached from the window first (on the GUI thread), then
    # stopped; so the rest of the GUI never sees a half-stopped manager.
    PIPELINE_STOP_ORDER = (
        # VideoML first: it holds a reference to VideoProcess's ml_queue.
        ("VideoMLProcess", "Stopping video ML…"),
        ("VideoProcess", "Stopping video stream…"),
        ("AudioProcess", "Stopping audio playback…"),
        ("IMUProcess", "Stopping smartwatch stream…"),
        ("SpeechProcess", "Stopping speech recognition…"),
        ("ProtocolProcess", "Stopping protocol model…"),
    )

    def _take_source_stop_steps(self):
        steps = []
        srt_client, self.srt_client = self.srt_client, None
        if srt_client is not None:
            steps.append(("Stopping data source…", srt_client.stop))
        manikin, self.ManikinProcess = self.ManikinProcess, None
        if manikin is not None:
            # Late queued messages must not reach the (reset) CPR card.
            for sig in (manikin.statusChanged, manikin.calibrationLoaded, manikin.dataReceived):
                try:
                    sig.disconnect()
                except TypeError:
                    pass
            self.CprWave.set_live(False)
            self.video_hud.clear_cpr()
            steps.append(("Stopping CPR manikin…", manikin.stop))
        smartglass, self.smartglass_process = self.smartglass_process, None
        if smartglass is not None:
            steps.append(("Stopping smart glasses server…", lambda: _terminate_popen(smartglass)))
        self.smartglass_log_thread = None
        self.smartglass_ws_url = None
        self.showing_qr_code = False
        return steps

    def _take_pipeline_stop_steps(self):
        steps = []
        for attr, label in self.PIPELINE_STOP_ORDER:
            manager = getattr(self, attr)
            setattr(self, attr, None)
            if manager is not None:
                steps.append((label, manager.stop))
        return steps

    @staticmethod
    def _run_steps_now(steps):
        """Synchronous variant (used for quick cleanups on error paths)."""
        for label, fn in steps:
            try:
                fn()
            except Exception:
                print(f"[GUI] Step failed: {label}")
                traceback.print_exc()

    def stop_pipeline_processes(self):
        self._run_steps_now(self._take_pipeline_stop_steps())

    def stop_source_processes(self):
        self._run_steps_now(self._take_source_stop_steps())

    def _run_steps_async(self, steps, on_done, on_progress=None):
        worker = _StopWorker(steps)
        if on_progress is not None:
            worker.progress.connect(on_progress)
        worker.finished.connect(lambda: self._on_stop_worker_finished(worker, on_done))
        self._stop_worker = worker
        worker.start()

    def _on_stop_worker_finished(self, worker, on_done):
        worker.wait()
        # Release the stopped managers here, on the GUI thread that owns them.
        worker.steps = None
        self._stop_worker = None
        on_done()

    def _should_play_audio_locally(self):
        return 2 in self._build_enabled_modalities()

    def _sync_audio_playback_process(self):
        should_play = self._should_play_audio_locally()
        audio_pipe_ready = os.path.exists(sim_seb.PIPE_AUDIO)

        if should_play and self.AudioProcess is None and audio_pipe_ready:
            print("[GUI] Starting local audio playback process...")
            self.AudioProcess = AudioStreamManager()
            self.AudioProcess.start()
        elif (not should_play or not audio_pipe_ready) and self.AudioProcess is not None:
            print("[GUI] Stopping local audio playback process...")
            self.AudioProcess.stop()
            self.AudioProcess = None

    def _build_enabled_modalities(self):
        """
        Mirror display selections into the ML pipes so speech/protocol can run
        whenever a source is active, while still allowing ML-only toggles.
        """
        modalities = set()
        source = self._current_source()

        # if self.VideoCheckBox.isChecked():
        #     modalities.update({1, 4})
        # elif self.VideoMLCheckBox.isChecked():
        #     modalities.add(4)
        #
        # if source == "smartglass":
        #     if self.AudioCheckBox.isChecked() or self.AudioMLCheckBox.isChecked():
        #         modalities.add(5)
        # elif self.AudioCheckBox.isChecked():
        #     modalities.update({2, 5})
        # elif self.AudioMLCheckBox.isChecked():
        #     modalities.add(5)
        #
        # if self.SmartWatchCheckBox.isChecked():
        #     modalities.update({3, 6})
        # elif self.SmartWatchMLCheckBox.isChecked():
        #     modalities.add(6)

        if self.VideoCheckBox.isChecked():
            modalities.update({1})
        if self.VideoMLCheckBox.isChecked():
            modalities.add(4)
        # VideoML always reads from the video pipe — ensure modality 1 is always present.
        modalities.add(1)

        # if source == "smartglass":
        #     if self.AudioCheckBox.isChecked() or self.AudioMLCheckBox.isChecked():
        #         modalities.add(5)
        if self.AudioCheckBox.isChecked():
            modalities.update({2})
        if self.AudioMLCheckBox.isChecked():
            modalities.add(5)

        if self.SmartWatchCheckBox.isChecked():
            modalities.update({3})
        if self.SmartWatchMLCheckBox.isChecked():
            modalities.add(6)

        return modalities

    def _smartglass_bind_host(self):
        host = self.smartglass_config["host"].strip()
        return host or "0.0.0.0"

    def _smartglass_port(self):
        return int(self.smartglass_config["port"] or 8889)

    def _smartglass_public_host(self, bind_host):
        if bind_host in {"", "0.0.0.0", "::"}:
            return self.ip_address or get_local_ipv4() or "127.0.0.1"
        return bind_host

    def _build_smartglass_ws_url(self, bind_host, port):
        public_host = self._smartglass_public_host(bind_host)
        return f"ws://{public_host}:{port}/ws"

    def _show_smartglass_qr(self, ws_url):
        try:
            import qrcode

            qr = qrcode.QRCode(border=2)
            qr.add_data(ws_url)
            qr.make(fit=True)

            image = qr.make_image(fill_color="black", back_color="white")
            png_buffer = BytesIO()
            image.save(png_buffer, format="PNG")

            pixmap = QPixmap()
            pixmap.loadFromData(png_buffer.getvalue(), "PNG")
            # VideoView scales it to fit (integer factor, crisp modules).
            self.video.clear()
            self.video.setAlignment(Qt.AlignCenter)
            self.video.setPixmap(pixmap)
            self.showing_qr_code = True
        except Exception as exc:
            print(f"[GUI] Failed to render QR code: {exc}")
            self.video.clear()
            self.video.setAlignment(Qt.AlignCenter)
            self.video.setText(
                "Scan this URL from the smartglass client:\n"
                f"{ws_url}"
            )
            self.showing_qr_code = False

    def _show_start_error(self, title, detail):
        """Make a failed start impossible to miss: video panel + log."""
        self.showing_qr_code = False
        self.video.setText(
            f'<p><font color="#ff8a8a" size="5"><b>{title}</b></font></p>'
            f'<p>{detail}</p>'
        )
        self.UpdateMsgBox([f"ERROR: {title} {detail}"])

    def _start_smartglass_server(self, enabled_types):
        bind_host = self._smartglass_bind_host()
        port = self._smartglass_port()
        ws_url = self._build_smartglass_ws_url(bind_host, port)

        owner = _tcp_port_owner(bind_host, port)
        if owner is not None:
            print(f"[GUI] Smartglass port {port} already in use by {owner}")
            self._show_start_error(
                f"Port {port} is already in use.",
                f"Held by {owner}. Probably a WebRTC server left over from an "
                "earlier run: stop it, then press Start again.",
            )
            return False

        env = os.environ.copy()
        env.update(
            {
                "HOST": bind_host,
                "PORT": str(port),
                "DISPLAY_VIDEO": "0",
                "PRINT_QR": "0",
                "PLAY_AUDIO": "0",
                "RECORD_AUDIO": "0",
                "PIPE_VIDEO_PATH": sim_seb.PIPE_VIDEO if 1 in enabled_types else "",
                "PIPE_AUDIO_PATH": "",
                "PIPE_AUDIO_ML_PATH": sim_seb.PIPE_AUDIO_ML if 5 in enabled_types else "",
                "PIPE_VIDEO_WIDTH": "480",
                "PIPE_VIDEO_HEIGHT": "270",
            }
        )

        server_script = demo_path("IO", "webrtc_server.py")
        self.smartglass_process = subprocess.Popen(
            [sys.executable, "-u", str(server_script)],
            cwd=str(demo_path()),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            **popen_die_with_parent_kwargs(),  # never outlive the GUI
        )
        self._start_smartglass_log_reader()

        time.sleep(1.0)
        if self.smartglass_process.poll() is not None:
            error_msg = (
                f"WebRTC server exited immediately with code {self.smartglass_process.returncode}. "
                "Check the SmartglassServer logs above for details."
            )
            exit_code = self.smartglass_process.returncode
            print(f"[GUI] {error_msg}")
            self.stop_source_processes()
            self._show_start_error(
                "Smart Glasses server failed to start.",
                f"It exited with code {exit_code}. "
                "See the [SmartglassServer] lines in the terminal.",
            )
            return False

        self.smartglass_ws_url = ws_url
        self._show_smartglass_qr(ws_url)
        self.UpdateMsgBox(
            [
                f"Smartglass WebRTC server started on port {port}.",
                f"Smartglass connection URL: {ws_url}",
                "Scan the QR code in the Video Content panel to connect.",
            ]
        )
        return True

    def update_transcript_widget(self, transcript):
        self.SpeechBox.append(transcript)
        # Feed transcript to protocol prediction model
        if hasattr(self, 'ProtocolProcess') and self.ProtocolProcess is not None:
            self.ProtocolProcess.feed_transcript(transcript)

    @pyqtSlot()
    def on_whisper_ready(self):
        """Called when STT is ready without clobbering live video or QR content."""
        self.UpdateMsgBox(["Speech pipeline ready."])
        if not self.video.hasFrame() and not self.showing_qr_code:
            self.video.setText('<font size="10" color="green"><b>Ready!</b></font>')
            self.video.setAlignment(QtCore.Qt.AlignCenter)

    # backend name -> (manager class, message)
    SPEECH_BACKENDS = {
        "whisper": (SpeechProcessManager, "Switching to Whisper local model..."),
        "google": (GoogleSpeechStreamManager, "Switching to Google Cloud Speech..."),
        "assemblyai": (AssemblyAISpeechStreamManager, "Switching to AssemblyAI Medical..."),
    }

    def _selected_speech_backend(self):
        if self.GoogleSpeechRadioButton.isChecked():
            return "google"
        if self.AssemblyAISpeechRadioButton.isChecked():
            return "assemblyai"
        return "whisper"

    def _start_speech_manager(self, backend: str):
        """
        Tear down whatever speech manager is currently running and immediately
        start the one for *backend*. All managers wait for audio on their own;
        cloud managers additionally open sessions only while a scene is active
        (see _set_speech_scene_active), so an idle app is never billed.
        """
        # Stop existing manager if any
        if hasattr(self, 'SpeechProcess') and self.SpeechProcess is not None:
            print('[GUI] Stopping current speech manager...')
            self.SpeechProcess.stop()
            self.SpeechProcess = None

        manager_cls, message = self.SPEECH_BACKENDS[backend]
        print(f'[GUI] Starting speech backend: {backend}')
        self.UpdateMsgBox([message])
        self.SpeechProcess = manager_cls()

        self.SpeechProcess.transcript_ready.connect(self.update_transcript_widget)
        self.SpeechProcess.whisper_ready.connect(self.on_whisper_ready)
        status_signal = getattr(self.SpeechProcess, "status_message", None)
        if status_signal is not None:
            status_signal.connect(self.on_speech_status)
        self.SpeechProcess.start()

    @pyqtSlot(str)
    def on_speech_status(self, message):
        """Status/errors from the speech backend (e.g. Google connection problems)."""
        self.UpdateMsgBox([message])

    def _google_speech_allowed(self):
        """Google Speech can be selected only with internet and credentials."""
        return self.internet_available and google_credentials_available()

    def _assemblyai_speech_allowed(self):
        """AssemblyAI can be selected only with internet and an API key."""
        return self.internet_available and assemblyai_key_available()

    def _set_speech_selection_enabled(self, enabled):
        """Enable/disable the speech backend choice (cloud ones only when usable)."""
        self.MLSpeechRadioButton.setEnabled(enabled)
        self.GoogleSpeechRadioButton.setEnabled(enabled and self._google_speech_allowed())
        self.AssemblyAISpeechRadioButton.setEnabled(enabled and self._assemblyai_speech_allowed())

    def _set_speech_scene_active(self, active):
        """
        Cloud speech backends stream (and bill) only while a scene is active:
        from a successful Start until Stop. Whisper has no such gate.
        """
        set_active = getattr(self.SpeechProcess, "set_active", None)
        if set_active is not None:
            set_active(active)

    @pyqtSlot(bool)
    def on_speech_mode_changed(self, checked):
        """
        Called when either radio button is toggled.
        Each toggle fires twice (one button unchecked, one checked) — only
        act on the checked=True event to avoid double-switching.
        """
        if not checked:
            return
        self._start_speech_manager(self._selected_speech_backend())

    def UpdateDataSourceConfig(self, source=None):
        """Show the configuration page for the selected data source."""
        source = self._normalize_source(source)
        page = self._config_pages.get(source)
        if page is not None and self.ConfigStack.currentWidget() is not page:
            self.ConfigStack.setCurrentWidget(page)
        if source == "smartglass":
            self._refresh_smartglass_info()
        self._sync_audio_playback_process()

    # ---- helpers for local-file browse buttons ----------------------------
    def _browse_local_video(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Video File", "",
            "Video Files (*.mp4 *.avi *.mkv *.mov);;All Files (*)"
        )
        if path:
            self.LocalVideoPathEdit.setText(path)

    def _browse_local_csv(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select CSV File", "",
            "CSV Files (*.csv);;All Files (*)"
        )
        if path:
            self.LocalCSVPathEdit.setText(path)

    @pyqtSlot()
    def StartButtonClick(self):

        print('Start pressed!')
        self.UpdateMsgBox(["Starting!"])
        self.video_hud.clear()
        self.reset = 0
        self.stopped = 0
        self.StartButton.setEnabled(False)
        self.StopButton.setEnabled(True)
        self.DataSourceBox.setEnabled(False)
        self._set_speech_selection_enabled(False)
        modalities = self._build_enabled_modalities()

        # Get data source and configuration
        source = self._current_source()
        self.video_hud.set_source(source)  # wording of the disconnected screen
        config = {}

        if source == "simulator":
            config = {
                'height': self.HeightSpinBox.value(),
                'width': self.WidthSpinBox.value(),
                'ip': self.IPAddressLineEdit.text(),
                'port': self.PortSpinBox.value()
            }
            # sim_seb.setup_pipes()
            self.srt_client = sim_seb.SRTReceiverProcess(config['ip'], config['port'], config['width'], config['height'], modalities)
            if not self.srt_client.start():
                error_msg = getattr(self.srt_client, 'last_error', None) or "Failed to start SRT receiver."
                print(f"[Main] {error_msg}")
                self.UpdateMsgBox([error_msg])
                self.StartButton.setEnabled(True)
                self.StopButton.setEnabled(False)
                self.DataSourceBox.setEnabled(True)
                self._set_speech_selection_enabled(True)
                self.srt_client = None
                return
        elif source == "smartglass":
            config = {
                'host': self._smartglass_bind_host(),
                'port': self._smartglass_port(),
            }
            if not self._start_smartglass_server(modalities):
                self.StartButton.setEnabled(True)
                self.StopButton.setEnabled(False)
                self.DataSourceBox.setEnabled(True)
                self._set_speech_selection_enabled(True)
                return


        elif source == "local files":
            video_path = self.LocalVideoPathEdit.text().strip()
            csv_path   = self.LocalCSVPathEdit.text().strip()

            if not video_path:
                self.UpdateMsgBox(["ERROR: Please select a video file."])
                self.StartButton.setEnabled(True)
                self.StopButton.setEnabled(False)
                self.DataSourceBox.setEnabled(True)
                self._set_speech_selection_enabled(True)
                return
            if not csv_path:
                self.UpdateMsgBox(["ERROR: Please select a CSV file."])
                self.StartButton.setEnabled(True)
                self.StopButton.setEnabled(False)
                self.DataSourceBox.setEnabled(True)
                self._set_speech_selection_enabled(True)
                return

            config = {
                'video': video_path,
                'csv':   csv_path,
                'width':  self.LocalWidthSpinBox.value(),
                'height': self.LocalHeightSpinBox.value(),
                'fps':    self.LocalFPSSpinBox.value(),
                'loop':   self.LocalLoopCheckBox.isChecked(),
            }
            self.srt_client = LocalFileSamplerProcess(
                video_file    = config['video'],
                csv_file      = config['csv'],
                width         = config['width'],
                height        = config['height'],
                fps           = config['fps'],
                enabled_types = modalities,
                loop          = config['loop'],
            )
            if not self.srt_client.start():
                error_msg = getattr(self.srt_client, 'last_error', None) or "Failed to start local file sampler."
                self.UpdateMsgBox([error_msg])
                self.StartButton.setEnabled(True)
                self.StopButton.setEnabled(False)
                self.DataSourceBox.setEnabled(True)
                self._set_speech_selection_enabled(True)
                self.srt_client = None
                return

        if self.ManikinCheckBox.isChecked():
            self._start_manikin()

        self._set_running(True)
        self._set_speech_scene_active(True)
        print(f"Modalities: {modalities}")
        print(f"Source: {source}")
        print(f"Config: {config}")



    # ---- inference server ----------------------------------------------------
    # state -> (pill text, pill state, clickable)
    INFERENCE_STATES = {
        "checking": ("Inference: checking…", "neutral", False),
        "ready": ("Inference ready", "good", False),
        "starting": ("Inference starting…", "active", False),
        "slow": ("Inference not responding", "warn", True),
        "stopped": ("Inference stopped", "bad", True),
        "error": ("Inference failed", "bad", True),
        "docker_down": ("Docker not running", "bad", False),
        "no_permission": ("Docker: no permission", "bad", False),
        "docker_missing": ("Docker not installed", "bad", False),
    }

    @pyqtSlot(dict)
    def _on_inference_status(self, status):
        state = status.get("state", "checking")
        detail = status.get("detail", "")
        text, pill_state, clickable = self.INFERENCE_STATES.get(state, (f"Inference: {state}", "warn", True))
        self.InferencePill.set_state(text, pill_state)
        self.InferencePill.set_clickable(clickable)
        tip = f"Vision inference server (Docker)\n{text}" + (f": {detail}" if detail else "")
        if clickable:
            tip += "\nClick to start it."
        self.InferencePill.setToolTip(tip)

        if state == self._inference_state:
            return
        previous, self._inference_state = self._inference_state, state
        if state == "ready":
            took = f" (started in {status['startup_s']:.0f} s)" if status.get("startup_s") else ""
            self.UpdateMsgBox([f"Inference server ready{took}"])
            if not self._inference_warmed:
                self._inference_warmed = True
                threading.Thread(target=VideoMLClient.warmup_static, daemon=True).start()
        elif state == "starting" and previous != "starting":
            self.UpdateMsgBox([f"Inference server: {detail}"])
        elif state in ("stopped", "error", "slow", "docker_down", "no_permission", "docker_missing"):
            self.UpdateMsgBox([f"Inference server: {detail or text}"])
            if status.get("log"):
                print(f"[Inference] container log:\n{status['log']}")

    @pyqtSlot()
    def _on_inference_pill_clicked(self):
        if self._inference_state in ("stopped", "error", "slow"):
            self.UpdateMsgBox(["Inference server: starting…"])
            self.InferencePill.set_state("Inference starting…", "active")
            self.InferencePill.set_clickable(False)
            self.inference_monitor.request_start()

    # ---- CPR manikin ---------------------------------------------------------
    MANIKIN_ICONS = {"ble": "bluetooth", "serial": "usb", "sim": "wave"}

    # state -> (pill text, pill state, waveform message or None for detail)
    MANIKIN_STATES = {
        "starting": ("Manikin starting…", "active", "Starting…"),
        "searching": ("Searching for manikin…", "active", None),
        "connecting": ("Manikin connecting…", "active", "Connecting…"),
        "waiting": ("Manikin connecting…", "active", "Connected, waiting for data…"),
        "streaming": ("Manikin connected", "good", ""),
        "stalled": ("Manikin: no data", "warn", "No data from the manikin…"),
        "reconnecting": ("Manikin reconnecting…", "warn", None),
        "adapter_off": ("Bluetooth off", "bad", None),
        "error": ("Manikin error", "bad", None),
        "stopped": ("Manikin stopped", "neutral", "Stopped"),
    }

    def _manikin_source(self):
        return self.ManikinSourceBox.currentData() or "ble"

    def _start_manikin(self):
        source = self._manikin_source()
        label = MANIKIN_SOURCE_LABELS.get(source, source)
        try:
            manager = ManikinStreamManager(
                source,
                data_path=data_path,
                save_enabled=manikinStream,
                serial_port=os.environ.get("EMS_MANIKIN_PORT") or None,
                ble_address=os.environ.get("EMS_MANIKIN_ADDRESS") or None,
                sim_faults=os.environ.get("EMS_MANIKIN_SIM_FAULTS") or None,
            )
            manager.statusChanged.connect(self._on_manikin_status)
            manager.calibrationLoaded.connect(self._on_manikin_calibration)
            manager.dataReceived.connect(self._on_manikin_data)
            manager.start()
        except Exception as exc:
            traceback.print_exc()
            self.UpdateMsgBox([f"Manikin: could not start ({exc})"])
            self.ManikinPill.set_state("Manikin failed to start", "bad")
            return
        self.ManikinProcess = manager
        self._manikin_state = None
        self.ManikinCheckBox.setEnabled(False)
        self.ManikinSourceBox.setEnabled(False)
        self._reset_cpr_card()
        self.CprWave.set_message("Starting…")
        self.CprWave.set_live(True)
        self.ManikinPill.set_icon(self.MANIKIN_ICONS.get(source))
        self.ManikinPill.set_state("Manikin starting…", "active")
        self.UpdateMsgBox([f"Manikin: connecting via {label}"])

    def _reset_manikin_pill(self):
        source = self._manikin_source()
        self.ManikinPill.set_icon(self.MANIKIN_ICONS.get(source))
        self.ManikinPill.set_state("Manikin idle", "neutral")
        self.ManikinPill.setToolTip(
            f"CPR manikin ({MANIKIN_SOURCE_LABELS.get(source, source)}): connects when you press Start")

    def _reset_cpr_card(self):
        source = self._manikin_source()
        self.CprSubLabel.setText(MANIKIN_SOURCE_LABELS.get(source, source))
        self.CprWave.set_live(False)
        self.CprWave.clear()
        self.CprWave.set_message("Press Start to connect")
        for tile in (self.CprRateTile, self.CprDepthTile, self.CprCountTile):
            tile.set_value("–", "", "idle")
        if source == "sim":
            self._show_manikin_calibration({"source": "sim"}, "")
        else:
            from EMS_CPR.cpr_calibration import load_latest
            record = load_latest(source)
            note = "" if record else ("Not calibrated yet: calibrate in the manikin app "
                                      "(cpr_data_visualizer.py) with the chest at rest.")
            self._show_manikin_calibration(record or {}, note)

    def _show_manikin_calibration(self, record, note):
        source = self._manikin_source()
        warn = bool(note)
        tooltip = ""
        if note:
            text = note
        elif record.get("source") == "sim":
            text = "Simulator: built-in calibration"
        else:
            text = (f"Calibrated {calibration_age_text(record)} · "
                    f"baseline {float(record['baseline_mm']):.0f} mm")
            if record.get("source") != source:
                text += f" (from {MANIKIN_SOURCE_LABELS.get(record.get('source'), record.get('source'))})"
                warn = True
            tooltip = (f"{record.get('time', '')}\n"
                       f"device: {record.get('device') or '-'}\n"
                       f"baseline {record.get('baseline_mm')} mm, noise {record.get('noise_mm')} mm, "
                       f"trigger {record.get('trigger_mm')} mm\n"
                       f"saved by {record.get('app') or '-'}")
        self.CprCalibrationLabel.setText(text)
        self.CprCalibrationLabel.setToolTip(tooltip)
        state = "warn" if warn else ""
        if self.CprCalibrationLabel.property("state") != state:
            self.CprCalibrationLabel.setProperty("state", state)
            self.CprCalibrationLabel.style().unpolish(self.CprCalibrationLabel)
            self.CprCalibrationLabel.style().polish(self.CprCalibrationLabel)

    @pyqtSlot(dict)
    def _on_manikin_calibration(self, record):
        if self.ManikinProcess is None:
            return
        self._show_manikin_calibration(record, record.get("note", ""))

    @pyqtSlot(dict)
    def _on_manikin_status(self, status):
        if self.ManikinProcess is None:
            return
        state = status.get("state") or "starting"
        detail = status.get("detail") or ""
        text, pill_state, message = self.MANIKIN_STATES.get(state, (f"Manikin: {state}", "warn", None))
        if message is None:
            message = detail[:1].upper() + detail[1:] if detail else text
        self.ManikinPill.set_state(text, pill_state)
        self.CprWave.set_message(message)

        lines = [f"{text}" + (f": {detail}" if detail and state != "streaming" else "")]
        if status.get("device"):
            lines.append(f"Device: {status['device']}")
        if state == "streaming":
            link = f"{status.get('rx_hz', 0):.0f} samples/s"
            if status.get("loss_pct") is not None:
                link += f", {status['loss_pct']:.1f}% lost"
            if status.get("rssi_dbm") is not None:
                link += f", RSSI {status['rssi_dbm']} dBm"
            lines.append(link)
        if status.get("connections", 0) > 1:
            lines.append(f"Reconnected {status['connections'] - 1}x this session")
        if status.get("recording"):
            lines.append(f"Recording to {status['recording']}")
        self.ManikinPill.setToolTip("\n".join(lines))

        if state != self._manikin_state:
            previous, self._manikin_state = self._manikin_state, state
            if state == "streaming":
                self.UpdateMsgBox([f"Manikin connected ({status.get('device') or status.get('source')})"])
            elif state in ("reconnecting", "adapter_off", "error") or (
                    state == "stalled" and previous == "streaming"):
                self.UpdateMsgBox([f"Manikin: {detail or text}"])

    @pyqtSlot(dict)
    def _on_manikin_data(self, message):
        if self.ManikinProcess is None:
            return
        samples = message.get("samples")
        if samples:
            self.CprWave.add_samples(samples)
        peaks = message.get("peaks")
        if peaks:
            self.CprWave.add_peaks(peaks)
        metrics = message.get("metrics")
        if metrics:
            self._update_cpr_tiles(metrics)
            if metrics.get("valid"):  # same gate as the glasses feed
                depth = metrics.get("depth_mm")
                self.video_hud.update_cpr(metrics.get("rate_cpm"),
                                          depth / 10.0 if depth is not None else None,
                                          metrics.get("streak"))

    def _update_cpr_tiles(self, metrics):
        valid = bool(metrics.get("valid"))
        rate = metrics.get("rate_cpm")
        if rate:
            hint = rate_feedback(rate) or ""
            state = ("good" if hint == "Doing great" else "warn") if valid else "idle"
            self.CprRateTile.set_value(f"{rate:.0f}", hint if valid else "", state)
        else:
            self.CprRateTile.set_value("–", "", "idle")
        depth = metrics.get("depth_mm")
        if depth is not None:
            hint = depth_feedback(depth) or ""
            state = ("good" if hint == "Doing great" else "warn") if valid else "idle"
            self.CprDepthTile.set_value(f"{depth / 10.0:.1f}", hint if valid else "", state)
        else:
            self.CprDepthTile.set_value("–", "", "idle")
        streak = metrics.get("streak") or 0
        self.CprCountTile.set_value(str(metrics.get("total") or 0),
                                    f"{streak} in this set" if streak else "", "idle")

    # ================================================================== GUI Functions ==================================================================
    @pyqtSlot(QImage)
    def setImage(self, image):
        self.showing_qr_code = False
        self.video.setImage(image)

    @pyqtSlot(str)
    def handle_message(self, message):
        self.Smartwatch.setText(message)

    @pyqtSlot(str)
    def handle_message2(self, message):
        self.VisionInformation.setText(message)

    @pyqtSlot(bool)
    def update_internet_status(self, is_available):
        # Called every second: only touch widgets when something changed.
        ip_address = get_local_ipv4()
        if ip_address != self.ip_address:
            self.ip_address = ip_address
            self.IpAddressLabel.set_state("IP " + str(ip_address), "neutral")
            self._refresh_smartglass_info()

        is_available = bool(is_available)
        changed = is_available != self.internet_available or self.InternetAvailLabel.state() == "neutral"
        self.internet_available = is_available

        if is_available:
            if changed:
                self.InternetAvailLabel.set_state("Internet available", "good")
                if not self.StopButton.isEnabled():
                    self._set_speech_selection_enabled(True)
        else:
            if changed:
                self.InternetAvailLabel.set_state("No internet", "bad")
                self.GoogleSpeechRadioButton.setEnabled(False)
                self.AssemblyAISpeechRadioButton.setEnabled(False)

            if(not self.MLSpeechRadioButton.isChecked()):
                # Switch to Whisper, then stop everything; the restart after
                # the stop picks up the radio state. (Signals blocked so the
                # speech manager isn't restarted while the stop is running.)
                self.MLSpeechRadioButton.blockSignals(True)
                self.MLSpeechRadioButton.setChecked(True)
                self.MLSpeechRadioButton.blockSignals(False)
                self.StopButtonClick()

    def _show_shutdown_dialog(self):
        if self.shutdown_dialog is None:
            dialog = QDialog(self)
            dialog.setWindowTitle("Shutting Down")
            dialog.setModal(True)
            dialog.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
            dialog.setWindowFlag(Qt.WindowCloseButtonHint, False)
            dialog.setMinimumWidth(360)
            dialog.setStyleSheet(
                """
                QDialog {
                    background-color: #f6f7f9;
                }
                QLabel#ShutdownTitle {
                    color: #142033;
                    font-size: 15px;
                    font-weight: 600;
                }
                QLabel#ShutdownMessage {
                    color: #4a5565;
                }
                QProgressBar {
                    border: 1px solid #d4d9e2;
                    border-radius: 6px;
                    background-color: #ffffff;
                    height: 14px;
                }
                QProgressBar::chunk {
                    background-color: #2f7dd1;
                    border-radius: 6px;
                }
                """
            )

            layout = QVBoxLayout(dialog)
            layout.setContentsMargins(24, 24, 24, 24)
            layout.setSpacing(12)

            title = QLabel("Closing CognitiveEMS")
            title.setObjectName("ShutdownTitle")
            title.setAlignment(Qt.AlignCenter)
            layout.addWidget(title)

            message = QLabel("Shutting down, please wait...")
            message.setObjectName("ShutdownMessage")
            message.setAlignment(Qt.AlignCenter)
            message.setWordWrap(True)
            layout.addWidget(message)

            progress = QProgressBar()
            progress.setRange(0, 0)
            progress.setTextVisible(False)
            layout.addWidget(progress)

            self.shutdown_dialog_message = message
            self.shutdown_dialog = dialog

        self.shutdown_dialog_message.setText("Shutting down, please wait...")
        self.shutdown_dialog.adjustSize()
        parent_center = self.frameGeometry().center()
        dialog_rect = self.shutdown_dialog.frameGeometry()
        dialog_rect.moveCenter(parent_center)
        self.shutdown_dialog.move(dialog_rect.topLeft())
        self.shutdown_dialog.show()
        self.shutdown_dialog.raise_()
        self.shutdown_dialog.activateWindow()
        QApplication.setOverrideCursor(Qt.WaitCursor)

    @pyqtSlot(str)
    def _set_shutdown_message(self, text):
        if self.shutdown_dialog_message is not None:
            self.shutdown_dialog_message.setText(text)

    def _hide_shutdown_dialog(self):
        if self.shutdown_dialog is not None:
            self.shutdown_dialog.hide()
        if QApplication.overrideCursor() is not None:
            QApplication.restoreOverrideCursor()

    def closeEvent(self, event):
        """
        Called when the GUI window is closed. The event is ignored while the
        cleanup runs on a worker thread (the dialog shows each step); the
        window closes for real from _finish_close().
        """
        if self._shutdown_complete:
            event.accept()
            return
        event.ignore()
        if self.is_closing:
            return  # shutdown already in progress

        self.is_closing = True
        print("[GUI] Closing, cleaning up processes...")
        self._show_shutdown_dialog()
        QtCore.QTimer.singleShot(SHUTDOWN_WATCHDOG_MS, self._force_shutdown)

        if self._stop_worker is not None:
            # A Stop is still running: let it finish, then shut down
            # (see _after_stop).
            self._close_requested = True
            self._set_shutdown_message("Finishing stop…")
            return
        self._begin_close_shutdown()

    def _begin_close_shutdown(self):
        steps = [("Stopping internet monitor…", self.internet_check_thread.stop),
                 ("Stopping inference monitor…", self.inference_monitor.stop)]
        steps += self._take_source_stop_steps() + self._take_pipeline_stop_steps()
        steps.append(("Cleaning up leftover processes…", _sweep_leftover_children))
        self._run_steps_async(steps, self._finish_close, self._set_shutdown_message)

    def _finish_close(self):
        print("[GUI] All processes stopped")
        self._shutdown_complete = True
        self._hide_shutdown_dialog()
        self.close()

    def _force_shutdown(self):
        if self._shutdown_complete:
            return
        print(f"[GUI] Shutdown did not finish within {SHUTDOWN_WATCHDOG_MS / 1000:.0f}s; "
              "killing remaining child processes and exiting.", flush=True)
        try:
            for desc in terminate_child_processes(timeout=1.0):
                print(f"[GUI] Killed: {desc}", flush=True)
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(1)

    # Called when closing the GUI
    def closeEvent1(self, event):
        print('Closing GUI')
        #self.feedback_client.send_message("Exiting!", 'exit')
        #self.feedback_client.sio.disconnect()
        #self.feedback_client.stop()
        # self.th2.exit()
        self.internet_check_thread.stop()
        self.stopped = 1
        self.reset = 1
        # self.VideoThread.stop()


        # Stop SRT receiver first (stops data flow)
        if hasattr(self, 'srt_client') and self.srt_client is not None:
            print("[GUI] Stopping SRT receiver...")
            self.srt_client.stop()

        # Stop video
        if hasattr(self, 'VideoProcess') and self.VideoProcess is not None:
            print("[GUI] Stopping VideoProcess...")
            self.VideoProcess.stop()

        # Stop audio
        if hasattr(self, 'AudioProcess') and self.AudioProcess is not None:
            print("[GUI] Stopping AudioProcess...")
            self.AudioProcess.stop()

        # Stop IMU/Watch
        if hasattr(self, 'IMUProcess') and self.IMUProcess is not None:
            print("[GUI] Stopping IMUProcess...")
            self.IMUProcess.stop()

        print("[GUI] All processes stopped")



        SpeechToNLPQueue.put('Kill')
        # EMSAgentSpeechToNLPQueue.put('Exit')
        FeedbackQueue.put('Kill')
        event.accept()

        # self.th2.join()



    @pyqtSlot()
    def SaveButtonClick(self):
        #name = QFileDialog.getSaveFileName(self, 'Save File')
        name = str(datetime.datetime.now().strftime("%c")) + ".txt"
        #file = open("./Dumps/" + name,'w')
        mode_text = self.DataSourceBox.currentText()
        speech_text = str(self.SpeechBox.toPlainText())
        concept_extraction_text = ""
        protocol_text = str(self.ProtocolBox.toPlainText())
        intervention_text = str(self.InterventionBox.toPlainText())
        msg_text = str(self.MsgBox.toPlainText())
        #text = "Mode:\n\n" + mode_text + "\n\nSpeech: \n\n" + speech_text +"\n\nConcept Extraction:\n\n" + concept_extraction_text + "\n\nProtocol Text:\n\n" + protocol_text + "\n\nIntervention:\n\n" + intervention_text + "\n\nSystem Messages Log:\n\n" + msg_text
        # file.write(text)
        # file.close()
        #self.UpdateMsgBox(["System state dumped to \n/Dumps/" + name])
        self.UpdateMsgBox(["System results saved to results.csv"])
        results = [speech_text, concept_extraction_text,
                   protocol_text, intervention_text]
        with open(demo_path("results.csv"), mode="a") as csv_file:
            writer = csv.writer(csv_file, delimiter=',')
            writer.writerow(results)

    # @pyqtSlot()
    # def StartButtonClick1(self):
    #     print('Start pressed!')
    #     self.UpdateMsgBox(["Starting!"])
    #     self.reset = 0
    #     self.stopped = 0
    #     self.StartButton.setEnabled(False)
    #     self.StopButton.setEnabled(True)
    #     self.DataSourceBox.setEnabled(False)
    #     self.ResetButton.setEnabled(False)
    #
    #
    #
    #
    #
    #     # ==== Start the Speech/Text Thread
    #     # hacky bypass for demo
    #     # if True:
    #     #     self.SpeechThread = StoppableThread(target=GoogleSpeechFileStream.GoogleSpeech, args=(
    #     #             self, SpeechToNLPQueue, './Audio_Scenarios/test5.wav',))
    #     #     # self.SpeechThread = StoppableThread(target=GoogleSpeechFileStream.GoogleSpeech, args=(
    #     #     #         self, SpeechToNLPQueue, './Audio_Scenarios/2019_Test/002_190105.wav',))
    #     #     self.SpeechThread.start()
    #     #     print("Demo Audio Started")
    #
    #     # If Microphone
    #     if(self.DataSourceBox.currentText() == 'Microphone'):
    #         if(self.GoogleSpeechRadioButton.isChecked()):
    #             self.SpeechThread = StoppableThread(
    #                 target=GoogleSpeechMicStream.GoogleSpeech, args=(self, SpeechToNLPQueue,EMSAgentSpeechToNLPQueue, data_path, audiostream, transcriptStream,))
    #
    #
    #         elif(self.MLSpeechRadioButton.isChecked()):
    #
    #             print("Starting Whisper for Microphone")
    #             # Start Whisper module
    #             whispercppcommand = [
    #                 "./stream",
    #                 "-m", # use specific whisper model
    #                 f"models/ggml-{pipeline_config.whisper_model_size}.bin",
    #                 "--threads",
    #                 str(pipeline_config.num_threads),
    #                 "--step",
    #                 str(pipeline_config.step),
    #                 "--length",
    #                 str(pipeline_config.length),
    #                 "--keep",
    #                 str(pipeline_config.keep_ms)
    #             ]
    #
    #             # If a Hard-coded Audio test file, use virtual mic to capture the recording
    #             # whispercppcommand.append("--capture")
    #
    #             # Start subprocess
    #             self.WhisperSubprocess = subprocess.Popen(whispercppcommand, cwd='EMS_Whisper/')
    #
    #             # time.sleep(5)
    #
    #             self.SpeechThread = StoppableThread(
    #                 target=WhisperMicStream.WhisperMicStream, args=(self, SpeechToNLPQueue,EMSAgentSpeechToNLPQueue,))
    #
    #
    #         self.SpeechThread.start()
    #         print('Microphone Speech Thread Started')
    #
    #     # If Other Audio File
    #     # elif(self.ComboBox.currentText() == 'Other Audio File'):
    #     #     audio_fname = QFileDialog.getOpenFileName(
    #     #         self, 'Open file', 'c:\\', "Wav files (*.wav)")
    #     #     if(self.GoogleSpeechRadioButton.isChecked()):
    #     #         self.SpeechThread = StoppableThread(target=GoogleSpeechFileStream.GoogleSpeech, args=(
    #     #             self, SpeechToNLPQueue, EMSAgentSpeechToNLPQueue, str(audio_fname), data_path, audiostream, transcriptStream,))
    #     #     elif(self.MLSpeechRadioButton.isChecked()):
    #     #         self.SpeechThread = StoppableThread(target=WavVecFileStream.WavVec, args=(self, SpeechToNLPQueue, str(audio_fname),)) #(target=DeepSpeechFileStream.DeepSpeech, args=(self, SpeechToNLPQueue, str(audio_fname),))
    #
    #     #     self.otheraudiofilename = str(audio_fname)
    #     #     self.SpeechThread.start()
    #     #     print("Other Audio File Speech Thread Started")
    #
    #     # If Text File
    #     # elif(self.ComboBox.currentText() == 'Text File'):
    #     #     text_fname = QFileDialog.getOpenFileName(
    #     #         self, 'Open file', 'c:\\', "Text files (*.txt)")
    #     #     self.SpeechThread = StoppableThread(target=TextSpeechStream.TextSpeech, args=(
    #     #         self, SpeechToNLPQueue, str(text_fname),))
    #     #     self.SpeechThread.start()
    #     #     print("Text File Speech Thread Started")
    #
    #     # If a Hard-coded Audio test file
    #     else:
    #         if(self.GoogleSpeechRadioButton.isChecked()):
    #             self.SpeechThread = StoppableThread(target=GoogleSpeechFileStream.GoogleSpeech, args=(
    #                 self, SpeechToNLPQueue, EMSAgentSpeechToNLPQueue,'./Audio_Scenarios/2019_Test/' + str(self.DataSourceBox.currentText()) + '.wav', data_path, audiostream, transcriptStream,))
    #         elif(self.MLSpeechRadioButton.isChecked()):
    #
    #
    #             # Start Whisper module
    #             whispercppcommand = [
    #                 "./stream",
    #                 "-m", # use specific whisper model
    #                 f"models/ggml-{pipeline_config.whisper_model_size}.bin",
    #                 "--threads",
    #                 str(pipeline_config.num_threads),
    #                 "--step",
    #                 str(pipeline_config.step),
    #                 "--length",
    #                 str(pipeline_config.length),
    #                 "--keep",
    #                 str(pipeline_config.keep_ms)
    #             ]
    #             # If a Hard-coded Audio test file, use virtual mic to capture the recording
    #             if(pipeline_config.hardcoded):
    #                 whispercppcommand.append("--capture")
    #
    #             # Start subprocess
    #             self.WhisperSubprocess = subprocess.Popen(whispercppcommand, cwd='EMS_Whisper/')
    #
    #             time.sleep(4)
    #
    #             self.SpeechThread = StoppableThread(
    #                 target=WhisperFileStream.Whisper, args=(self, SpeechToNLPQueue, EMSAgentSpeechToNLPQueue, './Audio_Scenarios/2019_Test/' + str(self.DataSourceBox.currentText()) + '.wav'))
    #
    #         self.SpeechThread.start()
    #         print("Hard-coded Audio File Speech Thread Started")
    #
    #     # ==== Start the Cognitive System Thread
    #     # if(self.CognitiveSystemThread == None):
    #     #     print("Cognitive System Thread Started")
    #     #     self.CognitiveSystemThread = StoppableThread(
    #     #         target=CognitiveSystem.CognitiveSystem, args=(self, SpeechToNLPQueue, FeedbackQueue, data_path, conceptExtractionStream, interventionStream,))
    #     #     # self.CognitiveSystemThread.start()
    #
    #
    #
    #
    #     # ==== Start the Feedback Thread ==== #
    #     # if(self.FeedbackThread == None):
    #     #     print("Feedback Thread Started")
    #     #     self.FeedbackThread = StoppableThread(
    #     #         target=Feedback.FeedbackClient, args=(self, data_path, FeedbackQueue))
    #     #     # self.FeedbackThread.start()

    @pyqtSlot()
    def StopButtonClick(self):
        """
        Stop all streaming processes and reset to pre-start state. The stop
        runs on a worker thread; _after_stop() restores the UI and restarts
        the idle pipeline once it is done.
        """
        if self._stop_worker is not None or self.is_closing:
            return  # a stop/shutdown is already in progress
        print("Stop pressed!")
        self.UpdateMsgBox(["Stopping!"])
        for widget in (self.StartButton, self.StopButton, self.DataSourceBox,
                       self.GoogleSpeechRadioButton, self.AssemblyAISpeechRadioButton,
                       self.MLSpeechRadioButton):
            widget.setEnabled(False)
        # Close any cloud speech session now (stops billing) rather than
        # after the sources have been torn down.
        self._set_speech_scene_active(False)
        self.RunStatusLabel.set_state("Stopping…", "active")

        steps = self._take_source_stop_steps() + self._take_pipeline_stop_steps()
        steps.append(("Cleaning up leftover processes…", _sweep_leftover_children))
        self._run_steps_async(steps, self._after_stop)

    def _after_stop(self):
        if self._close_requested:
            self._begin_close_shutdown()
            return

        # Re-enable UI controls
        self.StartButton.setEnabled(True)
        self.StopButton.setEnabled(False)
        self.DataSourceBox.setEnabled(True)
        self._set_speech_selection_enabled(True)
        self._set_running(False)

        # Clear widgets
        self.SpeechBox.clear()
        self.Smartwatch.clear()
        self.video.clear()
        self.ProtocolBox.clear()
        self.InterventionBox.clear()
        self.showing_qr_code = False
        self.ManikinCheckBox.setEnabled(True)
        self.ManikinSourceBox.setEnabled(True)
        self._reset_manikin_pill()
        self._reset_cpr_card()

        # Update state flags
        self.stopped = 1

        print("[StopButtonClick] Stopped successfully")
        self.UpdateMsgBox(["Stopped!"])
        self.start_video_audio_imu_processes()


    @pyqtSlot()
    def StopButtonClick1(self):
        print("Stop pressed!")
        self.UpdateMsgBox(["Stopping!"])
        self.stopped = 1
        time.sleep(.1)
        self.StartButton.setEnabled(True)
        self.DataSourceBox.setEnabled(True)
        self.SpeechThread.stop()

    @pyqtSlot()
    def GenerateFormButtonClick(self):
        print('Generate Form pressed!')
        self.UpdateMsgBox(["Form Being Generated!"])
        text = str(self.SpeechBox.toPlainText())
        #StoppableThread(target = GenerateForm.GenerateForm, args=(self, text,)).start()

    @pyqtSlot()
    def ResetButtonClick(self):
        print('Reset pressed!')
        self.UpdateMsgBox(["Resetting!"])
        self.reset = 1
        self.stopped = 1
        #self.feedback_client.send_message("Resetting", 'reset')

        try:
            self.WhisperSubprocess.kill()
            subprocess.Popen('pkill stream', shell=False)
        except:
            print("Could not kill Whisper!")
        if(self.WhisperSubprocess != None):
            self.WhisperSubprocess.terminate()
        self.WhisperSubprocess = None

        # if(self.CognitiveSystemThread != None):
        #     SpeechToNLPQueue.put('Kill')
        # #     EMSAgentSpeechToNLPQueue.put('Kill')
        # #     FeedbackQueue.put('Kill')
        # # SpeechToNLPQueue.put('Kill')
        # EMSAgentSpeechToNLPQueue.put('Kill')
        # FeedbackQueue.put('Kill')
        self.VUMeter.setValue(0)
        self.finalSpeechSegmentsSpeech = []
        self.finalSpeechSegmentsNLP = []
        self.SpeechBox.clear()
        self.ConceptExtraction.setText('')
        self.ProtocolBox.setText('')
        self.InterventionBox.setText('')
        self.nonFinalText = ""
        self.SpeechThread = None
        self.CognitiveSystemThread = None
        self.FeedbackThread = None
        time.sleep(.1)
        self.StartButton.setEnabled(True)

    def ClearWindows(self):
        self.finalSpeechSegmentsSpeech = []
        self.finalSpeechSegmentsNLP = []
        self.nonFinalText = ""
        self.SpeechBox.clear()
        self.ConceptExtraction.setText('')
        self.ProtocolBox.setText('')
        self.InterventionBox.setText('')

    # Update the Speech Box
    #@pyqtSlot
    # def UpdateSpeechBox(self, input):
    #
    #     item = input[0]
    #
    #     if(self.GoogleSpeechRadioButton.isChecked()):
    #         if(item.isFinal):
    #             if(item.origin == 'Speech'):
    #                 self.finalSpeechSegmentsSpeech.append(
    #                     '<b>' + item.transcript + '</b>')
    #             elif(item.origin == 'NLP'):
    #                 self.finalSpeechSegmentsNLP.append(
    #                     '<b>' + item.transcript + '</b>')
    #
    #
    #             text = ""
    #
    #             for a in self.finalSpeechSegmentsNLP:
    #                 text += a + "<br>"
    #
    #             for a in self.finalSpeechSegmentsSpeech[len(self.finalSpeechSegmentsNLP):]:
    #                 text += a + "<br>"
    #
    #             self.SpeechBox.setText('<b>' + text + '</b>')
    #             self.SpeechBox.moveCursor(QTextCursor.End)
    #             self.nonFinalText = ""
    #
    #         else:
    #             text = ""
    #
    #             for a in self.finalSpeechSegmentsNLP:
    #                 text += a + "<br>"
    #
    #             for a in self.finalSpeechSegmentsSpeech[len(self.finalSpeechSegmentsNLP):]:
    #                 text += a + "<br>"
    #
    #             if(not len(text)):
    #                 text = "<b></b>"
    #
    #             previousTextMinusPrinted = self.nonFinalText[:len(
    #                 self.nonFinalText) - item.numPrinted]
    #             self.nonFinalText = previousTextMinusPrinted + item.transcript
    #             self.SpeechBox.setText(text + self.nonFinalText)
    #             self.SpeechBox.moveCursor(QTextCursor.End)
    #
    #     if(self.MLSpeechRadioButton.isChecked()):
    #         if(item.isFinal):
    #             self.SpeechBox.clear()
    #
    #             self.finalSpeechSegmentsSpeech.append(item.transcript)
    #
    #
    #             # for a in self.finalSpeechSegmentsSpeech:
    #
    #
    #             #     text = sFinal
    #
    #             text = self.finalSpeechSegmentsSpeech[-1]
    #
    #             self.SpeechBox.setText('<b>' + text + '</b>')
    #             self.SpeechBox.moveCursor(QTextCursor.End)
    #             self.nonFinalText = ""



    # Update the Concept Extraction Box
    def UpdateConceptExtractionBox(self, input):
        global chunkdata
        item = input[0]

        self.ConceptExtraction.setText(item)
        if item != "":
            chunkdata.append(item)
        else:
            chunkdata.append("-")



    # Update the Protocols and Interventions Boxes
    def UpdateProtocolBoxes(self, input):
        global chunkdata

        self.ProtocolBox.setText("")
        if input:
            try:  # the top prediction goes on the HUD, as on the glasses
                self.video_hud.update_protocol(str(input[0].protocol), float(input[0].protocol_confidence))
            except (AttributeError, TypeError, ValueError):
                pass
        for received in input:
            try:
                protocol = received.protocol
                protocol_confidence = received.protocol_confidence
                if(protocol != None and protocol_confidence != None):
                    protocol_display = str(protocol) + " : " +str(round(protocol_confidence,2))
                    self.ProtocolBox.append(protocol_display)
                    chunkdata.append(protocol_display)
            except Exception as e:
                print("Key error!", e)


        try:
            intervention = received.intervention
            intervention_display = intervention

            self.InterventionBox.setText(intervention_display)
            chunkdata.append(intervention_display)
        except Exception as e:
            print("Key error!", e)


        with open(demo_path("check.csv"), mode="a") as csv_file:
            writer = csv.writer(csv_file, delimiter=',')
            writer.writerow(chunkdata)
        chunkdata = []

    # Update the System Message Box
    def UpdateMsgBox(self, input):
        item = input[0]
        #previousText = self.MsgBox.toPlainText()
        #self.MsgBox.setText(str(previousText).strip() + "\n" + str(datetime.datetime.now().strftime("%c"))[16:] + " - " + item + "\n")
        self.MsgBox.append(
            "<b>" + str(datetime.datetime.now().strftime("%c"))[16:] + "</b> - " + item)

        self.MsgBox.moveCursor(QTextCursor.End)

    # Update the VU Meter
    def UpdateVUBox(self, input):
        signal = input[0]
        try:
            amp = Amplitude.from_data(signal)
            if amp > self.maximal:
                self.maximal = amp

            value = amp.getValue()
            value = value * 100
            log_value = 50 * math.log10(value + 1)  # Plot on a log scale

            self.VUMeter.setValue(log_value)
        except:
            self.VUMeter.setValue(0)

    # Restarts Google Speech API, called when the API limit is reached
    # def StartGoogle(self, input):
    #     item = input[0]
    #     if(item == 'Mic'):
    #         self.SpeechThread = StoppableThread(
    #             target=GoogleSpeechMicStream.GoogleSpeech, args=(self, SpeechToNLPQueue,EMSAgentSpeechToNLPQueue, data_path, audiostream, transcriptStream))
    #         self.SpeechThread.start()
    #     elif(item == 'File'):
    #         if self.DataSourceBox.currentText() == 'Other Audio File':
    #             print("\n\nStart Again\n\n")
    #             self.SpeechThread = StoppableThread(target=GoogleSpeechFileStream.GoogleSpeech, args=(
    #                 self, SpeechToNLPQueue, EMSAgentSpeechToNLPQueue, self.otheraudiofilename, data_path, audiostream, transcriptStream))
    #         else:
    #             self.SpeechThread = StoppableThread(target=GoogleSpeechFileStream.GoogleSpeech, args=(
    #                 self, SpeechToNLPQueue, EMSAgentSpeechToNLPQueue, './Audio_Scenarios/2019_Test/' + str(self.DataSourceBox.currentText()) + '.wav', data_path, audiostream, transcriptStream))
    #         self.SpeechThread.start()

    # Enabled and/or disable given buttons in a tuple (Button Object, True/False)
    def ButtonsSetEnabled(self, input):
        for item in input:
            item[0].setEnabled(item[1])




    # fire up a temporary QApplication
def get_resolution_multiple_screens():

    app = QGuiApplication(sys.argv)
    #QtWidgets.QtGui
    all_screens = app.screens()

    for s in all_screens:

        print()
        print(s.name())
        print(s.availableGeometry())
        print(s.availableGeometry().width())
        print(s.availableGeometry().height())
        print(s.size())
        print(s.size().width())
        print(s.size().height())

    print()
    print('primary:', app.primaryScreen())
    print('primary:', app.primaryScreen().availableGeometry().width())
    print('primary:', app.primaryScreen().availableGeometry().height())

    # now choose one

def _configure_api_keys():
    """Load Demo/.env (all API keys) and report which keys are present, never their values."""
    load_env_file()
    if not ENV_FILE.is_file():
        print(f"[GUI] No {ENV_FILE}: copy .env.example to .env and add your API keys")
    present = [name for name in API_KEY_NAMES if os.environ.get(name)]
    missing = [name for name in API_KEY_NAMES if not os.environ.get(name)]
    print(f"[GUI] API keys set: {', '.join(present) or 'none'}"
          + (f" | not set: {', '.join(missing)}" if missing else ""))
    _configure_google_credentials()


def _configure_google_credentials():
    credentials = configure_google_credentials()
    if credentials:
        print(f"[GUI] Google Speech credentials: {credentials}")
    else:
        print(
            "[GUI] No Google Speech credentials (GOOGLE_APPLICATION_CREDENTIALS in "
            "Demo/.env); Google Speech disabled"
        )


def configure_runtime(argv=None):
    global datacollection, videostream, audiostream
    global smartwatchStream, conceptExtractionStream, manikinStream
    global protocolStream, interventionStream, transcriptStream

    args = list(argv or sys.argv)
    arg_count = len(args)

    print(f"Arguments count: {arg_count}")
    for i, arg in enumerate(args):
        print(f"Argument {i:>6}: {arg}")

    if arg_count >= 3:
        if args[1] != "--datacollect":
            print(
                "User Error: Please use --datacollect 1 or --datacollect 0 to specify "
                "if you want data collected."
            )
            raise SystemExit(1)

        enabled = args[2] == "1"
        datacollection = enabled
        videostream = enabled
        audiostream = enabled
        smartwatchStream = enabled
        manikinStream = enabled
        conceptExtractionStream = enabled
        protocolStream = enabled
        interventionStream = enabled
        transcriptStream = enabled

        if arg_count > 3 and args[3] == "--streams":
            videostream = False
            audiostream = False
            smartwatchStream = False
            manikinStream = False
            conceptExtractionStream = False
            protocolStream = False
            interventionStream = False
            transcriptStream = False
            print("User is specifying streams")
            for arg in args[4:]:
                if arg == "audio":
                    audiostream = True
                if arg == "video":
                    videostream = True
                if arg == "smartwatch":
                    smartwatchStream = True
                if arg == "manikin":
                    manikinStream = True
                if arg == "conceptextract":
                    conceptExtractionStream = True
                if arg == "protocol":
                    protocolStream = True
                if arg == "intervention":
                    interventionStream = True
                if arg == "transcript":
                    transcriptStream = True
                if arg == "all":
                    videostream = True
                    audiostream = True
                    smartwatchStream = True
                    manikinStream = True
                    conceptExtractionStream = True
                    protocolStream = True
                    interventionStream = True
                    transcriptStream = True
    else:
        print("No data collection arguments specified -- defaulting to no data collection")

    print(
        "stream bools: ",
        audiostream,
        videostream,
        smartwatchStream,
        manikinStream,
        conceptExtractionStream,
        protocolStream,
        interventionStream,
        transcriptStream,
    )

    audiostream = True
    videostream = True
    _configure_api_keys()


def run(argv=None):
    args = list(argv or sys.argv)

    # ------------------------------------------------------------------
    # Strip all batch-runner flags BEFORE configure_runtime sees the args
    # so they don't trip the positional --datacollect check.
    #
    # Supported flags (all optional, all used by run_scenarios.py):
    #   --auto-start <seconds>   click Start automatically after delay
    #   --source <name>          set DataSourceBox (e.g. "local files")
    #   --video <path>           prefill LocalVideoPathEdit
    #   --csv <path>             prefill LocalCSVPathEdit
    # ------------------------------------------------------------------
    auto_start_delay_ms = None
    prefill_source      = None
    prefill_video       = None
    prefill_csv         = None

    single_flags = {"--auto-start", "--source", "--video", "--csv"}
    filtered_args = []
    i = 0
    while i < len(args):
        if args[i] in single_flags and i + 1 < len(args):
            flag, val = args[i], args[i + 1]
            if flag == "--auto-start":
                try:
                    auto_start_delay_ms = int(float(val) * 1000)
                except ValueError:
                    print(f"WARNING: --auto-start value {val!r} is not a number, ignoring")
            elif flag == "--source":
                prefill_source = val
            elif flag == "--video":
                prefill_video = val
            elif flag == "--csv":
                prefill_csv = val
            i += 2
        else:
            filtered_args.append(args[i])
            i += 1

    configure_runtime(filtered_args)

    print("Starting GUI")
    # PyQt5 aborts the whole process on an exception escaping a slot or event
    # handler, which skips all cleanup. Log it instead and keep running.
    def _log_unhandled_exception(exc_type, exc_value, exc_tb):
        print("[GUI] Unhandled exception:", file=sys.stderr)
        traceback.print_exception(exc_type, exc_value, exc_tb)
    sys.excepthook = _log_unhandled_exception

    app = QApplication(filtered_args)
    theme.apply_theme(app)
    screen_resolution = app.primaryScreen().geometry()
    width, height = screen_resolution.width(), screen_resolution.height()
    print("Screen Resolution\nWidth: %s\nHeight: %s" % (width, height))

    window = MainWindow(width, height)
    window.showMaximized()

    # Ctrl+C / `kill` (SIGINT / SIGTERM) run the same clean shutdown as
    # closing the window. Python only runs signal handlers when it gets
    # control, so wake the interpreter regularly while Qt's loop runs.
    from PyQt5.QtCore import QTimer as _QTimer

    def _close_on_signal(signum, _frame):
        print(f"[GUI] Received signal {signum}; shutting down cleanly...")
        window.close()

    signal.signal(signal.SIGINT, _close_on_signal)
    signal.signal(signal.SIGTERM, _close_on_signal)
    signal_wakeup_timer = _QTimer()
    signal_wakeup_timer.timeout.connect(lambda: None)
    signal_wakeup_timer.start(250)

    # ------------------------------------------------------------------
    # Prefill: switch source and populate file fields before auto-start
    # fires so that StartButtonClick sees the correct values.
    # ------------------------------------------------------------------
    def _apply_prefill():
        if prefill_source is not None:
            # Accepts the logic key ("local files") or the label ("Local Files").
            idx = window.DataSourceBox.findData(window._normalize_source(prefill_source))
            if idx < 0:
                idx = window.DataSourceBox.findText(prefill_source, Qt.MatchFixedString)
            if idx >= 0:
                window.DataSourceBox.setCurrentIndex(idx)
                print(f"[prefill] Source set to: {prefill_source!r}")
            else:
                print(f"[prefill] WARNING: source {prefill_source!r} not found in DataSourceBox")

        # After source switch, UpdateDataSourceConfig has run and the
        # Local* widgets exist — safe to set them now.
        if prefill_video is not None:
            if hasattr(window, "LocalVideoPathEdit"):
                window.LocalVideoPathEdit.setText(prefill_video)
                print(f"[prefill] Video: {prefill_video}")
            else:
                print("[prefill] WARNING: LocalVideoPathEdit not found — wrong source?")

        if prefill_csv is not None:
            if hasattr(window, "LocalCSVPathEdit"):
                window.LocalCSVPathEdit.setText(prefill_csv)
                print(f"[prefill] CSV: {prefill_csv}")
            else:
                print("[prefill] WARNING: LocalCSVPathEdit not found — wrong source?")

    def _auto_click_start():
        print(f"[auto-start] Clicking Start button after {auto_start_delay_ms}ms delay")
        window.StartButtonClick()

    if prefill_source is not None or prefill_video is not None or prefill_csv is not None:
        from PyQt5.QtCore import QTimer
        # Prefill at t=0 (next event loop tick) so all widgets are rendered
        QTimer.singleShot(0, _apply_prefill)

    if auto_start_delay_ms is not None:
        from PyQt5.QtCore import QTimer
        QTimer.singleShot(auto_start_delay_ms, _auto_click_start)
        print(f"[auto-start] Scheduled Start click in {auto_start_delay_ms / 1000:.1f}s")

    return app.exec_()