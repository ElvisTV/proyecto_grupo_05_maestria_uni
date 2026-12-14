"""Register bundled native-library directories before application imports."""

from __future__ import annotations

import os
import sys
import ctypes


_DLL_DIRECTORY_HANDLES = []

if getattr(sys, "frozen", False):
    bundle_root = getattr(sys, "_MEIPASS", os.path.dirname(sys.executable))
    # PyInstaller's Windows bootloader points DLL lookup at _internal. Restore
    # the standard search order so MediaPipe can use the bundled runtime next
    # to the executable without inheriting Qt's runtime precedence.
    ctypes.windll.kernel32.SetDllDirectoryW(None)

    executable_directory = os.path.dirname(sys.executable)
    # Keep this list intentionally limited. Registering Qt's DLL directory
    # here would make its C++ runtime win over MediaPipe's system runtime.
    for native_directory in (
        executable_directory,
        os.path.join(bundle_root, "mediapipe", "python"),
    ):
        if os.path.isdir(native_directory):
            try:
                _DLL_DIRECTORY_HANDLES.append(os.add_dll_directory(native_directory))
            except OSError:
                # The application can still use the normal Windows DLL search path.
                pass

    # MediaPipe's native binding must resolve its OpenCV runtime before Qt's
    # runtime hook loads Qt libraries. This mirrors the import order used by
    # the source application on Windows.
    mediapipe_opencv = os.path.join(
        bundle_root, "mediapipe", "python", "opencv_world3410.dll"
    )
    if os.path.isfile(mediapipe_opencv):
        try:
            ctypes.WinDLL(mediapipe_opencv)
        except OSError:
            # The normal import will provide the detailed application error.
            pass

    # PyInstaller's Qt runtime hook runs before the application entry point.
    # Import MediaPipe here so its native binding is initialized first, as
    # required by the Windows wheels used by this project.
    try:
        import mediapipe  # noqa: F401
    except ImportError:
        # The regular application import will report a missing dependency.
        pass
