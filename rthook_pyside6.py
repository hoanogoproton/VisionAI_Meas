import os
import sys

# Ensure Qt can find its platform plugin (qwindows.dll) inside PyInstaller bundle
_MEI = getattr(sys, '_MEIPASS', None)
if _MEI is not None:
    plugin_path = os.path.join(_MEI, 'PySide6', 'plugins')
    if os.path.isdir(plugin_path):
        os.environ.setdefault('QT_QPA_PLATFORM_PLUGIN_PATH', plugin_path)