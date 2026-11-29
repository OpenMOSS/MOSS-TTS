import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from moss_tts_delay.model_paths import resolve_pretrained_model_ref


class WindowsPath:
    def __init__(self, value):
        self.value = value.replace("/", "\\")

    def exists(self):
        return False


class TestPretrainedModelRef(unittest.TestCase):
    def test_hugging_face_model_id_stays_forward_slash_string_on_windows(self):
        model_id = "OpenMOSS-Team/MOSS-TTSD-v1.0"
        with patch("moss_tts_delay.model_paths.Path", WindowsPath):
            self.assertEqual(resolve_pretrained_model_ref(model_id), model_id)

    def test_existing_local_model_path_remains_a_path(self):
        with TemporaryDirectory() as directory:
            self.assertEqual(resolve_pretrained_model_ref(directory), Path(directory))
