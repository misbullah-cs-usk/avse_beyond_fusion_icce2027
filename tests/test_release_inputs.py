"""Input contract tests; no datasets, weights or GPUs needed."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.io import wavfile

from run_model import enhance, read_mono


class ReleaseInputTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.audio = Path(self.temp.name) / 'input.wav'
        self.video = self.audio.with_suffix('.npy')
        self.cfg = SimpleNamespace(sample_rate=16000, video_fps=25, lip_crop_size=(88, 88))
        wavfile.write(self.audio, 16000, np.ones(16000, dtype=np.int16))

    def test_historical_pcm_scaling_is_role_specific(self):
        self.assertEqual(read_mono(self.audio, 16000)[0], np.float32(1 / 32768))
        self.assertEqual(read_mono(self.audio, 16000, reference=True)[0], np.float32(1 / 32767))

    def test_reject_stereo_reference(self):
        wavfile.write(self.audio, 16000, np.zeros((16000, 2), dtype=np.int16))
        with self.assertRaisesRegex(ValueError, 'expected nonempty mono'):
            read_mono(self.audio, 16000, reference=True)

    def test_reject_wrong_fps(self):
        np.save(self.video, np.zeros((25, 88, 88, 3), dtype=np.uint8))
        with self.assertRaisesRegex(ValueError, 'verified 25 fps'):
            enhance(None, self.cfg, self.audio, self.video, 50, 1)

    def test_reject_duration_mismatch(self):
        np.save(self.video, np.zeros((50, 88, 88, 3), dtype=np.uint8))
        with self.assertRaisesRegex(ValueError, 'durations .* disagree'):
            enhance(None, self.cfg, self.audio, self.video, 25, 1)

    def test_reject_invalid_cache(self):
        np.save(self.video, np.zeros((25, 88, 88, 3), dtype=np.float32))
        with self.assertRaisesRegex(ValueError, 'expected nonempty uint8'):
            enhance(None, self.cfg, self.audio, self.video, 25, 1)


if __name__ == '__main__':
    unittest.main()
