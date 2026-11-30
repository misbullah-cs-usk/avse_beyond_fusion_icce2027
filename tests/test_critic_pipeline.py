import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from tools.train_distilled_critic import CriticLabelDataset
from critic_pipeline import parse_critic_score_json


SCORE = {
    'intelligibility': 4,
    'noise_suppression': 4,
    'speaker_preservation': 4,
    'distortion': 2,
    'content_fidelity': 4,
    'av_synchronization': 4,
    'overall_quality': 4,
    'improvement_over_mixture': 3,
}


class CriticLabelDatasetTest(unittest.TestCase):
    def _dataset(self, enhanced_samples, mixture_samples):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        enhanced = root / 'enhanced.wav'
        mixture = root / 'mixture.wav'
        wavfile.write(enhanced, 16000, np.zeros(enhanced_samples, dtype=np.float32))
        wavfile.write(mixture, 16000, np.zeros(mixture_samples, dtype=np.float32))
        labels = root / 'labels.jsonl'
        labels.write_text(json.dumps({
            'scene_id': 'sample',
            'enhanced_path': str(enhanced),
            'mixture_path': str(mixture),
            'score': SCORE,
        }) + '\n')
        dataset = CriticLabelDataset(labels, 16000)
        return dataset

    def test_aligned_audio_is_accepted(self):
        item = self._dataset(48000, 48000)[0]
        self.assertEqual(item['enhanced'].numel(), item['mixture'].numel())

    def test_misaligned_audio_is_rejected(self):
        dataset = self._dataset(48000, 96000)
        with self.assertRaisesRegex(ValueError, 'temporally misaligned'):
            dataset[0]

    def test_truncated_optional_explanation_is_recovered(self):
        raw = json.dumps({**SCORE, 'hallucination_detected': False})[:-1] + ', "explanation": "truncated'
        score = parse_critic_score_json(raw)
        self.assertEqual(score.overall_quality, 4)
        self.assertEqual(score.improvement_over_mixture, 3)
        self.assertIsNone(score.explanation)


if __name__ == '__main__':
    unittest.main()
