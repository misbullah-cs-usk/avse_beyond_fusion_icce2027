import json
from dataclasses import dataclass
from types import SimpleNamespace
from pathlib import Path

from .score_schema import CriticScore, parse_critic_score_json


@dataclass(frozen=True)
class CriticRequest:
    scene_id: str
    clean_reference_path: Path
    noisy_mixture_path: Path
    enhanced_path: Path
    video_path: Path | None = None


class DummyOmniTeacherCritic:
    name = 'dummy_omni_teacher'
    version = 'dummy-v1'

    def score(self, request):
        del request
        raw = json.dumps(
            {
                'intelligibility': 3.0,
                'noise_suppression': 3.0,
                'speaker_preservation': 3.0,
                'distortion': 2.0,
                'content_fidelity': 3.0,
                'av_synchronization': 3.0,
                'overall_quality': 3.0,
                'improvement_over_mixture': 1.0,
                'hallucination_detected': False,
                'explanation': 'Deterministic dummy score.',
            }
        )
        return parse_critic_score_json(raw), raw


class QwenOmniTeacherCritic:
    """Local Qwen2.5-Omni teacher used only for offline label generation."""

    name = 'qwen2_5_omni_3b'

    def __init__(
        self,
        model_path='llm-models/Qwen2.5-Omni-3B',
        version='local-qwen2.5-omni-3b',
        max_new_tokens=512,
        video_sample_fps=2.0,
        max_video_frames=16,
    ):
        self.model_path = Path(model_path)
        self.version = version
        self.max_new_tokens = max_new_tokens
        self.video_sample_fps = video_sample_fps
        self.max_video_frames = max_video_frames
        self._model = None
        self._processor = None

    def _load(self):
        if self._model is None or self._processor is None:
            from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

            original_load_speakers = Qwen2_5OmniForConditionalGeneration.load_speakers
            Qwen2_5OmniForConditionalGeneration.load_speakers = lambda _model, _path: None
            try:
                model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
                    str(self.model_path),
                    torch_dtype='auto',
                    device_map='auto',
                    local_files_only=True,
                )
            finally:
                Qwen2_5OmniForConditionalGeneration.load_speakers = original_load_speakers
            model.disable_talker()
            self._ensure_text_only_talker(model)
            model.speaker_map['Chelsie'] = None
            processor = Qwen2_5OmniProcessor.from_pretrained(str(self.model_path), local_files_only=True)
            self._model = model
            self._processor = processor
        return self._model, self._processor

    @staticmethod
    def _ensure_text_only_talker(model):
        # Transformers 4.5x Qwen2.5-Omni touches self.talker.codec_pad_token
        # before it checks generation_mode="text". A minimal placeholder keeps
        # text-only generation usable without loading the full audio talker.
        model.talker = SimpleNamespace(codec_pad_token=0)
        model.has_talker = False
        return model

    def _conversation(self, request):
        rubric = (
            'You are an expert audio-visual speech enhancement critic. '
            'Score the enhanced speech compared with the clean reference and noisy mixture. '
            'Return only one compact JSON object with numeric scores from 0 to 5 for: '
            'intelligibility, noise_suppression, speaker_preservation, distortion, '
            'content_fidelity, av_synchronization, overall_quality, improvement_over_mixture; '
            'also include hallucination_detected boolean. Do not include an explanation or any other keys.'
        )
        content = [
            {'type': 'text', 'text': rubric},
            {'type': 'text', 'text': 'Clean reference audio:'},
            {'type': 'audio', 'audio': str(request.clean_reference_path)},
            {'type': 'text', 'text': 'Noisy mixture audio:'},
            {'type': 'audio', 'audio': str(request.noisy_mixture_path)},
            {'type': 'text', 'text': 'Enhanced output audio:'},
            {'type': 'audio', 'audio': str(request.enhanced_path)},
        ]
        if request.video_path is not None:
            video_frames = self._load_video_frames(request.video_path)
            content.extend([
                {'type': 'text', 'text': 'Silent target lip video:'},
                {
                    'type': 'video',
                    'video': video_frames,
                    'sample_fps': self.video_sample_fps,
                },
            ])
        return [
            {'role': 'system', 'content': [{'type': 'text', 'text': 'You are a precise speech enhancement evaluation model.'}]},
            {'role': 'user', 'content': content},
        ]

    def _load_video_frames(self, video_path):
        """Load a small frame list so qwen_omni_utils does not use torchvision video IO."""
        import cv2
        from PIL import Image

        video_path = Path(video_path)
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise RuntimeError(f'Could not open video for critic labeling: {video_path}')

        fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if frame_count <= 0:
            capture.release()
            raise RuntimeError(f'Could not read frame count for critic labeling: {video_path}')

        step = max(int(round(fps / max(self.video_sample_fps, 1e-6))), 1)
        indices = list(range(0, frame_count, step))
        if len(indices) > self.max_video_frames:
            stride = max(len(indices) / float(self.max_video_frames), 1.0)
            indices = [indices[int(i * stride)] for i in range(self.max_video_frames)]

        frames = []
        for index in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if not ok:
                continue
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(frame))
        capture.release()

        if not frames:
            raise RuntimeError(f'No frames decoded for critic labeling: {video_path}')
        return frames

    def score(self, request):
        import torch
        from qwen_omni_utils import process_mm_info

        model, processor = self._load()
        conversation = self._conversation(request)
        prompt = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        audios, images, videos = process_mm_info(conversation, use_audio_in_video=False)
        inputs = processor(
            text=prompt,
            audio=audios,
            images=images,
            videos=videos,
            return_tensors='pt',
            padding=True,
            use_audio_in_video=False,
            cap_pixels_per_frame=True,
        )
        inputs = inputs.to(model.device).to(model.dtype)
        self._ensure_text_only_talker(model)
        with torch.no_grad():
            text_ids = model.generate(
                **inputs,
                use_audio_in_video=False,
                generation_mode="text",
                thinker_max_new_tokens=self.max_new_tokens,
            )
        input_ids = inputs.get('input_ids') if hasattr(inputs, 'get') else None
        if input_ids is not None and text_ids.ndim == 2 and text_ids.shape[-1] > input_ids.shape[-1]:
            text_ids = text_ids[:, input_ids.shape[-1]:]
        raw = str(processor.batch_decode(text_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0])
        try:
            return parse_critic_score_json(raw), raw
        except Exception as exc:
            exc.raw_response = raw
            raise


def build_teacher_critic(name='dummy_omni_teacher', **kwargs):
    if name in ('dummy', 'dummy_omni_teacher'):
        return DummyOmniTeacherCritic()
    if name in ('qwen', 'qwen_omni', 'qwen2_5_omni_3b'):
        return QwenOmniTeacherCritic(**kwargs)
    raise ValueError(f'Unsupported teacher critic: {name}')
