# utils/dataset.py
import os
import random
import torch
from torch.utils.data import Dataset
import pandas as pd
import torchaudio
import cv2
import numpy as np
from scipy.io import wavfile
from utils.audio_processing import stft

from config import Config

cfg = Config()

class AVSEC3Dataset(Dataset):
    def __init__(self, csv_path, random_crop=None, lip_cache_dir=None, load_video=True, full_utterance=False):
        self.data = pd.read_csv(csv_path)
        self.sr = cfg.sample_rate
        self.n_fft = cfg.n_fft
        self.hop = cfg.hop_length
        self.win_length = cfg.win_length
        self.num_frames = cfg.num_frames
        self.audio_duration = cfg.audio_duration
        self.video_fps = cfg.video_fps
        self.random_crop = cfg.random_crop if random_crop is None else random_crop
        self.lip_cache_dir = cfg.lip_cache_dir if lip_cache_dir is None else lip_cache_dir
        self.load_video = load_video
        self.full_utterance = full_utterance
        self.face_mesh = None

        # Define lip landmarks
        self.lip_landmarks = [
            61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 308, 310, 311, 312, 13, 82, 81, 80, 191,
            78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191
        ]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]

        # Load audio
        clean, clean_sr = self._load_wav(row['clean_path'])
        noisy, noisy_sr = self._load_wav(row['noisy_path'])
        clean = self._prepare_audio(clean, clean_sr)
        noisy = self._prepare_audio(noisy, noisy_sr)
        if self.full_utterance:
            if self.load_video:
                video_frames, video_fps = self._load_full_video_frames(row['video_path'])
            else:
                video_frames, video_fps = self._empty_video(), self.video_fps
            return {
                'video': video_frames,
                'video_fps': float(video_fps),
                'clean_audio': clean,
                'noisy_audio': noisy,
            }
        start_sec = self._choose_start_sec(clean, row['video_path']) if self.load_video else 0.0
        clean, noisy = self._crop_audio_pair(clean, noisy, start_sec)

        # Convert to complex spectrograms
        clean_spec = self._stft(clean)
        noisy_spec = self._stft(noisy)

        # Load video frames (lip region)
        video_frames = self._load_video_frames(row['video_path'], start_sec) if self.load_video else self._empty_video()

        return {
            'clean_spec': clean_spec,
            'noisy_spec': noisy_spec,
            'video': video_frames,
            'clean_audio': clean,
            'noisy_audio': noisy
        }

    def _choose_start_sec(self, clean, video_path):
        if not self.random_crop:
            return 0.0
        target_len = int(self.audio_duration * self.sr)
        audio_max_start = max(0.0, (clean.size(1) - target_len) / self.sr)
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or self.video_fps
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        video_max_start = max(0.0, (frame_count - self.num_frames) / fps)
        max_start = min(audio_max_start, video_max_start)
        return random.uniform(0.0, max_start) if max_start > 0 else 0.0

    def _crop_audio_pair(self, clean, noisy, start_sec):
        target_len = int(self.audio_duration * self.sr)
        start = int(round(start_sec * self.sr))
        clean = clean[:, start:start + target_len]
        noisy = noisy[:, start:start + target_len]
        if clean.size(1) < target_len:
            pad = target_len - clean.size(1)
            clean = torch.nn.functional.pad(clean, (0, pad))
            noisy = torch.nn.functional.pad(noisy, (0, pad))
        return clean, noisy

    def _prepare_audio(self, audio, sample_rate):
        if audio.size(0) > 1:
            audio = audio.mean(dim=0, keepdim=True)
        if sample_rate != self.sr:
            audio = torchaudio.functional.resample(audio, sample_rate, self.sr)
        return audio

    def _load_wav(self, path):
        sample_rate, audio = wavfile.read(path)
        dtype = audio.dtype
        audio = torch.from_numpy(audio.astype(np.float32))
        if audio.ndim == 1:
            audio = audio.unsqueeze(0)
        else:
            audio = audio.transpose(0, 1)
        if np.issubdtype(dtype, np.integer):
            info = np.iinfo(dtype)
            audio = audio / max(abs(info.min), info.max)
        return audio, sample_rate

    def _stft(self, audio):
        return stft(audio, n_fft=self.n_fft, hop=self.hop, win_length=self.win_length).squeeze(0)

    def _load_video_frames(self, video_path, start_sec=0.0):
        cached = self._load_cached_lip_frames(video_path, start_sec)
        if cached is not None:
            return cached

        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or self.video_fps
        start_frame = int(round(start_sec * fps))
        if start_frame > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        frames = []
        while len(frames) < self.num_frames:
            ret, frame = cap.read()
            if not ret:
                break
            lip = self._extract_lip_region(frame)
            frames.append(lip)
        cap.release()

        # Pad if video is shorter
        while len(frames) < self.num_frames:
            frames.append(frames[-1] if frames else np.zeros((88, 88, 3), dtype=np.uint8))

        # Convert to torch [T, C, H, W] and normalize
        frames = np.array(frames[:self.num_frames]).astype(np.float32) / 255.0
        return torch.FloatTensor(frames).permute(0, 3, 1, 2)

    def _load_full_video_frames(self, video_path):
        cache_path = self._cache_path(video_path)
        fps = self._video_fps(video_path)
        if cache_path and os.path.exists(cache_path):
            frames = np.asarray(np.load(cache_path, mmap_mode='r'))
        else:
            cap = cv2.VideoCapture(video_path)
            frames = []
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frames.append(self._extract_lip_region(frame))
            cap.release()
            frames = np.asarray(frames)
        if len(frames) == 0:
            frames = np.zeros((1, *cfg.lip_crop_size, 3), dtype=np.uint8)
        frames = frames.astype(np.float32) / 255.0
        return torch.from_numpy(frames).permute(0, 3, 1, 2), fps

    def _empty_video(self):
        height, width = cfg.lip_crop_size
        return torch.zeros(self.num_frames, 3, height, width)

    def _cache_path(self, video_path):
        if not self.lip_cache_dir:
            return None
        stem = os.path.splitext(os.path.basename(video_path))[0]
        return os.path.join(self.lip_cache_dir, f'{stem}_lips.npy')

    def _load_cached_lip_frames(self, video_path, start_sec):
        cache_path = self._cache_path(video_path)
        if not cache_path or not os.path.exists(cache_path):
            return None
        fps = self._video_fps(video_path)
        start_frame = int(round(start_sec * fps))
        frames = np.load(cache_path, mmap_mode='r')
        frames = np.asarray(frames[start_frame:start_frame + self.num_frames])
        while len(frames) < self.num_frames:
            pad_frame = frames[-1] if len(frames) else np.zeros((*cfg.lip_crop_size, 3), dtype=np.uint8)
            frames = np.concatenate([frames, pad_frame[None]], axis=0)
        frames = frames[:self.num_frames].astype(np.float32) / 255.0
        return torch.from_numpy(frames).permute(0, 3, 1, 2)

    def _video_fps(self, video_path):
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or self.video_fps
        cap.release()
        return fps

    def _ensure_face_mesh(self):
        if self.face_mesh is not None:
            return
        try:
            import mediapipe as mp
        except ImportError:
            print("MediaPipe not installed. Please run: pip install mediapipe")
            raise
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5
        )

    def _extract_lip_region(self, frame):
        """
        Detect face and crop the lip region using MediaPipe.
        Returns a tightly cropped 88x88 RGB image.
        """
        self._ensure_face_mesh()
        # Convert BGR (OpenCV) to RGB (MediaPipe)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)

        h, w, _ = frame.shape

        if not results.multi_face_landmarks:
            # Fallback: return a black frame
            return np.zeros((88, 88, 3), dtype=np.uint8)

        landmarks = results.multi_face_landmarks[0].landmark

        # Get normalized x,y coordinates of lip landmarks
        lip_points = []
        for idx in self.lip_landmarks:
            x = int(landmarks[idx].x * w)
            y = int(landmarks[idx].y * h)
            lip_points.append([x, y])

        lip_points = np.array(lip_points)

        # Compute bounding box around lips with 30% padding
        min_x = max(0, int(np.min(lip_points[:, 0]) - 0.3 * (np.max(lip_points[:, 0]) - np.min(lip_points[:, 0]))))
        max_x = min(w, int(np.max(lip_points[:, 0]) + 0.3 * (np.max(lip_points[:, 0]) - np.min(lip_points[:, 0]))))
        min_y = max(0, int(np.min(lip_points[:, 1]) - 0.3 * (np.max(lip_points[:, 1]) - np.min(lip_points[:, 1]))))
        max_y = min(h, int(np.max(lip_points[:, 1]) + 0.3 * (np.max(lip_points[:, 1]) - np.min(lip_points[:, 1]))))

        # Crop and resize to target size
        lip_crop = frame[min_y:max_y, min_x:max_x]
        if lip_crop.size == 0:
            return np.zeros((88, 88, 3), dtype=np.uint8)

        lip_resized = cv2.resize(lip_crop, (88, 88), interpolation=cv2.INTER_CUBIC)

        return lip_resized
