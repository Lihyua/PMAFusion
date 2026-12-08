"""Streaming Video Dataset: Temporally-causal data loading for infinite video fusion.

Design Constraints:
  - Frames are NEVER temporally shuffled. Frame t+1 always follows frame t.
  - Videos are loaded as contiguous clips of fixed length (clip_len).
  - A boundary flag `is_new_video` signals when a new video sequence begins,
    triggering memory bank reset in the training loop.
  - Compatible with DataLoader(shuffle=False, num_workers=0) to guarantee order.

Directory Structure Expected:
  dataroot_ir/
    video_001/
      frame_0000.png
      frame_0001.png
      ...
    video_002/
      ...
  dataroot_vis/
    video_001/
      frame_0000.png
      ...
"""

import os
import glob
import math
import random
from typing import Dict, List, Tuple, Optional, Any

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class StreamingVideoDataset(Dataset):
    """Sequential video clip dataset preserving strict temporal causality.

    Returns contiguous clips of `clip_len` frames in strictly sequential order.
    Each sample includes a `is_new_video` flag indicating whether this clip is
    the first clip of a new video (requiring memory state reset).

    Args:
        opt: Configuration dictionary containing:
            - dataroot_ir: Path to infrared video directories.
            - dataroot_vis: Path to visible video directories.
            - clip_len: Number of frames per clip.
            - num_frame_per_video: Max frames per video (-1 for all).
            - use_flip: Whether to apply horizontal flip (applied consistently per video).
            - use_rot: Whether to apply rotation (applied consistently per video).
    """

    def __init__(self, opt: Dict[str, Any]) -> None:
        super().__init__()
        self.opt: Dict[str, Any] = opt
        self.dataroot_ir: str = opt['dataroot_ir']
        self.dataroot_vis: str = opt['dataroot_vis']
        self.clip_len: int = opt.get('clip_len', 4)
        self.num_frame_per_video: int = opt.get('num_frame_per_video', -1)
        # Center crop size (H, W). None = no crop
        self.crop_size: Optional[Tuple[int, int]] = opt.get('crop_size', None)

        # Discover video directories (sorted for reproducibility)
        self.video_dirs_ir: List[str] = sorted(
            [d for d in glob.glob(os.path.join(self.dataroot_ir, '*'))
             if os.path.isdir(d)]
        )
        self.video_dirs_vis: List[str] = sorted(
            [d for d in glob.glob(os.path.join(self.dataroot_vis, '*'))
             if os.path.isdir(d)]
        )

        assert len(self.video_dirs_ir) == len(self.video_dirs_vis), (
            f'IR/VIS video count mismatch: {len(self.video_dirs_ir)} vs {len(self.video_dirs_vis)}'
        )

        # Build the global clip index: list of (video_idx, start_frame, is_new_video)
        self.clip_index: List[Tuple[int, int, bool]] = []
        self.video_frames_ir: List[List[str]] = []
        self.video_frames_vis: List[List[str]] = []

        self._build_clip_index()

    def _build_clip_index(self) -> None:
        """Build a flat sequential index of all clips across all videos.

        Each entry: (video_idx, start_frame_idx, is_new_video)
        The first clip of each video has is_new_video=True.
        """
        supported_ext = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')

        for vid_idx in range(len(self.video_dirs_ir)):
            # Gather and sort frame paths
            ir_dir = self.video_dirs_ir[vid_idx]
            vis_dir = self.video_dirs_vis[vid_idx]

            ir_frames = sorted([
                os.path.join(ir_dir, f) for f in os.listdir(ir_dir)
                if f.lower().endswith(supported_ext)
            ])
            vis_frames = sorted([
                os.path.join(vis_dir, f) for f in os.listdir(vis_dir)
                if f.lower().endswith(supported_ext)
            ])

            # Truncate if num_frame_per_video is set
            if self.num_frame_per_video > 0:
                ir_frames = ir_frames[:self.num_frame_per_video]
                vis_frames = vis_frames[:self.num_frame_per_video]

            n_frames = min(len(ir_frames), len(vis_frames))
            assert n_frames >= self.clip_len, (
                f'Video {ir_dir} has {n_frames} frames, less than clip_len={self.clip_len}'
            )

            ir_frames = ir_frames[:n_frames]
            vis_frames = vis_frames[:n_frames]

            self.video_frames_ir.append(ir_frames)
            self.video_frames_vis.append(vis_frames)

            # Generate clip start indices (non-overlapping, sequential)
            n_clips = math.ceil(n_frames / self.clip_len)
            for clip_idx in range(n_clips):
                start = clip_idx * self.clip_len
                # Clamp start so the last clip doesn't exceed video length
                start = min(start, n_frames - self.clip_len)
                is_new = (clip_idx == 0)
                self.clip_index.append((vid_idx, start, is_new))

    def __len__(self) -> int:
        return len(self.clip_index)

    def _load_frame(self, path: str) -> np.ndarray:
        """Load a single frame as grayscale float32 in [0, 1].

        Args:
            path: Absolute path to the image file.

        Returns:
            frame: Grayscale image. Shape: [H, W], dtype float32, range [0, 1].
        """
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f'Cannot load frame: {path}')
        frame = img.astype(np.float32) / 255.0  # Shape: [H, W]

        # Center crop if configured
        if self.crop_size is not None:
            crop_h, crop_w = self.crop_size
            h, w = frame.shape
            top = (h - crop_h) // 2
            left = (w - crop_w) // 2
            frame = frame[top:top + crop_h, left:left + crop_w]

        return frame

    def __getitem__(self, index: int) -> Dict[str, Any]:
        """Return a contiguous video clip with temporal boundary flag.

        Args:
            index: Global clip index (sequential, never shuffled).

        Returns:
            Dictionary containing:
                - 'ir': IR clip tensor. Shape: [1, T, H, W]
                - 'vis': VIS clip tensor. Shape: [1, T, H, W]
                - 'is_new_video': Boolean flag (True if first clip of a new video).
                - 'video_name': Name of the source video directory.
                - 'frame_indices': List of frame indices within the video.
        """
        vid_idx, start_frame, is_new_video = self.clip_index[index]

        ir_paths = self.video_frames_ir[vid_idx]
        vis_paths = self.video_frames_vis[vid_idx]
        video_name = os.path.basename(self.video_dirs_ir[vid_idx])

        # Load clip_len consecutive frames
        ir_clip: List[np.ndarray] = []
        vis_clip: List[np.ndarray] = []
        frame_indices: List[int] = []

        for t in range(self.clip_len):
            frame_idx = start_frame + t
            ir_frame = self._load_frame(ir_paths[frame_idx])  # Shape: [H, W]
            vis_frame = self._load_frame(vis_paths[frame_idx])  # Shape: [H, W]
            ir_clip.append(ir_frame)
            vis_clip.append(vis_frame)
            frame_indices.append(frame_idx)

        # Stack into numpy arrays: [T, H, W]
        ir_array = np.stack(ir_clip, axis=0)  # Shape: [T, H, W]
        vis_array = np.stack(vis_clip, axis=0)  # Shape: [T, H, W]

        # Convert to tensors: [C=1, T, H, W]
        ir_tensor = torch.from_numpy(ir_array).unsqueeze(0)  # Shape: [1, T, H, W]
        vis_tensor = torch.from_numpy(vis_array).unsqueeze(0)  # Shape: [1, T, H, W]

        # Low-light augmentation: randomly darken VIS to simulate low-SNR conditions
        # This teaches the model to trust IR when VIS is degraded
        if random.random() < 0.3:
            darken_factor = random.uniform(0.02, 0.12)
            vis_tensor = vis_tensor * darken_factor

        return {
            'ir': ir_tensor,
            'vis': vis_tensor,
            'is_new_video': is_new_video,
            'video_name': video_name,
            'frame_indices': frame_indices,
        }


def create_streaming_dataloader(
    dataset_opt: Dict[str, Any],
    loader_opt: Dict[str, Any],
) -> torch.utils.data.DataLoader:
    """Create a DataLoader configured for streaming (no shuffle, no multi-worker mixing).

    Args:
        dataset_opt: Dataset configuration from YAML.
        loader_opt: DataLoader configuration from YAML.

    Returns:
        DataLoader with temporal causality preserved.
    """
    dataset = StreamingVideoDataset(dataset_opt)

    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=loader_opt.get('batch_size', 1),
        shuffle=False,  # CRITICAL: never shuffle streaming data
        num_workers=loader_opt.get('num_workers', 0),  # 0 to avoid temporal mixing
        pin_memory=loader_opt.get('pin_memory', True),
        drop_last=loader_opt.get('drop_last', False),
        persistent_workers=False,
    )

    return dataloader
