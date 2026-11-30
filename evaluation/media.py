import json
import math
from fractions import Fraction
from pathlib import Path
import subprocess


def install_video_reader():
    import decord
    import torch
    from qwen_omni_utils.v2_5 import vision_process

    original_reader = decord.VideoReader

    def single_thread_reader(*args, **kwargs):
        kwargs['num_threads'] = 1
        return original_reader(*args, **kwargs)

    decord.VideoReader = single_thread_reader

    # Decode only sampled frames instead of storing the entire video in memory.
    def read_selected_frames(video):
        import av

        path = str(Path(video['video'].removeprefix('file://')).resolve())
        command = [
            'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_frames',
            '-show_entries', 'stream=nb_read_frames,avg_frame_rate,width,height',
            '-of', 'json', path,
        ]
        info = json.loads(subprocess.run(
            command, capture_output=True, text=True, check=True, timeout=900,
        ).stdout)['streams'][0]
        fps = float(Fraction(info['avg_frame_rate']))
        total = int(info['nb_read_frames'])
        start, end, count = vision_process.calculate_video_frame_range(video, total, fps)
        frames = vision_process.smart_nframes(video, total_frames=count, video_fps=fps)
        indices = torch.linspace(start, end, frames).round().long().tolist()
        positions = {index: position for position, index in enumerate(sorted(set(indices)))}
        selected = torch.empty(
            (len(positions), info['height'], info['width'], 3), dtype=torch.uint8,
        )
        found = set()
        with av.open(path) as container:
            stream = container.streams.video[0]
            stream.codec_context.thread_count = 1
            for index, frame in enumerate(container.decode(stream)):
                if index in positions:
                    selected[positions[index]].copy_(torch.from_numpy(frame.to_ndarray(format='rgb24')))
                    found.add(index)
                if index >= indices[-1]:
                    break
        if len(found) != len(positions):
            raise ValueError('Video ended before the requested frames were decoded')
        order = torch.tensor([positions[index] for index in indices])
        tensor = selected.index_select(0, order).permute(0, 3, 1, 2)
        metadata = {
            'fps': fps, 'frames_indices': indices,
            'total_num_frames': count, 'video_backend': 'pyav',
        }
        return tensor, metadata, frames / count * fps

    vision_process.VIDEO_READER_BACKENDS['torchvision'] = read_selected_frames


def resized_minicpm_content(path, max_frames):
    import numpy as np
    from PIL import Image

    info = json.loads(subprocess.run(
        ['ffprobe', '-v', 'error', '-show_streams', '-show_format', '-of', 'json', path],
        capture_output=True, text=True, check=True, timeout=60,
    ).stdout)
    video = next(stream for stream in info['streams'] if stream['codec_type'] == 'video')
    duration = float(info['format'].get('duration', video.get('duration', 0)))
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError('Invalid video duration')
    frames = min(max_frames, max(1, math.ceil(duration)))
    fps = frames / duration
    filters = (
        'fps={:.12g}:start_time=0,scale=448:448:force_original_aspect_ratio=decrease,'
        'pad=448:448:(ow-iw)/2:(oh-ih)/2,setsar=1'
    ).format(fps)
    raw = subprocess.run([
        'ffmpeg', '-v', 'error', '-threads', '1', '-i', path, '-an', '-vf', filters,
        '-filter_threads', '1', '-frames:v', str(frames), '-f', 'rawvideo',
        '-pix_fmt', 'rgb24', '-threads', '1', 'pipe:1',
    ], capture_output=True, check=True, timeout=900).stdout
    images = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 448, 448, 3)
    audio = None
    if any(stream['codec_type'] == 'audio' for stream in info['streams']):
        raw_audio = subprocess.run([
            'ffmpeg', '-v', 'error', '-threads', '1', '-i', path, '-vn',
            '-map', '0:a:0', '-ac', '1', '-ar', '16000', '-f', 'f32le', 'pipe:1',
        ], capture_output=True, check=True, timeout=900).stdout
        audio = np.frombuffer(raw_audio, dtype='<f4').copy()
        if not len(audio):
            raise ValueError('Audio stream decoded empty')
    content = []
    for index, image in enumerate(images):
        content.append(Image.fromarray(image.copy()))
        if audio is not None:
            start = min(len(audio), int(index / fps * 16000))
            end = min(len(audio), int((index + 1) / fps * 16000)) if index + 1 < len(images) else len(audio)
            if end > start:
                content.append(audio[start:end])
    return content
