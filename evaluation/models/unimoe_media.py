import json
import math
from fractions import Fraction
import subprocess


def probe_video(path, count_frames=False):
    command = [
        'ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'stream=width,height,avg_frame_rate,r_frame_rate,nb_frames', '-of', 'json', str(path),
    ]
    info = json.loads(subprocess.run(command, capture_output=True, text=True, check=True, timeout=60).stdout)['streams'][0]
    count = int(info['nb_frames']) if str(info.get('nb_frames', '')).isdigit() else 0
    if count_frames or count <= 0:
        command = ['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_frames',
                   '-show_entries', 'stream=nb_read_frames', '-of', 'json', str(path)]
        count = int(json.loads(subprocess.run(command, capture_output=True, text=True, check=True, timeout=900).stdout)['streams'][0]['nb_read_frames'])
    fps = Fraction(info['avg_frame_rate'])
    if count < 2 or fps <= 0:
        raise ValueError('Video has insufficient frames or invalid FPS')
    constant_fps = Fraction(info.get('r_frame_rate', '0/1')) == fps
    return count, float(fps), int(info['width']), int(info['height']), constant_fps


def selected_frames(path, indices, width, height, fps, cfr):
    import av, numpy as np, torch
    unique = sorted(set(indices))
    position = {value: i for i, value in enumerate(unique)}
    amount = len(unique) * width * height * 3
    if amount > 4 * 1024 ** 3:
        raise ValueError('Selected RGB frames exceed bounded decoder budget')
    video = torch.empty((len(unique), height, width, 3), dtype=torch.uint8)

    def store(frame, index):
        image = frame.to_ndarray(format='rgb24')
        if image.shape != (height, width, 3):
            raise ValueError('Decoded geometry differs from source metadata')
        video[position[index]].copy_(torch.from_numpy(image))
    method = 'sequential_selected_only'
    if cfr:
        try:
            with av.open(path) as container:
                stream = container.streams.video[0]
                stream.thread_type = 'SLICE'
                stream.codec_context.thread_count = 1
                first = next(container.decode(stream))
                first_pts = first.pts
                if first_pts is None:
                    raise ValueError('Missing initial PTS')
                for target in unique:
                    if target == 0:
                        store(first, target)
                        continue
                    seek_pts = first_pts + math.floor(Fraction(target, 1) / Fraction(str(fps)) / stream.time_base)
                    container.seek(seek_pts, stream=stream, backward=True, any_frame=False)
                    found = False
                    for frame in container.decode(stream):
                        if frame.pts is None:
                            raise ValueError('Missing frame PTS')
                        value = float((frame.pts - first_pts) * stream.time_base) * fps
                        index = round(value)
                        if abs(value - index) > 0.01:
                            raise ValueError('Not constant frame timing')
                        if index < target:
                            continue
                        if index > target:
                            raise ValueError('Seek skipped requested frame')
                        store(frame, target)
                        found = True
                        break
                    if not found:
                        raise ValueError('Requested frame absent after seek')
            method = 'cfr_exact_index_seek'
        except Exception:
            cfr = False
    if not cfr:
        found = set()
        with av.open(path) as container:
            stream = container.streams.video[0]
            stream.thread_type = 'SLICE'
            stream.codec_context.thread_count = 1
            for index, frame in enumerate(container.decode(stream)):
                if index in position:
                    store(frame, index)
                    found.add(index)
                if index >= unique[-1]:
                    break
        if len(found) != len(unique):
            raise ValueError('Source ended before all requested frame indices')
    order = torch.tensor([position[i] for i in indices], dtype=torch.long)
    return (video.index_select(0, order).permute(0, 3, 1, 2), method)
