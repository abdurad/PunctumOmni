from .qa import ROOT, METRIC_NAMES, read_annotations, sample_row, build_prompt, evaluate

DEFAULT_ANNOTATIONS = ROOT / 'worldsense' / 'worldsense_flat.json'


def load_annotations(path, video_dir=None):
    return [sample_row(row, '{}_{}'.format(row['video'], row['index']), row['question'],
                       row['candidates'], row['answer'], video_dir, row['video'] + '.mp4')
            for row in read_annotations(path)]
