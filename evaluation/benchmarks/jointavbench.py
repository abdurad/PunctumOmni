from .qa import ROOT, METRIC_NAMES, read_annotations, sample_row, evaluate, require_default_prompt

DEFAULT_ANNOTATIONS = ROOT / 'jointavbench' / 'jointavbench_fixed.json'
DEPRECATED = ('TKGeXyYiLBo_task1_0', 'z9ncrJM4gd4_task1_0', 'STU9x7OxUy4_task2_4', 'T21p-RHFT3U_task2_1', 'STU9x7OxUy4_task4_4', 'TKGeXyYiLBo_task4_2', 'StCB7h6PjFw_task5_1', 'T21p-RHFT3U_task5_0', 'Rfos56t9HB4_task9_2')


def build_prompt(question, choices, prompt_style='detailed'):
    require_default_prompt(prompt_style)
    return "Watch the video carefully and answer the question with correct option letter (e.g., 'A').\nQuestion: " + question


def load_annotations(path, video_dir=None):
    return [sample_row(row, row['qid'], row['prompt'], row['options'], row['correct_prefix'],
                       video_dir, row['qid'] + '.mp4')
            for row in read_annotations(path) if row['qid'] not in DEPRECATED]
