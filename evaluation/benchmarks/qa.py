import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2] / 'data'
METRIC_NAMES = ('accuracy',)

PROMPT = """
Your task is to accurately answer multiple-choice questions based on the given video and audio together.
Select the single most accurate answer from the given choices.
Question: {question}
Choices: {choices}
Your answer should be a capital letter representing your choice: A, B, C, or D. Don't generate any other text.
"""


def read_annotations(path):
    with Path(path).open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()] if Path(path).suffix == '.jsonl' else json.load(stream)


def build_prompt(question, choices, prompt_style='detailed'):
    require_default_prompt(prompt_style)
    return PROMPT.format(question=question, choices=choices)


def require_default_prompt(prompt_style):
    if prompt_style != 'detailed':
        raise ValueError('This benchmark uses its experiment evaluation prompt')


def sample_row(row, question_id, question, choices, answer, video_dir=None, video=None):
    sample = dict(row, question_id=str(question_id), Question=question, Choice=choices, Answer=answer)
    if video_dir is not None:
        sample['video_path'] = str(Path(video_dir) / video)
    return sample


def parse_answer(model_answer, num_options):
    possible_answers = [chr(65 + i) for i in range(num_options)]
    if model_answer is None:
        return None
    cleaned_text = ' '.join(str(model_answer).split())
    if not cleaned_text:
        return None
    text_upper = cleaned_text.upper()
    found_answers = []
    if len(cleaned_text.split()) == 1:
        token = cleaned_text.strip().upper()
        if token in possible_answers:
            return token
        if len(token) == 2 and token[0] in possible_answers:
            if token[1] in '.)]:,':
                return token[0]
    for prefix in possible_answers:
        pattern = f'^{re.escape(prefix)}[.)\\]:,]?(?:\\s|$)'
        if re.search(pattern, text_upper):
            found_answers.append(prefix)
    regex_range = f'A-{possible_answers[-1]}'
    patterns = [
        f"""\\banswer(?:\\s+is)?\\s*[:=-]?\\s*[\\(\\[\\{{\\"']?\\s*([{regex_range}])""",
        f"""\\bcorrect\\s+answer(?:\\s+is)?\\s*[:=-]?\\s*[\\(\\[\\{{\\"']?\\s*([{regex_range}])""",
        f"""\\bcorrect\\s+choice(?:\\s+is)?\\s*[:=-]?\\s*[\\(\\[\\{{\\"']?\\s*([{regex_range}])""",
        f"""\\bchoice\\s*[:=-]\\s*[\\(\\[\\{{\\"']?\\s*([{regex_range}])""",
        f'\\boption\\s*[:=-]?\\s*([{regex_range}])\\b',
        f'\\bselect(?:ed)?\\s*[:=-]?\\s*([{regex_range}])\\b',
        f'\\bchoose\\s*[:=-]?\\s*([{regex_range}])\\b',
        f'\\b([{regex_range}])\\s+is\\s+(?:the\\s+)?(?:correct|right|answer)\\b',
        f'\\b([{regex_range}])\\s+is\\s+the\\s+answer\\b',
        f"\\bit['’]s\\s+([{regex_range}])\\b",
        f"\\bI['’]d\\s+go\\s+with\\s+([{regex_range}])\\b",
        f"""[\\(\\[\\{{\\"']\\s*([{regex_range}])\\s*[\\)\\]\\}}\\"']\\s*(?:is|as)\\s+(?:the\\s+)?(?:answer|correct)""",
        f'\\bis\\s+([{regex_range}])(?:[.)]|$|\\s)',
        f'\\bfinal\\s+answer(?:\\s+is)?\\s*[:=-]?\\s*([{regex_range}])',
    ]
    for pattern in patterns:
        matches = re.finditer(pattern, text_upper, flags=re.IGNORECASE)
        for match in matches:
            extracted = match.group(1).upper()
            if extracted in possible_answers:
                found_answers.append(extracted)
    if not found_answers:
        stripped = text_upper.rstrip()
        if stripped:
            last_char = stripped[-1]
            if last_char in possible_answers:
                found_answers.append(last_char)
            elif len(stripped) >= 2 and stripped[-1] == '.' and (stripped[-2] in possible_answers):
                found_answers.append(stripped[-2])
            elif len(stripped) >= 2 and stripped[-1] == ')' and (stripped[-2] in possible_answers):
                found_answers.append(stripped[-2])
    if not found_answers:
        for prefix in possible_answers:
            if re.search(f'\\b{re.escape(prefix)}[.)](?:\\s|$)', text_upper):
                found_answers.append(prefix)
    if found_answers:
        return found_answers[0]
    return None


def parse_legacy_answer(response):
    text = " ".join(str(response or "").split())
    patterns = (
        r"\bAnswer\s*:\s*([A-D])\b",
        r"\bAnswer\s+is\s*[:=-]?\s*([A-D])\b",
        r"\bThe\s+correct\s+answer\s+is\s*([A-D])\b",
        r"\bThe\s+best\s+answer\s+is\s*([A-D])\b",
        r"\bThe\s+answer\s+is\s*([A-D])\b",
        r"\bThe\s+correct\s+option\s+is\s*([A-D])\b",
        r"\bThe\s+best\s+option\s+is\s*([A-D])\b",
        r"\bBest\s+answer\s*:\s*([A-D])\b",
        r"\bBest\s+option\s*:\s*([A-D])\b",
        r"\boption\s+([A-D])\b",
        r"\bchoice\s+([A-D])\b",
    )
    for pattern in patterns:
        match = re.search(pattern, text, re.I)
        if match:
            return match.group(1).upper()
    match = re.match(r"^\s*([A-D])(?:\.|\)|\]|:|,|\s|$)", text, re.I)
    return match.group(1).upper() if match else None


def evaluate(records, legacy=False):
    scored = []
    for row in records:
        answer = parse_legacy_answer(row['model_answer']) if legacy else parse_answer(row['model_answer'], len(row['Choice']))
        reference = str(row['Answer']).strip().upper()
        if not legacy:
            match = re.search(r'\b([A-H])\b', reference)
            if match:
                reference = match.group(1)
        scored.append(dict(row, pred_answer=answer, is_correct=answer is not None and answer == reference))
    correct = sum(row['is_correct'] for row in scored)
    return {'total': len(scored), 'correct': correct, 'accuracy': correct / len(scored)}, scored
