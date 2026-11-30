import re


def time_to_seconds(time_value):
    # Convert MM:SS or HH:MM:SS timestamps to seconds.
    if time_value is None:
        return None
    if isinstance(time_value, (int, float)):
        return float(time_value)

    parts = str(time_value).strip().split(':')
    try:
        if len(parts) == 2:
            return int(parts[0]) * 60 + float(parts[1])
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    except ValueError:
        return None

    return None


def parse_prediction(prediction):
    prediction = '' if prediction is None else str(prediction).strip()
    answer = None
    pred_start = None
    pred_end = None

    # Extract the first bracketed evidence interval.
    timestamp_match = re.search(
        r'\[\s*(\d{1,3}:\d{2}(?::\d{2})?)\s*-\s*'
        r'(\d{1,3}:\d{2}(?::\d{2})?)\s*\]',
        prediction,
    )
    if timestamp_match:
        pred_start = time_to_seconds(timestamp_match.group(1))
        pred_end = time_to_seconds(timestamp_match.group(2))
        # Put reversed evidence boundaries in chronological order.
        if pred_start is not None and pred_end is not None and pred_start > pred_end:
            pred_start, pred_end = pred_end, pred_start

    # Extract the option letter from common answer formats.
    answer_patterns = [
        r"\banswer(?:\s+is)?\s*[:：=]?\s*[\(\[\{]?\s*([A-D])\s*[\)\]\}]?",
        r"\bcorrect\s+choice(?:\s+is)?\s*[:：=]?\s*[\(\[\{]?\s*([A-D])\s*[\)\]\}]?",
        r"\bcorrect\s+answer(?:\s+is)?\s*[:：=]?\s*[\(\[\{]?\s*([A-D])\s*[\)\]\}]?",
        r"\bthe\s+answer(?:\s+is)?\s*[:：=]?\s*[\(\[\{]?\s*([A-D])\s*[\)\]\}]?",
        r"\bthe\s+choice(?:\s+is)?\s*[:：=]?\s*[\(\[\{]?\s*([A-D])\s*[\)\]\}]?",
        r"\bchoice\s*[:：=]?\s*[\(\[\{]?\s*([A-D])\s*[\)\]\}]?",
    ]
    for pattern in answer_patterns:
        match = re.search(pattern, prediction, re.IGNORECASE)
        if match:
            answer = match.group(1).upper()
            break

    # Also accept an option letter on its own line.
    if answer is None:
        for line in reversed(prediction.splitlines()):
            match = re.fullmatch(
                r'[\(\[]?\s*([A-D])\s*[\)\]]?[.!]?',
                line.strip(),
                flags=re.IGNORECASE,
            )
            if match:
                answer = match.group(1).upper()
                break

    return answer, pred_start, pred_end
