DETAILED_PROMPT = """
            You must answer the multiple-choice question using the video and audio.

            QUESTION:
            {question}

            Choices:
            {choices}

            STRICT OUTPUT RULES:
            - Your response MUST contain exactly 2 lines.
            - Line 1 MUST be exactly in this format:
            Evidence: [MM:SS - MM:SS]
            - Line 2 MUST be exactly in this format:
            Answer: X
            - X MUST be exactly one uppercase letter: A, B, C, or D.
            - Use square brackets [ ] around the timestamps.
            - Use the exact separator " - " between the timestamps.
            - Do NOT use parentheses ( ).
            - Do NOT use quotation marks.
            - Do NOT write anything before "Evidence:".
            - Do NOT write anything after the answer letter.
            - Do NOT provide explanations.
            - Do NOT provide multiple evidence timestamps.
            - Do NOT provide multiple answers.
            - Do NOT add markdown, bullets, or extra whitespace.

            Your entire response MUST match this exact pattern:

            Evidence: [MM:SS - MM:SS]
            Answer: X

            For example, if the evidence is from 00:00 to 01:49 and the correct answer is A, your response MUST be:

            Evidence: [00:00 - 01:49]
            Answer: A

            Now answer the question.
            """


SIMPLE_PROMPT = """
            Your task is to answer the following multiple-choice question using both the video and audio.
            Question:
            {question}
            Choices:
            {choices}
            First, state the evidence timestamp in [MM:SS - MM:SS] format, then provide the correct choice letter (A, B, C, or D).
            """

def build_prompt(question, choices, prompt_style='detailed'):
    templates = {'detailed': DETAILED_PROMPT, 'simple': SIMPLE_PROMPT}
    if prompt_style not in templates:
        raise ValueError('Choose detailed or simple for prompt_style')

    return templates[prompt_style].format(
        question=question,
        choices='\n'.join(choices),
    )
