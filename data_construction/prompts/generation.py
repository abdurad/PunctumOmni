import json


def generate(video_data, tokenizer):
    system_instruction = "You are a reasoning agent. Generate structured JSON QA as output. Do not include introductory text or markdown formatting."
    
    user_message = f"""
        ### Task:
        Given a detailed description that summarizes the visual and audio (sound event sequence and speech) content of a video, provided as a JSON object with segmented timestamps, generate 5 question-answer pairs (one for each Question Type). Choose the appropriate segment for each question based on the question type definition and the provided descriptions to help humans better understand the video. You do not have access to the video. You MUST rely solely on the provided JSON data.
        
        #### Guidelines For Question-Answer Pairs Generation:
        - Modality Coverage: Across the generated questions, you MUST include at least one audio question, one visual question, and one audio-visual question. The remaining questions should be distributed to maintain modality balance and avoid concentration in a single modality. Each question MUST clearly specify its modality (audio, visual, or audio-visual).
        - Modality Enforcement: Audio QAs MUST be answerable using only audio information (human speech, environmental sounds, or object sounds) and MUST not be answerable from visual information alone. Visual QAs MUST be answerable using only visual information and MUST not be answerable from audio alone. Audio-visual QAs MUST require joint reasoning over both audio and visual information. The correct answer MUST not be inferable from only one modality in isolation.
        - Choice Balancing: When generating answer choices, ensure all choices are approximately equal in length, grammatical structure, and level of detail to avoid unintended data bias or stylistic cues. Randomize the position of the correct answer across A, B, C, and D, the correct answer MUST not consistently appear in the same option letter.
        - Difficulty: Increase the reasoning difficulty by designing distractor options that are plausible and contextually relevant. The correct answer should require careful attention to subtle visual details, acoustic cues, or cross-modal alignment.
        - Certainty: Each question MUST have exactly one clearly correct answer. The remaining options should appear plausible and may refer to other events or elements from the video, but they MUST not be correct or partially correct.
        - Information Control: Do not reveal excessive details in the question itself. Avoid including hints that allow the question to be answered without consulting the video content. All necessary evidence MUST come from the specified segment.
        - Temporal Coverage: You MUST ensure that the generated questions cover the entire video timeline. Do not concentrate questions in a single segment. Distribute the questions such that each comes from a different chronological part of the video (e.g., if there are 5 segments, generate one question per segment).
        - Timestamp Field: Strictly cite the specific segment timestamp (e.g., 0:01:25 - 0:02:10) where the visual and audio evidence occurs.
        - Evidence-Based Explanations: Provide a clear explanation for each correct answer, explicitly grounding the reasoning in the audio and/or visual evidence from the specified timestamp. Also clarify why the other options are incorrect to reduce hallucination risk.
        - Linguistic Neutrality: Start each question directly with the core query. Do not use lead-ins phrases such as “In this video,” “At the beginning,” or similar references to the segment or video. Avoid subjective or observer-based expressions like “we see,” “I see,” “he/she seems,” or “it appears” in both questions and choices. Use objective, evidence-based wording only.
        
        ### Question Types:
        You should generate the following types of questions:
        - Temporal-Order: Formulate questions to determine the chronological sequence of visual and audio events in the video.
        - Causal-Reasoning: Formulate questions to explain or infer the cause-effect relationship underlying an event (linking audio triggers to visual effects or vice-versa).
        - Relational-Reasoning: Formulate questions to infer functional or semantic relationships between entities.
        - Context-Understanding: Formulate questions to determine the environment or situational background that frames an event.
        - Event-Recognition: Formulate questions to identify or classify an action or event occurring in the video.
        
        ### Output Format:
        Return ONLY a JSON array. No prose, no code fences, no introductory explanations. The questions should be in the form of multiple choice. The choices should look like: ["A. Choice 1", "B. Choice 2", "C. Choice 3", "D. Choice 4"]
        The answer should be a single capital letter A, B, C, or D.
        Your output should be formed in a JSON file.
        
        Your response MUST be a single JSON array of objects following this structure:
        [{{"Type": <type-1>, "Modality": <modality-1>, "Question": <question-1>, "Choice": <choice-1>, "Answer": <answer-1>, "Timestamp": <timestamp-1>, "Explanation": <explanation-1>}},
        {{"Type": <type-2>, "Modality": <modality-2>,"Question": <question-2>, "Choice": <choice-2>, "Answer": <answer-2>, "Timestamp": <timestamp-1>, "Explanation": <explanation-2>}},
        ...]
        
        ### Input Data:
        {json.dumps(video_data, indent=2)}
        """

    messages = [
        {"role": "system", "content": system_instruction},
        {"role": "user", "content": user_message}
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
