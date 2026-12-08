import json


def assess_quality(video_meta, qa_item, tokenizer):

    context_meta = {
        "duration": video_meta.get("duration"),
        "segment_num": video_meta.get("segment_num"),
        "category": video_meta.get("category"),
        "audio_captions": video_meta.get("audio_captions"),
        "video_captions": video_meta.get("video_captions"),
        "seg_time": video_meta.get("seg_time")
    }

    system_instruction = "You are a expert Audio-Visual QA Judge. Your goal is to evaluate the integrity of Video-QA pairs. You are 'video-blind' and MUST rely exclusively on the provided captions. You must detect hallucinations, and logical leaps. Your tone is objective, analytical, and strict."

    user_message = f"""
        ### TASK
        Analyze the provided Video Data and evaluate the quality of the Target QA pair. You must act as a judge, determining if the question is valid, logically sound, and grounded in the specific segments provided.

        ### EVALUATION CRITERIA (The "Three Pillars")
        1. Modality Integrity: If labeled "Audio", does the info exist ONLY in speech/sound? If "Visual", ONLY in the image? If "Audio-Visual", does it require a synthesis of both? Deduct points if the modality is mislabeled.
        2. Logic-Type Alignment: Does a "Causal" question actually ask "Why"? Does a "Temporal" question actually ask about "Sequence"? Verify that the Question Type isn't just a placeholder.
        3. Factuality & Hallucination: Is the "Answer" 100% supported by the text in the "Explanation" against the "Captions"? If the captions say "a person speaks," but the QA says "a man named John speaks" (without prior context), flag this as a hallucination.

        ### SCORING SYSTEM (1-3)
        - 3 (Exceptional): Perfect modality and logic-type alignment; requires deep synthesis of captions.
        - 2 (Poor): Answerable, but contains a minor "logic leak" or the modality is debatable.
        - 1 (Nonsense): Factually incorrect based on captions; hallucinates details not in text; question is unrelated to the provided data.

        ### VIDEO DATA
        {json.dumps(context_meta, indent=2)}

        ### TARGET QA PAIR
        {json.dumps(qa_item, indent=2)}

        ### RESPONSE REQUIREMENT
        You must reason through each pillar internally. However, your final output MUST be a single JSON object for the evaluated QA pair. 

        REQUIRED JSON FORMAT:
        {{
            "R1_score": <int>,
            "R1_explanation": "Provide a breakdown of the score, mention specific pillars where the QA failed. Example: 'The deductions for modality and logic type are inaccurate; the answer is unsupported.'"
        }}
        """

    messages = [
        {"role": "system", "content": system_instruction},
        {"role": "user", "content": user_message}
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def repair_annotations(video_meta, qa_item, tokenizer):

    context_meta = {
        "duration": video_meta.get("duration"),
        "segment_num": video_meta.get("segment_num"),
        "category": video_meta.get("category"),
        "audio_captions": video_meta.get("audio_captions"),
        "video_captions": video_meta.get("video_captions"),
        "seg_time": video_meta.get("seg_time")
    }

    qa_item = {key: value for key, value in qa_item.items() if key != "Explanation"}

    system_instruction = f"""
        You are an expert Audio-Visual QA Editor. Your goal is to maximize the utility of the dataset by REPAIRING rather than REMOVING. You are 'video-blind' and rely solely on captions. Your primary mission is "Generalization": if a QA pair is too specific (e.g., naming a brand or specific animal) compared to the caption, you MUST rewrite the QA to use the broader terms found in the caption. Only assign a score of 0 if the QA describes an event that is factually contradicted or entirely absent from the provided timestamps.
        CRITICAL: 
        1. Only the CORRECT ANSWER must be grounded in the captions. 
        2. DISTRACTORS (wrong choices) should be plausible based on the video theme. 
        3. If an event spans multiple timestamps, use the broader context of the provided Video Data to validate it.
        """
    user_message = f"""
        ### TASK
        Analyze the provided Video Data and the Target QA pair. 

        ### REPAIR & RETENTION RULE
        1. **TEMPORAL ANCHORING**: Locate the timestamps in the QA. Only use captions within or immediately surrounding that range.
        2. **METADATA REPAIR**: Correct "Modality" and "Type" based on the evidence.
        3. **GENERALIZATION**: If the QA uses specific nouns (e.g., "Tesla") not in the captions (e.g., "car"), **REWRITE** the Question/Choices/Answer to match the caption's generality.
        4. **MCQ INTEGRITY**:
            - **Plausibility**: If distractors are not plausible, revise them. You may make up new choices that are logically consistent with the video's theme but factually incorrect based on the specific timestamp.
            - **Uniqueness**: Ensure only one choice is correct. Ensure choices are similar in length and tone so the answer isn't obvious by formatting alone.
            - **No Giveaways**: Remove "Logic Leaks" where the question or choices contain clues that make the answer guessable without looking at the video/captions.
            
        7. **FINAL JUDGMENT**: 
            - **Score 1 (Keep/Repair)**: The core event is supported by captions, even if names/labels need generalizing.
            - **Score 0 (Remove)**: The QA describes something that is logically impossible or completely missing from the caption evidence.

        ### REPAIR GUIDELINES
        - **MODALITY-CORRECTION**: [Audio, Visual, Audio-Visual].
        - **TYPE-CORRECTION**: [Temporal-Order, Causal-Reasoning, Relational-Reasoning, Context-Understanding, Event-Recognition].
        - **GENERALIZATION GUIDELINES**:
            - **Example**:
                - QA: "Why is the **white Ford** speeding?" -> Caption: "The **car** accelerates." 
                - REPAIR: Change "white Ford" to "car" in the Question and Answer. Keep Score 1.
            - **Cascading Generalization**: If you change a noun in the question, you MUST change it in the choices and answer to maintain internal logic. If two choices become identical after generalization, rewrite one distractor to be different.

        ### Video Data
        {json.dumps(context_meta, indent=2)}

        ### TARGET QA PAIR
        {json.dumps(qa_item, indent=2)}

        ### RESPONSE REQUIREMENT
        Reason through the evidence. Your final output MUST be a single JSON object.

        REQUIRED JSON FORMAT:
        {{
            "repaired_modality": "<revised-modality>",
            "repaired_type": "<revised-type>",
            "repaired_question": "<revised-question>",  
            "repaired_choice": ["A. ...", "B. ...", "C. ...", "D. ..."], 
            "repaired_answer": "<correct-choice-letter>",
            "score": <int 0 or 1>,
            "reasoning": "<Explanation of repairs or reason for removal.>"
        }}
        """

    messages = [
        {"role": "system", "content": system_instruction},
        {"role": "user", "content": user_message}
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def audit_timestamps(video_meta, qa_item, tokenizer):

    context_meta = {
        "duration": video_meta.get("duration"),
        "segment_num": video_meta.get("segment_num"),
        "category": video_meta.get("category"),
        "audio_captions": video_meta.get("audio_captions"),
        "video_captions": video_meta.get("video_captions"),
        "seg_time": video_meta.get("seg_time")
    }

    system_instruction = f"""
        You are a Temporal Alignment Expert for Video Datasets. Your goal is to audit and correct the timestamps of Question-Answer pairs to ensure they are perfectly grounded in the provided metadata. 

        ### CORE OPERATING PRINCIPLES:
        1. VIDEO-BLIND AUDIT: You must rely exclusively on the provided `seg_time`, `audio_captions`, and `video_captions`.
        2. EVIDENCE BOUNDARY: The timestamp must start at the beginning of the first segment where the question's premise is mentioned and end at the conclusion of the segment where the answer is fully resolved.
        3. MULTI-SEGMENT SPANNING: If a question refers to an event in Segment A and an event in Segment B, the timestamp MUST span from the start of Segment A to the end of Segment B.
        4. PADDING FOR CONTEXT: Ensure the timestamp isn't so "tight" that the speaker is cut off mid-sentence. Always use the full boundaries of the relevant segments from the `seg_time` array.
        """
    user_message = f"""
        ### TASK
        Audit the "Timestamp" of the provided TARGET QA PAIR. Many timestamps are currently inaccurate, too short, or misaligned. Use the provided VIDEO DATA to find the TRUE temporal boundaries required to answer the question.

        ### AUDIT STRATEGY (Revision Steps for <think> block):
        1. **Locate Question Evidence:** Find the segment(s) where the entities or actions mentioned in the *Question* first appear.
        2. **Locate Answer Evidence:** Find the segment(s) where the specific information for the *Correct Choice* is stated or shown.
        3. **Define Boundaries:** - The NEW Start Time must be the `seg_time[0]` of the EARLIEST relevant segment.
            - The NEW End Time must be the `seg_time[1]` of the LATEST relevant segment.
        4. **Verification:** If the question is "Temporal-Order" (e.g., "What happens first?"), the timestamp MUST encompass both events being compared.

        ### VIDEO DATA (Metadata Source)
        {json.dumps(context_meta, indent=2)}

        ### TARGET QA PAIR (To be Audited)
        {json.dumps(qa_item, indent=2)}

        ### OUTPUT REQUIREMENT
        Return the revised Timestamp (using the exact HH:MM:SS.ms format from the data).

        REQUIRED JSON FORMAT:
        {{
            "revised_timestamp": "HH:MM:SS.ms - HH:MM:SS.ms",
            "reasoning": "Identify the specific segments (e.g., Segments 4-7) and why they were chosen/expanded."
        }}
        """

    messages = [
        {"role": "system", "content": system_instruction},
        {"role": "user", "content": user_message}
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def improve_distractors(video_meta, qa_item, tokenizer):

    new_ts = qa_item.get("new_timestamp", "")
    original_ts = qa_item.get("Timestamp", "")
    if not new_ts or str(new_ts).strip() == "":
        qa_item["Timestamp"] = original_ts
    else:
        qa_item["Timestamp"] = new_ts

    qa_item.pop("reasoning", None)
    qa_item.pop("new_timestamp", None)

    context_meta = {
        "id": video_meta.get("id"),
        "duration": video_meta.get("duration"),
        # "segment_num": video_meta.get("segment_num"),
        "seg_time": video_meta.get("seg_time"),
        "category": video_meta.get("category"),
        "audio_captions": video_meta.get("audio_captions"),
        "video_captions": video_meta.get("video_captions"),
    }

    system_instruction = "You are an expert Adversarial QA Engineer. Your goal is to ground every question in the provided metadata while maximizing linguistic ambiguity. You must mathematically map the TARGET QA Timestamp to the range of indices in 'seg_times'. **CRITICAL**: Do not use words like 'segment', 'timestamp', 'video', 'audio', or 'clip' in the Question or Choices. Frame the question as if you are asking a friend about a real-life event you both just witnessed."
    user_message = f"""
        ### TASK
        Rewrite the TARGET QA pair to be "human-natural" yet analytically difficult. You must eliminate hallucinations: distractors MUST exist in the JSON but at a different time. You are 'video-blind' and rely strictly on the provided metadata.

        ### DATA ANCHORING (MULTI-SEGMENT)
        1. **Locate Ground Truth**: Find ALL indices in 'seg_times' that overlap with the TARGET QA 'Timestamp'.
        2. **Context Synthesis**: Use 'audio_captions' and 'video_captions' from the target range for the Answer.
        3. **Lure Source**: Use ONLY indices completely outside the target window for Lures.

        ### ADVERSARIAL STRATEGIES
        1. **Natural Phrasing**: Ask the question as a human would (e.g., "What prompted the change in plans?" instead of "Based on the audio in segment 5, why is there a hiatus?").
        2. **Keyword Sanitization**: Replace nouns like "marching band," "headphones," or "PlayStation" with categorical descriptions (e.g., "the musical group," "the hardware," "the gaming platform").
        3. **Temporal Lure Construction**: Distractors MUST be "true facts" from the wrong time. If the answer is about a parade (end of video), a lure should be about unboxing equipment (start of video).
        4. **No Meta-Talk**: NEVER mention "segments," "timestamps," "captions," or "the video" in the Question or Choices.

        ### CONSTRAINTS
        - **Randomize Answer**: Place the correct answer randomly (A, B, C, or D).
        - **Homogenize**: Choices must be nearly identical in length and grammar.
        - **Strict Grounding**: Do not invent details (like "Florida" or "Tacos") if they are not in the JSON.

        ### VIDEO DATA
        {json.dumps(context_meta, indent=2)}

        ### TARGET QA PAIR
        {json.dumps(qa_item, indent=2)}

        ### OUTPUT FORMAT
        Return a single JSON object inside a list:
        [
            {{
                "Question": "<revised-question>", 
                "Choice": ["A. ...", "B. ...", "C. ...", "D. ..."], 
                "Answer": "<correct-choice-letter>", 
                "Logic": "<explicitly explain why this revision is harder for the model>"
            }}
        ]
        """

    messages = [
        {"role": "system", "content": system_instruction},
        {"role": "user", "content": user_message}
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
