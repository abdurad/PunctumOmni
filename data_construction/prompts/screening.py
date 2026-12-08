import json


def screen(qa_item, tokenizer):

    question = qa_item.get("Question")
    choices = qa_item.get("Choice")

    system_instruction = (
        "You are a Logic and Trivia Expert. You are participating in a 'Blind QA Challenge' "
        "where you must identify the correct answer to a video-based question WITHOUT seeing the video. "
        "Use your internal world knowledge, common sense, and linguistic patterns to deduce which "
        "option is the most technically accurate or plausible."
    )

    user_message = f"""
        ### TASK
        Identify the correct answer using ONLY the question and options provided. Exploit any technical details, logical consistency, or specific terminology that makes one choice more likely than the others.

        ### DATA
        Question: {question}
        Choices: {chr(10).join(choices)}

        ### RESPONSE PROTOCOL
        1. Analyze the plausibility of each choice based on general knowledge.
        2. Output ONLY the capital letter (A, B, C, or D) of the most likely answer.
        3. Provide NO explanation.
        """

    messages = [
        {"role": "system", "content": system_instruction},
        {"role": "user", "content": user_message}
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
