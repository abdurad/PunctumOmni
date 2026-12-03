window.PUNCTUM_DATA = {
  "examples": [
    {
      "key": "audio",
      "modality": "Audio",
      "type": "Temporal-Order",
      "split": "PunctumOmni-Bench",
      "question": "At which point should the steeping process timing begin?",
      "choices": [
        "A. Once transferring to the serving vessel.",
        "B. Right when the lid snaps shut.",
        "C. Following the full press of the filter.",
        "D. Prior to the first quick mix."
      ],
      "answer": "B",
      "timestamp": "0:02:45.066 - 0:03:21.633",
      "duration": 260.0,
      "poster": "assets/images/audio-1.png",
      "video": "assets/videos/examples/audio-evidence.mp4",
      "clipStart": 165.066,
      "clipEnd": 201.633
    },
    {
      "key": "visual",
      "modality": "Visual",
      "type": "Event-Recognition",
      "split": "PunctumOmni-Bench",
      "question": "What technique was shown during the preparation process?",
      "choices": [
        "A. Arranging toppings on a flatbread base.",
        "B. Applying a glaze to enhance browning.",
        "C. Combining legumes with a main dish.",
        "D. Sealing the edges of a dough pocket."
      ],
      "answer": "D",
      "timestamp": "0:02:09.963 - 0:02:27.522",
      "duration": 202.0,
      "poster": "assets/images/visual-1.png",
      "video": "assets/videos/examples/visual-evidence.mp4",
      "clipStart": 129.963,
      "clipEnd": 147.522
    },
    {
      "key": "audiovisual",
      "modality": "Audio-Visual",
      "type": "Relational-Reasoning",
      "split": "PunctumOmni Training",
      "question": "Why were the flat stones positioned around the perimeter during setup?",
      "choices": [
        "A. To protect the surface during compression.",
        "B. To keep the base layer contained.",
        "C. To separate different types of ground cover.",
        "D. To anchor the top layer securely."
      ],
      "answer": "B",
      "timestamp": "0:00:16.708 - 0:00:34.958",
      "duration": 216.0,
      "poster": "assets/images/audiovisual-1.png",
      "video": "assets/videos/examples/audiovisual-evidence.mp4",
      "clipStart": 16.708,
      "clipEnd": 34.958
    },
    {
      "key": "review-question",
      "modality": "Audio",
      "type": "Temporal-Order",
      "split": "PunctumOmni-Bench",
      "question": "Which event occurs first?",
      "choices": [
        "A. Both events occur simultaneously.",
        "B. Mafu's involvement occurs before Cipriani's try.",
        "C. The try occurs before Mafu's involvement.",
        "D. The try by Sale occurs after Mafu's involvement."
      ],
      "answer": "C",
      "timestamp": "0:00:08.920 - 0:00:27.880",
      "duration": 158.0,
      "video": "assets/videos/examples/review-question-evidence.mp4",
      "poster": "assets/images/examples/review-question.jpg",
      "clipStart": 8.92,
      "clipEnd": 27.88,
      "review": {
        "field": "Question",
        "label": "Question wording",
        "before": {
          "Question": "Which event occurs first based on the audio captions?",
          "Choice": [
            "A. The try by Sale occurs after Mafu's involvement.",
            "B. Mafu's involvement occurs before Cipriani's try.",
            "C. Both events occur simultaneously.",
            "D. The try occurs before Mafu's involvement."
          ],
          "Answer": "D",
          "Timestamp": "0:00:08.920 - 0:00:27.880",
          "Modality": "Audio"
        },
        "after": {
          "Question": "Which event occurs first?",
          "Choice": [
            "A. The try by Sale occurs after Mafu's involvement.",
            "B. Mafu's involvement occurs before Cipriani's try.",
            "C. Both events occur simultaneously.",
            "D. The try occurs before Mafu's involvement."
          ],
          "Answer": "D",
          "Timestamp": "0:00:08.920 - 0:00:27.880",
          "Modality": "Audio"
        },
        "alsoChanged": []
      }
    },
    {
      "key": "review-options",
      "modality": "Audio-Visual",
      "type": "Event-Recognition",
      "split": "PunctumOmni-Bench",
      "question": "What gets mixed in after the crunching noise when they talk about using the outer layer of citrus?",
      "choices": [
        "A. Citrus powder.",
        "B. Vegetable stock.",
        "C. Herb garnish.",
        "D. Citrus peel shavings."
      ],
      "answer": "D",
      "timestamp": "0:02:07.427 - 0:03:09.856",
      "duration": 342.0,
      "video": "assets/videos/examples/review-options-evidence.mp4",
      "poster": "assets/images/examples/review-options.jpg",
      "clipStart": 127.42699999999999,
      "clipEnd": 189.856,
      "review": {
        "field": "Choice",
        "label": "Answer options",
        "before": {
          "Question": "What gets mixed in after the crunching noise when they talk about using the outer layer of citrus?",
          "Choice": [
            "A. Citrus peel shavings.",
            "B. Garlic powder.",
            "C. Vegetable stock.",
            "D. Herb garnish."
          ],
          "Answer": "A",
          "Timestamp": "0:02:07.427 - 0:03:09.856",
          "Modality": "Audio-Visual"
        },
        "after": {
          "Question": "What gets mixed in after the crunching noise when they talk about using the outer layer of citrus?",
          "Choice": [
            "A. Citrus peel shavings.",
            "B. Citrus powder.",
            "C. Vegetable stock.",
            "D. Herb garnish."
          ],
          "Answer": "A",
          "Timestamp": "0:02:07.427 - 0:03:09.856",
          "Modality": "Audio-Visual"
        },
        "alsoChanged": []
      }
    },
    {
      "key": "review-answer",
      "modality": "Visual",
      "type": "Event-Recognition",
      "split": "PunctumOmni-Bench",
      "question": "What did we observe the child engaged in during the coverage?",
      "choices": [
        "A. Maintaining a vehicle's exterior.",
        "B. Selling items at a street.",
        "C. Handling packages while gesturing.",
        "D. Transporting bundled materials."
      ],
      "answer": "B",
      "timestamp": "0:00:53.800 - 0:01:02.320",
      "duration": 162.0,
      "video": "assets/videos/examples/review-answer-evidence.mp4",
      "poster": "assets/images/examples/review-answer.jpg",
      "clipStart": 53.8,
      "clipEnd": 62.32,
      "review": {
        "field": "Answer",
        "label": "Correct answer",
        "before": {
          "Question": "What did we observe the child engaged in during the coverage?",
          "Choice": [
            "A. Selling items at a street cart.",
            "B. Maintaining a vehicle's exterior.",
            "C. Transporting bundled materials.",
            "D. Handling packages while gesturing."
          ],
          "Answer": "B",
          "Timestamp": "0:00:53.800 - 0:01:02.320",
          "Modality": "Visual"
        },
        "after": {
          "Question": "What did we observe the child engaged in during the coverage?",
          "Choice": [
            "A. Selling items at a street.",
            "B. Maintaining a vehicle's exterior.",
            "C. Transporting bundled materials.",
            "D. Handling packages while gesturing."
          ],
          "Answer": "A",
          "Timestamp": "0:00:53.800 - 0:01:02.320",
          "Modality": "Visual"
        },
        "alsoChanged": [
          "Answer options"
        ]
      }
    },
    {
      "key": "review-evidence",
      "modality": "Visual",
      "type": "Event-Recognition",
      "split": "PunctumOmni-Bench",
      "question": "Why was a team swiftly moving across a towering structure with reflective surfaces while transporting an individual?",
      "choices": [
        "A. Executing a covert tactical maneuver.",
        "B. Producing a high-octane cinematic moment.",
        "C. Documenting a breaking news event.",
        "D. Conducting a high-stakes rescue operation."
      ],
      "answer": "B",
      "timestamp": "0:00:32.832 - 0:00:36.403",
      "duration": 152.0,
      "video": "assets/videos/examples/review-evidence-evidence.mp4",
      "poster": "assets/images/examples/review-evidence.jpg",
      "clipStart": 32.832,
      "clipEnd": 50.617,
      "review": {
        "field": "Timestamp",
        "label": "Evidence interval",
        "before": {
          "Question": "Why was a team swiftly moving across a towering structure with reflective surfaces while transporting an individual?",
          "Choice": [
            "A. Conducting a high-stakes rescue operation.",
            "B. Documenting a breaking news event.",
            "C. Producing a high-octane cinematic moment.",
            "D. Executing a covert tactical maneuver."
          ],
          "Answer": "C",
          "Timestamp": "0:00:32.832 - 0:00:50.617",
          "Modality": "Visual"
        },
        "after": {
          "Question": "Why was a team swiftly moving across a towering structure with reflective surfaces while transporting an individual?",
          "Choice": [
            "A. Conducting a high-stakes rescue operation.",
            "B. Documenting a breaking news event.",
            "C. Producing a high-octane cinematic moment.",
            "D. Executing a covert tactical maneuver."
          ],
          "Answer": "C",
          "Timestamp": "0:00:32.832 - 0:00:36.403",
          "Modality": "Visual"
        },
        "alsoChanged": []
      }
    },
    {
      "key": "review-modality",
      "modality": "Audio-Visual",
      "type": "Temporal-Order",
      "split": "PunctumOmni-Bench",
      "question": "What happened immediately after the narrator highlighted the texture issues on the surface of the seats?",
      "choices": [
        "A. Heard a thud as the backrest was lowered.",
        "B. Adjusted the climate controls and checked the fuel gauge.",
        "C. Checked the interior upholstery and shut the vehicle door.",
        "D. Noticed a misaligned panel and examined the trunk."
      ],
      "answer": "A",
      "timestamp": "0:05:49.933 - 0:06:18.400",
      "duration": 573.0,
      "video": "assets/videos/examples/review-modality-evidence.mp4",
      "poster": "assets/images/examples/review-modality.jpg",
      "clipStart": 349.933,
      "clipEnd": 378.4,
      "review": {
        "field": "Modality",
        "label": "Modality label",
        "before": {
          "Question": "What happened right after the speaker pointed out the rough spots on the seating?",
          "Choice": [
            "A. Adjusted the climate controls and checked the fuel gauge.",
            "B. Checked the interior upholstery and shut the vehicle door.",
            "C. Noticed a misaligned panel and examined the trunk.",
            "D. Started the engine despite the rain and took a drive."
          ],
          "Answer": "B",
          "Timestamp": "0:05:49.933 - 0:06:18.400",
          "Modality": "Audio"
        },
        "after": {
          "Question": "What happened immediately after the narrator highlighted the texture issues on the surface of the seats?",
          "Choice": [
            "A. Adjusted the climate controls and checked the fuel gauge.",
            "B. Checked the interior upholstery and shut the vehicle door.",
            "C. Noticed a misaligned panel and examined the trunk.",
            "D. Heard a thud as the backrest was lowered."
          ],
          "Answer": "D",
          "Timestamp": "0:05:49.933 - 0:06:18.400",
          "Modality": "Audio-Visual"
        },
        "alsoChanged": [
          "Question wording",
          "Answer options",
          "Correct answer"
        ]
      }
    },
    {
      "key": "causal",
      "modality": "Audio-Visual",
      "type": "Causal-Reasoning",
      "split": "PunctumOmni-Bench",
      "question": "Why did they suggest using that tool with the loud blowing sound?",
      "choices": [
        "A. To break down residue with a chemical solution.",
        "B. To free up the crystals before suction.",
        "C. To prepare the surface for scrubbing.",
        "D. To clear away larger debris before treatment."
      ],
      "answer": "B",
      "timestamp": "0:00:31.197 - 0:00:38.079",
      "duration": 210.0,
      "video": "assets/videos/examples/causal-evidence.mp4",
      "poster": "assets/images/examples/causal.jpg",
      "clipStart": 31.197,
      "clipEnd": 38.079
    },
    {
      "key": "contextual",
      "modality": "Audio-Visual",
      "type": "Context-Understanding",
      "split": "PunctumOmni-Bench",
      "question": "Where was the construction site positioned compared to where the emergency happened?",
      "choices": [
        "A. Next to a storage area for hazardous items.",
        "B. Across from the affected structure.",
        "C. Near the temporary command post setup.",
        "D. South of a local plaza mentioned earlier."
      ],
      "answer": "B",
      "timestamp": "0:01:39.732 - 0:02:22.976",
      "duration": 145.0,
      "video": "assets/videos/examples/contextual-evidence.mp4",
      "poster": "assets/images/examples/contextual.jpg",
      "clipStart": 99.732,
      "clipEnd": 142.976
    }
  ],
  "results": [
    {
      "model": "MiniCPM-o-4.5",
      "family": "minicpm",
      "size": "9B",
      "accuracy": 63.52,
      "miou": 5.25,
      "joint": 1.53,
      "ours": false
    },
    {
      "model": "Punctum-MiniCPM-SFT",
      "family": "minicpm",
      "size": "9B",
      "accuracy": 71.3,
      "miou": 17.05,
      "joint": 10.33,
      "ours": true
    },
    {
      "model": "Qwen2.5-Omni",
      "family": "qwen25",
      "size": "7B",
      "accuracy": 48.09,
      "miou": 8.08,
      "joint": 2.93,
      "ours": false
    },
    {
      "model": "Punctum2.5-Omni-SFT",
      "family": "qwen25",
      "size": "7B",
      "accuracy": 67.35,
      "miou": 35.48,
      "joint": 25.13,
      "ours": true
    },
    {
      "model": "Punctum2.5-Omni-RL",
      "family": "qwen25",
      "size": "7B",
      "accuracy": 54.46,
      "miou": 31.71,
      "joint": 17.22,
      "ours": true
    },
    {
      "model": "Punctum2.5-Omni-SFT+RL",
      "family": "qwen25",
      "size": "7B",
      "accuracy": 67.6,
      "miou": 38.02,
      "joint": 27.3,
      "ours": true
    },
    {
      "model": "Qwen3-Omni",
      "family": "qwen3",
      "size": "30B-A3B",
      "accuracy": 57.78,
      "miou": 8.66,
      "joint": 3.32,
      "ours": false
    },
    {
      "model": "Punctum3-Omni-SFT",
      "family": "qwen3",
      "size": "30B-A3B",
      "accuracy": 74.36,
      "miou": 33.17,
      "joint": 27.81,
      "ours": true
    }
  ]
};
