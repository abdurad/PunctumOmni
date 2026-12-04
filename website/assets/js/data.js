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
  ],
  "leaderboard": [
    {
      "model": "Gemini-2.5-Pro",
      "size": "—",
      "type": "Proprietary",
      "input": "Audio+Video",
      "miou": 24.61,
      "joint": 17.09,
      "url": "https://github.com/abdurad/PunctumOmni/blob/main/docs/models/gemini.md"
    },
    {
      "model": "Gemini-3.5-Flash",
      "size": "—",
      "type": "Proprietary",
      "input": "Audio+Video",
      "miou": 32.75,
      "joint": 26.28,
      "url": "https://github.com/abdurad/PunctumOmni/blob/main/docs/models/gemini.md"
    },
    {
      "model": "Time-R1",
      "size": "7B",
      "type": "Open weights",
      "input": "Video",
      "miou": 18.26,
      "joint": null,
      "url": "https://github.com/abdurad/PunctumOmni/blob/main/docs/models/timer1.md"
    },
    {
      "model": "VideoChat-R1",
      "size": "7B",
      "type": "Open weights",
      "input": "Video",
      "miou": 20.35,
      "joint": 6.63,
      "url": "https://github.com/abdurad/PunctumOmni/blob/main/docs/models/videochatr1.md"
    },
    {
      "model": "TimeLens",
      "size": "7B",
      "type": "Open weights",
      "input": "Video",
      "miou": 17.88,
      "joint": null,
      "url": "https://github.com/abdurad/PunctumOmni/blob/main/docs/models/timelens.md"
    },
    {
      "model": "ChronusOmni",
      "size": "—",
      "type": "Open weights",
      "input": "Audio+Video",
      "miou": 16.69,
      "joint": null,
      "url": "https://github.com/abdurad/PunctumOmni/blob/main/docs/models/chronus.md"
    },
    {
      "model": "OmniAgent",
      "size": "7B",
      "type": "Open weights",
      "input": "Audio+Video",
      "miou": 13.71,
      "joint": null,
      "url": "https://github.com/abdurad/PunctumOmni/blob/main/docs/models/omniagent.md"
    },
    {
      "model": "Qwen2.5-Omni",
      "size": "7B",
      "type": "Open weights",
      "input": "Audio+Video",
      "miou": 8.08,
      "joint": 2.93,
      "url": "https://huggingface.co/Qwen/Qwen2.5-Omni-7B"
    },
    {
      "model": "MiniCPM-o-4.5",
      "size": "9B",
      "type": "Open weights",
      "input": "Audio+Video",
      "miou": 5.25,
      "joint": 1.53,
      "url": "https://huggingface.co/openbmb/MiniCPM-o-4_5"
    },
    {
      "model": "Uni-MoE-2.0-Omni",
      "size": "30B",
      "type": "Open weights",
      "input": "Audio+Video",
      "miou": 13.45,
      "joint": 6.76,
      "url": "https://github.com/abdurad/PunctumOmni/blob/main/docs/models/unimoe.md"
    },
    {
      "model": "Qwen3-Omni",
      "size": "30B",
      "type": "Open weights",
      "input": "Audio+Video",
      "miou": 8.66,
      "joint": 3.32,
      "url": "https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct"
    },
    {
      "model": "Punctum2.5-Omni-SFT",
      "size": "7B",
      "type": "Open weights",
      "input": "Audio+Video",
      "miou": 35.48,
      "joint": 25.13,
      "url": "https://huggingface.co/abdurad/PunctumOmni"
    },
    {
      "model": "Punctum-MiniCPM-SFT",
      "size": "9B",
      "type": "Open weights",
      "input": "Audio+Video",
      "miou": 17.05,
      "joint": 10.33,
      "url": "https://huggingface.co/abdurad/PunctumOmni"
    },
    {
      "model": "Punctum3-Omni-SFT",
      "size": "30B",
      "type": "Open weights",
      "input": "Audio+Video",
      "miou": 33.17,
      "joint": 27.81,
      "url": "https://huggingface.co/abdurad/PunctumOmni"
    },
    {
      "model": "Punctum2.5-Omni-RL",
      "size": "7B",
      "type": "Open weights",
      "input": "Audio+Video",
      "miou": 31.71,
      "joint": 17.22,
      "url": "https://huggingface.co/abdurad/PunctumOmni"
    },
    {
      "model": "Punctum2.5-Omni-SFT+RL",
      "size": "7B",
      "type": "Open weights",
      "input": "Audio+Video",
      "miou": 38.02,
      "joint": 27.3,
      "url": "https://huggingface.co/abdurad/PunctumOmni"
    }
  ],
  "breakdowns": {
    "types": [
      "Temporal-Order",
      "Causal-Reasoning",
      "Relational-Reasoning",
      "Contextual-Understanding",
      "Event-Recognition"
    ],
    "modalities": [
      "Audio",
      "Visual",
      "Audio-Visual"
    ],
    "models": {
      "Qwen2.5-Omni": {
        "type": {
          "mIoU": [
            9.23471839013439,
            4.637188272393885,
            10.709610526084873,
            9.303913577620337,
            4.725327429572639
          ],
          "joint@0.5": [
            3.7940379403794036,
            1.694915254237288,
            0.0,
            3.125,
            1.3513513513513513
          ]
        },
        "modality": {
          "mIoU": [
            7.826118725252257,
            9.569794865794641,
            7.8418979905975466
          ],
          "joint@0.5": [
            1.9047619047619049,
            1.7857142857142856,
            3.67965367965368
          ]
        }
      },
      "Punctum2.5-Omni-SFT": {
        "type": {
          "mIoU": [
            42.01909152444729,
            37.42806805466466,
            40.83132995374623,
            34.7380895367674,
            18.799388374313317
          ],
          "joint@0.5": [
            33.06233062330624,
            28.8135593220339,
            25.0,
            20.833333333333336,
            9.45945945945946
          ]
        },
        "modality": {
          "mIoU": [
            35.29612172289809,
            28.62017097904469,
            37.2315584978405
          ],
          "joint@0.5": [
            24.761904761904763,
            16.071428571428573,
            27.48917748917749
          ]
        }
      },
      "Punctum2.5-Omni-RL": {
        "type": {
          "mIoU": [
            38.51922036387014,
            28.440162762974968,
            24.86273666990307,
            27.536735182671222,
            22.198396163847903
          ],
          "joint@0.5": [
            24.390243902439025,
            13.559322033898304,
            6.25,
            11.458333333333332,
            9.45945945945946
          ]
        },
        "modality": {
          "mIoU": [
            31.93798032212013,
            22.183246307512736,
            33.918359387960535
          ],
          "joint@0.5": [
            14.285714285714285,
            8.928571428571429,
            20.562770562770563
          ]
        }
      },
      "Punctum2.5-Omni-SFT+RL": {
        "type": {
          "mIoU": [
            46.76782368368141,
            33.60107693934943,
            37.14883861772285,
            34.14890005553366,
            23.082294855824088
          ],
          "joint@0.5": [
            39.02439024390244,
            23.728813559322035,
            18.75,
            20.3125,
            9.45945945945946
          ]
        },
        "modality": {
          "mIoU": [
            36.05307180918392,
            29.778232638098785,
            40.91046149461551
          ],
          "joint@0.5": [
            23.333333333333332,
            17.857142857142858,
            31.38528138528138
          ]
        }
      },
      "Qwen3-Omni": {
        "type": {
          "mIoU": [
            9.025426552480816,
            8.99523759978525,
            9.816870820311188,
            9.648261763396993,
            6.225064607584542
          ],
          "joint@0.5": [
            2.9810298102981028,
            3.389830508474576,
            6.25,
            4.166666666666666,
            2.7027027027027026
          ]
        },
        "modality": {
          "mIoU": [
            8.314177110254246,
            6.955392991657735,
            9.235857059855872
          ],
          "joint@0.5": [
            3.3333333333333335,
            2.6785714285714284,
            3.463203463203463
          ]
        }
      },
      "Punctum3-Omni-SFT": {
        "type": {
          "mIoU": [
            39.407570763764255,
            28.558359197575157,
            27.637853370611992,
            32.606893928251466,
            20.79318399158881
          ],
          "joint@0.5": [
            33.87533875338754,
            23.728813559322035,
            18.75,
            27.604166666666668,
            15.54054054054054
          ]
        },
        "modality": {
          "mIoU": [
            33.725568478183696,
            24.60512896529639,
            34.996349564639345
          ],
          "joint@0.5": [
            25.71428571428571,
            20.535714285714285,
            30.519480519480517
          ]
        }
      },
      "MiniCPM-o-4.5": {
        "type": {
          "mIoU": [
            5.761302405030082,
            2.069503488322196,
            8.938060731538991,
            7.250833098959375,
            2.225640653332099
          ],
          "joint@0.5": [
            1.3550135501355014,
            0.0,
            6.25,
            2.604166666666667,
            0.6756756756756757
          ]
        },
        "modality": {
          "mIoU": [
            4.1336180371657845,
            9.27382850558879,
            4.774581074100271
          ],
          "joint@0.5": [
            0.4761904761904762,
            4.464285714285714,
            1.2987012987012987
          ]
        }
      },
      "Punctum-MiniCPM-SFT": {
        "type": {
          "mIoU": [
            22.013076783035228,
            9.707313564699813,
            9.080434742636283,
            14.955147271069677,
            11.17188572386349
          ],
          "joint@0.5": [
            11.924119241192411,
            5.084745762711865,
            0.0,
            11.458333333333332,
            8.108108108108109
          ]
        },
        "modality": {
          "mIoU": [
            18.11902489403839,
            12.166020346536026,
            17.744765467005514
          ],
          "joint@0.5": [
            11.904761904761903,
            7.142857142857142,
            10.38961038961039
          ]
        }
      },
      "Uni-MoE-2.0-Omni": {
        "type": {
          "mIoU": [
            13.0214901312928,
            12.915554600229187,
            18.494564492463653,
            17.004497961603516,
            9.560049315427674
          ],
          "joint@0.5": [
            5.420054200542006,
            6.779661016949152,
            6.25,
            10.416666666666668,
            5.405405405405405
          ]
        },
        "modality": {
          "mIoU": [
            10.408603522338842,
            20.594902957874254,
            13.095618285883296
          ],
          "joint@0.5": [
            3.3333333333333335,
            13.392857142857142,
            6.70995670995671
          ]
        }
      },
      "Gemini-2.5-Pro": {
        "type": {
          "mIoU": [
            31.45777282514024,
            16.215876288874245,
            22.317960677093808,
            19.677377481678892,
            17.54958568928296
          ],
          "joint@0.5": [
            24.932249322493224,
            5.084745762711865,
            12.5,
            12.5,
            8.783783783783784
          ]
        },
        "modality": {
          "mIoU": [
            19.59323187352136,
            24.9255409912477,
            26.820125797382747
          ],
          "joint@0.5": [
            10.476190476190476,
            16.964285714285715,
            20.12987012987013
          ]
        }
      },
      "Gemini-3.5-Flash": {
        "type": {
          "mIoU": [
            36.852857822986415,
            25.97580061097039,
            34.51074670600056,
            31.81234454784253,
            26.247792427520828
          ],
          "joint@0.5": [
            31.43631436314363,
            15.254237288135593,
            37.5,
            23.4375,
            20.27027027027027
          ]
        },
        "modality": {
          "mIoU": [
            30.725340167673366,
            32.66542198584989,
            33.69100314904221
          ],
          "joint@0.5": [
            23.333333333333332,
            30.357142857142854,
            26.623376623376622
          ]
        }
      },
      "VideoChat-R1": {
        "type": {
          "mIoU": [
            23.59721892043517,
            15.646551630652954,
            10.794534613881607,
            20.159893371852732,
            15.431994901501639
          ],
          "joint@0.5": [
            7.588075880758807,
            8.47457627118644,
            0.0,
            6.770833333333333,
            4.054054054054054
          ]
        },
        "modality": {
          "mIoU": [
            15.022463436505282,
            22.738432497932568,
            22.20009933561608
          ],
          "joint@0.5": [
            3.3333333333333335,
            8.035714285714286,
            7.792207792207792
          ]
        }
      },
      "ChronusOmni": {
        "type": {
          "mIoU": [
            17.241829660363578,
            12.273707612316594,
            14.824073279461633,
            17.567931340624554,
            16.149603176996436
          ],
          "joint@0.5": [
            null,
            null,
            null,
            null,
            null
          ]
        },
        "modality": {
          "mIoU": [
            14.792155464628435,
            17.909624659886198,
            17.26087130819998
          ],
          "joint@0.5": [
            null,
            null,
            null
          ]
        }
      },
      "TimeLens": {
        "type": {
          "mIoU": [
            17.210827688422476,
            15.759508533854277,
            3.62470699449064,
            22.206317941004215,
            16.348059949918635
          ],
          "joint@0.5": [
            null,
            null,
            null,
            null,
            null
          ]
        },
        "modality": {
          "mIoU": [
            13.851072887191233,
            23.404490050854083,
            18.3803018564764
          ],
          "joint@0.5": [
            null,
            null,
            null
          ]
        }
      },
      "Time-R1": {
        "type": {
          "mIoU": [
            21.190883064279294,
            12.991778515823817,
            9.094918019501996,
            17.301944153117297,
            15.287156057216656
          ],
          "joint@0.5": [
            null,
            null,
            null,
            null,
            null
          ]
        },
        "modality": {
          "mIoU": [
            14.111045513566541,
            23.758135489864124,
            18.813227516488148
          ],
          "joint@0.5": [
            null,
            null,
            null
          ]
        }
      },
      "OmniAgent": {
        "type": {
          "mIoU": [
            13.679954889406373,
            9.568374419231224,
            14.868192904056905,
            15.94508403833732,
            12.43204698023415
          ],
          "joint@0.5": [
            null,
            null,
            null,
            null,
            null
          ]
        },
        "modality": {
          "mIoU": [
            13.512264980944632,
            17.0185790421498,
            13.004482946118554
          ],
          "joint@0.5": [
            null,
            null,
            null
          ]
        }
      }
    }
  }
};
