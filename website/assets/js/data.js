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
      "frames": [
        {
          "src": "assets/images/audio-1.png",
          "seconds": 165.3
        },
        {
          "src": "assets/images/audio-2.png",
          "seconds": 175
        },
        {
          "src": "assets/images/audio-3.png",
          "seconds": 186
        }
      ]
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
      "frames": [
        {
          "src": "assets/images/visual-1.png",
          "seconds": 130.2
        },
        {
          "src": "assets/images/visual-2.png",
          "seconds": 136
        },
        {
          "src": "assets/images/visual-3.png",
          "seconds": 141.8
        }
      ]
    },
    {
      "key": "audiovisual",
      "modality": "Audio-Visual",
      "type": "Relational-Reasoning",
      "split": "Training set",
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
      "frames": [
        {
          "src": "assets/images/audiovisual-1.png",
          "seconds": 17
        },
        {
          "src": "assets/images/audiovisual-2.png",
          "seconds": 22
        },
        {
          "src": "assets/images/audiovisual-3.png",
          "seconds": 28
        }
      ]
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
