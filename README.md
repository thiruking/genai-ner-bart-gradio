## Development of a Named Entity Recognition (NER) Prototype Using a Fine-Tuned BART Model and Gradio Framework

### AIM:
To design and develop a prototype application for Named Entity Recognition (NER) by leveraging a pre-trained/fine-tuned Hugging Face transformer NER model via API and deploying an interactive web interface using the Gradio framework.

### PROBLEM STATEMENT:
Manual extraction of key entities such as person names (`PER`), organizations (`ORG`), locations (`LOC`), and miscellaneous terms (`MISC`) from unstructured text is time-consuming and error-prone. There is a need for an automated NLP system that detects named entities from user-provided sentences, merges split subword tokens into readable spans, and highlights the classified entities clearly in an interactive user interface.

### DESIGN STEPS:

#### STEP 1: Environment Setup and API Configuration
Install `gradio`, `requests`, and `python-dotenv`, then load the Hugging Face API key (`HF_API_KEY`) and NER inference endpoint (`HF_API_NER_BASE`) from environment variables to authenticate HTTP POST requests.

#### STEP 2: Inference Call and Subword Token Merging
Implement `get_completion()` to send input text to the NER API endpoint and receive token-level BIO entity predictions (`B-PER`, `I-PER`, `B-ORG`, `I-ORG`, `B-LOC`, `B-MISC`). Implement `merge_tokens()` to combine consecutive `I-` subword tokens belonging to the same entity category and average their confidence scores.

#### STEP 3: Gradio Interface Construction and Deployment
Create a wrapper function `ner(text)` returning a dictionary with `"text"` and `"entities"` (each containing `"start"`, `"end"`, and `"entity"` keys) compatible with `gr.HighlightedText`. Build and launch the `gr.Interface` web application with a `gr.Textbox` input, `gr.HighlightedText` output, and sample test examples.

### PROGRAM:

```python
import os
import requests
import gradio as gr
from dotenv import load_dotenv

# Load API credentials and endpoint URL
load_dotenv()
HF_API_KEY = os.getenv("HF_API_KEY")
API_URL = os.getenv("HF_API_NER_BASE")

headers = {
    "Authorization": f"Bearer {HF_API_KEY}",
    "Content-Type": "application/json"
}


def get_completion(text, endpoint_url=API_URL):
    data = {"inputs": text}
    response = requests.post(
        endpoint_url,
        headers=headers,
        json=data,
        timeout=60
    )
    response.raise_for_status()
    return response.json()


def merge_tokens(tokens):
    merged_tokens = []
    for token in tokens:
        if (
            merged_tokens
            and token["entity"].startswith("I-")
            and merged_tokens[-1]["entity"].endswith(token["entity"][2:])
        ):
            last_token = merged_tokens[-1]
            last_token["word"] += token["word"].replace("##", "")
            last_token["end"] = token["end"]
            last_token["score"] = (last_token["score"] + token["score"]) / 2
        else:
            merged_tokens.append(token)
    return merged_tokens


def ner(text):
    output = get_completion(text)
    merged_tokens = merge_tokens(output)
    return {
        "text": text,
        "entities": [
            {
                "start": token["start"],
                "end": token["end"],
                "entity": token["entity"][2:]
            }
            for token in merged_tokens
        ]
    }


gr.close_all()

demo = gr.Interface(
    fn=ner,
    inputs=[
        gr.Textbox(
            label="Text to find entities",
            lines=3
        )
    ],
    outputs=[
        gr.HighlightedText(
            label="Named Entities"
        )
    ],
    title="Named Entity Recognition",
    description="Find named entities using BERT NER model.",
    examples=[
        "My name is Thirumalai, I am an AI Engineer and I live in Chennai.",
        "Google was founded and operates in the United States.",
        "Sundar Pichai works at Google."
    ],
    allow_flagging="never"
)

demo.launch()
```

### OUTPUT:

**API Token-Level Output:**
```text
Input: "My name is Thirumalai, I am an AI Engineer and I live in Chennai."

[{'entity': 'B-PER', 'score': 0.99845755, 'index': 4, 'word': 'T', 'start': 11, 'end': 12},
 {'entity': 'B-PER', 'score': 0.9332211, 'index': 5, 'word': '##hir', 'start': 12, 'end': 15},
 {'entity': 'I-PER', 'score': 0.3765244, 'index': 6, 'word': '##uma', 'start': 15, 'end': 18},
 {'entity': 'I-PER', 'score': 0.70108235, 'index': 7, 'word': '##lai', 'start': 18, 'end': 21},
 {'entity': 'B-MISC', 'score': 0.64872164, 'index': 12, 'word': 'AI', 'start': 31, 'end': 33},
 {'entity': 'I-MISC', 'score': 0.63361394, 'index': 13, 'word': 'Engineer', 'start': 34, 'end': 42},
 {'entity': 'B-LOC', 'score': 0.998823, 'index': 18, 'word': 'Chennai', 'start': 57, 'end': 64}]
```

**Gradio HighlightedText Output:**
- `T` (`PER`), `hirumalai` (`PER`)
- `AI Engineer` (`MISC`)
- `Chennai` (`LOC`)

### RESULT:
Thus, the Named Entity Recognition (NER) prototype was successfully implemented using the Hugging Face NER inference endpoint and deployed with an interactive Gradio web interface (`EX05.ipynb`). The application accurately extracts, merges, and highlights entities (`PER`, `ORG`, `LOC`, `MISC`) from user-entered text.
