
import time
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM

# Create FastAPI application
app = FastAPI(title="Experiment 10 - Transformer Comparison")

# Load three AI models
print("Loading models...")

# 1. BERT - Encoder
bert = pipeline(
    "fill-mask",
    model="bert-base-uncased"
)

# 2. DistilGPT-2 - Decoder
gpt2 = pipeline(
    "text-generation",
    model="distilgpt2"
)

# 3. Flan-T5 - Encoder-Decoder
flan_tok = AutoTokenizer.from_pretrained(
    "google/flan-t5-small"
)

flan_model = AutoModelForSeq2SeqLM.from_pretrained(
    "google/flan-t5-small"
)

print("All models loaded successfully!")


# Five test questions for comparison
GOLDEN = [
    {
        "question": "Which data structure uses LIFO order?",
        "expected": "stack",
        "cloze": "The data structure that uses LIFO order is a [MASK].",
        "stem": "The data structure that uses LIFO order is a"
    },
    {
        "question": "Which data structure uses FIFO order?",
        "expected": "queue",
        "cloze": "The data structure that uses FIFO order is a [MASK].",
        "stem": "The data structure that uses FIFO order is a"
    },
    {
        "question": "Which search halves a sorted array at every step?",
        "expected": "binary",
        "cloze": "The search that halves a sorted array at every step is [MASK] search.",
        "stem": "The search that halves a sorted array at every step is called"
    },
    {
        "question": "Which graph traversal uses a queue?",
        "expected": "breadth",
        "cloze": "The graph traversal that uses a queue is [MASK]-first search.",
        "stem": "The graph traversal that uses a queue is called"
    },
    {
        "question": "A function that calls itself is called what?",
        "expected": "recursive",
        "cloze": "A function that calls itself is called a [MASK] function.",
        "stem": "A function that calls itself is called a"
    }
]


# Calculate execution time
def timed(fn, *args):
    start = time.time()
    output = fn(*args)
    milliseconds = round((time.time() - start) * 1000)
    return output, milliseconds


# BERT prediction
def run_bert(cloze):
    output = bert(cloze, top_k=3)

    return [
        {
            "token": item["token_str"].strip(),
            "p": round(item["score"], 3)
        }
        for item in output
    ]


# GPT-2 text generation
def run_gpt2(stem, max_new_tokens=25):
    output = gpt2(
        stem,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=gpt2.tokenizer.eos_token_id
    )[0]["generated_text"]

    return output[len(stem):].strip()


# Flan-T5 answer generation
def run_flan(prompt, max_new_tokens=40):
    ids = flan_tok(
        prompt,
        return_tensors="pt"
    )

    output = flan_model.generate(
        **ids,
        max_new_tokens=max_new_tokens
    )

    return flan_tok.decode(
        output[0],
        skip_special_tokens=True
    )


# Input data format
class CompareIn(BaseModel):
    bert_text: str
    text: str
    context: str | None = None


# Display website
@app.get("/")
def home():
    return FileResponse("static/index.html")


# Compare all three models
@app.post("/compare")
def compare(body: CompareIn):

    context = (body.context or "").strip()
    text = body.text.strip()

    bert_input = f"{context} {body.bert_text}".strip()

    if text.endswith("?"):
        gpt2_input = f"{context} Question: {text}\nAnswer:".strip()

        flan_input = (
            f"Context: {context}\nQuestion: {text}"
            if context else text
        )

    else:
        gpt2_input = f"{context} {text}".strip()

        flan_input = (
            f"Context: {context}\n{text}"
            if context else text
        )

    result = {
        "inputs": {
            "bert": bert_input,
            "gpt2": gpt2_input,
            "flan": flan_input
        }
    }

    if "[MASK]" in bert_input:
        result["bert"], result["bert_ms"] = timed(
            run_bert, bert_input
        )
    else:
        result["bert"] = [
            {
                "token": "Add [MASK] to the BERT sentence",
                "p": 0
            }
        ]
        result["bert_ms"] = 0

    result["gpt2"], result["gpt2_ms"] = timed(
        run_gpt2, gpt2_input
    )

    result["flan"], result["flan_ms"] = timed(
        run_flan, flan_input
    )

    return result


# Golden test: five questions
@app.get("/golden")
def golden():

    rows = []
    score = {
        "bert": 0,
        "gpt2": 0,
        "flan": 0
    }

    for item in GOLDEN:

        bert_answer = run_bert(item["cloze"])[0]["token"]

        gpt_answer = run_gpt2(
            item["stem"], 12
        )

        gpt_answer = (
            gpt_answer.split()[0].strip(".,")
            if gpt_answer else ""
        )

        flan_answer = run_flan(
            "Answer the question in one word: "
            + item["question"],
            10
        ).split()

        flan_answer = (
            flan_answer[0].strip(".,")
            if flan_answer else ""
        )

        hits = {
            "bert": bert_answer.lower().startswith(item["expected"]),
            "gpt2": gpt_answer.lower().startswith(item["expected"]),
            "flan": flan_answer.lower().startswith(item["expected"])
        }

        for model in score:
            score[model] += hits[model]

        rows.append({
            "question": item["question"],
            "expected": item["expected"],
            "bert": bert_answer,
            "gpt2": gpt_answer,
            "flan": flan_answer,
            "hits": hits
        })

    return {
        "rows": rows,
        "score": score,
        "total": len(GOLDEN)
    }


# Start the server
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000
    )
