import os
from pathlib import Path

import yaml

from lmms_eval.llm_judge import ServerConfig, get_server

# Load config from k12.yaml
with open(Path(__file__).parent / "k12.yaml", "r") as f:
    raw_data = f.readlines()
    safe_data = []
    for i, line in enumerate(raw_data):
        # remove function definition since yaml load cannot handle it
        if "!function" not in line:
            safe_data.append(line)

    config = yaml.safe_load("".join(safe_data))

# Initialize the judge server
API_TYPE = os.getenv("API_TYPE", "openai")
GPT_MODEL = os.getenv("MODEL_VERSION", "gpt-4o-2024-11-20")

server_config = ServerConfig(
    model_name=GPT_MODEL,
)
server = get_server(server_name=API_TYPE, config=server_config)


def k12_doc_to_visual(doc):
    visual_list = []
    if "image" in doc and doc["image"] is not None:
        visual_list.append(doc["image"].convert("RGB"))
    return visual_list


def k12_doc_to_text(doc):
    question = doc["question"]
    return question


def k12_process_results(doc, results):
    prediction = results[0].strip()
    question = doc["question"]
    answer = doc["answer"]

    # A judge call that still fails after its retries raises here: it is not a wrong answer.
    result = server.evaluate_binary(question=question, answer=answer, prediction=prediction, output_format="0/1")
    if not result["success"]:
        raise RuntimeError(f"Judge call failed: {result['raw_response']}")
    judge_result = 1 if result["result"] else 0

    return {"llm_as_judge_eval": judge_result}
