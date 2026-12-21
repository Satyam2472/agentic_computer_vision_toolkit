import requests
import json
from dotenv import load_dotenv
import os
from prompt_lib import MAIN_AGENT_SYSTEM_PROMPT, FOLLOW_UP_PROMPT
from skills.edge_detection import edge_by_sobel, edge_by_laplacian, edge_by_canny
from skills.ocr import ocr
import re
import base64
from PIL import Image, UnidentifiedImageError
from io import BytesIO
import numpy as np
import cv2
from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status
import io
import asyncio
import time

router = APIRouter()

load_dotenv()

LLM_API_KEY = os.environ.get("OPENROUTER_API_KEY")

SKILL_REGISTRY = {
    "edge_by_sobel": edge_by_sobel,
    "edge_by_laplacian": edge_by_laplacian,
    "edge_by_canny": edge_by_canny,
    "ocr": ocr,
}



async def agentic_tool_analysis(msg: str) -> str:
    system_prompt = MAIN_AGENT_SYSTEM_PROMPT.format(user_query=msg)

    response = requests.post(
        url="https://openrouter.ai/api/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {LLM_API_KEY}",
            "Content-Type": "application/json",
        },
        data=json.dumps({
            "model": "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
            "messages": [
                {"role": "user", "content": system_prompt}
            ],
            "reasoning": {"enabled": True},
        }),
    )

    payload = response.json()

    if "choices" not in payload:
        # Surface the real cause instead of a bare KeyError later
        raise RuntimeError(f"OpenRouter call failed: {payload}")

    return payload["choices"][0]["message"]["content"]



async def parse_tool_list(llm_text: str) -> list[str]:
    cleaned = re.sub(r"```(json)?", "", llm_text).strip()
    tools = json.loads(cleaned)
    if not isinstance(tools, list):
        raise ValueError(f"Expected a JSON array, got: {tools}")
    return tools


async def run_pipeline(image: Image.Image, tool_names: list[str]):
    current_image = image
    stacked_meta = []
    i = 0
    for name in tool_names:
        if name not in SKILL_REGISTRY:
            raise ValueError(f"Unknown tool: {name}")

        fn = SKILL_REGISTRY[name]
        out = await fn(current_image)
        i += 1
        cv2.imwrite(f"processed_data/processed_image_{i}.png", out["image"])
        print(f"Associated meta data: {out['meta']}")
        current_image = out["image"]
        stacked_meta.append(out["meta"])

    return current_image, stacked_meta




async def image_to_base64(image) -> str:
    if isinstance(image, np.ndarray):
        if image.ndim == 2:
            pil_image = Image.fromarray(image)
        else:
            pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    else:
        pil_image = image

    buf = BytesIO()
    pil_image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


async def send_to_agent_for_reasoning(
    image: Image.Image,
    stacked_meta: list[dict],
    original_query: str,
    questions: dict,
):
    b64_img = await image_to_base64(image)
    extracted_text = next(
        (m["extracted_text"] for m in stacked_meta if "extracted_text" in m), None
    )

    follow_up_query = FOLLOW_UP_PROMPT.format(user_query=original_query)

    state = [
        f"Original query: {follow_up_query}",
        f"Pipeline applied: {[m['tool'] for m in stacked_meta]}",
        f"{'OCR text found: ' + extracted_text if extracted_text else ''}",
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_img}"}},
    ]

    retry_counter = 0

    while retry_counter < 3:

        response = requests.post(
            url="https://openrouter.ai/api/v1/decisions",
            headers={"Authorization": f"Bearer {LLM_API_KEY}", "Content-Type": "application/json"},
            data=json.dumps({
                "model": "perplexity/pplx-decider-v1.3:free",
                "state": state,
                "questions": questions,
            }),
        )
        if response.status_code == 200:
            print(f"Response is successful !!")
            return response.json()["answers"]

        else:
            retry_counter += 1
            print(f"Falied the {retry_counter} request !")
            time.sleep(15)

    return response.json()

CRACK_QUESTIONS = {
    "has_crack": {
        "type": "noul",
        "instructions": "Does the processed image show a visible crack in the pipe?",
        "criteria": {"true": "A crack is visible", "false": "No crack is visible"},
    },
    "severity": {
        "type": "score",
        "instructions": "How severe does any visible crack appear?",
        "criteria": ["No crack", "Minor crack", "Severe crack"],
    },
}

async def process_image_query(user_query: str, raw_bytes: bytes):
    try:
        pil_image = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except UnidentifiedImageError as exc:
        raise ValueError("Invalid image file") from exc

    plan_text = await agentic_tool_analysis(user_query)
    tool_names = await parse_tool_list(plan_text)
    print(f"Name of the tools invoked: {tool_names}")

    final_image, stacked_meta = await run_pipeline(pil_image, tool_names)
    time.sleep(20)

    return await send_to_agent_for_reasoning(final_image, stacked_meta, user_query, CRACK_QUESTIONS)




@router.post("/what-is-this")
async def full_flow(
    user_query: str = Form(...),
    image: UploadFile = File(...),
):
    raw_bytes = await image.read()
    try:
        return await process_image_query(user_query, raw_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


# --- Script entry point for local testing, no FastAPI involved ---

if __name__ == "__main__":
    raw_image_path = "data/crack.jpg"
    query = "Is there any crack in the pipe?"

    with open(raw_image_path, "rb") as f:
        image_bytes = f.read()

    results = asyncio.run(process_image_query(query, image_bytes))
    print(results)