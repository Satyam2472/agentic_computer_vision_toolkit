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
from google import genai

load_dotenv()

# LLM_API_KEY = os.environ.get("OPENROUTER_API_KEY")
llm_api_key = os.environ.get("GEMINI_API_KEY")

router = APIRouter()
client = genai.Client(api_key=llm_api_key)


SKILL_REGISTRY = {
    "edge_by_sobel": edge_by_sobel,
    "edge_by_laplacian": edge_by_laplacian,
    "edge_by_canny": edge_by_canny,
    "ocr": ocr,
}



async def agentic_tool_analysis(msg: str, img: str) -> str:
    system_prompt = MAIN_AGENT_SYSTEM_PROMPT.format(user_query=msg)

    response = client.interactions.create(
        model="gemini-helium",
        input=[
            {"type": "text", "text": system_prompt}
        ]
    )
    print(response.output_text)
    return response.output_text



async def parse_tool_list(llm_text: str) -> list[str]:
    cleaned = cleaned = re.sub(
        r"^\s*```(?:json)?\s*|\s*```\s*$",
        "",
        llm_text,
        flags=re.IGNORECASE
    ).strip()
    tools = json.loads(cleaned)
    if not isinstance(tools, list):
        raise ValueError(f"Expected a JSON array, got: {tools}")
    return tools

# this function simply invokes the required tools needed and return the processed information
async def run_pipeline(image: Image.Image, tool_names: list[str]):
    current_image = image
    stacked_meta = []
    processed_img = []
    i = 0
    for name in tool_names:
        if name not in SKILL_REGISTRY:
            raise ValueError(f"Unknown tool: {name}")

        fn = SKILL_REGISTRY[name]
        out = await fn(current_image)
        i += 1
        output_image = out["image"]
        if isinstance(output_image, Image.Image):
            output_image = np.array(output_image)

        cv2.imwrite(
            f"processed_data/processed_image_{i}.jpeg",
            output_image
        )
        print(f"Associated meta data: {out['meta']}")
        processed_img.append(output_image)
        stacked_meta.append(out["meta"])

    return processed_img, stacked_meta




async def image_to_base64(image) -> str:

    if isinstance(image, np.ndarray):

        if image.ndim == 2:
            pil_image = Image.fromarray(image)

        elif image.ndim == 3:
            pil_image = Image.fromarray(
                cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            )

        else:
            raise ValueError("Invalid image dimensions")

    elif isinstance(image, Image.Image):
        pil_image = image

    else:
        raise TypeError("Unsupported image format")

    buf = BytesIO()
    pil_image.save(buf, format="JPEG")

    return base64.b64encode(
        buf.getvalue()
    ).decode("utf-8")



async def send_to_agent_for_reasoning(
    image: list[Image.Image],
    stacked_meta: list[dict],
    original_query: str
):  
    processed_img = []


    
    for img in image:
        b64_img = await image_to_base64(img)
        processed_img.append(b64_img)

    extracted_text = next(
        (m["extracted_text"] for m in stacked_meta if "extracted_text" in m), None
    )

    follow_up_query = FOLLOW_UP_PROMPT.format(user_query=original_query)

    state = "\n".join([
        f"Original query: {follow_up_query}",
        f"Pipeline applied: {[m['tool'] for m in stacked_meta]}",
        f"OCR text found: {extracted_text or 'No text detected'}"
    ])


    input_list=[
        {"type": "text", "text": state},
    ]

    for img in processed_img:
        input_list.append({
            "type": "image",
            "data": img,
            "mime_type": "image/jpeg"
        })


    response = client.interactions.create(
        model="gemini-helium",
        input=input_list
    )

    return response.output_text


async def process_image_query(user_query: str, raw_bytes: bytes):
    try:
        pil_image = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except UnidentifiedImageError as exc:
        raise ValueError("Invalid image file") from exc

    bse64_img = await image_to_base64(pil_image)

    plan_text = await agentic_tool_analysis(user_query, bse64_img)
    tool_names = await parse_tool_list(plan_text)
    print(f"Name of the tools invoked: {tool_names}")

    processed_images, stacked_meta = await run_pipeline(pil_image, tool_names)

    return await send_to_agent_for_reasoning(processed_images, stacked_meta, user_query)




@router.post("/what-is-this")
async def full_flow(
    user_query: str = Form(...),
    image: UploadFile = File(...),
):
    raw_bytes = await image.read()
    try:
        final_response =  await process_image_query(user_query, raw_bytes)
        return {"message": final_response}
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