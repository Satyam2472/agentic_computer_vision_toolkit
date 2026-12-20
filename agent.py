import requests
import json
from dotenv import load_dotenv
import os
from prompt_lib import MAIN_AGENT_SYSTEM_PROMPT, FOLLOW_UP_PROMPT
from skills.edge_detection import edge_by_sobel, edge_by_laplacian, edge_by_canny
from skills.ocr import ocr
import re
import base64
from PIL import Image
from io import BytesIO
import numpy as np
import cv2





load_dotenv()

LLM_API_KEY = os.environ.get("OPENROUTER_API_KEY")


SKILL_REGISTRY = {
    "edge_by_sobel": edge_by_sobel,
    "edge_by_laplacian": edge_by_laplacian,
    "edge_by_canny": edge_by_canny,
    "ocr": ocr
}

# API call with reasoning for an image analysis

def agentic_tool_analysis(msg):

    # embed the user query in the system prompt
    system_prompt = MAIN_AGENT_SYSTEM_PROMPT.format(user_query=msg)


    response = requests.post(
        url="https://openrouter.ai/api/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {LLM_API_KEY}",
            "Content-Type": "application/json",
        },
        data=json.dumps({
            "model": "google/gemma-4-26b-a4b-it:free",
            
            "messages": [
                {
                "role": "user",
                "content": system_prompt
                }
            ],
            "reasoning": {"enabled": True}
        })
    ).json()

    return response['choices'][0]['message']["content"]
    # print(response)
    # return response

# --- 2. Parse the model's tool-list output robustly ---

def parse_tool_list(llm_text: str) -> list[str]:
    # strip markdown fences defensively, even though you asked it not to use them
    cleaned = re.sub(r"```(json)?", "", llm_text).strip()
    tools = json.loads(cleaned)
    if not isinstance(tools, list):
        raise ValueError(f"Expected a JSON array, got: {tools}")
    return tools

# --- 3. Run the pipeline, stacking outputs ---

def run_pipeline(image: Image.Image, tool_names: list[str]):
    current_image = image
    stacked_meta = []  # accumulate side-info (like OCR text) across steps
    i = 0
    for name in tool_names:
        if name not in SKILL_REGISTRY:
            raise ValueError(f"Unknown tool: {name}")
        
        fn = SKILL_REGISTRY[name]
        # relevant tool call is being made right now
        out = fn(current_image)
        i+=1
        cv2.imwrite(f"processed/processed_image_{i}.png", out["image"])
        print(f"Associated meta deta: {out["meta"]}")
        current_image = out["image"]       # feed forward to the next tool
        stacked_meta.append(out["meta"])   # keep a record of what happened

    return current_image, stacked_meta



# --- 4. Encode final image + send back to the reasoning agent ---

def image_to_base64(image) -> str:
    # Convert numpy array (OpenCV) to PIL Image if needed
    if isinstance(image, np.ndarray):
        if image.ndim == 2:
            # grayscale (common after edge detection)
            pil_image = Image.fromarray(image)
        else:
            # color image — OpenCV uses BGR, PIL expects RGB
            pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    else:
        pil_image = image  # already a PIL Image

    buf = BytesIO()
    pil_image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")

def send_to_agent_for_reasoning(image: Image.Image, stacked_meta: list[dict], original_query: str):
    b64_img = image_to_base64(image)
    extracted_text = next(
        (m["extracted_text"] for m in stacked_meta if "extracted_text" in m), None
    )

    follow_up_query = FOLLOW_UP_PROMPT.format(user_query = original_query)

    content = [
        {"type": "text", "text": f"Original query: {follow_up_query}\n"
                                  f"Pipeline applied: {[m['tool'] for m in stacked_meta]}\n"
                                  f"{'OCR text found: ' + extracted_text if extracted_text else ''}"},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_img}"}},
    ]

    response = requests.post(
        url="https://openrouter.ai/api/v1/chat/completions",
        headers={"Authorization": f"Bearer {LLM_API_KEY}", "Content-Type": "application/json"},
        data=json.dumps({
            "model": "google/gemma-4-26b-a4b-it:free",  # needs vision support
            "messages": [{"role": "user", "content": content}],
        }),
    )
    return response.json()


def full_flow(user_query: str, image: Image.Image):
    # step 1: ask the model which tools to run
    plan_text = agentic_tool_analysis(user_query)  # your existing function
    tool_names = parse_tool_list(plan_text)
    print(f"Name of the tools invoked: {tool_names}")

    # step 2: run the pipeline, stacking outputs
    final_image, stacked_meta = run_pipeline(image, tool_names)

    # step 3: send processed image back for reasoning
    return send_to_agent_for_reasoning(final_image, stacked_meta, user_query)


raw_image = "data/crack.jpg"

query = "Is there any crack in the pipe?"
# print(agentic_tool_analysis(query))
print(full_flow(query, raw_image))