#### VisionAgent: An Agentic Computer Vision Toolkit

### 1. Core Idea
Instead of building one fixed computer-vision pipeline, build an LLM agent that can solve arbitrary visual tasks by choosing and chaining from a library of vision skills — object detection, segmentation, OCR, depth estimation, pose estimation, captioning, inpainting, etc. The user gives a natural-language instruction plus an image; the agent plans, calls the right skill(s) in sequence, and returns an annotated image plus an explanation. The important idea is that the LLM never reads a raw image, instead given the ask of the people in form of text, it picks the right skill to do the forensic of that image and with each tool, it uncovers the hidden reasons and findings.
This reframes CV from "one model, one task" to "one agent, any task" — the same pattern you'd use for a ReAct/tool-calling LLM agent, just with vision models as the tools instead of APIs.
### 2. Why Agentic (not a hardcoded pipeline)
• Open-ended queries: "find all the people not wearing helmets and blur their faces" needs detection → segmentation → classification → editing, chained dynamically — not hardcodable in advance.
• Composability: new capability = register one more skill; the agent discovers how to use it from its description, no pipeline rewrite.
• Explainability: the agent narrates its reasoning ("I detected 3 objects, then segmented the largest one, then classified it as..."), which is valuable for a portfolio demo.
### 3. Architecture
User → Chat/Upload UI → Orchestrator Agent (LLM, tool-calling) → Skill Registry → Vision Models → Result Renderer → back to user
• Orchestrator: an LLM (Claude/GPT, tool-calling mode) running a ReAct-style loop: observe image + instruction → pick skill → get structured result → decide next step → repeat until done → summarize.
• Skill Registry: each skill is a self-contained function/microservice with a strict schema — input: {image, params} → output: {structured_result, optional_image}. The agent sees only name + description + schema (like tool definitions).
• Shared Scratchpad: intermediate outputs (boxes, masks, crops) are stored so skills can feed each other (e.g., detect → crop → segment).
• Renderer: overlays boxes/masks/labels on the image and assembles the final annotated output + natural-language answer.
### 4. Candidate Skills (v1 library)
Edge detection
OCR
Classification
Object detection
Segementation

### 5. Tech Stack
• Backend: Python, FastAPI, each skill as a route or Docker service
• Agent framework: Claude/OpenAI tool-calling, or LangGraph for explicit multi-step control
• Models: HuggingFace + Ultralytics checkpoints, run on a single GPU (or CPU-quantized for demo)
• Frontend: As of now, Steamlit for testing purposes.
• Storage: local till development, later moving to the free-tier AWS instances.
6. MVP Roadmap
1.  Week 1–2: Wrap 3 skills (edge detection, classification, OCR) behind a unified schema; test standalone.
2.  Week 3: Build the agent loop (single tool call → result → respond).
3.  Week 4: Add multi-step chaining + scratchpad (detect → crop → segment).
4.  Week 5: Add 2–3 more skills, build the UI with overlay rendering.
5.  Week 6: Polish, write up reasoning traces as the demo's key selling point, record a walkthrough video.
7. Why This Stands Out
