
from fastapi import FastAPI
import agent

root_api = "/api/v1"

app = FastAPI(title="Agentic Computer Vision")

app.include_router(agent.router, prefix=root_api)
