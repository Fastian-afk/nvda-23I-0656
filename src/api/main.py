import os
from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.agent.lifecycle import Runtime
from src.api.routes import create_router


runtime = Runtime()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global runtime
    runtime.start()
    app.state.runtime = runtime
    yield
    if runtime.thread:
        runtime.thread.join(timeout=0.1)


app = FastAPI(title="NVDA Market Intelligence", lifespan=lifespan)


app.include_router(create_router(runtime))
