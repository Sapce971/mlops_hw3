from fastapi import FastAPI

app = FastAPI(title="NimbusDesk Agent")


@app.get("/health")
def health():
    return {"service": "agent", "status": "ok"}
