from fastapi import FastAPI

app = FastAPI(title="NimbusDesk Domain API")


@app.get("/health")
def health():
    return {"service": "domain", "status": "ok"}
