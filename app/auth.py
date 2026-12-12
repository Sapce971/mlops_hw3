"""Resolve opaque bearer tokens in both HTTP services."""

import os
import secrets
from typing import Annotated

from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .runtime import CURRENT

bearer = HTTPBearer(auto_error=False)


def token_user(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
) -> str:
    token = credentials.credentials.encode() if credentials else b""
    users = [
        name.removeprefix("TOKEN_").lower()
        for name, value in os.environ.items()
        if name.startswith("TOKEN_") and value and secrets.compare_digest(value.encode(), token)
    ]
    if len(users) != 1:
        raise HTTPException(401, "Invalid token", headers={"WWW-Authenticate": "Bearer"})
    if request.query_params:
        raise HTTPException(422, "Unexpected query parameters")
    if run := CURRENT.get():
        run.user = users[0]
    return users[0]


TokenUser = Annotated[str, Depends(token_user)]
