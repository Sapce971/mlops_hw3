"""Prepare local secrets once, preserving configuration across restarts."""

import os
import secrets
from pathlib import Path


def main():
    lines = Path(".env.example").read_text(encoding="utf-8").splitlines()
    for index, line in enumerate(lines):
        if line.startswith(("POSTGRES_PASSWORD=", "TOKEN_")):
            key = line.split("=", 1)[0]
            lines[index] = f"{key}={secrets.token_hex(32)}"

    try:
        fd = os.open(".env", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        return
    with os.fdopen(fd, "w", encoding="utf-8") as output:
        output.write("\n".join(lines) + "\n")
    print("Created .env with local credentials")


if __name__ == "__main__":
    main()
