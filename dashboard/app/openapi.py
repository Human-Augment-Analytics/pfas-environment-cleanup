"""Print the dashboard API schema without constructing a job manager."""

import json

from fastapi import FastAPI

from dashboard.app import server


def main() -> None:
    app = FastAPI()
    app.include_router(server.get_router())
    print(json.dumps(app.openapi(), indent=2))


if __name__ == "__main__":
    main()
