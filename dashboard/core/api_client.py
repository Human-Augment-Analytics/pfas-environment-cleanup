"""Small standard-library client for the single backend owner; no queue side effects."""

import json
from dataclasses import dataclass
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

DEFAULT_URL = "http://127.0.0.1:8000"
DEFAULT_TIMEOUT = 30.0


@dataclass(frozen=True, kw_only=True)
class Client:
    url: str = DEFAULT_URL
    timeout: float = DEFAULT_TIMEOUT

    def request(self, *, path: str, body: dict | None = None) -> object:
        """Return decoded API data or raise a useful ordinary exception."""
        if self.timeout <= 0:
            raise ValueError("API timeout must be positive")
        payload = json.dumps(body).encode() if body is not None else None
        request = Request(
            self.url.rstrip("/") + "/api/" + path,
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                return json.load(response)
        except HTTPError as error:
            detail = error.read().decode(errors="replace")
            raise ValueError(f"Backend HTTP {error.code}: {detail}") from error
        except (URLError, TimeoutError) as error:
            raise ValueError(f"Cannot reach backend at {self.url}: {error}") from error
