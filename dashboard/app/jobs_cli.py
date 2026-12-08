"""Terminal adapter for job requests handled by the existing backend owner."""

import argparse
import json
import sys
from pathlib import Path
from urllib.parse import quote

from dashboard.core import api_client


def request_file(*, request: str) -> dict:
    text = sys.stdin.read() if request == "-" else Path(request).read_text()
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("Request must be a JSON object")  # noqa: TRY004 -- input validation
    return value


def display(*, value: object, json_output: bool) -> None:
    # JSON is also the detailed human representation; lists get a compact table.
    if (
        not json_output
        and isinstance(value, dict)
        and isinstance(value.get("tasks"), list)
    ):
        for task in value["tasks"]:
            print(
                f"{task['id']}  {task['status']:<12} {task['kind']}  {task['candidate']}"
            )
        return
    print(json.dumps(value, indent=None if json_output else 2))


def list_jobs(
    *,
    api_url: str,
    request_timeout: float,
    json_output: bool,
    offset: int,
    active: bool,
) -> None:
    value = api_client.Client(url=api_url, timeout=request_timeout).request(
        path=f"jobs?offset={offset}&active={str(active).lower()}"
    )
    display(value=value, json_output=json_output)


def inspect_job(
    *, api_url: str, request_timeout: float, json_output: bool, job_id: str, suffix: str
) -> None:
    value = api_client.Client(url=api_url, timeout=request_timeout).request(
        path=f"tasks/{quote(job_id, safe='')}{suffix}"
    )
    display(value=value, json_output=json_output)


def cancel_job(
    *, api_url: str, request_timeout: float, json_output: bool, job_id: str
) -> None:
    value = api_client.Client(url=api_url, timeout=request_timeout).request(
        path=f"tasks/{quote(job_id, safe='')}/stop", body={}
    )
    display(value=value, json_output=json_output)


def preview_job(
    *,
    api_url: str,
    request_timeout: float,
    json_output: bool,
    request: str,
    save_review: Path | None,
) -> None:
    action = request_file(request=request)
    if "request" in action:
        action = action["request"]
    value = api_client.Client(url=api_url, timeout=request_timeout).request(
        path="jobs/preview", body=action
    )
    if save_review is not None:
        save_review.write_text(json.dumps(value, indent=2) + "\n")
        print(
            f"Inspect {save_review}, then explicitly submit it with jobs submit --request",
            file=sys.stderr,
        )
    display(value=value, json_output=json_output)


def submit_job(
    *, api_url: str, request_timeout: float, json_output: bool, request: str
) -> None:
    action = request_file(request=request)
    if "request" in action:
        action = action["request"]
    value = api_client.Client(url=api_url, timeout=request_timeout).request(
        path="jobs/submit", body=action
    )
    display(value=value, json_output=json_output)


def environment(
    *, api_url: str, request_timeout: float, json_output: bool, engine: str | None
) -> None:
    value = api_client.Client(url=api_url, timeout=request_timeout).request(
        path="simulations/capabilities"
    )
    if engine is not None:
        if not isinstance(value, dict):
            raise ValueError("Invalid capabilities response")
        value = {
            target: entries.get(engine)
            for target, entries in value["calculation_catalog"].items()
        }
        if not any(value.values()):
            raise ValueError(f"Unknown engine: {engine}")
    display(value=value, json_output=json_output)


def add_connection_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--api-url", default=api_client.DEFAULT_URL, help="existing backend URL"
    )
    parser.add_argument(
        "--request-timeout", type=float, default=api_client.DEFAULT_TIMEOUT
    )
    parser.add_argument(
        "--json", dest="json_output", action="store_true", help="JSON only on stdout"
    )


def add_parsers(commands: argparse._SubParsersAction) -> None:
    jobs = commands.add_parser("jobs", help="manage jobs through the active backend")
    actions = jobs.add_subparsers(required=True)
    listing = actions.add_parser("list", help="list a page of jobs (25 per page)")
    listing.add_argument("--offset", type=int, default=0)
    listing.add_argument("--active", action="store_true")
    listing.set_defaults(func=list_jobs)
    add_connection_options(listing)
    for name, suffix, description in (
        ("show", "", "inspect job state and details"),
        ("logs", "/logs", "read bounded job log tails"),
        ("results", "/results", "read scientific results and accounting"),
        ("replay", "/recipe", "print archived recipe and metadata without executing"),
        ("retry", "/retry-preview", "create a fresh review; submit explicitly"),
    ):
        child = actions.add_parser(
            name,
            help=description,
        )
        child.add_argument("job_id")
        child.set_defaults(func=inspect_job, suffix=suffix)
        add_connection_options(child)
    cancel = actions.add_parser("cancel", help="request cancellation")
    cancel.add_argument("job_id")
    cancel.set_defaults(func=cancel_job)
    add_connection_options(cancel)
    for name, function in (("preview", preview_job), ("submit", submit_job)):
        child = actions.add_parser(
            name,
            help="review a request"
            if name == "preview"
            else "submit an explicitly reviewed request",
        )
        child.add_argument("--request", required=True, help="JSON file, or - for stdin")
        if name == "preview":
            child.add_argument(
                "--save-review",
                type=Path,
                help="save request bound to this preview; does not submit",
            )
        child.set_defaults(func=function)
        add_connection_options(child)
    environments = commands.add_parser(
        "environment", help="configured capabilities; never allocates compute resources"
    )
    views = environments.add_subparsers(required=True)
    for name in ("list", "show"):
        child = views.add_parser(name)
        if name == "show":
            child.add_argument("engine")
        else:
            child.set_defaults(engine=None)
        child.set_defaults(func=environment)
        add_connection_options(child)
