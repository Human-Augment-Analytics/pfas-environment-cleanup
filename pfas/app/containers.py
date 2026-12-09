"""Human-readable container management at the PFAS CLI boundary."""

import argparse
import json
import shlex
import sys
from dataclasses import asdict

from pfas.app import completion
from pfas.core import containers


def add_parsers(groups: argparse._SubParsersAction) -> None:
    commands = groups.add_parser(
        "containers", help="Inspect and build local engine images"
    ).add_subparsers(required=True)
    status_parser = commands.add_parser(
        "status", help="Verify local container build inputs"
    )
    status_parser.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    status_parser.set_defaults(func=status)
    build_parser = commands.add_parser(
        "build", help="Build explicitly; never install software"
    )
    build_parser.add_argument(
        "engine", nargs="?"
    ).completer = completion.container_names
    build_parser.add_argument(
        "--outdated",
        action="store_true",
        help="Build missing/outdated standalone images",
    )
    build_parser.add_argument(
        "--sudo", action="store_true", help="Use sudo instead of fakeroot"
    )
    build_parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild current named images; authorize rebuilding unverified images",
    )
    build_parser.add_argument(
        "--command-only",
        action="store_true",
        help="Print build commands without building",
    )
    build_parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help=f"Concurrent builds, 1–{containers.MAX_WORKERS} (default: 1)",
    )
    build_parser.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    build_parser.set_defaults(func=build)


def status(*, json_output: bool = False) -> int:
    inventory = [
        containers.status(container=item)
        for item in containers.discover(root=containers.repository_root())
    ]
    if json_output:
        print(json.dumps([asdict(item) for item in inventory], indent=2))
    else:
        print(_table(inventory=inventory))
    return 0


def _table(*, inventory: list[containers.Status]) -> str:
    rows = [["Engine", "Image", "Size", "Build date", "Status", "Reason"]]
    for item in inventory:
        size = "—" if item.size is None else f"{item.size / (1024 * 1024):.1f} MiB"
        rows.append(
            [
                item.engine,
                item.image,
                size,
                item.built_at or "—",
                item.status,
                item.reason,
            ]
        )
    widths = [max(len(row[column]) for row in rows) for column in range(len(rows[0]))]
    return "\n".join(
        "  ".join(
            value.ljust(width) for value, width in zip(row, widths, strict=True)
        ).rstrip()
        for row in rows
    )


def _select(
    *,
    available: list[containers.Container],
    engine: str | None,
    outdated: bool,
    force: bool,
) -> tuple[list[containers.Container], list[containers.Status]]:
    if bool(engine) == outdated:
        raise ValueError("Supply one engine or --outdated")
    if engine:
        selected = [item for item in available if item.engine == engine]
        if not selected:
            raise ValueError(f"Unknown standalone engine: {engine}")
        return selected, [containers.status(container=item) for item in selected]
    inventory = [containers.status(container=item) for item in available]
    eligible = {
        containers.MISSING,
        containers.OUTDATED,
        containers.MISSING_DEPENDENCY,
    }
    if force:
        eligible.add(containers.UNVERIFIED)
    return (
        [
            item
            for item, report in zip(available, inventory, strict=True)
            if report.status in eligible
        ],
        inventory,
    )


def _show_plan(
    *, selected: list[containers.Container], inventory: list[containers.Status]
) -> None:
    for report in inventory:
        if report.engine in {item.engine for item in selected}:
            print(
                f"Build {report.engine}: {report.status}. {report.reason}",
                file=sys.stderr,
            )
        elif report.status == containers.UNVERIFIED:
            print(
                f"Unverified {report.engine}: {report.reason}. Use build {report.engine} --force to authorize rebuilding.",
                file=sys.stderr,
            )
        else:
            print(f"Skip {report.engine}: {report.status}", file=sys.stderr)


def build(
    *,
    engine: str | None,
    outdated: bool,
    sudo: bool,
    force: bool,
    command_only: bool,
    workers: int,
    json_output: bool = False,
) -> int:
    if not 1 <= workers <= containers.MAX_WORKERS:
        raise ValueError(f"workers must be between 1 and {containers.MAX_WORKERS}")
    if command_only and json_output:
        raise ValueError("--command-only prints shell commands; omit --json")
    available = containers.discover(root=containers.repository_root())
    selected, inventory = _select(
        available=available, engine=engine, outdated=outdated, force=force
    )
    _show_plan(selected=selected, inventory=inventory)
    if command_only:
        return _print_commands(selected=selected, sudo=sudo, force=force)
    results = containers.build_many(
        containers=selected, sudo=sudo, force=force, workers=workers
    )
    return _build_summary(results=results, inventory=inventory, json_output=json_output)


def _print_commands(
    *, selected: list[containers.Container], sudo: bool, force: bool
) -> int:
    for item in selected:
        state = containers.status(container=item)
        if state.status == containers.CURRENT and not force:
            continue
        containers.validate_dependencies(container=item)
        command = containers.build_command(container=item, sudo=sudo)
        print(f"cd -- {shlex.quote(str(item.root))} && {shlex.join(command)}")
    return 0


def _build_summary(
    *,
    results: list[containers.BuildResult],
    inventory: list[containers.Status],
    json_output: bool,
) -> int:
    failed = sum(result.outcome == containers.BUILD_FAILED for result in results)
    if json_output:
        print(
            json.dumps(
                {
                    "results": [asdict(result) for result in results],
                    "inventory": [asdict(item) for item in inventory],
                    "failed": failed,
                },
                indent=2,
            )
        )
    else:
        for result in results:
            print(
                f"{result.engine}: {result.outcome}"
                + (f" — {result.reason}" if result.reason else "")
            )
        built = sum(result.outcome == containers.BUILD_SUCCEEDED for result in results)
        print(
            f"Summary: {built} built, {failed} failed, {len(results) - built - failed} skipped; {len(inventory) - len(results)} not selected."
        )
    return 1 if failed else 0
