import json
import shutil
import sqlite3
from pathlib import Path

from dashboard.core import candidates as candidate_data
from dashboard.core.chemistry import interaction
from dashboard.core.chemistry.geometry import prepared_geometries
from dashboard.core.config import Config
from dashboard.core.jobs.persistence import now

SNAPSHOT_VERSION = 1
SNAPSHOT_DIR = "sections"
SNAPSHOT_PAGE_SIZE = 25
SNAPSHOT_TASK_FIELDS = (
    "id",
    "kind",
    "target",
    "scientific_result",
    "candidate",
    "system",
    "processes",
    "status",
    "created",
    "started",
    "ended",
    "exit_code",
    "evidence",
    "elapsed_seconds",
    "runtime",
    "resources",
    "usage",
    "image_hash",
    "version",
    "source_hash",
    "executed_input_hash",
    "pseudopotentials",
    "ram_estimate",
)


def readonly_tasks(database: Path) -> list[dict]:
    if not database.exists():
        return []
    # Export must not construct Store, whose startup recovers pending work.
    with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as db:
        return [
            json.loads(row[0])
            for row in db.execute("SELECT data FROM tasks ORDER BY rowid DESC")
        ]


def copy_diagram(config: Config, task: dict, output: Path) -> dict[str, str]:
    source = config.artifacts / task["id"] / "diagram.png"
    if (
        task["kind"] != "diagram"
        or task["status"] != "succeeded"
        or not source.exists()
    ):
        return {}
    name = task["id"] + ".png"
    shutil.copyfile(source, output / name)
    return {"diagram.png": "snapshot/" + name}


def snapshot_task(config: Config, task: dict, output: Path) -> dict:
    item = {key: task[key] for key in SNAPSHOT_TASK_FIELDS if key in task}
    item["geometries"] = prepared_geometries(
        task, lambda name: config.artifacts / task["id"] / name
    )
    item["artifacts"] = copy_diagram(config, task, output)
    return item


def export(config: Config, output: Path | str) -> dict:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    tasks = [
        snapshot_task(config, task, output)
        for task in readonly_tasks(config.artifacts / "tasks.sqlite")
    ]
    data = {
        "mode": "snapshot",
        "pf4_reference": interaction.pf4_reference(),
        "timestamp": now(),
        "candidates": candidate_data.load(),
        "reference": candidate_data.TFA,
        "tasks": tasks,
    }
    (output / "data.json").write_text(json.dumps(data, indent=2))
    write_sections(output, data)
    return data


def write_section(output: Path, path: str, payload: object) -> None:
    destination = output / SNAPSHOT_DIR / (path + ".json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, separators=(",", ":")))


def write_sections(output: Path, data: dict) -> None:
    write_section(
        output,
        "overview",
        {
            "candidate_count": len(data["candidates"]),
            "environment": "Read-only snapshot",
            "workflows": [],
        },
    )
    benchmark = data.get("pf4_reference")
    if benchmark:
        benchmark = {"experimental": interaction.experimental_pf4(), **benchmark}
    write_section(output, "benchmarks/pf4", benchmark)
    write_section(
        output,
        "candidates",
        {
            **{
                key: data[key]
                for key in ("mode", "candidates", "reference", "timestamp")
                if key in data
            },
            "tasks": [
                task
                for task in data["tasks"]
                if task["kind"] in ("diagram", "prepare", "estimate_ram")
            ],
        },
    )
    write_candidate_sections(output, data)
    write_jobs_sections(output, data["tasks"])
    (output / "manifest.json").write_text(
        json.dumps(
            {
                "version": SNAPSHOT_VERSION,
                "directory": SNAPSHOT_DIR,
                "task_count": len(data["tasks"]),
            }
        )
    )


def write_candidate_sections(output: Path, data: dict) -> None:
    histories: dict[str, list[dict]] = {}
    for task in data["tasks"]:
        histories.setdefault(task["candidate"], []).append(task)
    for candidate in [*data["candidates"], data["reference"]]:
        path = f"candidates/{candidate['id']}"
        history = histories.get(candidate["id"], [])
        structure = [
            task
            for task in history
            if task["kind"] in ("prepare", "diagram") and task["status"] == "succeeded"
        ]
        write_section(output, path, candidate)
        write_section(output, path + "/history", history)
        write_section(output, path + "/structure", structure)


def write_jobs_sections(output: Path, tasks: list[dict]) -> None:
    for offset in range(0, len(tasks), SNAPSHOT_PAGE_SIZE):
        summaries = []
        for task in tasks[offset : offset + SNAPSHOT_PAGE_SIZE]:
            keys = ("id", "candidate", "kind", "system", "status", "target")
            summaries.append(
                {key: task.get(key) for key in keys}
                | {
                    "accepted": (task.get("scientific_result") or {}).get("accepted"),
                }
            )
            write_section(output, f"tasks/{task['id']}", task)
        write_section(output, f"jobs/{offset}", {"workflows": [], "tasks": summaries})


def export_existing(*, output: Path) -> None:
    """Split the checked-in snapshot for static hosting without a job database."""
    write_sections(output, json.loads((output / "data.json").read_text()))
