import fcntl
import json
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Self, TextIO, cast

from dashboard.core import models

CHAIN_KEY = "chain"
ORDER_KEY = "slurm_order"
LOCK_SUFFIX = ".lock"
PROCESS_LOCKS: dict[str, "MutationLock"] = {}
REGISTRY_GUARDS: dict[str, threading.Lock] = {}
REGISTRY_GUARD_KEY = "mutation_locks"


class MutationLock:
    """Serialize threads and processes, retaining flock through nested entries."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.guard = threading.RLock()
        self.depth = 0
        self.descriptor: TextIO | None = None

    def __enter__(self) -> Self:
        self.guard.acquire()
        try:
            if self.depth == 0:
                self.descriptor = self.path.open("a+")
                fcntl.flock(self.descriptor.fileno(), fcntl.LOCK_EX)
            self.depth += 1
            return self
        except BaseException:
            if self.descriptor is not None:
                self.descriptor.close()
                self.descriptor = None
            self.guard.release()
            raise

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.depth -= 1
        try:
            if self.depth == 0 and self.descriptor is not None:
                self.descriptor.close()
                self.descriptor = None
        finally:
            self.guard.release()


def mutation_lock(path: Path) -> MutationLock:
    key = str(path.resolve())
    # setdefault atomically publishes one guard under CPython; construct at runtime.
    guard = REGISTRY_GUARDS.setdefault(REGISTRY_GUARD_KEY, threading.Lock())
    with guard:
        if key not in PROCESS_LOCKS:
            PROCESS_LOCKS[key] = MutationLock(Path(key + LOCK_SUFFIX))
        return PROCESS_LOCKS[key]


def now() -> str:
    return datetime.now(UTC).isoformat()


class Store:
    def __init__(self, path: Path | str, *, recover: bool = True) -> None:
        path = Path(path)
        self.mutation_lock = mutation_lock(path)
        self.lock = self.mutation_lock
        self.db = sqlite3.connect(path, check_same_thread=False)
        with self.mutation_lock:
            self.create_schema()
            if recover:
                self.recover_running()
                recovered_tasks = self.tasks()
                for batch in self.batches():
                    self.recover_batch(batch, recovered_tasks)

    def create_schema(self) -> None:
        """Keep the schema's linear SQL declarations together; no recovery runs here."""
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS tasks (id TEXT PRIMARY KEY, data TEXT NOT NULL)"
        )
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS artifacts (id TEXT PRIMARY KEY, path TEXT NOT NULL)"
        )
        self.db.execute(
            "CREATE INDEX IF NOT EXISTS task_action ON tasks (json_extract(data, '$.kind'), json_extract(data, '$.candidate'), json_extract(data, '$.system'), json_extract(data, '$.status'))"
        )
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS batches (id TEXT PRIMARY KEY, data TEXT NOT NULL)"
        )
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS settings (id TEXT PRIMARY KEY, data TEXT NOT NULL)"
        )
        for table in (
            "workflows",
            "workflow_submissions",
            "workflow_groups",
            "measurements",
        ):
            self.db.execute(
                f"CREATE TABLE IF NOT EXISTS {table} (id TEXT PRIMARY KEY, data TEXT NOT NULL)"
            )
        self.db.commit()

    def workflows(self, candidate: str) -> list[str]:
        with self.lock:
            return [
                row[0]
                for row in self.db.execute(
                    "SELECT id FROM workflows WHERE json_extract(data, '$.candidate')=? ORDER BY rowid DESC",
                    (candidate,),
                )
            ]

    def workflow(self, id: str) -> dict | None:
        with self.lock:
            row = self.db.execute(
                "SELECT data FROM workflows WHERE id=?", (id,)
            ).fetchone()
        return json.loads(row[0]) if row else None

    def workflow_children(self, id: str) -> list[str]:
        with self.lock:
            return [
                row[0]
                for row in self.db.execute(
                    "SELECT id FROM workflows WHERE json_extract(data, '$.specification.parent')=? ORDER BY rowid",
                    (id,),
                )
            ]

    def workflow_submission(self, id: str) -> str | None:
        with self.lock:
            row = self.db.execute(
                "SELECT data FROM workflow_submissions WHERE id=?",
                (id,),
            ).fetchone()
        return row[0] if row else None

    def publish_workflow(
        self,
        submission_id: str,
        workflow: dict,
        tasks: list[dict],
        artifacts: dict[str, Path],
    ) -> None:
        self.publish_workflows(submission_id, [workflow], tasks, artifacts, group=False)

    def workflow_group(self, id: str) -> list[str] | None:
        with self.lock:
            row = self.db.execute(
                "SELECT data FROM workflow_groups WHERE id=?", (id,)
            ).fetchone()
        return json.loads(row[0]) if row else None

    def publish_workflows(
        self,
        token: str,
        workflows: list[dict],
        tasks: list[dict],
        artifacts: dict[str, Path],
        *,
        group: bool,
    ) -> None:
        # Readers see the receipt, all workflows and every task after one commit.
        with self.lock, self.db:
            self.db.executemany(
                "INSERT INTO workflows VALUES (?, ?) ON CONFLICT(id) DO UPDATE SET data=excluded.data",
                [(item["id"], json.dumps(item)) for item in workflows],
            )
            if group:
                receipt = json.dumps([item["id"] for item in workflows])
                self.db.execute(
                    "INSERT INTO workflow_groups VALUES (?, ?)", (token, receipt)
                )
            else:
                self.db.execute(
                    "INSERT INTO workflow_submissions VALUES (?, ?)",
                    (token, workflows[0]["id"]),
                )
            self.db.executemany(
                "INSERT INTO tasks VALUES (?, ?)",
                [(task["id"], json.dumps(task)) for task in tasks],
            )
            self.db.executemany(
                "INSERT INTO artifacts VALUES (?, ?)",
                [(id, str(path)) for id, path in artifacts.items()],
            )

    def measurement(self, id: str) -> dict | None:
        with self.lock:
            row = self.db.execute(
                "SELECT data FROM measurements WHERE id=?", (id,)
            ).fetchone()
        return json.loads(row[0]) if row else None

    def put_measurement(self, id: str, measurement: dict) -> None:
        with self.lock, self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO measurements VALUES (?, ?)",
                (id, json.dumps(measurement)),
            )

    def matching_measurements(self, signature: str) -> list[dict]:
        with self.lock:
            rows = self.db.execute(
                "SELECT data FROM measurements WHERE json_extract(data, '$.signature')=?",
                (signature,),
            ).fetchall()
        return [json.loads(row[0]) for row in rows]

    def recover_running(self) -> None:
        # Local processes died with the server; independent Slurm jobs did not.
        for task in self.tasks():
            if task["status"] == "running" and task.get("target") != "slurm":
                self.update(
                    task["id"],
                    status="interrupted",
                    ended=now(),
                    error="Server restarted; retry explicitly",
                )

    def entry_identity(
        self, candidate: str, system: str, processes: int
    ) -> tuple[str, str, int]:
        return candidate, system, processes

    def recovery_identity(
        self, entry: dict | models.TaskRecord, batch: dict
    ) -> tuple[str, str, int]:
        return self.entry_identity(
            entry["candidate"],
            entry.get("system", batch.get("system", "candidate")),
            entry.get("processes", 1),
        )

    def batch_has_system_entries(self, batch: dict) -> bool:
        return bool(batch.get("estimate_systems")) or any(
            "system" in entry for entry in batch["entries"]
        )

    def recovered_task_entry(self, task: models.TaskRecord, batch: dict) -> dict:
        entry = {
            "candidate": task["candidate"],
            "processes": task.get("processes", 1),
            "status": "queued",
            "task_id": task["id"],
            "reason": "",
        }
        # Old batches without system fields retain their original entry schema.
        if self.batch_has_system_entries(batch):
            entry["system"] = task.get("system", batch.get("system", "candidate"))
        return entry

    def recovered_entries(self, batch: dict, tasks: list[models.TaskRecord]) -> dict:
        entries = {
            self.recovery_identity(entry, batch): entry for entry in batch["entries"]
        }
        # Tasks may have committed before their batch entry was saved.
        for task in tasks:
            if task.get("batch_id") == batch["id"]:
                entries[self.recovery_identity(task, batch)] = (
                    self.recovered_task_entry(task, batch)
                )
        return entries

    def unavailable_entry(
        self, candidate: str, system: str, processes: int, batch: dict
    ) -> dict:
        entry = {
            "candidate": candidate,
            "status": "unavailable",
            "reason": "Batch acceptance interrupted; review again",
        }
        # Legacy single-rank entries omitted both system and process count.
        if self.batch_has_system_entries(batch):
            entry.update(system=system, processes=processes)
        elif batch.get("estimate_processes"):
            entry["processes"] = processes
        return entry

    def batch_pairs(self, batch: dict) -> list[tuple[str, str, int]]:
        ranks = batch.get("estimate_processes") or [
            batch.get("resources", {}).get("cpus", 1)
        ]
        systems = batch.get("estimate_systems") or [batch.get("system", "candidate")]
        return [
            (candidate, system, rank)
            for candidate in batch["candidates"]
            for system in systems
            for rank in ranks
        ]

    def recover_batch(self, batch: dict, tasks: list[models.TaskRecord]) -> None:
        entries = self.recovered_entries(batch, tasks)
        pairs = self.batch_pairs(batch)
        # Preserve accepted work and explicitly flag entries lost during acceptance.
        for candidate, system, rank in pairs:
            identity = self.entry_identity(candidate, system, rank)
            if identity not in entries:
                entries[identity] = self.unavailable_entry(
                    candidate, system, rank, batch
                )
        batch["entries"] = [entries[pair] for pair in pairs]
        batch["accepting"] = False
        known = set(batch["task_ids"]) | {
            task["id"] for task in tasks if task.get("batch_id") == batch["id"]
        }
        batch["task_ids"] = [
            entry["task_id"]
            for entry in batch["entries"]
            if entry.get("task_id") in known
        ]
        self.put_batch(batch)

    def tasks(self) -> list[models.TaskRecord]:
        with self.lock:
            return [
                json.loads(row[0])
                for row in self.db.execute("SELECT data FROM tasks ORDER BY rowid DESC")
            ]

    def get(self, id: str) -> models.TaskRecord:
        with self.lock:
            row = self.db.execute("SELECT data FROM tasks WHERE id=?", (id,)).fetchone()
        if row is None:
            raise ValueError("Unknown task")
        return json.loads(row[0])

    def prepared(self, candidate: str, system: str) -> list[models.TaskRecord]:
        # Resolve defaults without decoding the entire history for every queued job.
        sql = "SELECT data FROM tasks WHERE json_extract(data, '$.kind')='prepare' AND json_extract(data, '$.status')='succeeded'"
        parameters = ()
        if system != "tfa":
            sql += " AND json_extract(data, '$.candidate')=?"
            parameters = (candidate,)
        with self.lock:
            return [
                json.loads(row[0])
                for row in self.db.execute(sql + " ORDER BY rowid DESC", parameters)
            ]

    def active(
        self, kind: str, candidate: str, system: str
    ) -> models.TaskRecord | None:
        with self.lock:
            row = self.db.execute(
                "SELECT data FROM tasks WHERE json_extract(data, '$.kind')=? AND json_extract(data, '$.candidate')=? AND json_extract(data, '$.system')=? AND json_extract(data, '$.status') IN ('queued', 'running') LIMIT 1",
                (kind, candidate, system),
            ).fetchone()
        return json.loads(row[0]) if row else None

    def next_queued(self) -> models.TaskRecord | None:
        with self.lock:
            row = self.db.execute(
                "SELECT data FROM tasks WHERE json_extract(data, '$.status')='queued' ORDER BY rowid LIMIT 1"
            ).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, task: dict | models.TaskRecord) -> models.TaskRecord:
        with self.lock, self.db:
            self.db.execute(
                "INSERT INTO tasks VALUES (?, ?) ON CONFLICT(id) DO UPDATE SET data=excluded.data",
                (task["id"], json.dumps(task)),
            )
        return cast(models.TaskRecord, task)

    def update(self, id: str, **values: object) -> models.TaskRecord:
        with self.lock:
            return self.put({**self.get(id), **values})

    def register(self, id: str, path: Path) -> str:
        with self.lock, self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO artifacts VALUES (?, ?)", (id, str(path))
            )
        return "/api/artifacts/" + id

    def artifact(self, id: str) -> str | None:
        with self.lock:
            row = self.db.execute(
                "SELECT path FROM artifacts WHERE id=?", (id,)
            ).fetchone()
        return row[0] if row else None

    def batches(self) -> list[dict]:
        with self.lock:
            return [
                json.loads(row[0])
                for row in self.db.execute(
                    "SELECT data FROM batches ORDER BY rowid DESC"
                )
            ]

    def batch(self, id: str) -> dict | None:
        with self.lock:
            row = self.db.execute(
                "SELECT data FROM batches WHERE id=?", (id,)
            ).fetchone()
        return json.loads(row[0]) if row else None

    def put_batch(self, batch: dict) -> dict:
        with self.lock, self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO batches VALUES (?, ?)",
                (batch["id"], json.dumps(batch)),
            )
        return batch

    def settings(self, defaults: dict) -> dict:
        with self.lock:
            row = self.db.execute(
                "SELECT data FROM settings WHERE id='queue'"
            ).fetchone()
        return {**defaults, **(json.loads(row[0]) if row else {})}

    def set_settings(self, settings: dict) -> dict:
        with self.lock, self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO settings VALUES ('queue', ?)",
                (json.dumps(settings),),
            )
        return settings

    def metadata(self, key: str, defaults: dict) -> dict:
        with self.lock:
            row = self.db.execute(
                "SELECT data FROM settings WHERE id=?", (key,)
            ).fetchone()
            return {**defaults, **(json.loads(row[0]) if row else {})}

    def set_metadata(self, key: str, value: dict) -> dict:
        with self.lock, self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO settings VALUES (?, ?)",
                (key, json.dumps(value)),
            )
        return value

    def chain(self) -> models.ChainState:
        return cast(
            models.ChainState,
            self.metadata(
                CHAIN_KEY,
                {
                    "enabled": False,
                    "paused": True,
                    "active_task_id": None,
                    "dispatcher": None,
                    "last_attempt": None,
                    "error": "",
                    "events": [],
                },
            ),
        )

    def set_chain(self, values: models.ChainUpdate) -> models.ChainState:
        with self.lock:
            return cast(
                models.ChainState,
                self.set_metadata(CHAIN_KEY, {**self.chain(), **values}),
            )

    def ordered_ids(self) -> list[str]:
        with self.lock:
            eligible = [
                task["id"]
                for task in reversed(self.tasks())
                if task["status"] == "queued"
                and task.get("target") == "slurm"
                and not task.get("scheduler")
            ]
            saved = self.metadata(ORDER_KEY, {"ids": []})["ids"]
            return [key for key in saved if key in eligible] + [
                key for key in eligible if key not in saved
            ]

    def reorder(self, ids: list[str], expected: list[str]) -> list[str]:
        with self.lock:
            if self.ordered_ids() != expected:
                raise ValueError("Queue changed; refresh before reordering")
            if len(ids) != len(set(ids)) or set(ids) != set(expected):
                raise ValueError(
                    "Order must contain every waiting Slurm task exactly once"
                )
            self.set_metadata(ORDER_KEY, {"ids": ids})
            return self.ordered_ids()

    def queued(self) -> list[models.TaskRecord]:
        with self.lock:
            tasks = [t for t in reversed(self.tasks()) if t["status"] == "queued"]
            ordered = iter(self.get(key) for key in self.ordered_ids())
            return [
                next(ordered)
                if task.get("target") == "slurm" and not task.get("scheduler")
                else task
                for task in tasks
            ]
