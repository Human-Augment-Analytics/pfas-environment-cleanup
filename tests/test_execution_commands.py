"""Pure composition plus lightweight local shell fixtures, with no HPC software."""

import dataclasses
import json
import shlex
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from engine_cli import core, metadata
from engines.core import command_builders as engines

SPECIAL = "spaces ' \" $HOME ; $(false) | &"


def run(argv: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, text=True, capture_output=True, check=False)


def test_native_workdir_environment_and_boundaries(tmp_path: Path) -> None:
    argv = [
        sys.executable,
        "-c",
        "import os,sys,json; print(json.dumps([os.getcwd(),os.getenv('VALUE'),sys.argv[1:]]))",
        SPECIAL,
        "",
    ]
    command = core.build_command(argv=argv, workdir=tmp_path, env={"VALUE": SPECIAL})
    result = run(command)
    assert result.returncode == 0
    assert json.loads(result.stdout) == [str(tmp_path), SPECIAL, [SPECIAL, ""]]
    assert core.native_command(argv=["true"]) == ["true"]
    assert core.native_command(argv=["true"], env={"A": "a b"}) == [
        "env",
        "--",
        "A=a b",
        "true",
    ]
    assert (
        run(core.native_command(argv=["true"], workdir=tmp_path / "missing")).returncode
        != 0
    )


def test_modules_same_environment_and_failure(tmp_path: Path) -> None:
    init = tmp_path / "module ' init.sh"
    init.write_text(
        'module() { if [ "$1" = purge ]; then export STACK=purged; else export STACK="$2"; fi; }\n'
    )
    argv = [sys.executable, "-c", "import os; print(os.environ['STACK'])"]
    command = core.build_command(
        argv=argv,
        workdir=tmp_path,
        modules=core.ModuleArgs(modules=(SPECIAL,), init_script=init),
    )
    assert run(command).stdout.strip() == SPECIAL
    init.write_text("module() { return 42; }\n")
    marker = tmp_path / "should-not-exist"
    for modules in ((), ("bad",)):
        command = core.load_modules_command(
            argv=["touch", str(marker)], modules=modules, init_script=init
        )
        assert run(command).returncode != 0
        assert not marker.exists()
    assert (
        run(
            core.load_modules_command(
                argv=["true"], modules=(), init_script=tmp_path / "missing"
            )
        ).returncode
        != 0
    )
    assert core.load_modules_command(argv=["true"], modules=(), purge=False) == ["true"]


def test_order_and_resource_inheritance(tmp_path: Path) -> None:
    native = ["tool", SPECIAL, ""]
    image = core.ApptainerArgs(
        image=tmp_path / "custom image.sif",
        executable="/custom/apptainer",
        binds=("/data:/data:ro",),
    )
    modules = core.ModuleArgs(modules=("compiler",), purge=False)
    step = core.SrunArgs()
    batch = core.SbatchArgs(ntasks=2, cpus_per_task=8, mem="16G", time="02:00:00")
    command = core.build_command(
        argv=native,
        workdir=tmp_path,
        env={"OMP_NUM_THREADS": "8"},
        apptainer=image,
        modules=modules,
        srun=step,
        sbatch=batch,
    )
    inner = core.apptainer_command(
        argv=native,
        image=str(image.image),
        workdir=str(tmp_path),
        env={"OMP_NUM_THREADS": "8"},
        executable=image.executable,
        binds=image.binds,
    )
    launched = core.srun_command(argv=inner)
    assert command == core.sbatch_command(
        argv=core.load_modules_command(argv=launched, **dataclasses.asdict(modules)),
        **dataclasses.asdict(batch),
    )
    assert launched[:3] == ["srun", "--exact", "--"]
    assert "--ntasks" not in shlex.join(launched)
    assert shlex.split(command[-1])[0] == "bash"
    assert core.build_command(
        argv=native, workdir=tmp_path, apptainer=image
    ) == core.apptainer_command(
        argv=native,
        image=str(image.image),
        workdir=str(tmp_path),
        executable=image.executable,
        binds=image.binds,
    )


@pytest.mark.parametrize(
    "step", [core.SrunArgs(ntasks=3), core.SrunArgs(cpus_per_task=9)]
)
def test_conflicting_resources(tmp_path: Path, step: core.SrunArgs) -> None:
    with pytest.raises(ValueError, match="exceeds"):
        core.build_command(
            argv=["true"],
            workdir=tmp_path,
            srun=step,
            sbatch=core.SbatchArgs(ntasks=2, cpus_per_task=8),
        )


def test_srun_and_sbatch() -> None:
    assert core.srun_command(
        argv=["tool", ""], ntasks=2, cpus_per_task=4, mpi="pmix", exact=False
    ) == ["srun", "--ntasks=2", "--cpus-per-task=4", "--mpi=pmix", "--", "tool", ""]
    assert core.sbatch_command(
        argv=["tool", SPECIAL], partition="cpu", account="acct", qos="normal"
    )[-1] == shlex.join(["tool", SPECIAL])
    assert core.slurm_command is core.sbatch_command
    assert (
        core.apptainer_build(image="a", definition="b", executable="custom")[0]
        == "custom"
    )
    assert (
        core.apptainer_pull(image="a", uri="docker://a", executable="custom")[0]
        == "custom"
    )


@pytest.mark.parametrize(
    "kwargs", [{"ntasks": 0}, {"cpus_per_task": True}, {"mpi": "bad mpi"}]
)
def test_invalid_srun(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        core.srun_command(argv=["true"], **kwargs)  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize("env", [{"A-B": "x"}, {"A": "\0"}])
def test_invalid_environment(tmp_path: Path, env: dict[str, str]) -> None:
    for image in (None, core.ApptainerArgs(image=tmp_path / "a.sif")):
        with pytest.raises(ValueError):
            core.build_command(
                argv=["true"], workdir=tmp_path, env=env, apptainer=image
            )


def test_all_executable_overrides(tmp_path: Path) -> None:
    builders = [
        engines.ORCACommandBuilder(input_file=tmp_path),
        engines.XTBCommandBuilder(input_file=tmp_path),
        engines.QuantumESPRESSOCommandBuilder(input_file=tmp_path, pseudopotentials=()),
        engines.CP2KCommandBuilder(
            input_file=tmp_path, basis_file=tmp_path, potential_file=tmp_path
        ),
        engines.CRESTCommandBuilder(input_file=tmp_path),
        engines.CENSOCommandBuilder(input_file=tmp_path, config_file=tmp_path),
        engines.PySCFCommandBuilder(driver=tmp_path, inputs=()),
    ]
    for builder in builders:
        overridden = dataclasses.replace(builder, executable="/custom path/tool")
        assert overridden.get_command()[0] == "/custom path/tool"
        assert "/custom path/tool" in shlex.join(overridden.get_availability_command())
        version = overridden.get_version_command()
        assert version is None or version[0] == "/custom path/tool"
    censo = dataclasses.replace(
        builders[5], xtb_executable="/native/xtb", orca_executable="/native/orca"
    )
    assert "/native/orca" in shlex.join(censo.get_availability_command())
    assert "/native/xtb" in shlex.join(censo.get_availability_command())


def test_general_probes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    builder = engines.XTBCommandBuilder(input_file=tmp_path, executable="/custom/xtb")
    mocked = Mock(
        return_value=subprocess.CompletedProcess([], 0, "xtb version 6.7.1", "")
    )
    monkeypatch.setattr(subprocess, "run", mocked)
    modules = core.ModuleArgs(modules=("xtb",), init_script=Path("/site/init"))
    assert core.is_available(builder=builder)
    assert mocked.call_args.args[0][0] == "/bin/sh"
    assert core.get_version(builder=builder, modules=modules) == "6.7.1"
    assert mocked.call_args.args[0][0] == "bash"
    image = tmp_path / "custom.sif"
    image.touch()
    assert core.is_available(
        builder=builder,
        modules=modules,
        apptainer=core.ApptainerArgs(image=image, executable="custom-app"),
    )
    assert "custom-app" in mocked.call_args.args[0][-1]
    assert mocked.call_args.kwargs["timeout"] == core.PROBE_TIMEOUT_SECONDS
    assert "srun" not in mocked.call_args.args[0][-1]


def test_metadata_actual_environment_and_serialization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOADEDMODULES", "compiler:mpi:engine")
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    image = tmp_path / "actual.sif"
    image.write_bytes(b"actual image")
    report = metadata.collect_metadata(
        engine="python",
        native_argv=[sys.executable],
        execution_argv=["planned"],
        inputs=(image,),
        image=image,
    )
    report["intended"] = {"image": image, "modules": ["engine"]}
    output = tmp_path / "metadata.json"
    metadata.save_metadata(path=output, metadata=report)
    saved = json.loads(output.read_text())
    observed = saved["observed"]
    assert observed["loaded_modules"] == ["compiler", "mpi", "engine"]
    assert observed["environment"]["SLURM_JOB_ID"] == "123"
    assert observed["image"]["sha256"] == metadata.file_sha256(path=image)
    assert observed["version"] is None
    assert saved["intended"]["image"] == str(image)
    with pytest.raises(TypeError):
        metadata.save_metadata(path=output, metadata={"unsupported": object()})


def test_notebook_default_and_compute_observer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run the actual notebook, then its staged observer against a fake CP2K."""
    import contextlib
    import io
    import os

    notebook = json.loads(Path("engines/sketch/example.ipynb").read_text())
    scope: dict[str, object] = {}
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            for cell in notebook["cells"]:
                source = "".join(cell["source"])
                if (
                    cell["cell_type"] == "code"
                    and source.strip() != "scratch.cleanup()"
                ):
                    exec(compile(source, "example.ipynb", "exec"), scope)  # noqa: S102 -- execute trusted repository notebook
        fake = tmp_path / "cp2k"
        fake.write_text(
            '#!/bin/sh\nif [ "$1" = --version ]; then echo "CP2K version 2024.1"; else echo calculated; fi\n'
        )
        fake.chmod(0o755)
        monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
        result = run(
            core.build_command(
                argv=[sys.executable, "observe_then_run.py"], workdir=scope["workdir"]
            )
        )  # ty: ignore[invalid-argument-type]
        assert result.returncode == 0, result.stderr
        observed = json.loads(
            (scope["workdir"] / "calculation-environment.json").read_text()
        )["observed"]  # ty: ignore[unsupported-operator]
        assert observed["version"] == "2024.1"
        assert observed["resolved_executable"] == str(fake)
        assert "calculated" in result.stdout
    finally:
        if "scratch" in scope:
            scope["scratch"].cleanup()  # ty: ignore[unresolved-attribute]


def test_censo_native_dependency_config(tmp_path: Path) -> None:
    source = tmp_path / "source.xyz"
    source.write_text("prepared geometry")
    config = tmp_path / "censo.ini"
    config.write_text("[paths]\nxtb = /native/xtb\norca = /native/orca\n")
    builder = engines.CENSOCommandBuilder(
        input_file=source,
        config_file=config,
        xtb_executable="/native/xtb",
        orca_executable="/native/orca",
    )
    builder.prepare_workdir(workdir=tmp_path / "valid")
    config.write_text("[paths]\nxtb = /container/xtb\norca = /container/orca\n")
    with pytest.raises(ValueError, match="must match"):
        builder.prepare_workdir(workdir=tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()


def test_module_load_failure_and_missing_initialization(tmp_path: Path) -> None:
    init = tmp_path / "init.sh"
    init.write_text(
        'module() { if [ "$1" = purge ]; then return 0; else return 17; fi; }\n'
    )
    marker = tmp_path / "not-run"
    command = core.load_modules_command(
        argv=["touch", str(marker)], modules=("missing",), init_script=init
    )
    assert run(command).returncode == 17
    assert not marker.exists()
    init.write_text("false\n")
    assert (
        run(
            core.load_modules_command(
                argv=["touch", str(marker)], modules=(), init_script=init
            )
        ).returncode
        != 0
    )
    assert not marker.exists()


def test_cli_sbatch_alias() -> None:
    result = run(
        [
            sys.executable,
            "-m",
            "engine_cli",
            "sbatch-command",
            "--ntasks",
            "2",
            "--",
            "printf",
            SPECIAL,
        ]
    )
    assert result.returncode == 0
    assert shlex.split(result.stdout) == core.sbatch_command(
        argv=["printf", SPECIAL], ntasks=2
    )


def test_batch_shell_roundtrip_with_fake_slurm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise nested sbatch/module/srun shells using trivial stand-in executables."""
    import os

    for name, script in {
        "sbatch": 'while [ "$1" != --wrap ]; do shift; done\nshift\nexec /bin/sh -c "$1"\n',
        "srun": 'while [ "$1" != -- ]; do shift; done\nshift\nexec "$@"\n',
    }.items():
        path = tmp_path / name
        path.write_text("#!/bin/sh\n" + script)
        path.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    init = tmp_path / "modules.sh"
    init.write_text("module() { export MODULE_SEEN=yes; }\n")
    argv = [
        sys.executable,
        "-c",
        "import json,os,sys; print(json.dumps([os.getcwd(),os.environ['MODULE_SEEN'],os.environ['VALUE'],sys.argv[1:]]))",
        SPECIAL,
        "",
    ]
    command = core.build_command(
        argv=argv,
        workdir=tmp_path,
        env={"VALUE": SPECIAL},
        modules=core.ModuleArgs(modules=("compiler",), init_script=init),
        srun=core.SrunArgs(),
        sbatch=core.SbatchArgs(cpus_per_task=8),
    )
    result = run(command)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == [str(tmp_path), "yes", SPECIAL, [SPECIAL, ""]]
