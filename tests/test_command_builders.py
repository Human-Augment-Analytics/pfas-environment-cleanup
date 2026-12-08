"""Standalone builders and bounded probes require no scientific installation."""

import dataclasses
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from engine_cli import core
from engines.core import command_builders as engines


@pytest.fixture
def builders(tmp_path: Path) -> list[core.ApptainerCommandBuilder]:
    source = tmp_path / "source"
    source.write_text("prepared scientific input")
    return [
        engines.ORCACommandBuilder(input_file=source),
        engines.XTBCommandBuilder(input_file=source),
        engines.QuantumESPRESSOCommandBuilder(input_file=source, pseudopotentials=()),
        engines.CP2KCommandBuilder(
            input_file=source, basis_file=source, potential_file=source
        ),
        engines.CRESTCommandBuilder(input_file=source),
        engines.CENSOCommandBuilder(input_file=source, config_file=source),
        engines.PySCFCommandBuilder(driver=source, inputs=()),
    ]


def test_native_commands(builders: list[core.ApptainerCommandBuilder]) -> None:
    assert [builder.get_command() for builder in builders] == [
        ["/opt/orca/orca", "input.in"],
        [
            "xtb",
            "source.xyz",
            "--sp",
            "--gfn",
            "2",
            "--parallel",
            "1",
            "--chrg",
            "0",
            "--uhf",
            "0",
        ],
        ["pw.x", "-in", "input.in"],
        ["cp2k", "-i", "input.in"],
        ["crest", "source.xyz", "--gfn2", "-T", "1", "--chrg", "0", "--uhf", "0"],
        [
            "censo",
            "-i",
            "source.xyz",
            "--refinement",
            "--inprc",
            "censo.ini",
            "--maxcores",
            "1",
            "--omp-min",
            "1",
            "-c",
            "0",
            "-u",
            "0",
        ],
        ["python", "-I", "pyscf_calculation.py"],
    ]


def test_protocol_and_preparation(
    builders: list[core.ApptainerCommandBuilder], tmp_path: Path
) -> None:
    expected = [
        {"input.in"},
        {"source.xyz"},
        {"input.in"},
        {"input.in", "basis.dat", "potential.dat"},
        {"source.xyz"},
        {"source.xyz", "censo.ini"},
        {"pyscf_calculation.py"},
    ]
    for index, (builder, filenames) in enumerate(zip(builders, expected, strict=True)):
        assert isinstance(builder, core.ApptainerCommandBuilder)
        assert dataclasses.is_dataclass(builder)
        with pytest.raises(dataclasses.FrozenInstanceError):
            builder.cpus = 2  # ty: ignore[invalid-assignment]
        workdir = builder.prepare_workdir(workdir=tmp_path / str(index))
        assert workdir.is_absolute()
        assert {path.name for path in workdir.iterdir()} == filenames
        assert all(
            path.read_text() == "prepared scientific input"
            for path in workdir.iterdir()
        )
        with pytest.raises(FileExistsError):
            builder.prepare_workdir(workdir=workdir)


def test_dependencies_and_collisions(tmp_path: Path) -> None:
    deck = tmp_path / "deck.in"
    deck.write_text("deck")
    pseudo = tmp_path / "H.UPF"
    pseudo.write_text("pseudo")
    builder = engines.QuantumESPRESSOCommandBuilder(
        input_file=deck, pseudopotentials=(pseudo,)
    )
    workdir = builder.prepare_workdir(workdir=tmp_path / "qe")
    assert (workdir / pseudo.name).read_text() == "pseudo"
    duplicate = engines.PySCFCommandBuilder(driver=deck, inputs=(deck, deck))
    with pytest.raises(ValueError, match="unique"):
        duplicate.prepare_workdir(workdir=tmp_path / "duplicate")
    assert not (tmp_path / "duplicate").exists()
    missing = engines.CP2KCommandBuilder(
        input_file=deck, basis_file=pseudo, potential_file=tmp_path / "missing"
    )
    with pytest.raises(FileNotFoundError):
        missing.prepare_workdir(workdir=tmp_path / "missing-work")
    assert not (tmp_path / "missing-work").exists()


def test_no_overwrite_or_symlink(tmp_path: Path) -> None:
    source = tmp_path / "source.xyz"
    source.write_text("source")
    builder = engines.XTBCommandBuilder(input_file=source)
    workdir = tmp_path / "results"
    workdir.mkdir()
    result = workdir / "energy.txt"
    result.write_text("important result")
    with pytest.raises(FileExistsError):
        builder.prepare_workdir(workdir=workdir)
    assert result.read_text() == "important result"
    link = tmp_path / "link"
    link.symlink_to(workdir, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        builder.prepare_workdir(workdir=link)


def test_options_and_environment(tmp_path: Path) -> None:
    builder = engines.CRESTCommandBuilder(
        input_file=tmp_path / "missing", cpus=4, charge=-1, multiplicity=3, quick=True
    )
    assert builder.get_command() == [
        "crest",
        "source.xyz",
        "--gfn2",
        "-T",
        "4",
        "--gbsa",
        "water",
        "-quick",
        "-mdlen",
        "1.0",
        "--chrg",
        "-1",
        "--uhf",
        "2",
    ]
    assert builder.get_environment() == {
        "OMP_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "4",
        "NUMEXPR_NUM_THREADS": "4",
    }
    censo = engines.CENSOCommandBuilder(
        input_file=tmp_path, config_file=tmp_path, cpus=8
    )
    assert set(censo.get_environment().values()) == {"1"}
    with pytest.raises(ValueError):
        engines.ORCACommandBuilder(input_file=tmp_path, cpus=0)
    with pytest.raises(ValueError):
        engines.XTBCommandBuilder(input_file=tmp_path, multiplicity=False)


def test_composition_is_pure(
    builders: list[core.ApptainerCommandBuilder],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    forbidden = Mock(side_effect=AssertionError("Unexpected I/O"))
    monkeypatch.setattr(subprocess, "run", forbidden)
    monkeypatch.setattr(Path, "mkdir", forbidden)
    monkeypatch.setattr(Path, "open", forbidden)
    monkeypatch.setattr(Path, "is_file", forbidden)
    for builder in builders:
        assert core.apptainer_command_from_builder(
            builder=builder, workdir=tmp_path, container_dir=tmp_path
        ) == core.apptainer_command(
            argv=builder.get_command(),
            image=str(tmp_path / builder.IMAGE),
            workdir=str(tmp_path),
            env=builder.get_environment(),
            cleanenv=True,
        )
        assert core.apptainer_build_from_builder(
            builder=builder, container_dir=tmp_path, fakeroot=True
        ) == [
            "apptainer",
            "build",
            "--fakeroot",
            str(tmp_path / builder.IMAGE),
            str(tmp_path / builder.DEFINITION),
        ]
    forbidden.assert_not_called()


@pytest.mark.parametrize(
    "index,output,version",
    [
        (0, "ORCA 6.1", None),
        (1, "* xtb version 6.7.1 (abc)", "6.7.1"),
        (2, "Program PWSCF v.7.6 starts", "7.6"),
        (3, "CP2K version 2024.1", "2024.1"),
        (4, "Version 3.0.2", "3.0.2"),
        (5, "CENSO version 3.0.8", "3.0.8"),
        (6, "2.15.1\n", "2.15.1"),
    ],
)
def test_versions(
    builders: list[core.ApptainerCommandBuilder],
    index: int,
    output: str,
    version: str | None,
) -> None:
    assert builders[index].parse_version(output=output) == version
    assert builders[index].parse_version(output="unrecognized") is None


def test_missing_images(
    builders: list[core.ApptainerCommandBuilder],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = Mock()
    monkeypatch.setattr(subprocess, "run", run)
    for builder in builders:
        assert not core.image_exists(builder=builder, container_dir=tmp_path)
        assert not core.is_available(builder=builder, container_dir=tmp_path)
        assert core.get_version(builder=builder, container_dir=tmp_path) is None
    run.assert_not_called()


def test_probes(
    builders: list[core.ApptainerCommandBuilder],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    builder = builders[1]
    (tmp_path / builder.IMAGE).touch()
    run = Mock(return_value=subprocess.CompletedProcess([], 0, "", "xtb version 6.7.1"))
    monkeypatch.setattr(subprocess, "run", run)
    assert core.image_exists(builder=builder, container_dir=tmp_path)
    assert core.is_available(builder=builder, container_dir=tmp_path)
    assert core.get_version(builder=builder, container_dir=tmp_path) == "6.7.1"
    assert run.call_args.kwargs["timeout"] == core.PROBE_TIMEOUT_SECONDS
    assert run.call_args.kwargs["capture_output"]
    assert not Path(run.call_args.kwargs["cwd"]).exists()
    assert run.call_args.args[0][-2:] == ["xtb", "--version"]
    run.return_value = subprocess.CompletedProcess([], 0, "unrecognized", "")
    assert core.is_available(builder=builder, container_dir=tmp_path)
    assert core.get_version(builder=builder, container_dir=tmp_path) is None


@pytest.mark.parametrize(
    "failure",
    [
        FileNotFoundError("apptainer"),
        subprocess.TimeoutExpired("probe", 15),
        subprocess.CompletedProcess([], 127, "", "missing executable"),
    ],
)
def test_probe_failure(
    builders: list[core.ApptainerCommandBuilder],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: object,
) -> None:
    builder = builders[1]
    (tmp_path / builder.IMAGE).touch()
    run = (
        Mock(side_effect=failure)
        if isinstance(failure, Exception)
        else Mock(return_value=failure)
    )
    monkeypatch.setattr(subprocess, "run", run)
    with pytest.warns(RuntimeWarning):
        assert not core.is_available(builder=builder, container_dir=tmp_path)
    with pytest.warns(RuntimeWarning):
        assert core.get_version(builder=builder, container_dir=tmp_path) is None


def test_unsupported_version(
    builders: list[core.ApptainerCommandBuilder],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    orca = builders[0]
    (tmp_path / orca.IMAGE).touch()
    run = Mock(return_value=subprocess.CompletedProcess([], 0, "", ""))
    monkeypatch.setattr(subprocess, "run", run)
    assert core.get_version(builder=orca, container_dir=tmp_path) is None
    run.assert_not_called()
    assert core.is_available(builder=orca, container_dir=tmp_path)
    assert "xtb" in " ".join(builders[5].get_availability_command())
    assert "/opt/orca/orca" in " ".join(builders[5].get_availability_command())


def test_probe_commands_and_defaults(
    builders: list[core.ApptainerCommandBuilder],
) -> None:
    assert [builder.get_version_command() for builder in builders] == [
        None,
        ["xtb", "--version"],
        ["pw.x", "-version"],
        ["cp2k", "--version"],
        ["crest", "--version"],
        ["censo", "--version"],
        ["python", "-I", "-c", "import pyscf; print(pyscf.__version__)"],
    ]
    for builder in builders:
        assert builder.get_environment() == {
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
        }
        assert (
            Path(__file__).resolve().parents[1] / "containers" / builder.DEFINITION
        ).is_file()


@pytest.mark.parametrize("index", range(7))
def test_each_availability_probe(
    builders: list[core.ApptainerCommandBuilder],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    index: int,
) -> None:
    builder = builders[index]
    image = tmp_path / builder.IMAGE
    image.mkdir()
    assert not core.image_exists(builder=builder, container_dir=tmp_path)
    image.rmdir()
    image.touch()
    run = Mock(return_value=subprocess.CompletedProcess([], 0, "", ""))
    monkeypatch.setattr(subprocess, "run", run)
    assert core.is_available(builder=builder, container_dir=tmp_path)
    command = run.call_args.args[0]
    assert (
        command[-len(builder.get_availability_command()) :]
        == builder.get_availability_command()
    )
    run.return_value = subprocess.CompletedProcess([], 1, "", "engine not found")
    with pytest.warns(RuntimeWarning, match="engine not found"):
        assert not core.is_available(builder=builder, container_dir=tmp_path)


def test_relative_path_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    builder = engines.XTBCommandBuilder(input_file=Path("missing.xyz"))
    command = core.apptainer_command_from_builder(
        builder=builder, workdir=Path("work space"), container_dir=Path("containers")
    )
    assert f"{tmp_path / 'work space'}:/work" in command
    assert str(tmp_path / "containers" / "xtb.sif") in command
    assert core.apptainer_build_from_builder(
        builder=builder, container_dir=Path("containers")
    ) == [
        "apptainer",
        "build",
        str(tmp_path / "containers/xtb.sif"),
        str(tmp_path / "containers/xtb.def"),
    ]
