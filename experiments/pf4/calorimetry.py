"""Replot the six numeric columns of the supplied single-sheet BIFF8 workbooks."""

from collections.abc import Callable
from pathlib import Path
from struct import unpack_from
from zipfile import ZipFile

import matplotlib.pyplot as plt

ARCHIVE = Path("../literature/waclawek_data.zip")
OUTPUT = Path("experiments/pf4/figures")
OLE_END = 0xFFFFFFFA
SHEET_POINTER, END_OF_SHEET = 0x85, 0x0A
NUMBER, FORMULA, RK, MULTIPLE_RK = 0x203, 0x06, 0x27E, 0xBD
FIRST_DATA_ROW = 3
DIRECTORY_ENTRY_BYTES = 128
MIN_REGULAR_STREAM_BYTES = 4096
WORKBOOK_STREAM_NAME = "Workbook"
EXPECT_BY_PFAS = {
    "PF8": (9961, 33, 193),
    "PF7": (9961, 33, 193),
    "PF6": (7261, 24, 185),
    "PF5": (7261, 24, 185),
    "PF4": (7261, 24, 185),
}


def sector_chain(
    start: int, fat: memoryview, read_sector: Callable[[int], bytes]
) -> bytes:
    sectors: list[bytes] = []
    visited: set[int] = set()
    while start < OLE_END:
        if start in visited or start >= len(fat):
            raise ValueError("Invalid OLE sector chain")
        visited.add(start)
        sectors.append(read_sector(start))
        start = fat[start]
    return b"".join(sectors)


def workbook_entry(directory: bytes) -> tuple[int, int]:
    for offset in range(0, len(directory), DIRECTORY_ENTRY_BYTES):
        name_length = unpack_from("<H", directory, offset + 64)[0]
        name = directory[offset : offset + max(0, name_length - 2)].decode("utf-16-le")
        if name == WORKBOOK_STREAM_NAME:
            start, size = unpack_from("<IQ", directory, offset + 116)
            return start, size
    raise ValueError("Workbook stream missing")


def workbook_stream(container: bytes) -> bytes:
    """Read a regular OLE stream using the FAT sectors in the header."""
    sector_size = 1 << unpack_from("<H", container, 30)[0]

    def read_sector(index: int) -> bytes:
        start = (index + 1) * sector_size
        return container[start : start + sector_size]

    fat_ids = unpack_from("<109I", container, 76)
    fat_bytes = b"".join(read_sector(index) for index in fat_ids if index < OLE_END)
    fat = memoryview(fat_bytes).cast("I")
    directory_start = unpack_from("<I", container, 48)[0]
    directory = sector_chain(directory_start, fat, read_sector)
    start, size = workbook_entry(directory)
    if size < MIN_REGULAR_STREAM_BYTES:
        raise ValueError("Expected a regular Workbook stream")
    return sector_chain(start, fat, read_sector)[:size]


def records(stream: bytes, offset: int) -> list[tuple[int, bytes]]:
    result = []
    while offset + 4 <= len(stream):
        kind, length = unpack_from("<HH", stream, offset)
        offset += 4
        result.append((kind, stream[offset : offset + length]))
        if kind == END_OF_SHEET:
            break
        offset += length
    return result


def rk_value(encoded: int) -> float:
    raw = encoded.to_bytes(4, "little")
    if encoded & 2:
        value = float(int.from_bytes(raw, "little", signed=True) >> 2)
    else:
        value = unpack_from("<d", bytes(4) + (encoded & ~3).to_bytes(4, "little"))[0]
    return value / 100 if encoded & 1 else value


def numeric_cells(kind: int, data: bytes) -> list[tuple[int, int, float]]:
    if kind not in (NUMBER, FORMULA, RK, MULTIPLE_RK):
        return []
    row, column = unpack_from("<HH", data)
    if kind == NUMBER or (kind == FORMULA and data[12:14] != b"\xff\xff"):
        return [(row, column, unpack_from("<d", data, 6)[0])]
    if kind == RK:
        return [(row, column, rk_value(unpack_from("<I", data, 6)[0]))]
    if kind == MULTIPLE_RK:
        return [
            (row, column + index, rk_value(unpack_from("<I", data, offset + 2)[0]))
            for index, offset in enumerate(range(4, len(data) - 2, 6))
        ]
    return []


def extract_series(container: bytes) -> list[list[tuple[float, float]]]:
    stream = workbook_stream(container)
    (sheet,) = [data for kind, data in records(stream, 0) if kind == SHEET_POINTER]
    offset = unpack_from("<I", sheet)[0]
    values = {
        (row, column): value
        for kind, data in records(stream, offset)
        for row, column, value in numeric_cells(kind, data)
        if row >= FIRST_DATA_ROW and column < 6
    }
    return [
        [
            (values[row, column], values[row, column + 1])
            for row, axis in sorted(values)
            if axis == column and (row, column + 1) in values
        ]
        for column in (0, 2, 4)
    ]


def plot_panel(
    rate_axis: plt.Axes,
    isotherm_axis: plt.Axes,
    name: str,
    series: list[list[tuple[float, float]]],
) -> None:
    trace, integrated, fit = series
    rate_axis.plot(*zip(*trace), linewidth=0.7)
    rate_axis.set(title=name, xlabel="Time (s)", ylabel="Corrected heat rate (µJ/s)")
    # The workbook includes a PF4 fit, but the publication reports no accepted fit.
    if name != "PF4":
        isotherm_axis.plot(*zip(*fit), linewidth=1, label="Supplied fit curve")
    isotherm_axis.scatter(
        *zip(*integrated), s=10, color="black", label="Integrated heats"
    )
    isotherm_axis.set(title=name, xlabel="Molar ratio")


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rates, rate_axes = plt.subplots(3, 2, figsize=(9, 8), layout="constrained")
    isotherms, isotherm_axes = plt.subplots(
        1, 5, figsize=(12, 3), sharey=True, layout="constrained"
    )
    with ZipFile(ARCHIVE) as archive:
        for index, member in enumerate(sorted(archive.namelist(), reverse=True)):
            series = extract_series(archive.read(member))
            name = Path(member).stem.removesuffix("a")
            expected = EXPECT_BY_PFAS[name]
            counts = tuple(map(len, series))
            if counts != expected:
                raise ValueError(f"Unexpected series lengths for {member}: {counts}")
            print(member, counts)
            plot_panel(rate_axes.flat[index], isotherm_axes[index], name, series)
    rate_axes.flat[-1].set_visible(False)
    isotherm_axes[0].set_ylabel("Enthalpy (kJ/mol)")
    isotherm_axes[0].legend(fontsize="x-small", loc="lower right")
    rates.savefig(OUTPUT / "figure-s2-heat-rates.png", dpi=160)
    isotherms.savefig(OUTPUT / "figure-3-isotherms.png", dpi=160)


if __name__ == "__main__":
    main()
