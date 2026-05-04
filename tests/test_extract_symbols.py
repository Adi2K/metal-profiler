import struct
from typing import Optional

from metal_profiler.extract import extract_gpu_binary, extract_gpu_binary_info


APPLEGPU_CPUTYPE = 0x01000013


def _fixed_name(raw: bytes) -> bytes:
    return raw[:16].ljust(16, b"\0")


def _section(sectname: bytes, segname: bytes, *, addr: int, size: int, offset: int) -> bytes:
    return (
        _fixed_name(sectname)
        + _fixed_name(segname)
        + struct.pack("<QQIIIIIIII", addr, size, offset, 0, 0, 0, 0, 0, 0, 0)
    )


def _segment_with_sections(sections: list[bytes]) -> bytes:
    cmdsize = 72 + 80 * len(sections)
    header = struct.pack(
        "<II16sQQQQIIII",
        0x19,  # LC_SEGMENT_64
        cmdsize,
        b"__TEXT".ljust(16, b"\0"),
        0,
        0,
        0,
        0,
        0,
        0,
        len(sections),
        0,
    )
    return header + b"".join(sections)


def _macho(commands: list[bytes], payloads: list[tuple[int, bytes]]) -> bytes:
    sizeofcmds = sum(len(command) for command in commands)
    header = struct.pack("<IiiIIIII", 0xFEEDFACF, APPLEGPU_CPUTYPE, 0, 1, len(commands), sizeofcmds, 0, 0)
    blob = bytearray(header + b"".join(commands))
    for offset, payload in payloads:
        if len(blob) < offset:
            blob.extend(b"\0" * (offset - len(blob)))
        blob[offset : offset + len(payload)] = payload
    return bytes(blob)


def _symtab(symbols: list[tuple[str, int]], *, symoff: int, stroff: int) -> tuple[bytes, bytes, bytes]:
    strings = bytearray(b"\0")
    entries = bytearray()
    for name, value in symbols:
        strx = len(strings)
        strings.extend(name.encode("utf-8") + b"\0")
        entries.extend(struct.pack("<IBBHQ", strx, 0x0F, 1, 0, value))

    command = struct.pack("<IIIIII", 0x2, 24, symoff, len(symbols), stroff, len(strings))
    return command, bytes(entries), bytes(strings)


def _archive_with_inner_text(text: bytes, *, symbols: Optional[list[tuple[str, int]]] = None) -> bytes:
    inner_text_offset = 0x200
    commands = [_segment_with_sections([_section(b"__text", b"__TEXT", addr=0, size=len(text), offset=inner_text_offset)])]
    payloads = [(inner_text_offset, text)]

    if symbols is not None:
        symoff = inner_text_offset + len(text) + 0x20
        nlist_size = 16 * len(symbols)
        symcmd, symentries, strings = _symtab(symbols, symoff=symoff, stroff=symoff + nlist_size)
        commands.append(symcmd)
        payloads.extend([(symoff, symentries), (symoff + len(symentries), strings)])

    inner = _macho(commands, payloads)

    outer_compute_offset = 0x180
    outer = _macho(
        [_segment_with_sections([_section(b"__compute", b"__TEXT", addr=0, size=len(inner), offset=outer_compute_offset)])],
        [(outer_compute_offset, inner)],
    )

    fat_header_size = 8 + 20
    return (
        struct.pack(">II", 0xCBFEBABE, 1)
        + struct.pack(">IIIII", APPLEGPU_CPUTYPE, 0, fat_header_size, len(outer), 0)
        + outer
    )


def test_extract_gpu_binary_info_skips_constant_program_prefix(tmp_path):
    text = b"CONSTANT" + b"MAIN-CODE"
    archive = tmp_path / "archive.metallib"
    archive.write_bytes(
        _archive_with_inner_text(
            text,
            symbols=[("_agc.main.constant_program", 0), ("_agc.main", len(b"CONSTANT"))],
        )
    )

    extracted = extract_gpu_binary_info(str(archive))

    assert extracted.code == b"MAIN-CODE"
    assert extracted.code_offset == len(b"CONSTANT")
    assert extracted.text_size == len(text)
    assert extracted.symbols["_agc.main"] == len(b"CONSTANT")
    assert extract_gpu_binary(str(archive)) == b"MAIN-CODE"


def test_extract_gpu_binary_info_falls_back_to_full_text_without_entry_symbol(tmp_path):
    text = b"WHOLE-TEXT"
    archive = tmp_path / "archive.metallib"
    archive.write_bytes(_archive_with_inner_text(text, symbols=None))

    extracted = extract_gpu_binary_info(str(archive))

    assert extracted.code == text
    assert extracted.code_offset == 0
    assert extracted.text_size == len(text)
    assert any("_agc.main" in warning for warning in extracted.warnings)
