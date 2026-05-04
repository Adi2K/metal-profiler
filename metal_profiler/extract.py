"""
extract.py — Extract native AGX GPU binary from Metal shaders.

Pipeline:
  1. Compile .metal → .metallib (xcrun metal)
  2. Create MTLBinaryArchive via ObjC helper (triggers GPU JIT)
  3. Parse fat Mach-O → extract applegpu slice
  4. Parse inner Mach-O → extract __compute section
  5. Parse innermost Mach-O → extract __text section (native instructions)
"""

import subprocess
import struct
import tempfile
import os
from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class MachOSection:
    """A section inside one Mach-O image."""

    segment: str
    section: str
    offset: int
    size: int
    addr: int


@dataclass(frozen=True)
class ExtractedGPUCode:
    """Native GPU code plus the Mach-O context used to extract it."""

    code: bytes
    code_offset: int
    text_size: int
    symbols: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def compile_metal(source: str, include_dirs: list[str] = None) -> str:
    """Compile Metal source to .metallib. Returns path."""
    src = tempfile.NamedTemporaryFile(suffix='.metal', mode='w', delete=False)
    src.write(source)
    src.close()

    lib = src.name.replace('.metal', '.metallib')
    cmd = ["xcrun", "metal", "-o", lib, src.name]
    if include_dirs:
        for d in include_dirs:
            cmd.extend(["-I", d])

    result = subprocess.run(cmd, capture_output=True, text=True)
    os.unlink(src.name)
    if result.returncode != 0:
        raise RuntimeError(f"Metal compilation failed:\n{result.stderr}")
    return lib


def compile_metallib_file(metal_path: str) -> str:
    """Compile a .metal file to .metallib. Returns path."""
    lib = metal_path.rsplit('.', 1)[0] + '.metallib'
    lib = os.path.join(tempfile.gettempdir(), os.path.basename(lib))
    cmd = ["xcrun", "metal", "-o", lib, metal_path]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Metal compilation failed:\n{result.stderr}")
    return lib


def create_binary_archive(metallib_path: str, function_names: list[str]) -> str:
    """
    Create MTLBinaryArchive from metallib (triggers GPU JIT).
    Returns path to the archive file containing native GPU code.
    """
    archive_path = metallib_path.replace('.metallib', '_archive.metallib')

    # Build ObjC helper inline
    objc_src = tempfile.NamedTemporaryFile(suffix='.m', mode='w', delete=False)
    funcs_array = ', '.join(f'@"{f}"' for f in function_names)
    objc_src.write(f'''
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
int main() {{
    @autoreleasepool {{
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        NSError *error = nil;
        NSURL *url = [NSURL fileURLWithPath:@"{metallib_path}"];
        id<MTLLibrary> lib = [device newLibraryWithURL:url error:&error];
        if (!lib) {{ NSLog(@"Library: %@", error); return 1; }}

        MTLBinaryArchiveDescriptor *desc = [[MTLBinaryArchiveDescriptor alloc] init];
        id<MTLBinaryArchive> archive = [device newBinaryArchiveWithDescriptor:desc error:&error];
        if (!archive) {{ NSLog(@"Archive: %@", error); return 1; }}

        for (NSString *name in @[{funcs_array}]) {{
            id<MTLFunction> func = [lib newFunctionWithName:name];
            if (!func) {{ NSLog(@"Function %@ not found", name); continue; }}
            MTLComputePipelineDescriptor *pd = [[MTLComputePipelineDescriptor alloc] init];
            pd.computeFunction = func;
            [archive addComputePipelineFunctionsWithDescriptor:pd error:&error];
        }}

        NSURL *outURL = [NSURL fileURLWithPath:@"{archive_path}"];
        [archive serializeToURL:outURL error:&error];
        if (error) {{ NSLog(@"Serialize: %@", error); return 1; }}
    }}
    return 0;
}}
''')
    objc_src.close()

    # Compile and run
    helper_bin = objc_src.name.replace('.m', '')
    subprocess.run([
        "xcrun", "clang", "-framework", "Metal", "-framework", "Foundation",
        "-fobjc-arc", "-O2", "-o", helper_bin, objc_src.name
    ], check=True, capture_output=True)

    subprocess.run([helper_bin], check=True, capture_output=True)

    # Cleanup
    os.unlink(objc_src.name)
    os.unlink(helper_bin)

    return archive_path


def extract_gpu_binary(archive_path: str) -> bytes:
    """
    Extract native GPU instructions from a binary archive.
    Parses the fat Mach-O → applegpu slice → __compute → entry code.
    """
    return extract_gpu_binary_info(archive_path).code


def extract_gpu_binary_info(archive_path: str, entry_symbol: str = '_agc.main') -> ExtractedGPUCode:
    """
    Extract native GPU instructions and Mach-O context from a binary archive.

    Apple's archive places a small ``_agc.main.constant_program`` at the start of
    the inner ``__TEXT,__text`` section on M3/G15. Starting disassembly at byte 0
    feeds constants/padding to the ISA decoder. When the normal ``_agc.main``
    symbol is present, start extraction there and preserve its original section
    offset for PC-relative disassembly.
    """
    with open(archive_path, 'rb') as f:
        data = f.read()

    # Parse fat binary header (0xcbfebabe)
    magic = struct.unpack('>I', data[0:4])[0]
    if magic != 0xcbfebabe:
        raise ValueError(f"Not a fat binary: 0x{magic:08x}")

    nfat = struct.unpack('>I', data[4:8])[0]

    # Find applegpu slice
    gpu_offset = gpu_size = 0
    for i in range(nfat):
        base = 8 + i * 20
        cputype = struct.unpack('>I', data[base:base+4])[0]
        offset = struct.unpack('>I', data[base+8:base+12])[0]
        size = struct.unpack('>I', data[base+12:base+16])[0]
        if cputype == 0x01000013:  # APPLEGPU
            gpu_offset = offset
            gpu_size = size
            break

    if gpu_size == 0:
        raise ValueError("No applegpu slice found in archive")
    if gpu_offset + gpu_size > len(data):
        raise ValueError("applegpu slice extends past archive end")

    outer = data[gpu_offset:gpu_offset + gpu_size]

    # Parse outer Mach-O → find __TEXT/__compute section
    compute_section = _find_section_info(outer, b'__compute', b'__TEXT')
    if compute_section is None:
        raise ValueError("No __compute section found")

    compute = outer[compute_section.offset:compute_section.offset + compute_section.size]

    # Parse inner Mach-O → find __TEXT/__text section
    text_section = _find_section_info(compute, b'__text', b'__TEXT')
    if text_section is None:
        raise ValueError("No __text section found in __compute")

    text = compute[text_section.offset:text_section.offset + text_section.size]
    symbols = _parse_symbols(compute)
    warnings = []
    code_offset = 0

    if entry_symbol in symbols:
        start = symbols[entry_symbol] - text_section.addr
        if 0 <= start < len(text):
            code_offset = start
            text = text[start:]
        else:
            warnings.append(
                f"Entry symbol {entry_symbol!r} has out-of-range value "
                f"0x{symbols[entry_symbol]:x}; using full __text"
            )
    else:
        warnings.append(f"Entry symbol {entry_symbol!r} not found; using full __text")

    return ExtractedGPUCode(
        code=text,
        code_offset=code_offset,
        text_size=text_section.size,
        symbols=symbols,
        warnings=warnings,
    )


def _find_section(macho_data: bytes, sect_name: bytes, seg_name: bytes) -> tuple[int, int]:
    """Find a section in a Mach-O binary. Returns (offset, size)."""
    info = _find_section_info(macho_data, sect_name, seg_name)
    return (info.offset, info.size) if info is not None else (0, 0)


def _find_section_info(macho_data: bytes, sect_name: bytes, seg_name: bytes) -> Optional[MachOSection]:
    """Find a section in a Mach-O binary. Returns section metadata."""
    if len(macho_data) < 32:
        return None

    magic = struct.unpack('<I', macho_data[0:4])[0]
    if magic != 0xfeedfacf:
        return None

    ncmds = struct.unpack('<I', macho_data[16:20])[0]

    off = 32  # after mach_header_64
    for _ in range(ncmds):
        if off + 8 > len(macho_data):
            return None
        cmd = struct.unpack('<I', macho_data[off:off+4])[0]
        cmdsize = struct.unpack('<I', macho_data[off+4:off+8])[0]
        if cmdsize < 8 or off + cmdsize > len(macho_data):
            return None

        if cmd == 0x19:  # LC_SEGMENT_64
            nsects = struct.unpack('<I', macho_data[off+64:off+68])[0]

            sect_off = off + 72
            for _ in range(min(nsects, 20)):
                if sect_off + 80 > off + cmdsize:
                    break
                sn = macho_data[sect_off:sect_off+16].split(b'\0')[0]
                sg = macho_data[sect_off+16:sect_off+32].split(b'\0')[0]
                addr = struct.unpack('<Q', macho_data[sect_off+32:sect_off+40])[0]
                size = struct.unpack('<Q', macho_data[sect_off+40:sect_off+48])[0]
                foff = struct.unpack('<I', macho_data[sect_off+48:sect_off+52])[0]

                if sn == sect_name and sg == seg_name and size > 0:
                    if foff + size > len(macho_data):
                        raise ValueError(f"Section {seg_name!r},{sect_name!r} extends past Mach-O end")
                    return MachOSection(
                        segment=sg.decode('utf-8', 'replace'),
                        section=sn.decode('utf-8', 'replace'),
                        offset=foff,
                        size=size,
                        addr=addr,
                    )
                sect_off += 80

        off += cmdsize

    return None


def _parse_symbols(macho_data: bytes) -> dict[str, int]:
    """Parse an inner Mach-O LC_SYMTAB into a name → value map."""
    if len(macho_data) < 32 or struct.unpack('<I', macho_data[0:4])[0] != 0xfeedfacf:
        return {}

    symbols: dict[str, int] = {}
    ncmds = struct.unpack('<I', macho_data[16:20])[0]
    off = 32
    for _ in range(ncmds):
        if off + 8 > len(macho_data):
            return symbols
        cmd = struct.unpack('<I', macho_data[off:off+4])[0]
        cmdsize = struct.unpack('<I', macho_data[off+4:off+8])[0]
        if cmdsize < 8 or off + cmdsize > len(macho_data):
            return symbols

        if cmd == 0x2:  # LC_SYMTAB
            symoff, nsyms, stroff, strsize = struct.unpack('<IIII', macho_data[off+8:off+24])
            if symoff + nsyms * 16 > len(macho_data) or stroff + strsize > len(macho_data):
                return symbols

            strtab = macho_data[stroff:stroff + strsize]
            for i in range(nsyms):
                entry = macho_data[symoff + i * 16:symoff + (i + 1) * 16]
                strx, _typ, _sect, _desc, value = struct.unpack('<IBBHQ', entry)
                if strx == 0 or strx >= len(strtab):
                    continue
                end = strtab.find(b'\0', strx)
                if end == -1:
                    continue
                name = strtab[strx:end].decode('utf-8', 'replace')
                symbols[name] = value
            return symbols

        off += cmdsize

    return symbols


def disassemble(gpu_binary: bytes, code_offset: int = 0) -> str:
    """Disassemble native GPU binary using vendored applegpu."""
    import io
    from contextlib import redirect_stdout

    from ._disassemble import disassemble as _disasm

    buf = io.StringIO()
    with redirect_stdout(buf):
        _disasm(gpu_binary, code_offset=code_offset)

    return buf.getvalue()
