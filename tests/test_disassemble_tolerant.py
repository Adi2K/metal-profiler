from __future__ import annotations

import io
from contextlib import redirect_stdout

import pytest

from metal_profiler import _disassemble
from metal_profiler.profiler import analyze, format_report, parse_disassembly


class _BrokenDescriptor:
    def matches(self, n: int) -> bool:
        return True

    def decode_mnem(self, n: int) -> str:
        return "device_load"

    def decode_size(self, n: int) -> int:
        return 4

    def disassemble(self, n: int, pc: int | None = None) -> str:
        raise AssertionError("simulated M3 operand decode failure")


def test_disassemble_tolerates_descriptor_decode_errors(monkeypatch):
    """A single M3-only operand decode failure should not abort the whole dump."""
    monkeypatch.setattr(_disassemble.applegpu, "opcode_to_number", lambda code: 0x1234)
    monkeypatch.setattr(_disassemble.applegpu, "instruction_descriptors", [_BrokenDescriptor()])

    out = io.StringIO()
    with redirect_stdout(out):
        _disassemble.disassemble(bytes.fromhex("00112233"))

    text = out.getvalue()
    assert "0:" in text
    assert "00112233" in text
    assert "decode_error" in text
    assert "AssertionError" in text


def test_disassemble_strict_mode_preserves_fail_fast_behavior(monkeypatch):
    """Strict mode keeps the old behavior for debugging exact decoder bugs."""
    monkeypatch.setattr(_disassemble.applegpu, "opcode_to_number", lambda code: 0x1234)
    monkeypatch.setattr(_disassemble.applegpu, "instruction_descriptors", [_BrokenDescriptor()])

    with pytest.raises(AssertionError, match="simulated M3 operand decode failure"):
        _disassemble.disassemble(bytes.fromhex("00112233"), strict=True)


def test_parse_and_analyze_decode_error_pseudo_instruction():
    """Profiler analysis should survive tolerant-disassembler pseudo-instructions."""
    instructions = parse_disassembly(
        """
        0: 00112233             decode_error AssertionError: simulated M3 operand decode failure
        4: 0800                 stop
        """
    )

    assert [inst.mnemonic for inst in instructions] == ["decode_error", "stop"]
    result = analyze(instructions)
    assert result.total_instructions == 2
    assert result.scib_cycles >= 1.0


def test_format_report_includes_disassembly_health_warning():
    """Reports with decode errors should be clearly marked low-confidence."""
    instructions = parse_disassembly(
        """
        0: 00112233             decode_error AssertionError: simulated M3 operand decode failure
        4: 4455                 unknown
        6: 0800                 stop
        """
    )
    report = format_report(analyze(instructions), "m3_kernel")

    assert "Disassembly Health" in report
    assert "Decode errors:    1" in report
    assert "Unknown instrs:   1" in report
    assert "low-confidence" in report
