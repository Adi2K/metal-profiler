from metal_profiler.profiler import analyze, format_report, parse_disassembly


def test_code_size_is_relative_to_first_disassembled_offset():
    instructions = parse_disassembly(
        """
        40: 0ca0 unknown
        42: 1006 unknown
        """
    )

    report = format_report(analyze(instructions), "offset_kernel")

    assert "Code size:       4 bytes" in report
