import pytest

from huffman import  construct

MAXDCODES = 30 


FIXED_HUFFMAN_CODE_LENGTHS = (
    [8] * 144
    + [9] * 112
    + [7] * 24
    + [8] * 8
)

FIXED_HUFFMAN_LENGTH_COUNTS = {
    7: 24,
    8: 152,
    9: 112,
}

FIXED_HUFFMAN_SYMBOLS = (
    list(range(256, 280))
    + list(range(0, 144))
    + list(range(280, 288))
    + list(range(144, 256))
)
FIXLCODES = 288

FIXED_DISTANCE_CODE_LENGTHS = [5] * MAXDCODES

FIXED_DISTANCE_LENGTH_COUNTS = {
    5: MAXDCODES,
}
FIXED_DISTANCE_SYMBOLS = list(range(MAXDCODES))



def test_construct_builds_fixed_huffman_table():
    table = construct(FIXED_HUFFMAN_CODE_LENGTHS, FIXLCODES)

    assert table is not None
    assert table.symbol == FIXED_HUFFMAN_SYMBOLS

    for bit_length, expected_count in FIXED_HUFFMAN_LENGTH_COUNTS.items():
        assert table.count[bit_length] == expected_count


def test_construct_builds_fixed_distance_table():
    table = construct(FIXED_DISTANCE_CODE_LENGTHS, MAXDCODES)

    assert table is not None
    assert table.symbol == FIXED_DISTANCE_SYMBOLS

    for bit_length, expected_count in FIXED_DISTANCE_LENGTH_COUNTS.items():
        assert table.count[bit_length] == expected_count
