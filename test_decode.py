import pytest
from huffman import State, Huffman, decode

def state_with_input(data):
    s = State()
    s.outbuf = []
    s.outlen = 0
    s.outcnt = 0
    s.inbuf = list(data)
    s.inlen = len(s.inbuf)
    s.incnt = 0
    s.bitbuf = 0
    s.bitcnt = 0
    return s


def test_decode_one_bit_symbol():
    h = Huffman(1)
    h.count[1] = 1
    h.symbol[0] = 65

    s = state_with_input(bytes([0b00000000]))

    assert decode(s, h) == 65
    assert s.incnt == 1
    assert s.bitcnt == 7


def test_decode_two_bit_symbol():
    h = Huffman(2)
    h.count[1] = 1
    h.count[2] = 1
    h.symbol[0] = 65
    h.symbol[1] = 66

    s = state_with_input(bytes([0b00000001]))

    assert decode(s, h) == 66
    assert s.incnt == 1
    assert s.bitcnt == 6


def test_decode_three_bit_first_symbol_at_length_three():
    h = Huffman(4)
    h.count[1] = 1
    h.count[2] = 1
    h.count[3] = 2
    h.symbol[0] = 65
    h.symbol[1] = 66
    h.symbol[2] = 67
    h.symbol[3] = 68

    s = state_with_input(bytes([0b00000011]))

    assert decode(s, h) == 67
    assert s.incnt == 1
    assert s.bitcnt == 5


def test_decode_three_bit_second_symbol_at_length_three():
    h = Huffman(4)
    h.count[1] = 1
    h.count[2] = 1
    h.count[3] = 2
    h.symbol[0] = 65
    h.symbol[1] = 66
    h.symbol[2] = 67
    h.symbol[3] = 68

    s = state_with_input(bytes([0b00000111]))

    assert decode(s, h) == 68
    assert s.incnt == 1
    assert s.bitcnt == 5


def test_decode_fixed_literal_A():
    h = Huffman(288)
    h.count[7] = 24
    h.count[8] = 152
    h.count[9] = 112

    h.symbol = (
        list(range(256, 280))
        + list(range(0, 144))
        + list(range(280, 288))
        + list(range(144, 256))
    )

    s = state_with_input(bytes([0x8E]))

    assert decode(s, h) == 65
    assert s.incnt == 1
    assert s.bitcnt == 0


def test_decode_invalid_code_returns_minus_10():
    h = Huffman(1)
    h.count[1] = 1
    h.symbol[0] = 65

    s = state_with_input(bytes([0xFF, 0x7F]))

    assert decode(s, h) == -10

