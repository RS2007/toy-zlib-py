import pytest
from huffman import State

#def test_bits_1():
#    s = State(inbuf=[0xAC], inlen=1)
#    assert s.bits(3) == 0b100
#    assert s.incnt == 1
#    print(bin(s.bitbuf))
#    print("0b10101")
#    assert s.bitbuf == 0b10101
#    assert s.bitcnt == 5


def test_bits_2():
    s = State(inbuf=[0xAC], inlen=1)
    assert s.bits(3) == 0b100
    assert s.bits(2) == 0b01
    assert s.incnt == 1
    assert s.bitbuf == 0b101
    assert s.bitcnt == 3


def test_bits_3():
    s = State(inbuf=[0xAC, 0xF0], inlen=2)
    assert s.bits(10) == 0xAC
    assert s.incnt == 2
    assert s.bitbuf == 0b111100
    assert s.bitcnt == 6


def test_bits_4():
    s = State(inbuf=[0xAC], inlen=1, incnt=1, bitbuf=0b101, bitcnt=3)
    assert s.bits(0) == 0
    assert s.incnt == 1
    assert s.bitbuf == 0b101
    assert s.bitcnt == 3


def test_bits_5():
    s = State(inbuf=[0xF0, 0x55], inlen=2, bitbuf=0b101, bitcnt=3)
    expected_val = 0b101 | (0xF0 << 3) | (0x55 << 11)
    assert s.bits(13) == (expected_val & ((1 << 13) - 1))
    assert s.incnt == 2
    assert s.bitbuf == expected_val >> 13
    assert s.bitcnt == 6


def test_bits_6():
    s = State(inbuf=[0xAC], inlen=1)
    with pytest.raises(EOFError):
        s.bits(9)
