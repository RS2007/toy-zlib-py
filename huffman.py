from typing import List
from pprint import pformat
from dataclasses import dataclass, field
import math
from constants import lens, lext, dists, dext


"""
struct huffman {
    short *count;       /* number of symbols of each length */
    short *symbol;      /* canonically ordered symbols */
};
"""

MAXBITS = 15


# zlib header parsing from chatgpt and this maybe buggy, for testing actual full zlib compressed buffers
@dataclass
class ZlibHeader:
    cmf: int
    flg: int

    # CMF fields
    compression_method: int  # CM
    compression_info: int  # CINFO
    window_size: int

    # FLG fields
    fcheck: int
    fdict: bool
    flevel: int

    # Optional dictionary id
    dictid: int | None

    # Position where raw DEFLATE data begins
    deflate_start: int


def parse_zlib_header(data: bytes) -> ZlibHeader:
    if len(data) < 2:
        raise ValueError("zlib stream too short: missing CMF/FLG header")

    cmf = data[0]
    flg = data[1]

    # CMF layout:
    #
    # bits 0..3: CM    compression method
    # bits 4..7: CINFO compression info
    compression_method = cmf & 0x0F
    compression_info = cmf >> 4

    # FLG layout:
    #
    # bits 0..4: FCHECK
    # bit  5:    FDICT
    # bits 6..7: FLEVEL
    fcheck = flg & 0x1F
    fdict = (flg & 0x20) != 0
    flevel = flg >> 6

    # Header checksum check:
    #
    # CMF and FLG form a 16-bit integer.
    # It must be divisible by 31.
    header_value = (cmf << 8) | flg

    if header_value % 31 != 0:
        raise ValueError(
            f"bad zlib header check: (CMF << 8 | FLG) % 31 = {header_value % 31}"
        )

    # Compression method 8 means DEFLATE.
    if compression_method != 8:
        raise ValueError(
            f"unsupported compression method {compression_method}; expected 8 for DEFLATE"
        )

    # For DEFLATE, CINFO must be <= 7.
    # Window size = 2^(CINFO + 8)
    if compression_info > 7:
        raise ValueError(f"invalid CINFO {compression_info}; must be <= 7 for DEFLATE")

    window_size = 1 << (compression_info + 8)

    pos = 2
    dictid = None

    if fdict:
        if len(data) < pos + 4:
            raise ValueError("zlib stream has FDICT set but missing 4-byte DICTID")

        # DICTID is stored big-endian.
        dictid = int.from_bytes(data[pos : pos + 4], "big")
        pos += 4

    return ZlibHeader(
        cmf=cmf,
        flg=flg,
        compression_method=compression_method,
        compression_info=compression_info,
        window_size=window_size,
        fcheck=fcheck,
        fdict=fdict,
        flevel=flevel,
        dictid=dictid,
        deflate_start=pos,
    )


"""
Huffman stores two pieces of information:
1. count[1...MAXBITS] is the number of symbols for each length
2. symbol: symbol values in canonical huffman order (length 1 , length 2 , length 3 and within each length we have huffman canonical order)
"""


class Huffman:
    count: List[int]
    symbol: List[int]
    n: int

    def __init__(self, n):
        self.count = [0 for _ in range(MAXBITS)]
        self.symbol = [0 for _ in range(n)]
        self.n = n

    def __str__(self):
        return pformat(vars(self))


def construct(lengths: List[int], n: int) -> Huffman:
    h = Huffman(n)

    # Fill in the counts
    for length in lengths:
        h.count[length] += 1

    # Sanity check if lengths can fit in the huffman encoding
    # Kraft-McMillan inequality can be used
    # zlib tries to fill in the tree at each depth and check if we are out of slots at any points
    left = 1
    for length in range(1, MAXBITS):
        left <<= 1  # total number of nodes at the level, branches the earlier leftover nodes and gets the count
        left -= h.count[length]  # how many nodes are left, that can be branched
        if left < 0:
            raise Exception("No way bro, you oversubscribed")

    # Fill in the symbols

    # Get offsets to the symbol array
    offs = [0 for _ in range(MAXBITS + 1)]
    offs[1] = 0
    # Using the previous off[i] , we get off[i+1] by adding the count[i]
    for length in range(1, MAXBITS):
        offs[length + 1] = offs[length] + h.count[length]

    for i in range(h.n):
        if lengths[i] != 0:
            h.symbol[offs[lengths[i]]] = i
            offs[lengths[i]] += 1

    return h


"""
struct state {
    /* output state */
    unsigned char *out;         /* output buffer */
    unsigned long outlen;       /* available space at out */
    unsigned long outcnt;       /* bytes written to out so far */

    /* input state */
    const unsigned char *in;    /* input buffer */
    unsigned long inlen;        /* available input at in */
    unsigned long incnt;        /* bytes read so far */
    int bitbuf;                 /* bit buffer */
    int bitcnt;                 /* number of bits in bit buffer */

    /* input limit error return state for bits() and decode() */
    jmp_buf env;
};
"""


def mask(n_bits: int):
    return (1 << n_bits) - 1


@dataclass
class State:
    outbuf: bytearray = field(default_factory=bytearray)
    outlen: int = 0
    outcnt: int = 0
    inbuf: bytes = field(default_factory=bytes)
    inlen: int = 0
    incnt: int = 0
    bitbuf: int = 0
    bitcnt: int = 0

    def load_bytes(self, n_bytes: int):
        if self.inlen < self.incnt + n_bytes:
            raise EOFError
        # append the bytes from the slice to the bitbuf buffer and increase bitcnt
        for byt in self.inbuf[self.incnt : self.incnt + n_bytes]:
            assert 0 <= byt <= 255
            self.bitbuf = self.bitbuf | (byt << self.bitcnt)
            self.bitcnt += 8
            self.incnt += 1
        # print("self.incnt is %d" % (self.incnt))

    def get_bits(self, n_bits: int) -> int:
        val = self.bitbuf & mask(n_bits)
        # print("Earlier bitbuf: ", bin(self.bitbuf))
        # print(bin(val))
        # print("self.bitcnt = %d, n_bits = %d" % (self.bitcnt, n_bits))
        self.bitcnt -= n_bits
        self.bitbuf = self.bitbuf >> n_bits
        # print("Later bitbuf: ", bin(self.bitbuf))
        return val

    def bits(self, need: int) -> int:
        # our self.bitcnt contains enough bits for now, early exit
        if need <= self.bitcnt:
            self.bitcnt -= need
            val = self.bitbuf & mask(need)
            self.bitbuf = self.bitbuf >> need
            return val

        # We need to load from the inbuf for this
        # First, we compute how many bytes are required (more than need bits)
        # Load the bytes to the bifbuf value and store the count
        # Then once we have the number we can safely pickup bits from bitbuf
        # Decrement the bitcnt, increment the incnt
        n_bytes = math.ceil((need - self.bitcnt) / 8)
        self.load_bytes(n_bytes)

        val = self.get_bits(need)

        return val


def decode(s: State, h: Huffman):
    code = 0  # what is the read code till now
    first = 0  # where does the first canonical code for the length appear
    index = 0  # where does the length huffman codes start?
    for length in range(1, MAXBITS):
        code |= s.bits(1)
        count = h.count[length]
        # print("code = %b , count = %d" % (code ,count))
        if first <= code < first + count:
            return h.symbol[index + (code - first)]
        # Update , first, code and index
        first += count  # go to the last canonical huffman code for the length
        first *= 2  # in order to go to the next canonical huffman code, we have to descent the binary tree and hence * 2
        code *= 2  # make space for the next bit to occupy lsb position
        index += count  # get the index in the symbol array for the symbol
    return -10


def symbol_eof(symbol):
    return symbol == 256


def codes(s: State, length_huffman: Huffman, distance_huffman: Huffman):
    while True:
        symbol = decode(s, length_huffman)
        if symbol < 256:
            s.outbuf += bytes([symbol])
            s.outcnt += 1
        else:
            if symbol_eof(symbol):
                break
            symbol -= 257
            unqualified_length = lens[symbol]
            bits_to_read = lext[symbol]
            length = unqualified_length + s.bits(bits_to_read)

            # Get the distance code, to find what buffer to actually copy
            symbol = decode(s, distance_huffman)
            assert symbol >= 0
            unqualified_distance = dists[symbol]
            bits_to_read = dext[symbol]
            distance = unqualified_distance + s.bits(bits_to_read)

            assert distance <= s.outcnt

            while length:
                length -= 1
                s.outbuf.append(s.outbuf[s.outcnt - distance])
                s.outcnt += 1


virgin: bool = True
length_huffman: None | Huffman = None
distance_huffman: None | Huffman = None


def fixed(s: State):
    global virgin, length_huffman, distance_huffman
    if virgin:
        length_huffman = construct([8] * 144 + [9] * 112 + [7] * 24 + [8] * 8, 288)
        distance_huffman = construct([5] * 30, 30)
        virgin = False
    assert length_huffman is not None
    assert distance_huffman is not None
    return codes(s, length_huffman, distance_huffman)


def puff(source: bytes) -> bytes:
    s = State(inbuf=source, inlen=len(source))
    # Do not accept any other huffman kinds except for fixed huffman tables
    while True:
        last = s.bits(1)  # last is 1 for the actual last block
        type = s.bits(2)
        assert type == 1
        fixed(s)
        if last:
            break
    return bytes(s.outbuf)


"""
if __name__ == "__main__":
    import zlib

    src = "abcd"
    compressed = zlib.compress(bytes(src, "utf-8"))
    hdr = parse_zlib_header(compressed)
    print(puff(compressed[hdr.deflate_start :]))
"""
if __name__ == "__main__":
    import random
    import zlib

    def raw_deflate_fixed(data: bytes) -> bytes:
        c = zlib.compressobj(
            level=6,
            method=zlib.DEFLATED,
            wbits=-15,  # raw deflate, no zlib/gzip wrapper
            strategy=zlib.Z_FIXED,
        )
        compressed = c.compress(data) + c.flush()
        btype = (compressed[0] >> 1) & 0b11
        if btype != 1:
            raise ValueError(f"zlib emitted non-fixed block: BTYPE={btype}")
        return compressed

    rng = random.Random(0)

    for i in range(10_000):
        size = rng.randint(0, 1024)
        original = bytes(rng.choice(b"abcd") for _ in range(size))
        compressed = raw_deflate_fixed(original)

        try:
            got = puff(compressed)
        except Exception:
            print("crash on iteration:", i)
            print("original:", original)
            print("compressed:", compressed)
            raise

        if got != original:
            print("mismatch on iteration:", i)
            print("original:", original)
            print("got:     ", got)
            print("compressed:", compressed)
            raise AssertionError("puff output mismatch")

    print("ok")
