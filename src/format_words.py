def format_word(value):
    rem = value << 10
    for i in range(14, 9, -1):
        if rem & (1 << i):
            rem ^= 0x537 << (i - 10)
    return ((value << 10) | rem) ^ 0x5412


WORDS = {format_word(x): ("MLHQ"[x >> 3], x & 7) for x in range(32)}
