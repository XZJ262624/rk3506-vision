"""UART V3 对照函数。没有相机、串口或平台依赖，调用者负责时序确认。"""


def measure(cards, divider, overflow=False, ambiguous=False):
    """输入已还原的 [x,y,w,h,digit] 与 [slope,intercept,top,bottom]。
    返回候选六项或 None。只有两次观测确认后才可交给 encode 作为有效数据。
    """
    n = len(cards)
    if overflow or ambiguous or not 1 <= n <= 4 or divider is None:
        return None
    k, b, lo, hi = divider
    ordered = sorted(cards, key=lambda p: 2*p[0] + p[2])
    left = 0
    y2_sum = 0
    for i, (x, y, w, h, d) in enumerate(ordered):
        if not (0 <= d <= 9 and w > 0 and h > 0 and 0 <= x <= 640-w and 0 <= y <= 480-h):
            return None
        cy = y + h/2
        dx = x + w/2 - (k*cy + b)
        if not lo <= cy <= hi or (n > 1 and abs(dx) < 1):
            return None
        if dx < 0 or (n == 1 and abs(dx) <= 12):
            if i != left:
                return None
            left += 1
        y2_sum += 2*y + h
    if left > 2 or n-left > 2:
        return None
    result = [0, 0, 0, 0, min(479, (y2_sum+n)//(2*n)), n]
    for i, card in enumerate(ordered):
        result[2-left+i] = card[4]
    return result


def crc16(data):
    crc = 0xffff
    for value in data:
        crc ^= value << 8
        for _ in range(8):
            crc = ((crc << 1) ^ (0x1021 if crc & 0x8000 else 0)) & 0xffff
    return crc


def encode(seq, frame_ms, confirmed=None):
    """confirmed 为已确认的六项数据。省略或传 None 时生成合法空包。"""
    valid = confirmed is not None
    if valid:
        if (len(confirmed) != 6 or any(type(v) is not int for v in confirmed)
                or any(v < 0 or v > 9 for v in confirmed[:4])
                or not 0 <= confirmed[4] <= 479 or not 1 <= confirmed[5] <= 4
                or sum(v != 0 for v in confirmed[:4]) > confirmed[5]):
            raise ValueError("invalid V3 payload")
    out = bytearray(24)
    out[0:4] = bytes((0xA5, 0x5A, 3, int(valid)))
    for i in range(2):
        out[4+i] = (seq >> (8*i)) & 255
    for i in range(4):
        out[6+i] = (frame_ms >> (8*i)) & 255
    if valid:
        for i, v in enumerate(confirmed):
            out[10+2*i] = v & 255
            out[11+2*i] = v >> 8
    crc = crc16(out[2:22])
    out[22] = crc & 255
    out[23] = crc >> 8
    return bytes(out)
