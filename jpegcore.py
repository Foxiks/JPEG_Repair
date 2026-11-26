"""Minimal baseline JPEG decoder working at coefficient level, with bit-position
tracking per MCU, used for analysis and repair of corrupted streams."""
import struct
import numpy as np

ZIGZAG = np.array([
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5,
    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63])


class JpegError(Exception):
    pass


class Huff:
    def __init__(self, counts, symbols):
        # lookup: (length, code) -> symbol ; build maxcode tables
        self.lookup = {}
        code = 0
        k = 0
        for length in range(1, 17):
            for _ in range(counts[length - 1]):
                self.lookup[(length, code)] = symbols[k]
                k += 1
                code += 1
            code <<= 1
        self.maxlen = max(l for l, _ in self.lookup) if self.lookup else 0
        # 16-bit peek table: index = next 16 bits -> symbol, code length (0 = invalid)
        self.sym = np.zeros(65536, np.int32)
        self.len = np.zeros(65536, np.int32)
        for (length, code), s in self.lookup.items():
            lo = code << (16 - length)
            hi = (code + 1) << (16 - length)
            self.sym[lo:hi] = s
            self.len[lo:hi] = length
        self.sym_l = self.sym.tolist()
        self.len_l = self.len.tolist()


class Jpeg:
    def __init__(self, data: bytes):
        self.data = data
        self.qt = {}
        self.ht = {}
        self.parse()

    def parse(self):
        d = self.data
        if d[:2] != b'\xff\xd8':
            raise JpegError('not a JPEG (no SOI)')
        i = 2
        self.restart_interval = 0
        while i < len(d):
            if d[i] != 0xFF:
                raise JpegError('bad marker at %d' % i)
            m = d[i + 1]
            if m == 0xFF:
                i += 1
                continue
            L = struct.unpack('>H', d[i + 2:i + 4])[0]
            seg = d[i + 4:i + 2 + L]
            if m == 0xDB:
                p = 0
                while p < len(seg):
                    pq, tq = seg[p] >> 4, seg[p] & 15
                    if pq:
                        vals = struct.unpack('>64H', seg[p + 1:p + 129]); p += 129
                    else:
                        vals = list(seg[p + 1:p + 65]); p += 65
                    q = np.zeros(64, np.int32)
                    q[ZIGZAG] = np.array(vals)
                    self.qt[tq] = q.reshape(8, 8)
            elif m in (0xC0, 0xC1):
                self.precision = seg[0]
                self.height, self.width = struct.unpack('>HH', seg[1:5])
                n = seg[5]
                self.comps = []
                for k in range(n):
                    cid, hv, tq = seg[6 + 3 * k], seg[7 + 3 * k], seg[8 + 3 * k]
                    self.comps.append(dict(id=cid, h=hv >> 4, v=hv & 15, tq=tq))
            elif m == 0xC2:
                raise JpegError('progressive JPEG is not supported yet')
            elif m == 0xC4:
                p = 0
                while p < len(seg):
                    tc, th = seg[p] >> 4, seg[p] & 15
                    counts = list(seg[p + 1:p + 17])
                    nsym = sum(counts)
                    syms = list(seg[p + 17:p + 17 + nsym])
                    self.ht[(tc, th)] = Huff(counts, syms)
                    p += 17 + nsym
            elif m == 0xDD:
                self.restart_interval = struct.unpack('>H', seg[:2])[0]
            elif m == 0xDA:
                n = seg[0]
                self.scan = []
                for k in range(n):
                    cid, t = seg[1 + 2 * k], seg[2 + 2 * k]
                    self.scan.append((cid, t >> 4, t & 15))
                self.scan_start = i + 2 + L
                break
            i += 2 + L
        self.hmax = max(c['h'] for c in self.comps)
        self.vmax = max(c['v'] for c in self.comps)
        self.mcuw = 8 * self.hmax
        self.mcuh = 8 * self.vmax
        self.mcux = (self.width + self.mcuw - 1) // self.mcuw
        self.mcuy = (self.height + self.mcuh - 1) // self.mcuh
        self.n_mcu = self.mcux * self.mcuy
        self._destuff()

    def _destuff(self):
        """Extract entropy-coded bytes (remove FF00 stuffing), stop at a real marker.
        Keeps a map from destuffed byte index to file offset."""
        d = self.data
        out = bytearray()
        offs = []
        j = self.scan_start
        self.markers_in_scan = []
        while j < len(d):
            b = d[j]
            if b == 0xFF and j + 1 < len(d):
                nb = d[j + 1]
                if nb == 0x00:
                    out.append(0xFF); offs.append(j); j += 2; continue
                if 0xD0 <= nb <= 0xD7:
                    self.markers_in_scan.append((len(out), j, nb))
                    j += 2; continue
                if nb == 0xFF:
                    j += 1; continue
                self.scan_end = j
                break
            out.append(b); offs.append(j); j += 1
        else:
            self.scan_end = len(d)
        self.ecs = bytes(out)
        self.ecs_offs = offs
        # bit array for fast access
        self.bits = np.unpackbits(np.frombuffer(self.ecs, np.uint8))
        self.nbits = len(self.bits)
        # peek16[p] = next 16 bits starting at bit p (zero padded)
        b = np.concatenate([self.bits, np.zeros(16, np.uint8)]).astype(np.int64)
        pk = np.zeros(self.nbits + 1, np.int64)
        for i in range(16):
            pk += b[i:i + self.nbits + 1] << (15 - i)
        self.peek16 = pk.tolist()

    def bit_to_file_offset(self, bitpos):
        k = bitpos // 8
        if k < len(self.ecs_offs):
            return self.ecs_offs[k]
        return self.scan_end

    # ---------------- entropy decoding -----------------
    def blocks_per_mcu(self):
        out = []
        for ci, c in enumerate(self.comps):
            for _ in range(c['h'] * c['v']):
                out.append(ci)
        return out

    def decode(self, start_bit=0, start_mcu=0, pred=None, max_mcu=None,
               stop_on_error=True):
        """Decode MCUs from a bit position. Returns dict with coefficient blocks
        per MCU, MCU start bits, end bit, predictors and error info."""
        nbits = self.nbits
        pk = self.peek16
        scanmap = {cid: (td, ta) for cid, td, ta in self.scan}
        comp_tabs = []
        for c in self.comps:
            td, ta = scanmap[c['id']]
            dc, ac = self.ht[(0, td)], self.ht[(1, ta)]
            comp_tabs.append((dc.sym_l, dc.len_l, ac.sym_l, ac.len_l))
        bpm = self.blocks_per_mcu()
        tabs = [comp_tabs[ci] for ci in bpm]
        pred = list(pred) if pred is not None else [0] * len(self.comps)
        pos = start_bit
        mcus = []
        starts = []
        err = None
        end_mcu = self.n_mcu if max_mcu is None else min(self.n_mcu, start_mcu + max_mcu)
        m = start_mcu
        ri = self.restart_interval
        zz = ZIGZAG.tolist()
        while m < end_mcu:
            if ri and m > start_mcu and m % ri == 0:
                pos = (pos + 7) // 8 * 8
                pred = [0] * len(self.comps)
            starts.append(pos)
            mstart = pos
            blocks = []
            try:
                for bi, ci in enumerate(bpm):
                    dsym, dlen, asym, alen = tabs[bi]
                    if pos >= nbits:
                        raise JpegError('eof')
                    v = pk[pos]
                    L = dlen[v]
                    if L == 0:
                        raise JpegError('bad huffman code')
                    t = dsym[v]
                    pos += L
                    if t > 11:
                        raise JpegError('bad DC size')
                    if t:
                        if pos + t > nbits:
                            raise JpegError('eof')
                        x = pk[pos] >> (16 - t)
                        pos += t
                        if x < (1 << (t - 1)):
                            x -= (1 << t) - 1
                        pred[ci] += x
                    coef = [0] * 64
                    coef[0] = pred[ci]
                    k = 1
                    while k < 64:
                        if pos >= nbits:
                            raise JpegError('eof')
                        v = pk[pos]
                        L = alen[v]
                        if L == 0:
                            raise JpegError('bad huffman code')
                        rs = asym[v]
                        pos += L
                        r, s = rs >> 4, rs & 15
                        if s == 0:
                            if r == 15:
                                k += 16
                                continue
                            break
                        k += r
                        if k > 63:
                            raise JpegError('AC index overflow')
                        if pos + s > nbits:
                            raise JpegError('eof')
                        x = pk[pos] >> (16 - s)
                        pos += s
                        if x < (1 << (s - 1)):
                            x -= (1 << s) - 1
                        coef[zz[k]] = x
                        k += 1
                    blocks.append(np.array(coef, np.int32))
            except JpegError as e:
                err = (m, mstart, str(e))
                starts.pop()
                pos = mstart
                break
            mcus.append(blocks)
            m += 1
        return dict(mcus=mcus, starts=starts, end_bit=pos, next_mcu=m,
                    pred=pred, err=err)

    # ---------------- reconstruction -----------------
    def render(self, coef_mcus, first_mcu=0, mask=None):
        """Vectorised IDCT of all MCUs (None -> mid-grey)."""
        C = _idct_matrix()
        n = self.n_mcu
        planes = []
        bi0 = 0
        for ci, c in enumerate(self.comps):
            nb = c['h'] * c['v']
            arr = np.zeros((n, nb, 64), np.float32)
            for mi, blocks in enumerate(coef_mcus):
                if blocks is not None:
                    arr[mi] = np.array(blocks[bi0:bi0 + nb])
            q = self.qt[c['tq']].astype(np.float32)
            Cf = C.astype(np.float32)
            px = Cf.T @ (arr.reshape(n, nb, 8, 8) * q) @ Cf + 128
            px = px.reshape(self.mcuy, self.mcux, c['v'], c['h'], 8, 8)
            plane = px.transpose(0, 2, 4, 1, 3, 5).reshape(self.mcuy * c['v'] * 8, self.mcux * c['h'] * 8)
            planes.append(plane)
            bi0 += nb
        return planes_to_rgb(self, planes)

    def render_slow(self, coef_mcus, first_mcu=0, mask=None):
        """coef_mcus: list (len n_mcu) of block lists or None. Returns RGB uint8."""
        C = _idct_matrix()
        bpm = self.blocks_per_mcu()
        H = self.mcuy * self.mcuh
        W = self.mcux * self.mcuw
        planes = []
        for ci, c in enumerate(self.comps):
            sh = self.vmax // c['v']; sw = self.hmax // c['h']
            planes.append(np.full((H // sh, W // sw), 128.0, np.float32))
        q = [self.qt[c['tq']] for c in self.comps]
        for mi, blocks in enumerate(coef_mcus):
            if blocks is None:
                continue
            my, mx = divmod(mi, self.mcux)
            bi = 0
            for ci, c in enumerate(self.comps):
                for vy in range(c['v']):
                    for hx in range(c['h']):
                        b = blocks[bi].reshape(8, 8) * q[ci]
                        px = C.T @ b @ C + 128
                        y0 = (my * c['v'] + vy) * 8; x0 = (mx * c['h'] + hx) * 8
                        planes[ci][y0:y0 + 8, x0:x0 + 8] = px
                        bi += 1
        return planes_to_rgb(self, planes)


def planes_to_rgb(jp, planes):
    H = jp.mcuy * jp.mcuh; W = jp.mcux * jp.mcuw
    full = []
    for ci, c in enumerate(jp.comps):
        sh = jp.vmax // c['v']; sw = jp.hmax // c['h']
        p = planes[ci]
        if sh > 1 or sw > 1:
            p = _upsample(p, sh, sw)
        full.append(p[:H, :W])
    if len(full) == 1:
        rgb = np.stack([full[0]] * 3, -1)
    else:
        Y, Cb, Cr = full[0], full[1] - 128, full[2] - 128
        rgb = np.stack([Y + 1.402 * Cr, Y - 0.344136 * Cb - 0.714136 * Cr, Y + 1.772 * Cb], -1)
    return np.clip(rgb[:jp.height, :jp.width] + 0.5, 0, 255).astype(np.uint8)


def _upsample(p, sh, sw):
    # smooth (fancy-like) upsampling via bilinear
    H, W = p.shape
    ys = (np.arange(H * sh) + 0.5) / sh - 0.5
    xs = (np.arange(W * sw) + 0.5) / sw - 0.5
    y0 = np.clip(np.floor(ys).astype(int), 0, H - 1); y1 = np.clip(y0 + 1, 0, H - 1)
    x0 = np.clip(np.floor(xs).astype(int), 0, W - 1); x1 = np.clip(x0 + 1, 0, W - 1)
    fy = np.clip(ys - np.floor(ys), 0, 1)[:, None]; fx = np.clip(xs - np.floor(xs), 0, 1)[None, :]
    a = p[y0][:, x0]; b = p[y0][:, x1]; c = p[y1][:, x0]; d = p[y1][:, x1]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


_C = None


def _idct_matrix():
    global _C
    if _C is None:
        C = np.zeros((8, 8))
        for k in range(8):
            for n in range(8):
                C[k, n] = (np.sqrt(1 / 8) if k == 0 else np.sqrt(2 / 8)) * np.cos(np.pi * (2 * n + 1) * k / 16)
        _C = C
    return _C


# ---------------------------------------------------------------------------
# Baseline encoder for already-quantised coefficients (lossless re-packing)
# ---------------------------------------------------------------------------
def _build_codes(counts, symbols):
    codes = {}
    code = 0
    k = 0
    for length in range(1, 17):
        for _ in range(counts[length - 1]):
            codes[symbols[k]] = (code, length)
            k += 1
            code += 1
        code <<= 1
    return codes


STD_DC_L = ([0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0], list(range(12)))
STD_DC_C = ([0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0], list(range(12)))
STD_AC_L = ([0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7d], [
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
    0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0,
    0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7,
    0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5,
    0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2,
    0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa])
STD_AC_C = ([0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77], [
    0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
    0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0,
    0x15, 0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26,
    0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
    0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
    0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
    0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5,
    0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3,
    0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda,
    0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa])


def _segment(marker, payload):
    return bytes([0xFF, marker]) + struct.pack('>H', len(payload) + 2) + payload


def encode_jpeg(jp, coef_mcus):
    """Write a baseline JPEG from quantised coefficients (list of MCUs, each a list
    of 64-int zigzag-free blocks in natural order), reusing the source quant tables.
    Huffman tables: standard ones (cover every symbol)."""
    out = bytearray(b'\xff\xd8')
    out += _segment(0xE0, b'JFIF\x00\x01\x02\x00\x00\x01\x00\x01\x00\x00')
    for tq, q in sorted(jp.qt.items()):
        zz = q.reshape(64)[ZIGZAG]
        if zz.max() > 255:
            out += _segment(0xDB, bytes([0x10 | tq]) + struct.pack('>64H', *[int(v) for v in zz]))
        else:
            out += _segment(0xDB, bytes([tq]) + bytes(int(v) for v in zz))
    sof = struct.pack('>BHHB', 8, jp.height, jp.width, len(jp.comps))
    for c in jp.comps:
        sof += bytes([c['id'], (c['h'] << 4) | c['v'], c['tq']])
    out += _segment(0xC0, sof)
    tabs = [(0, 0, STD_DC_L), (1, 0, STD_AC_L), (0, 1, STD_DC_C), (1, 1, STD_AC_C)]
    for tc, th, (cnt, sym) in tabs:
        out += _segment(0xC4, bytes([(tc << 4) | th]) + bytes(cnt) + bytes(sym))
    sos = bytes([len(jp.comps)])
    for ci, c in enumerate(jp.comps):
        t = 0 if ci == 0 else 1
        sos += bytes([c['id'], (t << 4) | t])
    sos += bytes([0, 63, 0])
    out += _segment(0xDA, sos)
    dcc = [_build_codes(*STD_DC_L), _build_codes(*STD_DC_C)]
    acc = [_build_codes(*STD_AC_L), _build_codes(*STD_AC_C)]
    bpm = jp.blocks_per_mcu()
    # bit writer
    acc_bits = 0
    nacc = 0
    buf = bytearray()

    def put(code, length):
        nonlocal acc_bits, nacc
        acc_bits = (acc_bits << length) | code
        nacc += length
        while nacc >= 8:
            nacc -= 8
            byte = (acc_bits >> nacc) & 0xFF
            buf.append(byte)
            if byte == 0xFF:
                buf.append(0)
        acc_bits &= (1 << nacc) - 1 if nacc else 0

    def magnitude(v):
        a = abs(int(v))
        s = a.bit_length()
        bits = int(v) if v >= 0 else int(v) + (1 << s) - 1
        return s, bits

    pred = [0] * len(jp.comps)
    zero = np.zeros(64, np.int32)
    for blocks in coef_mcus:
        for bi, ci in enumerate(bpm):
            b = blocks[bi] if blocks is not None else zero
            t = 0 if ci == 0 else 1
            zz = np.asarray(b).reshape(64)[ZIGZAG]
            diff = int(zz[0]) - pred[ci]
            pred[ci] = int(zz[0])
            s, bits = magnitude(diff)
            c, l = dcc[t][s]
            put(c, l)
            if s:
                put(bits, s)
            run = 0
            nzidx = np.nonzero(zz[1:])[0]
            last = nzidx[-1] + 1 if len(nzidx) else 0
            for k in range(1, last + 1):
                v = int(zz[k])
                if v == 0:
                    run += 1
                    continue
                while run > 15:
                    c, l = acc[t][0xF0]
                    put(c, l)
                    run -= 16
                s, bits = magnitude(v)
                c, l = acc[t][(run << 4) | s]
                put(c, l)
                put(bits, s)
                run = 0
            if last < 63:
                c, l = acc[t][0x00]
                put(c, l)
    if nacc:
        put((1 << (8 - nacc)) - 1, 8 - nacc)
    out += buf
    out += b'\xff\xd9'
    return bytes(out)


def forward_dct_quant(jp, rgb, mcu_indices):
    """Quantised DCT blocks for selected MCUs computed from an RGB image."""
    C = _idct_matrix()
    H = jp.mcuy * jp.mcuh
    W = jp.mcux * jp.mcuw
    img = np.zeros((H, W, 3), np.float64)
    img[:jp.height, :jp.width] = rgb
    img[jp.height:, :jp.width] = rgb[-1:]
    img[:, jp.width:] = img[:, jp.width - 1:jp.width]
    R, G, B = img[..., 0], img[..., 1], img[..., 2]
    Y = 0.299 * R + 0.587 * G + 0.114 * B
    Cb = -0.168736 * R - 0.331264 * G + 0.5 * B + 128
    Cr = 0.5 * R - 0.418688 * G - 0.081312 * B + 128
    planes = [Y, Cb, Cr][:len(jp.comps)]
    out = {}
    for mi in mcu_indices:
        my, mx = divmod(mi, jp.mcux)
        blocks = []
        for ci, c in enumerate(jp.comps):
            sh = jp.vmax // c['v']; sw = jp.hmax // c['h']
            q = jp.qt[c['tq']]
            for vy in range(c['v']):
                for hx in range(c['h']):
                    y0 = my * jp.mcuh + vy * 8 * sh; x0 = mx * jp.mcuw + hx * 8 * sw
                    blk = planes[ci][y0:y0 + 8 * sh, x0:x0 + 8 * sw]
                    if sh > 1 or sw > 1:
                        blk = blk.reshape(8, sh, 8, sw).mean((1, 3))
                    d = C @ (blk - 128) @ C.T
                    blocks.append(np.round(d / q).astype(np.int32).reshape(64))
        out[mi] = blocks
    return out
