"""Repair of JPEG streams damaged by lost/corrupted packets.

Model: the entropy-coded data is a concatenation of received packets; at a
"break" (a bit position in the stream) some data is missing or garbled.
After a break the decoder resynchronises by itself, but
  * a few MCUs around the break are garbage,
  * the following MCUs are shifted (MCUs were lost),
  * DC predictors are wrong -> constant DC offset per component.
For every break we find the resync point, the number of lost MCUs (shift)
and DC offsets, then place the segment at its true position.
"""
import numpy as np
from jpegcore import Jpeg, JpegError, _idct_matrix, planes_to_rgb, ZIGZAG


class Break:
    def __init__(self, bit, source='auto'):
        self.bit = int(bit)          # bit position in destuffed stream where damage starts
        self.source = source
        self.resync_bit = None       # bit where trustworthy decoding restarts
        self.extra_skip = 0          # user: drop N more MCUs at segment start
        self.shift = None            # number of MCUs lost (true index gap)
        self.dc_off = None           # [Y, Cb, Cr] offset in quantized DC units (subtracted)
        self.auto_shift = None
        self.auto_dc = None
        self.locked = False          # user-edited values are kept on re-analysis
        self.score_curve = None
        self.conv = None
        self.null = False
        self.fit_key = None
        self.merged = False
        self.cands = []
        self.seg_first_true = None
        self.seg_len = 0

    def to_dict(self):
        return dict(bit=self.bit, extra_skip=self.extra_skip, shift=self.shift,
                    dc_off=None if self.dc_off is None else list(map(int, self.dc_off)),
                    locked=self.locked)


class Repairer:
    def __init__(self, data: bytes, log=print):
        self.log = log
        self.jp = Jpeg(data)
        jp = self.jp
        self.N = jp.n_mcu
        self.bpm = jp.blocks_per_mcu()
        self.naive = jp.decode()
        self.breaks = []
        self.C = _idct_matrix()
        self.q = [jp.qt[c['tq']].astype(np.float64) for c in jp.comps]
        self.packet = 0

    # ------------------------------------------------------------------
    # detection
    # ------------------------------------------------------------------
    def mcu_anomaly(self, res):
        st = res['starts'] + [res['end_bit']]
        bits = np.diff(st).astype(float)
        mx = np.array([max(np.abs(b[1:]).max() for b in m) for m in res['mcus']]) if res['mcus'] else np.zeros(0)
        n = len(bits)
        if n == 0:
            return bits, mx
        from numpy.lib.stride_tricks import sliding_window_view
        pad = 15
        bp = np.pad(bits, pad, mode='edge')
        win = sliding_window_view(bp, 2 * pad + 1)
        med = np.median(win, 1)
        mad = np.median(np.abs(win - med[:, None]), 1) + 3
        z = (bits - med) / mad
        return z, mx

    def edge_residuals(self, res=None):
        """Per-MCU mismatch between the MCU top edge and the bottom edge of the
        MCU above (naive placement)."""
        res = self.naive if res is None else res
        W = self.jp.mcux
        n = len(res['mcus'])
        tl = self.tiles(res['mcus'])
        r = np.full(n, np.nan)
        if n > W:
            s = 0
            for ci in range(len(tl)):
                w = 1.0 if ci == 0 else 2.0
                top = tl[ci][W:, :2].mean(1)
                bot = tl[ci][:-W, -2:].mean(1)
                s = s + w * np.abs(top - bot).mean(1)
            r[W:] = s
        return r

    def find_damage(self):
        """Return list of (mcu_index, start_byte, end_byte, strength) for MCUs where
        the stream is really damaged (spike + persistent misalignment after it)."""
        res = self.naive
        n = len(res['mcus'])
        z, mx = self.mcu_anomaly(res)
        r = self.edge_residuals(res)
        base = np.nanmedian(r)
        st = res['starts'] + [res['end_bit']]
        W = self.jp.mcux
        out = []
        cand = np.where((z > 6) | (mx >= 40))[0]
        for i in cand:
            a = i + 2
            b = min(n, i + 40)
            if b - a < 5 or i < W:
                continue
            after = np.nanmedian(r[a:b])
            if after > 4.0 * base:
                out.append((int(i), self.jp.bit_to_file_offset(st[i]),
                            self.jp.bit_to_file_offset(st[i + 1]), float(after / base)))
        # stream ended early (missing data at the end) is also damage, handled in analyze
        return out

    def detect_packet_size(self, damage=None, candidates=(2048, 1024, 512, 256, 128, 64, 32, 16)):
        """Packet size: the largest size whose boundaries sit right at the start
        of every damaged area."""
        damage = self.find_damage() if damage is None else damage
        firsts = []
        for d in damage:
            if firsts and d[0] - firsts[-1][0] <= 8:
                continue
            firsts.append(d)
        L = len(self.jp.data)
        if not firsts:
            return 0
        for p in candidates:
            ok = all(any(abs(k * p - d[1]) <= 16 for k in (d[1] // p, d[1] // p + 1)) for d in firsts)
            chance = (33.0 / p) ** len(firsts)
            if ok and (chance < 0.05 or (L % p == 0 and chance < 0.3)):
                return p
        return 0

    def detect_breaks(self, packet=None):
        jp = self.jp
        damage = self.find_damage()
        if packet is None:
            packet = self.detect_packet_size(damage)
        self.packet = packet
        st = self.naive['starts']
        cand = [(d[0], d[1], 'damage') for d in damage]
        if packet:
            # weaker anomalies right at packet boundaries are candidates too
            z, mx = self.mcu_anomaly(self.naive)
            for i in np.where((z > 6) | (mx >= 40))[0]:
                fa = jp.bit_to_file_offset(st[i])
                cand.append((int(i), fa, 'weak'))
        bitspos = {}
        for i, fa, kind in cand:
            if packet:
                ks = [k * packet for k in (fa // packet, fa // packet + 1) if abs(k * packet - fa) <= 16]
                if not ks:
                    continue
                b = int(np.searchsorted(jp.ecs_offs, ks[0])) * 8
            else:
                b = int(st[i])
            if b not in bitspos or kind == 'damage':
                bitspos[b] = kind
        out = []
        for b in sorted(bitspos):
            if out and b - out[-1].bit < 12 * 8:
                if bitspos[b] == 'damage':
                    out[-1].source = 'damage'
                continue
            br = Break(b, bitspos[b])
            out.append(br)
        self.breaks = out
        return self.breaks

    def add_break_at_mcu(self, mcu_index):
        """Manual break: user points at a (shown, naive) MCU."""
        st = self.naive['starts']
        if mcu_index >= len(st):
            return None
        b = int(st[mcu_index])
        if self.packet:
            fa = self.jp.bit_to_file_offset(b)
            fb = self.jp.bit_to_file_offset(st[mcu_index + 1]) if mcu_index + 1 < len(st) else fa + 8
            k = fb // self.packet
            if k * self.packet >= fa - 24:
                b = int(np.searchsorted(self.jp.ecs_offs, k * self.packet)) * 8
        for x in self.breaks:
            if abs(x.bit - b) < 64:
                return x
        br = Break(b, 'manual')
        self.breaks.append(br)
        self.breaks.sort(key=lambda x: x.bit)
        return br

    # ------------------------------------------------------------------
    # resync
    # ------------------------------------------------------------------
    def find_resync(self, bit, span=400, nmcu=30):
        """First MCU start after `bit` on which decodings from many different
        start offsets agree (the synchronised chain)."""
        jp = self.jp
        counts = {}
        paths = []
        for o in range(0, span):
            b0 = bit + o
            if b0 >= jp.nbits:
                break
            r = jp.decode(start_bit=b0, start_mcu=0, max_mcu=nmcu)
            paths.append(r['starts'])
            for s in r['starts']:
                counts[s] = counts.get(s, 0) + 1
        if not counts:
            return None, []
        conv = None
        for s in sorted(counts):
            before = min(len(paths), s - bit)
            if before >= 16 and counts[s] >= 0.9 * before:
                conv = s
                break
        if conv is None:
            conv = max(counts, key=counts.get)
        # candidate earlier starts: offsets whose path hits conv
        cands = sorted({bit + o for o, p in enumerate(paths) if conv in p and bit + o < conv})
        return conv, cands

    # ------------------------------------------------------------------
    # tiles for scoring
    # ------------------------------------------------------------------
    def tiles(self, mcus):
        """Pixel tiles of MCUs without the 128 level shift. Returns per component
        arrays (n, h, w)."""
        jp = self.jp
        C = self.C
        n = len(mcus)
        out = []
        bi0 = 0
        for ci, c in enumerate(jp.comps):
            nb = c['h'] * c['v']
            arr = np.zeros((n, 8 * c['v'], 8 * c['h']))
            if n:
                blocks = np.array([[m[bi0 + k] for k in range(nb)] for m in mcus], np.float64)
                blocks = blocks.reshape(n, nb, 8, 8) * self.q[ci]
                px = C.T @ blocks @ C
                for k in range(nb):
                    vy, hx = divmod(k, c['h'])
                    arr[:, vy * 8:vy * 8 + 8, hx * 8:hx * 8 + 8] = px[:, k]
            out.append(arr)
            bi0 += nb
        return out

    # ------------------------------------------------------------------
    # main analysis
    # ------------------------------------------------------------------
    def analyze(self, max_shift=None, progress=None):
        jp = self.jp
        if max_shift is None:
            max_shift = 3 * jp.mcux
        self.breaks.sort(key=lambda b: b.bit)
        active = [b for b in self.breaks if not b.null]
        nst = self.naive['starts'] + [self.naive['end_bit']]
        naive_index = {s: i for i, s in enumerate(self.naive['starts'])}
        first = self.naive
        cut0 = active[0].bit if active else jp.nbits + 1
        good0 = self._mcus_before(first, 0, cut0)
        known, tiles_known = {}, {}
        self.kmask = np.zeros(self.N, bool)
        self.kbot = [np.zeros((self.N, 8 * c['h'])) for c in jp.comps]
        self.kbits = np.full(self.N, np.nan)
        self._place(known, tiles_known, good0, 0, [0] * len(jp.comps), np.diff(nst)[:len(good0)])
        true_next = len(good0)
        self.last_end = nst[len(good0)] if good0 else 0
        self.garbage = set()
        for bi, br in enumerate(active):
            if progress:
                progress(bi, len(active))
            nxt = active[bi + 1].bit if bi + 1 < len(active) else None
            if br.conv is None:
                br.conv, br.cands = self.find_resync(br.bit)
            if br.conv is None:
                continue
            if nxt is not None and nxt <= br.conv:
                # next break lies inside the resync zone: merge it into this one
                active[bi + 1].null = True
                active[bi + 1].merged = True
                return self.analyze(max_shift, progress)
            cut = nxt if nxt is not None else jp.nbits + 1
            r = jp.decode(start_bit=br.conv, pred=[0] * len(jp.comps))
            seg = self._mcus_before(r, br.conv, cut)
            if not seg:
                br.seg_len = 0
                continue
            if (br.auto_shift is None or br.fit_key != (cut, true_next)) and not (br.locked and br.resync_bit is not None):
                br.fit_key = (cut, true_next)
                lost_bits = br.conv - self.last_end
                shift, off, curve, bsc = self._fit_shift(seg, tiles_known, true_next, max_shift, lost_bits)
                br.score_curve = curve
                if bsc is None and nxt is not None:
                    # segment too short to place: merge the next break into this one
                    active[bi + 1].null = True
                    active[bi + 1].merged = True
                    return self.analyze(max_shift, progress)
                # null hypothesis: nothing was lost here (naive decoding is right)
                if br.source != 'manual' and br.conv in naive_index:
                    j_conv = naive_index[br.conv]
                    j_cut = sum(1 for x in nst[1:] if x <= br.bit)
                    sn = j_conv - j_cut
                    mn, _, sen, _ = self._score_shift(self._prep_fit(seg), tiles_known, true_next, sn, full=True)
                    if mn is not None and bsc is not None and (shift == sn or mn - bsc[0] < 3 * np.hypot(sen, bsc[1])):
                        br.null = True
                        return self.analyze(max_shift, progress)
                m, p, poff = self._extend_prefix(br, seg, shift, off, tiles_known, true_next)
                br.resync_bit = p
                br.auto_shift = shift - m
                br.auto_dc = poff
            if not br.locked or br.shift is None:
                br.shift, br.dc_off = br.auto_shift, list(br.auto_dc)
            r = jp.decode(start_bit=br.resync_bit, pred=[0] * len(jp.comps))
            seg = self._mcus_before(r, br.resync_bit, cut)
            sbits = np.diff(r['starts'][:len(seg) + 1] if len(r['starts']) > len(seg) else r['starts'] + [r['end_bit']])[:len(seg)]
            seg = seg[br.extra_skip:]
            sbits = sbits[br.extra_skip:]
            start = true_next + br.shift + br.extra_skip
            br.seg_first_true = start
            br.seg_len = len(seg)
            self._place(known, tiles_known, seg, start, br.dc_off, sbits)
            self._trim_start(known, tiles_known, start, len(seg), br)
            true_next = start + len(seg)
            self.last_end = br.resync_bit + int(np.sum(sbits)) + 0
        # dense-garbage MCUs left in the image (corrupted but not lost data)
        for t, m in list(known.items()):
            nz = sum(int((b[1:] != 0).sum()) for b in m)
            mxv = max(int(np.abs(b[1:]).max()) for b in m)
            if nz >= 60 and mxv <= 3:
                self.garbage.add(t)
                del known[t]
        self.known = known
        return known

    def _trim_start(self, known, tiles_known, start, n, br, look=8):
        """Drop leading MCUs of a segment that clearly don't fit (residual garbage)."""
        W = self.jp.mcux
        zero = [0] * len(self.jp.comps)
        res = []
        for k in range(min(n, W)):
            t = start + k
            if t - W in tiles_known and t in tiles_known:
                tl = [[x] for x in tiles_known[t]]
                res.append(self._resid([np.array(v) for v in tl], 0, tiles_known[t - W], zero))
        if len(res) < 10:
            return
        thr = max(4 * np.median(res), np.percentile(res, 97))
        br.trimmed = []
        for k in range(min(n, look)):
            t = start + k
            if t - W not in tiles_known or t not in tiles_known:
                continue
            tl = [np.array([x]) for x in tiles_known[t]]
            if self._resid(tl, 0, tiles_known[t - W], zero) > thr:
                del known[t]
                del tiles_known[t]
                self.kmask[t] = False
                br.trimmed.append(t)

    def _extend_prefix(self, br, seg, shift, off, tiles_known, true_next):
        """Among start candidates before the sync point choose the earliest one whose
        extra MCUs look like valid image data at their implied position."""
        jp = self.jp
        W = jp.mcux
        start = true_next + shift
        # residual threshold from the segment's own first row
        tl = self.tiles(seg[:W])
        res = []
        for k in range(len(seg[:W])):
            a = start + k - W
            if a in tiles_known:
                res.append(self._resid(tl, k, tiles_known[a], off))
        thr = max(3 * np.median(res), np.percentile(res, 95)) if len(res) > 5 else 1e9
        best = (0, br.conv, off)
        seen = set()
        for p in br.cands:
            r = jp.decode(start_bit=p, pred=[0] * len(jp.comps), max_mcu=80)
            pre = self._mcus_before(r, p, br.conv)
            m = len(pre)
            if m == 0 or len(r['starts']) <= m or r['starts'][m] != br.conv:
                continue
            pred = [0] * len(jp.comps)
            for mm in pre:
                for bi, b in enumerate(mm):
                    pred[self.bpm[bi]] = b[0]
            poff = [off[ci] + pred[ci] for ci in range(len(off))]
            tlp = self.tiles(pre)
            # count trailing MCUs (closest to the sync point) that look valid
            good = 0
            for k in range(m - 1, -1, -1):
                a = start - m + k - W
                if start - m + k < true_next or a not in tiles_known:
                    break
                if self._resid(tlp, k, tiles_known[a], poff) > thr:
                    break
                good += 1
            if good > best[0]:
                # decoding restarts at the first good MCU with zero predictors:
                # remove the predictor accumulated over the discarded garbage MCUs
                pg = [0] * len(jp.comps)
                for mm in pre[:m - good]:
                    for bi, b in enumerate(mm):
                        pg[self.bpm[bi]] = b[0]
                best = (good, r['starts'][m - good], [int(poff[ci] - pg[ci]) for ci in range(len(poff))])
        return best

    def _resid(self, tl, k, above, off):
        s = 0
        for ci in range(len(tl)):
            o = off[ci] * self.q[ci][0, 0] / 8
            w = 1.0 if ci == 0 else 2.0
            s += w * np.abs(tl[ci][k][:2].mean(0) - o - above[ci][-2:].mean(0)).mean()
        return s

    def _mcus_before(self, res, start_bit, cut):
        st = res['starts'] + [res['end_bit']]
        out = []
        for i, m in enumerate(res['mcus']):
            if st[i + 1] <= cut:
                out.append(m)
            else:
                break
        return out

    def _place(self, known, tiles_known, seg, start, dc_off, bits=None):
        if not seg:
            return
        if bits is not None:
            for k, b in enumerate(bits):
                if 0 <= start + k < self.N:
                    self.kbits[start + k] = b
        fixed = []
        for m in seg:
            mm = []
            for bi, b in enumerate(m):
                ci = self.bpm[bi]
                b = b.copy()
                b[0] -= int(dc_off[ci])
                mm.append(b)
            fixed.append(mm)
        tl = self.tiles(fixed)
        for k, m in enumerate(fixed):
            t = start + k
            if 0 <= t < self.N:
                known[t] = m
                tiles_known[t] = [tl[ci][k] for ci in range(len(tl))]
                self.kmask[t] = True
                for ci in range(len(tl)):
                    self.kbot[ci][t] = tl[ci][k][-2:].mean(0)

    def _prep_fit(self, seg):
        use = min(len(seg), 3 * self.jp.mcux)
        tl = self.tiles(seg[:use])
        return use, [tl[ci][:, :2].mean(1) for ci in range(len(tl))]

    def _score_shift(self, prep, tiles_known, true_next, shift, full=False):
        """Mean edge mismatch (after best DC offset) between the segment placed at
        true_next+shift and the known MCUs above it. Returns (mean, offsets[, se, n])."""
        W = self.jp.mcux
        use, tops = prep
        start = true_next + shift
        k = np.arange(use)
        idx = start + k - W
        valid = (idx >= 0) & (start + k < self.N)
        valid[valid] &= self.kmask[idx[valid]]
        n = int(valid.sum())
        if n < 8:
            return (None, None, None, 0) if full else (None, None)
        per = 0
        offs = []
        iv = idx[valid]
        for ci in range(len(tops)):
            D = tops[ci][valid] - self.kbot[ci][iv]
            o = np.median(D)
            offs.append(o)
            per = per + (1.0 if ci == 0 else 2.0) * np.abs(D - o).mean(1)
        m = float(per.mean())
        se = float(per.std() / np.sqrt(n) + 0.02 * m)
        return (m, offs, se, n) if full else (m, offs)

    def _to_dc(self, offs):
        return [int(round(offs[ci] * 8 / self.q[ci][0, 0])) for ci in range(len(offs))]

    def expected_shift(self, true_next, lost_bits):
        """How many MCUs fit into lost_bits, using bit sizes of the MCUs in the
        row above (vertical correlation of detail)."""
        W = self.jp.mcux
        kb = self.kbits
        local = np.nanmedian(kb[max(0, true_next - 2 * W):true_next]) if true_next else 48
        if not np.isfinite(local):
            local = 48
        acc, s = 0.0, 0
        while acc < lost_bits and s < 4 * W:
            a = true_next + s - W
            b = kb[a] if 0 <= a < self.N and np.isfinite(kb[a]) else local
            acc += 0.5 * b + 0.5 * local
            s += 1
        return s - (acc - lost_bits) / max(local, 1)

    def _fit_shift(self, seg, tiles_known, true_next, max_shift, lost_bits=None):
        """Search number of lost MCUs. Combines edge continuity (with confidence
        bound) and a prior from the number of discarded bits (+ whole lost packets).
        Returns (shift, dc_offsets[int], curve, (mean, se))."""
        prep = self._prep_fit(seg)
        res = []
        for shift in range(0, max_shift + 1):
            res.append(self._score_shift(prep, tiles_known, true_next, shift, full=True))
        crit = np.array([np.nan if m is None else m + 2 * se for m, o, se, n in res])
        if np.all(np.isnan(crit)):
            return 0, [0] * len(prep[1]), list(crit), None
        ib = int(np.nanargmin(crit))
        se_b = res[ib][2]
        cost = (crit - crit[ib]) / max(se_b, 1e-6)
        if lost_bits is not None and lost_bits > 0:
            pbits = 8 * (self.packet or 64)
            prior = np.full(len(cost), np.inf)
            s_arr = np.arange(len(cost))
            for L in range(0, 40):
                E = self.expected_shift(true_next, lost_bits + L * pbits)
                if E > max_shift + 10:
                    break
                sig = 0.12 * E + 1.5
                prior = np.minimum(prior, 0.5 * ((s_arr - E) / sig) ** 2 + 3.0 * L)
            cost = cost + prior
        cost = np.where(np.isnan(cost), np.inf, cost)
        shift = int(np.argmin(cost))
        m, offs, se, n = res[shift]
        self.last_cost = cost
        return shift, self._to_dc(offs), list(cost), (m, se)

    # ------------------------------------------------------------------
    # output
    # ------------------------------------------------------------------
    def render(self, known=None, fill=True):
        jp = self.jp
        known = self.known if known is None else known
        mcus = [known.get(i) for i in range(self.N)]
        rgb = jp.render(mcus)
        mask = self.lost_mask(known)
        if fill and mask.any():
            rgb = inpaint(rgb, mask)
        return rgb, mask

    def lost_mask(self, known=None):
        jp = self.jp
        known = self.known if known is None else known
        m = np.zeros((jp.mcuy * jp.mcuh, jp.mcux * jp.mcuw), bool)
        for i in range(self.N):
            if i not in known:
                y, x = divmod(i, jp.mcux)
                m[y * jp.mcuh:(y + 1) * jp.mcuh, x * jp.mcuw:(x + 1) * jp.mcuw] = True
        return m[:jp.height, :jp.width]


def inpaint(rgb, mask, use_cv2=True):
    """Fill masked pixels. OpenCV (Telea) if installed, else harmonic fill
    (Laplace equation) solved band by band with a coarse-to-fine scheme."""
    if use_cv2:
        try:
            import cv2
            m = mask.astype(np.uint8) * 255
            m = cv2.dilate(m, np.ones((3, 3), np.uint8))
            return cv2.inpaint(rgb, m, 12, cv2.INPAINT_TELEA)
        except ImportError:
            pass
    out = rgb.astype(np.float32).copy()
    rows = np.where(mask.any(1))[0]
    if len(rows) == 0:
        return rgb
    # group masked rows into bands
    bands = []
    a = b = rows[0]
    for r in rows[1:]:
        if r - b > 32:
            bands.append((a, b)); a = r
        b = r
    bands.append((a, b))
    H = rgb.shape[0]
    for a, b in bands:
        y0, y1 = max(0, a - 24), min(H, b + 25)
        sub = out[y0:y1]
        m = mask[y0:y1]
        sub[m] = np.nan
        out[y0:y1] = _harmonic(sub, m)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def _harmonic(img, m, iters=150):
    h, w = m.shape
    if min(h, w) > 16:
        # coarse solution as initial guess
        hs, ws = (h + 1) // 2, (w + 1) // 2
        pad = np.full((hs * 2, ws * 2, img.shape[2]), np.nan, np.float32)
        pad[:h, :w] = img
        blocks = pad.reshape(hs, 2, ws, 2, -1)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            small = np.nanmean(blocks, axis=(1, 3))
        ms = np.isnan(small[..., 0])
        small = _harmonic(small, ms, iters)
        init = np.repeat(np.repeat(small, 2, 0), 2, 1)[:h, :w]
    else:
        known = img[~m]
        init = np.broadcast_to(known.mean(0) if len(known) else 128, img.shape).copy()
    x = img.copy()
    x[m] = init[m]
    for _ in range(iters):
        p = np.pad(x, ((1, 1), (1, 1), (0, 0)), mode='edge')
        avg = (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]) * 0.25
        x[m] = avg[m]
    return x


def export_jpeg(rep, rgb_filled):
    """Repaired JPEG: original coefficients where known (no recompression), DCT of
    the inpainted picture for lost MCUs."""
    from jpegcore import encode_jpeg, forward_dct_quant
    lost = [i for i in range(rep.N) if i not in rep.known]
    filled = forward_dct_quant(rep.jp, rgb_filled, lost)
    mcus = [rep.known.get(i, filled.get(i)) for i in range(rep.N)]
    mcus = [[np.asarray(b).reshape(64) for b in m] for m in mcus]
    return encode_jpeg(rep.jp, mcus)
