#!/usr/bin/env python3
"""JPEG Repair — восстановление JPEG, повреждённых при передаче (битые/потерянные
пакеты, обрезанный конец файла).

Запуск интерфейса:   python jpeg_repair.py [файл]
Пакетный режим:      python jpeg_repair.py файл -o результат.jpg [--packet 64|auto|0]

Требуется: Python 3.9+, numpy, Pillow. Желательно: opencv-python (лучше заливка).
"""
import os
import sys
import threading
import queue
import argparse
import bisect
import traceback

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jpegcore import JpegError
from repair import Repairer, export_jpeg

APP_TITLE = 'JPEG Repair — восстановление битых JPEG'
DEFAULT_GAIN = 2.0
_APP = None


# ---------------------------------------------------------------------------
# Engine wrapper (no GUI code here, so it can be tested headless)
# ---------------------------------------------------------------------------
class Session:
    def __init__(self, path):
        self.path = path
        with open(path, 'rb') as f:
            self.data = f.read()
        self.rep = None
        self.raw_rgb = None
        self.fixed_rgb = None
        self.mask = None
        self.packet_setting = 'auto'

    def load(self):
        self.rep = Repairer(self.data)
        jp = self.rep.jp
        mcus = self.rep.naive['mcus'] + [None] * (self.rep.N - len(self.rep.naive['mcus']))
        self.raw_rgb = jp.render(mcus)
        self.fixed_rgb = self.raw_rgb
        self.mask = np.zeros(self.raw_rgb.shape[:2], bool)

    def auto(self, packet='auto', progress=None):
        self.packet_setting = packet
        self.rep = Repairer(self.data)
        if packet == 'auto':
            self.rep.detect_breaks()
        else:
            self.rep.detect_breaks(packet=int(packet))
        self.reanalyze(progress)

    def reanalyze(self, progress=None):
        self.rep.analyze(progress=progress)
        self.fixed_rgb, self.mask = self.rep.render()

    def active_breaks(self):
        return [b for b in self.rep.breaks if not b.null]

    def summary(self):
        r = self.rep
        jp = r.jp
        nb = len(self.active_breaks())
        lost = int(r.N - len(r.known)) if hasattr(r, 'known') else 0
        txt = '%dx%d, блоков %d' % (jp.width, jp.height, r.N)
        if r.packet:
            txt += ', пакет %d байт' % r.packet
        if hasattr(r, 'known'):
            txt += '; разрывов: %d, потеряно блоков: %d (%.2f%%)' % (nb, lost, 100.0 * lost / r.N)
        if r.naive['err']:
            txt += '; поток обрывается на блоке %d' % r.naive['err'][0]
        return txt

    def naive_mcu_of_bit(self, bit):
        st = self.rep.naive['starts']
        i = bisect.bisect_right(st, bit) - 1
        return max(i, 0)

    def save_png(self, path):
        Image.fromarray(self.fixed_rgb).save(path)

    def save_jpeg(self, path):
        data = export_jpeg(self.rep, self.fixed_rgb)
        with open(path, 'wb') as f:
            f.write(data)


def break_row(s, i, br):
    jp = s.rep.jp
    byte = jp.bit_to_file_offset(br.bit)
    m = s.naive_mcu_of_bit(br.bit)
    pos = '%d,%d' % divmod(m, jp.mcux)
    if br.null:
        status = 'объединён' if br.merged else 'ложный / выкл.'
        return (i + 1, byte, pos, '—', '—', status)
    dc = '/'.join(str(int(v)) for v in (br.dc_off or []))
    status = 'вручную' if br.locked else ('добавлен' if br.source == 'manual' else 'авто')
    return (i + 1, byte, pos, br.shift if br.shift is not None else '?', dc, status)


# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------
def run_gui(initial=None):
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    from PIL import ImageTk

    class Tooltip:
        """Hint shown when the mouse rests over a widget."""
        def __init__(self, widget, text):
            self.w, self.text, self.tip = widget, text, None
            widget.bind('<Enter>', self.show)
            widget.bind('<Leave>', self.hide)

        def show(self, e=None):
            if self.tip:
                return
            x = self.w.winfo_rootx() + 10
            y = self.w.winfo_rooty() + self.w.winfo_height() + 4
            self.tip = tk.Toplevel(self.w)
            self.tip.wm_overrideredirect(True)
            self.tip.wm_geometry('+%d+%d' % (x, y))
            tk.Label(self.tip, text=self.text, justify='left', background='#ffffe0',
                     relief='solid', borderwidth=1, padx=6, pady=4).pack()

        def hide(self, e=None):
            if self.tip:
                self.tip.destroy()
                self.tip = None

    class App:
        def __init__(self, root):
            self.root = root
            root.title(APP_TITLE)
            root.geometry('1400x860')
            self.s = None
            self.busy = False
            self.q = queue.Queue()
            self.zoom = 1.0
            self.ox = self.oy = 0.0
            self.view = tk.StringVar(value='fixed')
            self.gain = tk.DoubleVar(value=DEFAULT_GAIN)
            self.show_lost = tk.BooleanVar(value=False)
            self.show_breaks = tk.BooleanVar(value=True)
            self.packet = tk.StringVar(value='авто')
            self.show_rejected = tk.BooleanVar(value=False)
            self.sel = None
            self._photo = None
            self._drag = None
            self._build()
            root.after(100, self._poll)
            if initial:
                root.after(200, lambda: self.open_file(initial))

        # ---------------- layout ----------------
        def _build(self):
            tb = ttk.Frame(self.root, padding=4)
            tb.pack(side='top', fill='x')
            ttk.Button(tb, text='Открыть…', command=self.open_dialog).pack(side='left')
            ttk.Separator(tb, orient='vertical').pack(side='left', fill='y', padx=6)
            ttk.Label(tb, text='Пакет, байт:').pack(side='left')
            cb = ttk.Combobox(tb, textvariable=self.packet, width=7, state='readonly',
                              values=['авто', 'нет', '16', '32', '64', '128', '256', '512', '1024'])
            cb.pack(side='left', padx=(2, 6))
            self.btn_auto = ttk.Button(tb, text='Пересчитать', command=self.auto)
            self.btn_auto.pack(side='left')
            Tooltip(self.btn_auto, 'Заново найти все сбои и автоматически подобрать сдвиги и цвет.\n'
                                   'Нужно после смены размера пакета.\n'
                                   'Ручные правки разрывов при этом сбрасываются.')
            ttk.Separator(tb, orient='vertical').pack(side='left', fill='y', padx=6)
            ttk.Button(tb, text='Сохранить JPEG…', command=lambda: self.save('jpg')).pack(side='left')
            ttk.Button(tb, text='Сохранить PNG…', command=lambda: self.save('png')).pack(side='left', padx=2)
            ttk.Separator(tb, orient='vertical').pack(side='left', fill='y', padx=6)
            ttk.Radiobutton(tb, text='Как есть', value='raw', variable=self.view, command=self.redraw).pack(side='left')
            ttk.Radiobutton(tb, text='Восстановлено', value='fixed', variable=self.view, command=self.redraw).pack(side='left')
            ttk.Checkbutton(tb, text='Подсветить потери', variable=self.show_lost, command=self.redraw).pack(side='left', padx=4)
            ttk.Checkbutton(tb, text='Разрывы', variable=self.show_breaks, command=self.redraw).pack(side='left')
            ttk.Label(tb, text='  Яркость').pack(side='left')
            ttk.Scale(tb, from_=1.0, to=8.0, variable=self.gain, length=120,
                      command=lambda e: self.redraw()).pack(side='left')
            b = ttk.Button(tb, text='Сброс', width=6, command=self.reset_gain)
            b.pack(side='left', padx=(2, 0))
            Tooltip(b, 'Вернуть яркость по умолчанию (×%g)' % DEFAULT_GAIN)
            ttk.Button(tb, text='Вписать', command=self.fit).pack(side='left', padx=4)
            ttk.Button(tb, text='1:1', command=lambda: self.set_zoom(1.0)).pack(side='left')

            body = ttk.PanedWindow(self.root, orient='horizontal')
            body.pack(fill='both', expand=True)
            cf = ttk.Frame(body)
            self.canvas = tk.Canvas(cf, background='#202020', highlightthickness=0, cursor='crosshair')
            self.canvas.pack(fill='both', expand=True)
            body.add(cf, weight=4)

            side = ttk.Frame(body, padding=6)
            body.add(side, weight=1)
            hdr = ttk.Frame(side)
            hdr.pack(fill='x')
            ttk.Label(hdr, text='Разрывы потока', font=('TkDefaultFont', 10, 'bold')).pack(side='left')
            ttk.Checkbutton(hdr, text='показать отклонённые', variable=self.show_rejected,
                            command=self.refresh_table).pack(side='right')
            cols = ('n', 'byte', 'mcu', 'lost', 'dc', 'st')
            self.tree = ttk.Treeview(side, columns=cols, show='headings', height=14, selectmode='browse')
            for c, t, w in zip(cols, ('№', 'Байт', 'Блок (ряд,кол)', 'Потеряно', 'DC Y/Cb/Cr', 'Статус'),
                               (32, 64, 96, 66, 90, 100)):
                self.tree.heading(c, text=t)
                self.tree.column(c, width=w, anchor='center', stretch=False)
            self.tree.pack(fill='both', expand=True)
            self.tree.bind('<<TreeviewSelect>>', self.on_select)

            ed = ttk.LabelFrame(side, text='Выбранный разрыв', padding=6)
            ed.pack(fill='x', pady=6)
            self.e_shift = tk.IntVar(); self.e_skip = tk.IntVar()
            self.e_dc = [tk.IntVar(), tk.IntVar(), tk.IntVar()]
            row = 0
            for label, var, lo, hi in (('Потеряно блоков', self.e_shift, -2000, 9000),
                                       ('Отбросить в начале', self.e_skip, 0, 500)):
                ttk.Label(ed, text=label).grid(row=row, column=0, sticky='w')
                ttk.Spinbox(ed, from_=lo, to=hi, textvariable=var, width=8,
                            command=self.apply_edit).grid(row=row, column=1, sticky='w', pady=1)
                row += 1
            for k, name in enumerate(('DC сдвиг Y', 'DC сдвиг Cb', 'DC сдвиг Cr')):
                ttk.Label(ed, text=name).grid(row=row, column=0, sticky='w')
                ttk.Spinbox(ed, from_=-2047, to=2047, textvariable=self.e_dc[k], width=8,
                            command=self.apply_edit).grid(row=row, column=1, sticky='w', pady=1)
                row += 1
            bf = ttk.Frame(ed)
            bf.grid(row=row, column=0, columnspan=2, sticky='we', pady=(6, 0))
            ttk.Button(bf, text='Применить', command=self.apply_edit).pack(side='left')
            ttk.Button(bf, text='Авто', command=self.reset_auto).pack(side='left', padx=2)
            ttk.Button(bf, text='Вкл/выкл', command=self.toggle).pack(side='left')
            ttk.Button(bf, text='Удалить', command=self.delete).pack(side='left', padx=2)
            ttk.Label(side, justify='left', foreground='#555', wraplength=330, text=(
                'Колесо — масштаб, перетаскивание — сдвиг.\n'
                'Ctrl+клик в режиме «Как есть» — добавить разрыв в этом блоке '
                '(если автоматика его пропустила).\n'
                '«Потеряно блоков» сдвигает всё, что ниже разрыва; '
                'DC-сдвиги исправляют яркость и цвет сегмента.\n'
                'Стрелки ←/→ при выбранном разрыве: ±1 блок.')).pack(anchor='w', fill='x')

            sb = ttk.Frame(self.root, padding=(4, 2))
            sb.pack(side='bottom', fill='x')
            self.status = ttk.Label(sb, text='Откройте файл (JPEG или буфер с JPEG-данными).')
            self.status.pack(side='left', fill='x', expand=True)
            self.pos = ttk.Label(sb, text='', width=48, anchor='e')
            self.pos.pack(side='right')
            self.prog = ttk.Progressbar(sb, length=160, mode='determinate')
            self.prog.pack(side='right', padx=6)

            c = self.canvas
            c.bind('<Configure>', lambda e: self.redraw())
            c.bind('<ButtonPress-1>', self.on_press)
            c.bind('<B1-Motion>', self.on_drag)
            c.bind('<ButtonRelease-1>', self.on_release)
            c.bind('<Control-Button-1>', self.on_ctrl_click)
            c.bind('<Motion>', self.on_motion)
            c.bind('<MouseWheel>', self.on_wheel)
            c.bind('<Button-4>', lambda e: self.zoom_at(e.x, e.y, 1.25))
            c.bind('<Button-5>', lambda e: self.zoom_at(e.x, e.y, 0.8))
            self.root.bind('<Left>', lambda e: self.nudge(-1))
            self.root.bind('<Right>', lambda e: self.nudge(1))

        # ---------------- background work ----------------
        def run_bg(self, title, fn, done=None):
            if self.busy:
                return
            self.busy = True
            self.btn_auto.state(['disabled'])
            self.status.config(text=title + '…')
            self.prog.config(value=0)

            def progress(i, n):
                self.q.put(('prog', 100.0 * i / max(n, 1)))

            def work():
                try:
                    fn(progress)
                    self.q.put(('done', done))
                except Exception as e:
                    self.q.put(('error', '%s\n\n%s' % (e, traceback.format_exc(limit=3))))
            threading.Thread(target=work, daemon=True).start()

        def _poll(self):
            try:
                while True:
                    kind, val = self.q.get_nowait()
                    if kind == 'prog':
                        self.prog.config(value=val)
                    elif kind == 'done':
                        self.busy = False
                        self.btn_auto.state(['!disabled'])
                        self.prog.config(value=100)
                        self.refresh_table()
                        self.redraw()
                        self.status.config(text=self.s.summary() if self.s and self.s.rep else '')
                        if val:
                            val()
                    elif kind == 'error':
                        self.busy = False
                        self.btn_auto.state(['!disabled'])
                        self.status.config(text='Ошибка')
                        messagebox.showerror(APP_TITLE, val)
            except queue.Empty:
                pass
            self.root.after(100, self._poll)

        # ---------------- file actions ----------------
        def open_dialog(self):
            p = filedialog.askopenfilename(title='Открыть повреждённый JPEG',
                                           filetypes=[('Все файлы', '*.*'), ('JPEG', '*.jpg *.jpeg *.jfif')])
            if p:
                self.open_file(p)

        def open_file(self, path):
            try:
                s = Session(path)
            except OSError as e:
                messagebox.showerror(APP_TITLE, str(e))
                return
            self.s = s
            self.sel = None
            self.root.title('%s — %s' % (APP_TITLE, os.path.basename(path)))

            def job(progress):
                s.load()
                s.auto(self._packet_value(), progress)
            self.run_bg('Анализ файла', job, done=self.fit)

        def _packet_value(self):
            v = self.packet.get()
            return 'auto' if v == 'авто' else ('0' if v == 'нет' else v)

        def auto(self):
            if not self.s or self.busy:
                return
            if self.s.rep and any(b.locked or b.source == 'manual' for b in self.s.rep.breaks):
                if not messagebox.askyesno(APP_TITLE, 'Ручные правки разрывов будут сброшены. Продолжить?'):
                    return
            self.sel = None
            self.run_bg('Поиск сбоев и восстановление', lambda p: self.s.auto(self._packet_value(), p))

        def save(self, kind):
            if not self.s or self.busy:
                return
            base = os.path.splitext(os.path.basename(self.s.path))[0] + '_fixed'
            if kind == 'jpg':
                p = filedialog.asksaveasfilename(defaultextension='.jpg', initialfile=base + '.jpg',
                                                 filetypes=[('JPEG', '*.jpg')])
                if p:
                    self.run_bg('Сохранение JPEG', lambda pr: self.s.save_jpeg(p),
                                done=lambda: self.status.config(text='Сохранено: ' + p))
            else:
                p = filedialog.asksaveasfilename(defaultextension='.png', initialfile=base + '.png',
                                                 filetypes=[('PNG', '*.png')])
                if p:
                    self.run_bg('Сохранение PNG', lambda pr: self.s.save_png(p),
                                done=lambda: self.status.config(text='Сохранено: ' + p))

        # ---------------- breaks table / editor ----------------
        def refresh_table(self):
            self.tree.delete(*self.tree.get_children())
            if not self.s or not self.s.rep:
                return
            for i, br in enumerate(self.s.rep.breaks):
                if br.null and not self.show_rejected.get() and br is not self.sel:
                    continue
                iid = str(i)
                self.tree.insert('', 'end', iid=iid, values=break_row(self.s, i, br),
                                 tags=('off',) if br.null else ())
            self.tree.tag_configure('off', foreground='#999')
            if self.sel is not None and self.sel in self.s.rep.breaks:
                iid = str(self.s.rep.breaks.index(self.sel))
                if not self.tree.exists(iid):
                    return
                self.tree.selection_set(iid)
                self.tree.see(iid)
                self.fill_editor(self.sel)

        def on_select(self, e=None):
            it = self.tree.selection()
            if not it or not self.s:
                return
            br = self.s.rep.breaks[int(it[0])]
            if br is not self.sel:
                self.sel = br
                self.fill_editor(br)
                self.goto_break(br)

        def fill_editor(self, br):
            self.e_shift.set(br.shift if br.shift is not None else 0)
            self.e_skip.set(br.extra_skip)
            for k in range(3):
                self.e_dc[k].set(int(br.dc_off[k]) if br.dc_off is not None and k < len(br.dc_off) else 0)

        def _edited(self):
            if not self.sel or self.busy:
                return False
            return True

        def apply_edit(self):
            if not self._edited():
                return
            br = self.sel
            try:
                br.shift = int(self.e_shift.get())
                br.extra_skip = max(0, int(self.e_skip.get()))
                br.dc_off = [int(v.get()) for v in self.e_dc][:len(self.s.rep.jp.comps)]
            except (tk.TclError, ValueError):
                return
            br.locked = True
            br.source = 'manual'
            br.null = False
            self.run_bg('Пересчёт', lambda p: self.s.reanalyze(p))

        def nudge(self, d):
            if not self.sel or self.busy or self.sel.null:
                return
            self.e_shift.set(int(self.e_shift.get()) + d)
            self.apply_edit()

        def reset_auto(self):
            if not self._edited():
                return
            br = self.sel
            br.locked = False
            br.extra_skip = 0
            br.auto_shift = None
            br.fit_key = None
            self.run_bg('Пересчёт', lambda p: self.s.reanalyze(p))

        def toggle(self):
            if not self._edited():
                return
            br = self.sel
            if br.null:
                br.null = False
                br.merged = False
                br.source = 'manual'
                br.auto_shift = None
                br.fit_key = None
            else:
                br.null = True
                br.source = 'manual'
            for b in self.s.rep.breaks:  # later fits depend on this one
                if b.bit > br.bit and not b.locked:
                    b.auto_shift = None
            self.run_bg('Пересчёт', lambda p: self.s.reanalyze(p))

        def delete(self):
            if not self._edited():
                return
            self.s.rep.breaks.remove(self.sel)
            self.sel = None
            for b in self.s.rep.breaks:
                if not b.locked:
                    b.auto_shift = None
            self.run_bg('Пересчёт', lambda p: self.s.reanalyze(p))

        def on_ctrl_click(self, e):
            if not self.s or self.busy:
                return 'break'
            x, y = self.to_img(e.x, e.y)
            jp = self.s.rep.jp
            if not (0 <= x < jp.width and 0 <= y < jp.height):
                return 'break'
            if self.view.get() != 'raw':
                self.status.config(text='Разрыв добавляется в режиме «Как есть» — переключите вид.')
                return 'break'
            mi = int(y) // jp.mcuh * jp.mcux + int(x) // jp.mcuw
            br = self.s.rep.add_break_at_mcu(mi)
            if br is None:
                return 'break'
            br.null = False
            br.source = 'manual'
            self.sel = br
            for b in self.s.rep.breaks:
                if b.bit >= br.bit and not b.locked:
                    b.auto_shift = None
            self.run_bg('Добавление разрыва', lambda p: self.s.reanalyze(p))
            return 'break'

        # ---------------- view ----------------
        def current(self):
            if not self.s or self.s.raw_rgb is None:
                return None
            return self.s.raw_rgb if self.view.get() == 'raw' else self.s.fixed_rgb

        def reset_gain(self):
            self.gain.set(DEFAULT_GAIN)
            self.redraw()

        def fit(self):
            img = self.current()
            if img is None:
                return
            cw, ch = max(self.canvas.winfo_width(), 50), max(self.canvas.winfo_height(), 50)
            h, w = img.shape[:2]
            self.zoom = min(cw / w, ch / h)
            self.ox = (w - cw / self.zoom) / 2
            self.oy = (h - ch / self.zoom) / 2
            self.redraw()

        def set_zoom(self, z):
            cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
            cx, cy = self.to_img(cw / 2, ch / 2)
            self.zoom = z
            self.ox, self.oy = cx - cw / 2 / z, cy - ch / 2 / z
            self.redraw()

        def zoom_at(self, x, y, f):
            ix, iy = self.to_img(x, y)
            self.zoom = min(max(self.zoom * f, 0.05), 32)
            self.ox, self.oy = ix - x / self.zoom, iy - y / self.zoom
            self.redraw()

        def on_wheel(self, e):
            self.zoom_at(e.x, e.y, 1.25 if e.delta > 0 else 0.8)

        def to_img(self, x, y):
            return self.ox + x / self.zoom, self.oy + y / self.zoom

        def to_canvas(self, x, y):
            return (x - self.ox) * self.zoom, (y - self.oy) * self.zoom

        def on_press(self, e):
            self._drag = (e.x, e.y, self.ox, self.oy, False)

        def on_drag(self, e):
            if not self._drag:
                return
            x0, y0, ox, oy, _ = self._drag
            if abs(e.x - x0) + abs(e.y - y0) > 3:
                self._drag = (x0, y0, ox, oy, True)
                self.ox = ox - (e.x - x0) / self.zoom
                self.oy = oy - (e.y - y0) / self.zoom
                self.redraw()

        def on_release(self, e):
            if self._drag and not self._drag[4]:
                self.pick_break(e.x, e.y)
            self._drag = None

        def break_mcu(self, br):
            """MCU index where a break is drawn in the current view."""
            if self.view.get() == 'raw':
                return self.s.naive_mcu_of_bit(br.bit)
            return br.seg_first_true

        def pick_break(self, x, y):
            if not self.s or not self.s.rep:
                return
            jp = self.s.rep.jp
            ix, iy = self.to_img(x, y)
            best, bd = None, 1e9
            for br in self.s.rep.breaks:
                if br.null and self.view.get() != 'raw':
                    continue
                m = self.break_mcu(br)
                if m is None:
                    continue
                my, mx = divmod(m, jp.mcux)
                cx, cy = (mx + 0.5) * jp.mcuw, (my + 0.5) * jp.mcuh
                d = np.hypot(cx - ix, cy - iy) * self.zoom
                if d < bd:
                    best, bd = br, d
            if best is not None and bd < 30:
                iid = str(self.s.rep.breaks.index(best))
                if not self.tree.exists(iid):
                    self.sel = best
                    self.refresh_table()
                self.tree.selection_set(iid)
                self.tree.see(iid)

        def goto_break(self, br):
            m = self.break_mcu(br)
            if m is None:
                return
            jp = self.s.rep.jp
            my, mx = divmod(m, jp.mcux)
            cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
            if self.zoom < 1:
                self.zoom = 1.0
            self.ox = (mx + 0.5) * jp.mcuw - cw / 2 / self.zoom
            self.oy = (my + 0.5) * jp.mcuh - ch / 2 / self.zoom
            self.redraw()

        def on_motion(self, e):
            if not self.s or not self.s.rep:
                return
            jp = self.s.rep.jp
            x, y = self.to_img(e.x, e.y)
            if not (0 <= x < jp.width and 0 <= y < jp.height):
                self.pos.config(text='')
                return
            r, c = int(y) // jp.mcuh, int(x) // jp.mcuw
            txt = 'x=%d y=%d  блок %d,%d' % (x, y, r, c)
            if self.view.get() == 'raw':
                mi = r * jp.mcux + c
                st = self.s.rep.naive['starts']
                if mi < len(st):
                    txt += '  байт %d' % jp.bit_to_file_offset(st[mi])
            elif self.s.mask is not None and self.s.mask[int(y), int(x)]:
                txt += '  (заполнено)'
            self.pos.config(text=txt)

        def redraw(self):
            c = self.canvas
            c.delete('all')
            img = self.current()
            if img is None:
                return
            h, w = img.shape[:2]
            cw, ch = c.winfo_width(), c.winfo_height()
            z = self.zoom
            x0 = int(max(0, np.floor(self.ox))); y0 = int(max(0, np.floor(self.oy)))
            x1 = int(min(w, np.ceil(self.ox + cw / z) + 1)); y1 = int(min(h, np.ceil(self.oy + ch / z) + 1))
            if x1 <= x0 or y1 <= y0:
                return
            crop = img[y0:y1, x0:x1]
            g = float(self.gain.get())
            lut = np.clip(255.0 * (np.arange(256) / 255.0 * g) ** 0.9, 0, 255).astype(np.uint8)
            crop = lut[crop]
            if self.show_lost.get() and self.view.get() == 'fixed' and self.s.mask is not None:
                m = self.s.mask[y0:y1, x0:x1]
                if m.any():
                    crop = crop.copy()
                    crop[m] = (crop[m] * 0.5 + np.array([255, 40, 40]) * 0.5).astype(np.uint8)
            pil = Image.fromarray(crop)
            tw, th = max(1, int(round((x1 - x0) * z))), max(1, int(round((y1 - y0) * z)))
            pil = pil.resize((tw, th), Image.NEAREST if z >= 1 else Image.BILINEAR)
            self._photo = ImageTk.PhotoImage(pil)
            px, py = self.to_canvas(x0, y0)
            c.create_image(px, py, image=self._photo, anchor='nw')
            if self.show_breaks.get() and self.s.rep:
                jp = self.s.rep.jp
                for i, br in enumerate(self.s.rep.breaks):
                    if br.null and (self.view.get() != 'raw' or not self.show_rejected.get()):
                        continue
                    m = self.break_mcu(br)
                    if m is None:
                        continue
                    my, mx = divmod(m, jp.mcux)
                    ax, ay = self.to_canvas(mx * jp.mcuw, my * jp.mcuh)
                    bx, by = self.to_canvas((mx + 1) * jp.mcuw, (my + 1) * jp.mcuh)
                    col = '#00e5ff' if br is self.sel else ('#888888' if br.null else '#ffd000')
                    c.create_rectangle(ax, ay, bx, by, outline=col, width=2)
                    c.create_text(bx + 3, ay, text=str(i + 1), fill=col, anchor='nw',
                                  font=('TkDefaultFont', 9, 'bold'))

    root = tk.Tk()
    if sys.platform.startswith('linux'):
        try:
            ttk.Style().theme_use('clam')
        except tk.TclError:
            pass
    global _APP
    _APP = App(root)
    root.mainloop()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def run_cli(args):
    s = Session(args.input)
    s.load()
    s.auto(args.packet)
    print(s.summary())
    for i, br in enumerate(s.rep.breaks):
        row = break_row(s, i, br)
        print('  #%s  байт %s  блок %s  потеряно %s  DC %s  [%s]' % row)
    out = args.output or os.path.splitext(args.input)[0] + '_fixed.jpg'
    if out.lower().endswith('.png'):
        s.save_png(out)
    else:
        s.save_jpeg(out)
    print('Сохранено:', out)


def main():
    if len(sys.argv) > 1 and (len(sys.argv) > 2 or sys.argv[1].startswith('-')):
        ap = argparse.ArgumentParser(description='Восстановление повреждённых JPEG')
        ap.add_argument('input')
        ap.add_argument('-o', '--output', help='результат (.jpg или .png)')
        ap.add_argument('--packet', default='auto', help='размер пакета в байтах, auto или 0')
        a = ap.parse_args()
        try:
            run_cli(a)
        except JpegError as e:
            sys.exit('Ошибка: %s' % e)
    else:
        run_gui(sys.argv[1] if len(sys.argv) > 1 else None)


if __name__ == '__main__':
    main()
