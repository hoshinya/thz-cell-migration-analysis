"""
wh_cell_picker.py  —  解析対象にする細胞を画像上で選んで登録するツール

使い方（詳しくは README_cell_picker.md）
  左クリック            : 細胞を選択 / 解除
  左ドラッグ            : 四角で囲んだ細胞をまとめて選択（細胞の重心が枠内にあるもの）
  Shift + 左ドラッグ    : 四角で囲んだ細胞をまとめて解除
  右ドラッグ / 中ドラッグ : 画面の移動
  マウスホイール        : 拡大・縮小（カーソル位置を中心）
  Ctrl+S 保存, Ctrl+Z 元に戻す, F 全体表示, H 塗りの表示/非表示, PageUp/PageDown 前/次の画像

入力（各実験フォルダ）
  <実験>/polarity_analysis_raw_tiles/<画像>_segmentation.png   表示する画像（計測に使った輪郭入り）
  <実験>/polarity_analysis_raw_tiles/cell_measurements.csv     細胞番号・先端/後続・重心
  <実験>/cellpose_masks/<…>_cp_cells.tif                        細胞のラベル画像（クリック位置 → 細胞番号）
出力
  <実験>/polarity_analysis_raw_tiles/<画像>_selected_cells.csv  選んだ細胞の一覧（label は cell_measurements.csv の label と同じ）
"""
import os, sys, csv, json, glob, datetime
import numpy as np
from PIL import Image, ImageTk
import tifffile
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

Image.MAX_IMAGE_PIXELS = None
HERE = os.path.dirname(os.path.abspath(__file__))
CFG_PATH = os.path.join(HERE, 'cell_picker_config.json')
SEL_COLOR = np.array([40, 120, 255], np.float32)     # tint of selected cells (blue; image: red = Hoechst, green = phalloidin)
SEL_ALPHA = 0.45
LEVELS = [1, 2, 4, 8]                                # display pyramid (image px per level px)
SUFFIX = '_segmentation.png'
OUT_SUFFIX = '_selected_cells.csv'
OUT_COLS = ['image', 'source_file', 'label', 'leading_edge', 'cy_px', 'cx_px', 'area_um2']


def canonical_name(fname):
    """Same rule as wh_polarity.canonical_name: file stem -> '<condition>_<side>' (woTHz / withTHz / Jasp, Up / Down)."""
    n = fname.replace('_raw16bit', '').replace('_16bitUp', '').replace('_16bit', '').replace('_raw', '').replace('_60x', '')
    if n.startswith('Jasp'): cond = n.split('_')[0]        # 'Jasp' (1022) or 'Jasp1'/'Jasp2'/'Jasp3' (1106) - keep the dish index
    elif n.startswith('woTHz') or n.startswith('Cont') or 'OFF' in n.upper(): cond = 'woTHz'
    else: cond = 'withTHz'
    side = 'Up' if '_up' in n.lower() or n.lower().endswith('up') else 'Down'
    return f'{cond}_{side}', cond, side


def find_images(folder):
    """*_segmentation.png in the folder itself; if there are none, in <folder>/polarity_analysis_raw_tiles and <folder>/*/polarity_analysis_raw_tiles."""
    pngs = sorted(glob.glob(os.path.join(glob.escape(folder), '*' + SUFFIX)))
    if not pngs:
        pngs = sorted(glob.glob(os.path.join(glob.escape(folder), 'polarity_analysis_raw_tiles', '*' + SUFFIX)) +
                      glob.glob(os.path.join(glob.escape(folder), '*', 'polarity_analysis_raw_tiles', '*' + SUFFIX)))
    return pngs


def experiment_dir(png_path):
    d = os.path.dirname(os.path.abspath(png_path))
    return os.path.dirname(d) if os.path.basename(d).startswith('polarity_analysis') else d


def read_measurements(folder, name):
    """Rows of cell_measurements.csv for this image -> dict label -> info."""
    path = os.path.join(folder, 'cell_measurements.csv')
    cells = {}
    if not os.path.exists(path): return cells
    with open(path, newline='', encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            if r.get('image') != name: continue
            try:
                cells[int(float(r['label']))] = dict(
                    source_file=r.get('source_file', ''), leading_edge=r.get('leading_edge', '') in ('True', 'true', '1'),
                    touches_border=r.get('touches_border', '') in ('True', 'true', '1'),
                    cy=float(r['cy_px']), cx=float(r['cx_px']), area=float(r.get('area_um2', 'nan') or 'nan'))
            except (KeyError, ValueError):
                continue
    return cells


def find_mask(exp_dir, name, source_file=''):
    """<exp>/cellpose_masks/<source_file>_cp_cells.tif, otherwise the mask whose canonical name equals the image name."""
    mdir = os.path.join(exp_dir, 'cellpose_masks')
    if source_file:
        p = os.path.join(mdir, source_file + '_cp_cells.tif')
        if os.path.exists(p): return p
    cands = [p for p in sorted(glob.glob(os.path.join(glob.escape(mdir), '*_cp_cells.tif')))
             if canonical_name(os.path.basename(p)[:-len('_cp_cells.tif')])[0] == name]
    return cands[0] if cands else None


class ImageData:
    """One segmentation image: display pyramid, label image, analysable cells, current selection."""

    def __init__(self, png_path):
        self.png = png_path
        self.folder = os.path.dirname(os.path.abspath(png_path))
        self.name = os.path.basename(png_path)[:-len(SUFFIX)]
        self.exp_dir = experiment_dir(png_path)
        self.exp = os.path.basename(self.exp_dir)
        self.out_path = os.path.join(self.folder, self.name + OUT_SUFFIX)
        self.warnings = []
        rgb = Image.open(png_path).convert('RGB')
        self.cells = read_measurements(self.folder, self.name)
        if not self.cells: self.warnings.append('cell_measurements.csv にこの画像の細胞がありません')
        src = next(iter(self.cells.values()))['source_file'] if self.cells else ''
        mpath = find_mask(self.exp_dir, self.name, src)
        if mpath is None: raise FileNotFoundError(f'細胞マスクが見つかりません: {os.path.join(self.exp_dir, "cellpose_masks")}')
        self.mask_path = mpath
        lab = tifffile.imread(mpath).astype(np.int32)
        H = min(rgb.height, lab.shape[0]); W = min(rgb.width, lab.shape[1])
        if (rgb.height, rgb.width) != lab.shape: self.warnings.append(f'画像 {rgb.width}x{rgb.height} とマスク {lab.shape[1]}x{lab.shape[0]} の大きさが違います')
        rgb = rgb.crop((0, 0, W, H)); lab = lab[:H, :W]
        self.H, self.W = H, W
        # display pyramid (box-filtered RGB, nearest-neighbour labels)
        self.rgb = {1: np.asarray(rgb)}; self.lab = {1: lab}
        for f in LEVELS[1:]:
            self.rgb[f] = np.asarray(rgb.reduce(f)); self.lab[f] = lab[::f, ::f][:self.rgb[f].shape[0], :self.rgb[f].shape[1]]
        nmax = int(lab.max())
        for k in self.cells: nmax = max(nmax, k)
        self.selectable = np.zeros(nmax + 1, bool)
        for k, c in self.cells.items():
            if not c['touches_border'] and k <= nmax: self.selectable[k] = True
        self.sel = np.zeros(nmax + 1, bool)
        # consistency check: label at the measured centroid must be the measured label
        if self.cells:
            ok = [lab[min(max(int(round(c['cy'])), 0), H - 1), min(max(int(round(c['cx'])), 0), W - 1)] == k for k, c in self.cells.items()]
            frac = float(np.mean(ok))
            if frac < 0.9: self.warnings.append(f'マスクと計測表の細胞番号の一致率が低い ({frac:.0%})。マスクのファイルを確認してください')
        self.load_selection()
        self.saved = self.sel.copy()        # state on disk -> 'dirty' = differs from it

    # ---- selection --------------------------------------------------------------------------
    @property
    def dirty(self):
        return not np.array_equal(self.sel, self.saved)

    def load_selection(self):
        if not os.path.exists(self.out_path): return
        with open(self.out_path, newline='', encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                try: k = int(float(r['label']))
                except (KeyError, ValueError): continue
                if 0 < k < len(self.sel) and self.selectable[k]: self.sel[k] = True

    def save_selection(self):
        rows = []
        for k in np.flatnonzero(self.sel):
            c = self.cells.get(int(k))
            if c is None: continue
            rows.append(dict(image=self.name, source_file=c['source_file'], label=int(k), leading_edge=c['leading_edge'],
                             cy_px=round(c['cy'], 1), cx_px=round(c['cx'], 1), area_um2=round(c['area'], 1)))
        tmp = self.out_path + '.tmp'
        with open(tmp, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=OUT_COLS); w.writeheader(); w.writerows(rows)
        os.replace(tmp, self.out_path)
        self.saved = self.sel.copy()
        return len(rows)

    def label_at(self, y, x):
        if 0 <= y < self.H and 0 <= x < self.W: return int(self.lab[1][int(y), int(x)])
        return 0

    def cell_status(self, k):
        if k <= 0: return ''
        c = self.cells.get(k)
        if c is None: return f'細胞 {k}: 計測表にない細胞（核なし）— 選択できません'
        if c['touches_border']: return f'細胞 {k}: 画像端に接するため計測から除外済み — 選択できません'
        kind = '先端細胞' if c['leading_edge'] else '後続細胞'
        return f'細胞 {k}: {kind}, 面積 {c["area"]:.0f} µm², {"選択中" if self.sel[k] else "未選択"}'

    def toggle(self, k):
        if 0 < k < len(self.sel) and self.selectable[k]:
            self.sel[k] = not self.sel[k]; return True
        return False

    def labels_in_box(self, y0, x0, y1, x1):
        """Selectable cells whose centroid lies inside the box (image coordinates)."""
        ya, yb = sorted((y0, y1)); xa, xb = sorted((x0, x1))
        return [k for k, c in self.cells.items() if self.selectable[k] and ya <= c['cy'] <= yb and xa <= c['cx'] <= xb]

    def set_many(self, labels, value):
        changed = 0
        for k in labels:
            if self.sel[k] != value: self.sel[k] = value; changed += 1
        return changed

    def counts(self):
        n_sel_e = sum(1 for k, c in self.cells.items() if self.sel[k] and c['leading_edge'])
        n_sel_f = sum(1 for k, c in self.cells.items() if self.sel[k] and not c['leading_edge'])
        n_e = sum(1 for k, c in self.cells.items() if self.selectable[k] and c['leading_edge'])
        n_f = sum(1 for k, c in self.cells.items() if self.selectable[k] and not c['leading_edge'])
        return n_sel_e, n_e, n_sel_f, n_f

    # ---- rendering --------------------------------------------------------------------------
    def render(self, ox, oy, zoom, cw, ch, show_fill=True):
        """Canvas image (cw x ch) for the view whose top-left image coordinate is (ox, oy) at `zoom` screen px per image px."""
        f = 1
        for L in LEVELS:
            if L <= 1.0 / zoom: f = L
        s = zoom * f
        rgb, lab = self.rgb[f], self.lab[f]
        h, w = lab.shape
        x0 = max(int(np.floor(ox / f)), 0); y0 = max(int(np.floor(oy / f)), 0)
        x1 = min(int(np.ceil((ox + cw / zoom) / f)) + 1, w); y1 = min(int(np.ceil((oy + ch / zoom) / f)) + 1, h)
        canvas = Image.new('RGB', (cw, ch), (40, 40, 40))
        if x1 <= x0 or y1 <= y0: return canvas
        crop = rgb[y0:y1, x0:x1]
        if show_fill and self.sel.any():
            m = self.sel[lab[y0:y1, x0:x1]]
            if m.any():
                crop = crop.copy()
                crop[m] = (crop[m].astype(np.float32) * (1 - SEL_ALPHA) + SEL_COLOR * SEL_ALPHA).astype(np.uint8)
        im = Image.fromarray(crop)
        tw, th = max(int(round((x1 - x0) * s)), 1), max(int(round((y1 - y0) * s)), 1)
        im = im.resize((tw, th), Image.NEAREST if s >= 1 else Image.BILINEAR)
        canvas.paste(im, (int(round((x0 * f - ox) * zoom)), int(round((y0 * f - oy) * zoom))))
        return canvas


# ================================================================================================
UI_FONT = ('Meiryo UI', 10) if sys.platform == 'win32' else ('Noto Sans CJK JP', 10)


if True:   # (indentation block kept so the class body below stays readable)
    class App:
        def __init__(self, root):
            self.root = root
            root.title('細胞選択ツール (wh_cell_picker)')
            root.geometry('1500x900')
            if sys.platform == 'win32':
                try: root.state('zoomed')
                except Exception: pass
            self.cfg = self.load_cfg()
            self.folder = self.cfg.get('folder') or os.path.dirname(HERE)
            self.images = []; self.data = None; self.idx = None
            self.zoom = 1.0; self.ox = 0.0; self.oy = 0.0
            self.undo = []; self.drag = None; self.pan = None; self.photo = None
            self.show_fill = tk.BooleanVar(value=True)
            # --- layout -------------------------------------------------------------------
            top = ttk.Frame(root); top.pack(side='top', fill='x')
            for text, cmd in [('フォルダを選択', self.choose_folder), ('◀ 前の画像', lambda: self.step(-1)), ('次の画像 ▶', lambda: self.step(+1)),
                              ('保存 (Ctrl+S)', self.save), ('元に戻す (Ctrl+Z)', self.do_undo), ('全体表示 (F)', self.fit),
                              ('全細胞を選択', lambda: self.select_all(True)), ('全細胞を解除', lambda: self.select_all(False))]:
                ttk.Button(top, text=text, command=cmd).pack(side='left', padx=2, pady=3)
            ttk.Checkbutton(top, text='選択した細胞を塗る (H)', variable=self.show_fill, command=self.redraw).pack(side='left', padx=8)
            self.folder_lbl = ttk.Label(top, text='', font=UI_FONT); self.folder_lbl.pack(side='left', padx=8)
            help_txt = ('左クリック: 選択/解除　左ドラッグ: 囲んだ細胞を選択　Shift+左ドラッグ: 囲んだ細胞を解除　'
                        '右ドラッグ: 移動　ホイール: 拡大縮小　PageUp/PageDown: 前/次の画像')
            ttk.Label(root, text=help_txt, font=UI_FONT, foreground='#444').pack(side='top', fill='x', padx=6)
            body = ttk.PanedWindow(root, orient='horizontal'); body.pack(fill='both', expand=True)
            from tkinter import font as tkfont
            fnt = tkfont.Font(root=root, font=UI_FONT); px = lambda text: fnt.measure(text) + 16     # widths from the actual font (DPI-safe)
            ttk.Style(root).configure('Treeview', rowheight=fnt.metrics('linespace') + 6, font=UI_FONT)
            ttk.Style(root).configure('Treeview.Heading', font=UI_FONT)
            cols = [('exp', '実験', px('[除外] 20261022 WH Jasp 固定')), ('img', '画像（元ファイル）', px('withTHz_Down  (THzOFF_Down)')), ('state', '状態', px('* 保存済み 000'))]
            left = ttk.Frame(body, width=sum(w for _, _, w in cols) + 20); body.add(left, weight=0)
            self.tree = ttk.Treeview(left, columns=('exp', 'img', 'state'), show='headings', selectmode='browse')
            for c, t, wdt in cols:
                self.tree.heading(c, text=t); self.tree.column(c, width=wdt, minwidth=40, stretch=False)
            self.tree.pack(fill='both', expand=True)
            self.tree.bind('<<TreeviewSelect>>', self.on_pick)
            self.canvas = tk.Canvas(body, background='#282828', highlightthickness=0, cursor='crosshair'); body.add(self.canvas, weight=1)
            self.status = ttk.Label(root, text='', font=UI_FONT, anchor='w'); self.status.pack(side='bottom', fill='x', padx=6, pady=2)
            self.info = ttk.Label(root, text='', font=UI_FONT, anchor='w', foreground='#0b5394'); self.info.pack(side='bottom', fill='x', padx=6)
            # --- events -------------------------------------------------------------------
            c = self.canvas
            c.bind('<Configure>', lambda e: self.redraw())
            c.bind('<ButtonPress-1>', self.on_l_down); c.bind('<B1-Motion>', self.on_l_move); c.bind('<ButtonRelease-1>', self.on_l_up)
            for b in (2, 3):
                c.bind(f'<ButtonPress-{b}>', self.on_pan_start); c.bind(f'<B{b}-Motion>', self.on_pan_move); c.bind(f'<ButtonRelease-{b}>', self.on_pan_end)
            c.bind('<MouseWheel>', self.on_wheel)                                     # Windows / macOS
            c.bind('<Button-4>', lambda e: self.zoom_at(e.x, e.y, 1.25)); c.bind('<Button-5>', lambda e: self.zoom_at(e.x, e.y, 0.8))   # X11
            c.bind('<Motion>', self.on_motion)
            root.bind('<Control-s>', lambda e: self.save()); root.bind('<Control-z>', lambda e: self.do_undo())
            root.bind('<KeyPress-f>', lambda e: self.fit()); root.bind('<KeyPress-h>', lambda e: (self.show_fill.set(not self.show_fill.get()), self.redraw()))
            root.bind('<Prior>', lambda e: self.step(-1)); root.bind('<Next>', lambda e: self.step(+1))
            root.protocol('WM_DELETE_WINDOW', self.on_close)
            self.populate()

        # ---- config / list ------------------------------------------------------------------
        def load_cfg(self):
            try:
                with open(CFG_PATH, encoding='utf-8') as f: return json.load(f)
            except Exception:
                return {}

        def save_cfg(self):
            try:
                with open(CFG_PATH, 'w', encoding='utf-8') as f: json.dump(dict(folder=self.folder), f, ensure_ascii=False, indent=1)
            except Exception:
                pass

        def choose_folder(self):
            if not self.confirm_unsaved(): return
            d = filedialog.askdirectory(initialdir=self.folder, title='segmentation.png のあるフォルダ（または実験フォルダの親フォルダ）を選択')
            if d:
                self.folder = os.path.normpath(d); self.save_cfg(); self.data = None; self.idx = None; self.canvas.delete('all'); self.populate()

        def state_text(self, png):
            out = png[:-len(SUFFIX)] + OUT_SUFFIX
            if not os.path.exists(out): return '未着手'
            try:
                with open(out, newline='', encoding='utf-8-sig') as f: n = sum(1 for _ in csv.DictReader(f))
            except Exception:
                n = '?'
            return f'保存済み {n}'

        def source_names(self, folder):
            """image -> source file stem (e.g. woTHz_Up -> Cont_Up) from cell_measurements.csv, for the list display."""
            out = {}
            path = os.path.join(folder, 'cell_measurements.csv')
            try:
                with open(path, newline='', encoding='utf-8-sig') as f:
                    for r in csv.DictReader(f):
                        if r.get('image') and r['image'] not in out:
                            out[r['image']] = r.get('source_file', '').replace('_raw16bit', '').replace('_raw', '')
            except Exception:
                pass
            return out

        def populate(self):
            self.images = find_images(self.folder)
            srcmap = {}
            self.folder_lbl.config(text=self.folder)
            self.tree.delete(*self.tree.get_children())
            for i, p in enumerate(self.images):
                exp = os.path.basename(experiment_dir(p))
                if os.path.exists(os.path.join(experiment_dir(p), 'README_EXCLUDED.md')): exp = '[除外] ' + exp
                fold = os.path.dirname(p)
                if fold not in srcmap: srcmap[fold] = self.source_names(fold)
                nm = os.path.basename(p)[:-len(SUFFIX)]; src = srcmap[fold].get(nm, '')
                self.tree.insert('', 'end', iid=str(i), values=(exp, nm + (f'  ({src})' if src and src != nm else ''), self.state_text(p)))
            self.status.config(text=f'{len(self.images)} 枚の画像（*{SUFFIX}）' if self.images else f'このフォルダに *{SUFFIX} がありません')

        def refresh_row(self):
            if self.idx is None: return
            p = self.images[self.idx]; vals = list(self.tree.item(str(self.idx), 'values'))
            vals[2] = ('* ' if self.data and self.data.dirty else '') + self.state_text(p)
            self.tree.item(str(self.idx), values=vals)

        # ---- image switching ----------------------------------------------------------------
        def confirm_unsaved(self):
            if self.data is not None and self.data.dirty:
                r = messagebox.askyesnocancel('未保存の変更', f'{self.data.exp} / {self.data.name} の選択が保存されていません。保存しますか？')
                if r is None: return False
                if r: self.save()
            return True

        def on_pick(self, _e=None):
            sel = self.tree.selection()
            if not sel: return
            i = int(sel[0])
            if i == self.idx: return
            if not self.confirm_unsaved():
                self.tree.selection_set(str(self.idx)) if self.idx is not None else None; return
            self.open_image(i)

        def step(self, d):
            if not self.images: return
            i = 0 if self.idx is None else min(max(self.idx + d, 0), len(self.images) - 1)
            self.tree.selection_set(str(i)); self.tree.see(str(i))

        def open_image(self, i):
            self.status.config(text='読み込み中…'); self.root.config(cursor='watch'); self.root.update()
            try:
                self.data = ImageData(self.images[i]); self.idx = i; self.undo = []
            except Exception as ex:
                self.root.config(cursor=''); messagebox.showerror('読み込みエラー', str(ex)); self.status.config(text=str(ex)); return
            self.root.config(cursor='')
            if self.data.warnings: messagebox.showwarning('確認', '\n'.join(self.data.warnings))
            self.fit(); self.update_status()

        # ---- view ---------------------------------------------------------------------------
        def fit(self):
            if self.data is None: return
            cw, ch = max(self.canvas.winfo_width(), 50), max(self.canvas.winfo_height(), 50)
            self.zoom = min(cw / self.data.W, ch / self.data.H)
            self.ox = -(cw / self.zoom - self.data.W) / 2; self.oy = -(ch / self.zoom - self.data.H) / 2
            self.redraw()

        def redraw(self):
            if self.data is None: return
            cw, ch = max(self.canvas.winfo_width(), 1), max(self.canvas.winfo_height(), 1)
            im = self.data.render(self.ox, self.oy, self.zoom, cw, ch, self.show_fill.get())
            self.photo = ImageTk.PhotoImage(im)
            self.canvas.delete('img'); self.canvas.create_image(0, 0, image=self.photo, anchor='nw', tags='img'); self.canvas.tag_lower('img')

        def to_img(self, x, y):
            return self.oy + y / self.zoom, self.ox + x / self.zoom

        def zoom_at(self, x, y, factor):
            if self.data is None: return
            fit = min(self.canvas.winfo_width() / self.data.W, self.canvas.winfo_height() / self.data.H)
            z = min(max(self.zoom * factor, fit * 0.5), 8.0)
            iy, ix = self.to_img(x, y)
            self.zoom = z; self.ox = ix - x / z; self.oy = iy - y / z
            self.redraw()

        def on_wheel(self, e):
            self.zoom_at(e.x, e.y, 1.25 if e.delta > 0 else 0.8)

        def on_pan_start(self, e): self.pan = (e.x, e.y, self.ox, self.oy); self.canvas.config(cursor='fleur')
        def on_pan_move(self, e):
            if self.pan is None: return
            x0, y0, ox0, oy0 = self.pan; self.ox = ox0 - (e.x - x0) / self.zoom; self.oy = oy0 - (e.y - y0) / self.zoom; self.redraw()
        def on_pan_end(self, e): self.pan = None; self.canvas.config(cursor='crosshair')

        # ---- selection ----------------------------------------------------------------------
        def push_undo(self):
            self.undo.append(self.data.sel.copy()); self.undo = self.undo[-100:]

        def on_l_down(self, e):
            if self.data is None: return
            self.drag = dict(x=e.x, y=e.y, shift=bool(e.state & 0x0001), rect=None)

        def on_l_move(self, e):
            d = self.drag
            if d is None: return
            if d['rect'] is None and abs(e.x - d['x']) + abs(e.y - d['y']) > 5:
                d['rect'] = self.canvas.create_rectangle(d['x'], d['y'], e.x, e.y, outline='#ff5050' if d['shift'] else '#40e0ff', width=2, dash=(6, 3))
            if d['rect'] is not None: self.canvas.coords(d['rect'], d['x'], d['y'], e.x, e.y)

        def on_l_up(self, e):
            d = self.drag; self.drag = None
            if d is None or self.data is None: return
            if d['rect'] is not None:
                self.canvas.delete(d['rect'])
                y0, x0 = self.to_img(d['x'], d['y']); y1, x1 = self.to_img(e.x, e.y)
                labs = self.data.labels_in_box(y0, x0, y1, x1)
                self.push_undo()
                n = self.data.set_many(labs, not d['shift'])
                if n == 0: self.undo.pop()
                self.info.config(text=f'{"解除" if d["shift"] else "選択"}: {n} 個（枠内の対象細胞 {len(labs)} 個）')
            else:
                iy, ix = self.to_img(e.x, e.y); k = self.data.label_at(iy, ix)
                self.push_undo()
                if self.data.toggle(k): self.info.config(text=self.data.cell_status(k))
                else:
                    self.undo.pop(); self.info.config(text=self.data.cell_status(k) if k else '細胞の外です')
            self.redraw(); self.update_status(); self.refresh_row()

        def select_all(self, value):
            if self.data is None: return
            self.push_undo()
            n = self.data.set_many([k for k in self.data.cells if self.data.selectable[k]], value)
            if n == 0: self.undo.pop()
            self.redraw(); self.update_status(); self.refresh_row()

        def do_undo(self):
            if self.data is None or not self.undo: return
            self.data.sel = self.undo.pop()
            self.redraw(); self.update_status(); self.refresh_row()

        def save(self):
            if self.data is None: return
            try:
                n = self.data.save_selection()
            except Exception as ex:
                messagebox.showerror('保存エラー', str(ex)); return
            self.info.config(text=f'保存しました: {self.data.out_path}（{n} 個, {datetime.datetime.now():%H:%M:%S}）')
            self.update_status(); self.refresh_row()

        def on_motion(self, e):
            if self.data is None or self.drag is not None or self.pan is not None: return
            iy, ix = self.to_img(e.x, e.y); k = self.data.label_at(iy, ix)
            self.status.config(text=self.base_status() + (f'　|　{self.data.cell_status(k)}' if k else ''))

        def base_status(self):
            se, ne, sf, nf = self.data.counts()
            return (f'{self.data.exp} / {self.data.name}{" *未保存" if self.data.dirty else ""}　|　選択 {se + sf} / 対象 {ne + nf}'
                    f'（先端 {se}/{ne}、後続 {sf}/{nf}）　|　倍率 {self.zoom:.2f}')

        def update_status(self):
            if self.data is not None: self.status.config(text=self.base_status())

        def on_close(self):
            if self.confirm_unsaved(): self.save_cfg(); self.root.destroy()



def main():
    if sys.platform == 'win32':
        try:
            import ctypes; ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    root = tk.Tk()
    try:
        ttk.Style(root).theme_use('vista' if sys.platform == 'win32' else 'clam')
    except Exception:
        pass
    App(root)
    root.mainloop()


if __name__ == '__main__':
    main()
