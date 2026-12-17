"""EmpireK14 - WWE 2K26 -> 2K14 (Xbox 360) character porter.  Native offline desktop app (Tkinter + built-in software 3D viewer): no browser, no internet."""
import os, sys, math, time, queue, tempfile, threading, traceback
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk

BG, PANEL, BG2, LINE, TX, MUT, AC, AC2 = '#0a111d', '#0e1827', '#0b1422', '#1a2b44', '#dbe6f3', '#7f93ab', '#2ee6c5', '#14b89c'
FONT = ('Segoe UI', 10); FB = ('Segoe UI', 10, 'bold'); FH = ('Segoe UI', 10, 'bold'); FS = ('Segoe UI', 9); FMONO = ('Consolas', 9)
CHAR = {'head': 'Head', 'body': 'Body'}


class Check(tk.Frame):
    """flat teal check box (a Canvas square + label)"""
    def __init__(s, parent, text='', var=None, bg=PANEL, fg=TX, wrap=0, command=None, font=FONT):
        super().__init__(parent, bg=bg, cursor='hand2'); s.var = var if var is not None else tk.BooleanVar(value=False); s.cmd = command
        s.box = tk.Canvas(s, width=16, height=16, bg=bg, highlightthickness=0); s.box.pack(side='left', padx=(0, 8), pady=2)
        s.lbl = tk.Label(s, text=text, bg=bg, fg=fg, font=font, justify='left', anchor='w', wraplength=wrap, cursor='hand2')
        if text: s.lbl.pack(side='left', fill='x', expand=True)
        for w in (s, s.box, s.lbl): w.bind('<Button-1>', s.toggle)
        s.tid = s.var.trace_add('write', lambda *a: s.draw()); s.bind('<Destroy>', s.gone); s.draw()

    def gone(s, e=None):
        try: s.var.trace_remove('write', s.tid)
        except Exception: pass

    def toggle(s, e=None):
        s.var.set(not s.var.get())
        if s.cmd: s.cmd()

    def draw(s):
        try:
            s.box.delete('all'); on = bool(s.var.get()); s.box.create_rectangle(1, 1, 15, 15, outline=AC if on else '#3a5272', fill=BG2)
            if on: s.box.create_rectangle(4, 4, 12, 12, fill=AC, outline=AC)
        except tk.TclError: pass


class Flat(tk.Label):
    """flat text button"""
    def __init__(s, parent, text, command, fg=TX, bg=PANEL, font=FONT, padx=12, pady=7):
        super().__init__(parent, text=text, fg=fg, bg=bg, font=font, padx=padx, pady=pady, cursor='hand2'); s.cmd = command; s.fg0 = fg; s.on = True
        s.bind('<Button-1>', lambda e: s.on and s.cmd()); s.bind('<Enter>', lambda e: s.on and s.config(fg=AC)); s.bind('<Leave>', lambda e: s.config(fg=s.fg0 if s.on else MUT))

    def enable(s, on): s.on = on; s.config(fg=s.fg0 if on else MUT)


class Scroll(tk.Frame):
    def __init__(s, parent, bg=BG, width=None):
        super().__init__(parent, bg=bg); s.cv = tk.Canvas(s, bg=bg, highlightthickness=0, width=width or 10)
        s.sb = ttk.Scrollbar(s, orient='vertical', command=s.cv.yview, style='Dark.Vertical.TScrollbar'); s.cv.configure(yscrollcommand=s.sb.set)
        s.sb.pack(side='right', fill='y'); s.cv.pack(side='left', fill='both', expand=True)
        s.inner = tk.Frame(s.cv, bg=bg); s.win = s.cv.create_window(0, 0, window=s.inner, anchor='nw')
        s.inner.bind('<Configure>', lambda e: s.cv.configure(scrollregion=s.cv.bbox('all')))
        s.cv.bind('<Configure>', lambda e: s.cv.itemconfigure(s.win, width=e.width))
        for w in (s.cv, s.inner): w.bind('<Enter>', s.enter); w.bind('<Leave>', s.leave)

    def enter(s, e=None): s.bind_all('<MouseWheel>', s.wheel); s.bind_all('<Button-4>', s.wheel); s.bind_all('<Button-5>', s.wheel)
    def leave(s, e=None):
        for k in ('<MouseWheel>', '<Button-4>', '<Button-5>'): s.unbind_all(k)

    def wheel(s, e):
        if s.inner.winfo_height() <= s.cv.winfo_height(): return
        s.cv.yview_scroll(-1 if (e.num == 4 or getattr(e, 'delta', 0) > 0) else 1, 'units')


try:                                                                                  # GPU view (same libraries as EmpireK19): pip install PyOpenGL pyopengltk
    from OpenGL import GL as gl
    from pyopengltk import OpenGLFrame
    HAVE_GL = True
except Exception:
    gl = None; OpenGLFrame = object; HAVE_GL = False


class Nav:
    """mouse navigation shared by the GPU and the software viewer: drag = orbit, right drag = pan, wheel = zoom, double click = fit"""
    def nav_bind(s):
        s.bind('<ButtonPress-1>', s.down); s.bind('<ButtonPress-3>', s.down); s.bind('<B1-Motion>', s.orbit); s.bind('<B3-Motion>', s.pan)
        s.bind('<MouseWheel>', s.wheel); s.bind('<Button-4>', s.wheel); s.bind('<Button-5>', s.wheel); s.bind('<Double-Button-1>', lambda e: s.view('full'))

    def set_scene(s, sc): s.scene = sc; s.request(True)
    def down(s, e): s.last = (e.x, e.y)

    def orbit(s, e):
        if not s.scene or not s.last: return
        s.scene.yaw += (e.x - s.last[0]) * .008; s.scene.pitch = max(-1.5, min(1.5, s.scene.pitch + (e.y - s.last[1]) * .008)); s.last = (e.x, e.y); s.request()

    def pan(s, e):
        if not s.scene or not s.last: return
        s.scene.pan(e.x - s.last[0], e.y - s.last[1], s.winfo_height()); s.last = (e.x, e.y); s.request()

    def wheel(s, e):
        if not s.scene: return
        up = e.num == 4 or getattr(e, 'delta', 0) > 0; s.scene.zoom(.88 if up else 1.14); s.request()

    def view(s, a):
        if s.scene: s.scene.view(a); s.request(True)


class GLViewer(Nav, OpenGLFrame):
    """GPU 3D view drawn straight into the window by OpenGL (fixed pipeline: works on any graphics driver): smooth orbit / zoom / spin"""
    def __init__(s, parent, on_fail=None, **kw):
        super().__init__(parent, **kw); s.animate = 0; s.scene = None; s.tex = True; s.alpha = True; s.spin = False; s.last = None; s.on_fail = on_fail
        s.lists = {}; s.texid = None; s.scene_id = None; s.failed = False; s.queued = False; s.ready = False; s.nav_bind(); s.after(16, s.tick)

    def initgl(s):
        gl.glClearColor(10 / 255, 17 / 255, 29 / 255, 1.0); gl.glEnable(gl.GL_DEPTH_TEST); gl.glDisable(gl.GL_CULL_FACE); gl.glEnable(gl.GL_NORMALIZE)
        gl.glEnable(gl.GL_LIGHTING); gl.glEnable(gl.GL_LIGHT0); gl.glLightModeli(gl.GL_LIGHT_MODEL_TWO_SIDE, 1); gl.glLightModelfv(gl.GL_LIGHT_MODEL_AMBIENT, (0.0, 0.0, 0.0, 1.0))
        gl.glLightfv(gl.GL_LIGHT0, gl.GL_AMBIENT, (0.5, 0.5, 0.5, 1.0)); gl.glLightfv(gl.GL_LIGHT0, gl.GL_DIFFUSE, (0.62, 0.62, 0.62, 1.0)); gl.glLightfv(gl.GL_LIGHT0, gl.GL_SPECULAR, (0.0, 0.0, 0.0, 1.0))
        gl.glEnable(gl.GL_COLOR_MATERIAL); gl.glColorMaterial(gl.GL_FRONT_AND_BACK, gl.GL_AMBIENT_AND_DIFFUSE); gl.glTexEnvi(gl.GL_TEXTURE_ENV, gl.GL_TEXTURE_ENV_MODE, gl.GL_MODULATE)
        gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 1); s.ready = True

    def upload(s):
        import numpy as np
        for l in s.lists.values(): gl.glDeleteLists(l, 1)
        if s.texid is not None: gl.glDeleteTextures([s.texid])
        sc = s.scene; s.lists = {}
        P = np.ascontiguousarray(sc.P, np.float32); N = np.ascontiguousarray(sc.N, np.float32); U = np.ascontiguousarray(sc.U, np.float32)
        for k, m in enumerate(sc.meshes):
            idx = np.ascontiguousarray(sc.T[m['o'] // 3:(m['o'] + m['n']) // 3], np.uint32).reshape(-1)
            lst = gl.glGenLists(1); gl.glNewList(lst, gl.GL_COMPILE)
            gl.glEnableClientState(gl.GL_VERTEX_ARRAY); gl.glEnableClientState(gl.GL_NORMAL_ARRAY); gl.glEnableClientState(gl.GL_TEXTURE_COORD_ARRAY)
            gl.glVertexPointer(3, gl.GL_FLOAT, 0, P); gl.glNormalPointer(gl.GL_FLOAT, 0, N); gl.glTexCoordPointer(2, gl.GL_FLOAT, 0, U)
            gl.glDrawElements(gl.GL_TRIANGLES, int(len(idx)), gl.GL_UNSIGNED_INT, idx)
            gl.glDisableClientState(gl.GL_TEXTURE_COORD_ARRAY); gl.glDisableClientState(gl.GL_NORMAL_ARRAY); gl.glDisableClientState(gl.GL_VERTEX_ARRAY); gl.glEndList(); s.lists[k] = lst
        t = gl.glGenTextures(1); gl.glBindTexture(gl.GL_TEXTURE_2D, t)
        for pn, v in ((gl.GL_TEXTURE_WRAP_S, 0x812F), (gl.GL_TEXTURE_WRAP_T, 0x812F), (gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR), (gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR_MIPMAP_LINEAR)): gl.glTexParameteri(gl.GL_TEXTURE_2D, pn, v)
        try: gl.glTexParameterf(gl.GL_TEXTURE_2D, 0x84FE, 8.0); gl.glGetError()                                # anisotropic filtering where the driver has it
        except Exception: pass
        im = Image.fromarray(sc.atlas, 'RGBA'); lv = 0
        while True:
            a = np.ascontiguousarray(np.asarray(im), np.uint8); gl.glTexImage2D(gl.GL_TEXTURE_2D, lv, gl.GL_RGBA, a.shape[1], a.shape[0], 0, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, a)
            if min(im.size) <= 1: break
            im = im.resize((max(1, im.width // 2), max(1, im.height // 2)), Image.BOX); lv += 1
        gl.glTexParameteri(gl.GL_TEXTURE_2D, 0x813D, lv); s.texid = t; s.scene_id = id(sc)

    def request(s, final=False):                                                         # ask for one redraw (several requests become one)
        if s.failed or s.queued: return
        s.queued = True; s.after_idle(s.expose)

    def expose(s):
        s.queued = False
        try: s.tkExpose(None)
        except Exception:
            try: s.event_generate('<Expose>')
            except Exception: pass

    def tick(s):
        try:
            if s.scene and s.spin and not s.failed: s.scene.yaw += .02; s.request()
        finally: s.after(16, s.tick)

    def redraw(s):                                                                       # pyopengltk calls this with the GL context current
        try: s.draw()
        except Exception as e:
            s.failed = True
            if s.on_fail: s.on_fail('%s: %s' % (type(e).__name__, e))

    def draw(s):
        import numpy as np, viewer_gpu
        w, h = max(2, s.winfo_width()), max(2, s.winfo_height()); gl.glViewport(0, 0, w, h); gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT)
        sc = s.scene
        if sc is None: return
        if s.scene_id != id(sc): s.upload()
        mv, pr = viewer_gpu._mats(sc, w, h)
        gl.glMatrixMode(gl.GL_PROJECTION); gl.glLoadMatrixf(np.ascontiguousarray(pr.T, np.float32)); gl.glMatrixMode(gl.GL_MODELVIEW); gl.glLoadIdentity()
        gl.glLightfv(gl.GL_LIGHT0, gl.GL_POSITION, (0.35, 0.6, 0.8, 0.0)); gl.glLoadMatrixf(np.ascontiguousarray(mv.T, np.float32))
        gl.glLightfv(gl.GL_LIGHT0, gl.GL_POSITION, (0.35, 0.6, 0.8, 0.0))                  # light fixed to the camera
        if s.tex: gl.glEnable(gl.GL_TEXTURE_2D); gl.glBindTexture(gl.GL_TEXTURE_2D, s.texid); gl.glColor3f(1, 1, 1)
        else: gl.glDisable(gl.GL_TEXTURE_2D); gl.glColor3f(.6, .47, .41)
        for k, m in enumerate(sc.meshes):
            if not sc.vis[k]: continue
            if s.alpha and s.tex and sc.hair_mesh[k]: gl.glEnable(gl.GL_ALPHA_TEST); gl.glAlphaFunc(gl.GL_GREATER, 0.5)
            else: gl.glDisable(gl.GL_ALPHA_TEST)
            gl.glCallList(s.lists[k])
        gl.glDisable(gl.GL_ALPHA_TEST)


class Viewer(Nav, tk.Canvas):
    """software 3D view (viewer_soft) shown on a Canvas - used when OpenGL is not available"""
    def __init__(s, parent, **kw):
        super().__init__(parent, bg=BG, highlightthickness=0, **kw); s.scene = None; s.photo = None; s.tex = True; s.alpha = True; s.spin = False
        s.busy = False; s.dirty = False; s.last = None; s.final_job = None; s.msg = 'Port a mod (or open a .pac) to see it here.'
        s.bind('<Configure>', lambda e: s.request(True)); s.nav_bind(); s.after(40, s.tick)

    def request(s, final=False):
        s.dirty = True
        if s.final_job: s.after_cancel(s.final_job)
        s.final_job = s.after(260, lambda: s.redraw_now(True))

    def tick(s):
        try:
            if s.scene and s.spin and not s.busy: s.scene.yaw += .03; s.dirty = True
            if s.dirty and not s.busy: s.dirty = False; s.redraw_now(False)
        finally: s.after(40, s.tick)

    def redraw_now(s, final):
        w, h = s.winfo_width(), s.winfo_height()
        if w < 20 or h < 20: return
        s.busy = True
        try:
            s.delete('all')
            if not s.scene: s.create_text(w // 2, h // 2, text=s.msg + '\nDrag to turn  -  right drag to move  -  wheel to zoom', fill=MUT, font=FONT, justify='center'); return
            im = s.scene.render(w, h, textures=s.tex, alpha=s.alpha, ss=(1.4 if final and not s.spin else (0.55 if not final else 0.8)))
            s.photo = ImageTk.PhotoImage(im); s.create_image(0, 0, image=s.photo, anchor='nw')
        except Exception: traceback.print_exc()
        finally: s.busy = False


class App(tk.Tk):
    def __init__(s):
        super().__init__(); s.title('EmpireK14  -  2K26 -> 2K14 character porter'); s.configure(bg=BG)
        sw, sh = s.winfo_screenwidth(), s.winfo_screenheight(); s.geometry('%dx%d+%d+%d' % (min(1500, sw - 40), min(900, sh - 80), 20, 20)); s.minsize(980, 620)
        s.q = queue.Queue(); s.mod_root = None; s.mod_name = ''; s.meshes = []; s.sel = {}; s.attires = []; s.views = []; s.cur = 0; s.last_out = None; s.busy = False; s.prog = 0.0
        s.work = tempfile.mkdtemp(prefix='EmpireK14_'); import empire_server as ES; s.ES = ES; ES.ST['work'] = s.work; ES.ST['platform'] = 'pc'; ES.log = lambda *a: s.log(*a)
        s.set_logo(); s.style(); s.vars()
        base = next((os.path.join(here, f) for f in os.listdir(here) if f.lower().startswith('cody_rhodes') and f.endswith('.pac')), '')
        s.bundled = base; s.build(); s.after(100, s.poll); s.protocol('WM_DELETE_WINDOW', s.quit_app); s.after(300, s.init_gpu)

    # -------------------------------------------------------------- setup
    def style(s):
        st = ttk.Style(s)
        try: st.theme_use('clam')
        except tk.TclError: pass
        st.configure('Dark.Vertical.TScrollbar', background='#1a2b44', troughcolor=BG, bordercolor=BG, arrowcolor=MUT, lightcolor='#1a2b44', darkcolor='#1a2b44', gripcount=0)
        st.configure('TCombobox', fieldbackground=BG2, background=PANEL, foreground=TX, arrowcolor=AC, bordercolor=LINE, lightcolor=LINE, darkcolor=LINE, selectbackground=BG2, selectforeground=TX)
        st.map('TCombobox', fieldbackground=[('readonly', BG2)], foreground=[('readonly', TX)], selectbackground=[('readonly', BG2)], selectforeground=[('readonly', TX)])
        s.option_add('*TCombobox*Listbox.background', BG2); s.option_add('*TCombobox*Listbox.foreground', TX); s.option_add('*TCombobox*Listbox.selectBackground', AC2); s.option_add('*TCombobox*Listbox.font', FONT)

    def vars(s):
        s.v_base = tk.StringVar(); s.v_mod = tk.StringVar(); s.v_out = tk.StringVar(); s.v_att = tk.StringVar(); s.v_stat = tk.StringVar(value='Ready')
        s.o_sep = tk.BooleanVar(value=False); s.o_eyes = tk.BooleanVar(value=True); s.o_hair = tk.BooleanVar(value=True); s.o_max = tk.BooleanVar(value=True)
        s.o_fit = tk.BooleanVar(value=True); s.o_keep = tk.BooleanVar(value=False); s.o_fill = tk.StringVar(value='11'); s.o_verts = tk.StringVar(value='64000')
        s.v_tex = tk.BooleanVar(value=True); s.v_alpha = tk.BooleanVar(value=True); s.v_spin = tk.BooleanVar(value=False)

    def entry(s, parent, var, **kw):
        return tk.Entry(parent, textvariable=var, bg=BG2, fg=TX, insertbackground=AC, relief='flat', highlightthickness=1, highlightbackground=LINE, highlightcolor=AC2, font=FONT, **kw)

    def set_logo(s):
        s.logo_small = None
        try:
            import ctypes; ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID('EmpireK14.Porter')        # own taskbar icon, not Python's
        except Exception: pass
        try:
            ico = os.path.join(here, 'EmpireK14.ico')
            if os.path.exists(ico):
                try: s.iconbitmap(default=ico)
                except Exception: pass
            png = os.path.join(here, 'EmpireK14_logo_512.png')
            if os.path.exists(png):
                im = Image.open(png).convert('RGBA'); s.logo_img = ImageTk.PhotoImage(im.resize((64, 64), Image.LANCZOS)); s.iconphoto(True, s.logo_img)
                s.logo_small = ImageTk.PhotoImage(im.resize((56, 56), Image.LANCZOS))
        except Exception: pass

    def head(s, parent, text): return tk.Label(parent, text=text, bg=BG, fg=AC, font=FH, anchor='w')

    def build(s):
        top = tk.Frame(s, bg=BG); top.pack(fill='x', padx=22, pady=(12, 2))
        if s.logo_small: tk.Label(top, image=s.logo_small, bg=BG).pack(side='left', padx=(0, 10))
        tk.Label(top, text='EmpireK14', bg=BG, fg=AC, font=('Segoe UI', 26, 'bold')).pack(side='left'); tk.Label(top, text='character porter', bg=BG, fg=MUT, font=FS).pack(side='left', padx=10, pady=(14, 0))
        tk.Label(top, text='2K26  →  2K14', bg=BG, fg=TX, font=('Segoe UI', 17, 'bold')).pack(side='right')
        foot = tk.Frame(s, bg='#08101b', highlightthickness=1, highlightbackground='#0f1b2e'); foot.pack(side='bottom', fill='x')
        s.btn = tk.Label(foot, text='PORT', bg=AC2, fg='#04251f', font=('Segoe UI', 11, 'bold'), padx=40, pady=9, cursor='hand2'); s.btn.pack(side='left', padx=(22, 14), pady=10); s.btn.bind('<Button-1>', lambda e: s.go())
        s.pb = tk.Canvas(foot, height=14, bg=BG2, highlightthickness=1, highlightbackground=LINE); s.pb.pack(side='left', fill='x', expand=True, pady=10)
        tk.Label(foot, textvariable=s.v_stat, bg='#08101b', fg=MUT, font=FS, width=34, anchor='e').pack(side='left', padx=14)
        body = tk.Frame(s, bg=BG); body.pack(fill='both', expand=True)
        body.columnconfigure(0, weight=3, minsize=560); body.columnconfigure(1, weight=2, minsize=380); body.rowconfigure(0, weight=1)
        sc = Scroll(body); sc.grid(row=0, column=0, sticky='nsew', padx=(22, 8)); L = sc.inner
        # 1 base
        s.head(L, '1. Base WWE 2K14 character pack (.pac)  (Optional - leave empty to use the built-in Cody_Rhodes_25 base)').pack(fill='x', pady=(8, 4))
        b1 = tk.Frame(L, bg=PANEL, highlightthickness=1, highlightbackground=LINE); b1.pack(fill='x'); s.entry(b1, s.v_base).pack(side='left', fill='x', expand=True, padx=10, pady=10, ipady=5); Flat(b1, 'Browse...', s.pick_base).pack(side='left', padx=4)
        # 2 mod
        s.head(L, '2. WWE 2K26 mod to port (folder, or .zip / .rar / .7z, or the parts of a split archive)').pack(fill='x', pady=(12, 4))
        b2 = s.b2 = tk.Frame(L, bg=PANEL, highlightthickness=1, highlightbackground=LINE); b2.pack(fill='x'); e = s.entry(b2, s.v_mod, state='readonly', readonlybackground=BG2); e.pack(side='left', fill='x', expand=True, padx=10, pady=10, ipady=5)
        Flat(b2, 'Folder...', s.pick_dir).pack(side='left'); Flat(b2, 'Archive...', s.pick_zip).pack(side='left', padx=(0, 4))
        s.att_row = tk.Frame(L, bg=BG); tk.Label(s.att_row, text='Attire:', bg=BG, fg=MUT, font=FS).pack(side='left'); s.att_box = ttk.Combobox(s.att_row, textvariable=s.v_att, state='readonly', width=50); s.att_box.pack(side='left', padx=8, pady=6); s.att_box.bind('<<ComboboxSelected>>', lambda e: s.reload())
        # 3 pieces
        s.head(L, '3. Which pieces to use from the 2K26 mod (ticked = ported)').pack(fill='x', pady=(12, 4))
        b3 = tk.Frame(L, bg=PANEL, highlightthickness=1, highlightbackground=LINE); b3.pack(fill='x'); b3.columnconfigure(1, weight=1)
        s.chars = tk.Frame(b3, bg=PANEL, width=210); s.chars.grid(row=0, column=0, sticky='nw', padx=12, pady=10)
        right = tk.Frame(b3, bg=PANEL); right.grid(row=0, column=1, sticky='nsew', padx=(6, 10), pady=10)
        hr = tk.Frame(right, bg=PANEL); hr.pack(fill='x'); tk.Label(hr, text='Attire pieces', bg=PANEL, fg=TX, font=FB).pack(side='left'); tk.Label(hr, text='  (tick the attire each piece goes into)', bg=PANEL, fg=MUT, font=FS).pack(side='left')
        Flat(hr, 'None', lambda: s.setall(0, 0), padx=6, pady=0).pack(side='right'); Flat(hr, 'All usable', lambda: s.setall(1, 1), padx=6, pady=0).pack(side='right')
        s.pieces = tk.Frame(right, bg=PANEL); s.pieces.pack(fill='x', pady=(6, 0))
        # 4 options
        s.head(L, '4. Options').pack(fill='x', pady=(12, 4))
        b4 = tk.Frame(L, bg=PANEL, highlightthickness=1, highlightbackground=LINE); b4.pack(fill='x', ipady=4)
        for var, txt, cmd in ((s.o_sep, 'Separate ENTRANCE attire: a second attire in the same .pac (pick Ring / Entrance per piece)', s.render), (s.o_eyes, "Use the mod's own eye meshes (placed exactly where 2K26 has them)", None),
                              (s.o_hair, 'Port hair and beard', None), (s.o_max, 'Maximum quality: no size limit (untick if the game crashes on loading)', None)):
            Check(b4, txt, var, command=cmd, wrap=620).pack(fill='x', padx=10, pady=1)
        ro = tk.Frame(b4, bg=PANEL); ro.pack(fill='x', padx=10, pady=(6, 2)); tk.Label(ro, text='Output .pac:', bg=PANEL, fg=MUT, font=FS).pack(side='left'); s.entry(ro, s.v_out).pack(side='left', fill='x', expand=True, padx=8, ipady=4); Flat(ro, 'Save as...', s.pick_out).pack(side='left')
        s.adv_btn = Flat(L, 'Advanced options  ▸', s.toggle_adv, fg=MUT, bg=BG, padx=2); s.adv_btn.pack(anchor='w', pady=(6, 0))
        s.adv = tk.Frame(L, bg=PANEL, highlightthickness=1, highlightbackground=LINE)
        Check(s.adv, 'Fit the 2K14 skeleton to the 2K26 body (recommended: keeps belts, straps and body exactly as authored; untick for the old stretch-to-2K14 method)', s.o_fit, wrap=620).pack(fill='x', padx=10, pady=(6, 1)); Check(s.adv, 'Keep the 2K26 skeleton alignment as authored (can break hands)', s.o_keep, wrap=620).pack(fill='x', padx=10, pady=1)
        for txt, var in (('Hair strand width (3 thin ... 15 solid)', s.o_fill), ('Hair + beard vertex limit (max 64000)', s.o_verts)):
            r = tk.Frame(s.adv, bg=PANEL); r.pack(fill='x', padx=10, pady=3); tk.Label(r, text=txt, bg=PANEL, fg=MUT, font=FS).pack(side='left'); s.entry(r, var, width=8).pack(side='right', ipady=3)
        s.logbox = tk.Text(L, height=9, bg='#070d17', fg='#9fb4cc', font=FMONO, relief='flat', highlightthickness=1, highlightbackground=LINE, state='disabled', wrap='word'); s.logbox.pack(fill='x', pady=(12, 16))
        # right: 3D
        R = tk.Frame(body, bg=BG); R.grid(row=0, column=1, sticky='nsew', padx=(8, 16)); R.rowconfigure(2, weight=1); R.columnconfigure(0, weight=1)
        h1 = tk.Frame(R, bg=BG); h1.grid(row=0, column=0, sticky='ew'); tk.Label(h1, text='3D CHARACTER', bg=BG, fg=TX, font=FB).pack(side='left'); s.vname = tk.Label(h1, text='(nothing loaded)', bg=BG, fg=MUT, font=FS); s.vname.pack(side='left', padx=8)
        for t, a in (('Fit', 'full'), ('Head', 'face'), ('Side', 90), ('Back', 180), ('Front', 0)): Flat(h1, t, (lambda a=a: s.vw.view(a)), bg=BG, padx=8, pady=3).pack(side='right')
        h2 = tk.Frame(R, bg=BG); h2.grid(row=1, column=0, sticky='ew', pady=(0, 4))
        Check(h2, 'Textures', s.v_tex, bg=BG, fg=MUT, font=FS, command=s.vopts).pack(side='left', padx=(0, 12)); Check(h2, 'Hair alpha', s.v_alpha, bg=BG, fg=MUT, font=FS, command=s.vopts).pack(side='left', padx=(0, 12)); Check(h2, 'Spin', s.v_spin, bg=BG, fg=MUT, font=FS, command=s.vopts).pack(side='left')
        Flat(h2, 'Open .pac...', s.open_pac, bg=BG, padx=8, pady=3).pack(side='right'); s.tabs = tk.Frame(h2, bg=BG); s.tabs.pack(side='right', padx=8)
        mid = tk.Frame(R, bg=BG, highlightthickness=1, highlightbackground=LINE); mid.grid(row=2, column=0, sticky='nsew'); mid.rowconfigure(0, weight=1); mid.columnconfigure(0, weight=1)
        s.mid = mid; s.make_viewer(False)
        mv = tk.Frame(mid, bg=PANEL, width=170); mv.grid(row=0, column=1, sticky='ns'); mv.grid_propagate(False); tk.Label(mv, text='MESH VISIBILITY', bg=PANEL, fg=AC, font=('Segoe UI', 8, 'bold')).pack(anchor='w', padx=8, pady=(6, 2))
        s.ml = Scroll(mv, bg=PANEL); s.ml.pack(fill='both', expand=True, padx=4)
        tk.Label(R, text='Drag: orbit  -  Right drag: pan  -  Wheel: zoom  -  Double-click: fit', bg=BG, fg=MUT, font=FS).grid(row=3, column=0, sticky='w', pady=(4, 8))
        s.render(); s.draw_prog()

    # -------------------------------------------------------------- helpers
    def log(s, *a): s.q.put(('log', ' '.join(str(x) for x in a)))

    def draw_prog(s):
        s.pb.delete('all'); w = max(1, s.pb.winfo_width()); s.pb.create_rectangle(0, 0, int(w * s.prog), 20, fill=AC, outline=AC)

    def toggle_adv(s):
        if s.adv.winfo_ismapped(): s.adv.pack_forget(); s.adv_btn.config(text='Advanced options  ▸')
        else: s.adv.pack(fill='x', after=s.adv_btn); s.adv_btn.config(text='Advanced options  ▾')

    def vopts(s): s.vw.tex = s.v_tex.get(); s.vw.alpha = s.v_alpha.get(); s.vw.spin = s.v_spin.get(); s.vw.request(True)

    def poll(s):
        try:
            while True:
                k, v = s.q.get_nowait()
                if k == 'log':
                    s.logbox.config(state='normal'); s.logbox.insert('end', v + '\n'); s.logbox.see('end'); s.logbox.config(state='disabled'); s.prog = min(.95, s.prog + (.95 - s.prog) * .045) if s.busy else s.prog; s.draw_prog()
                elif k == 'mod': s.after_mod(v)
                elif k == 'meshes': s.meshes = v; s.render(); s.stat('%d pieces found' % len(v))
                elif k == 'scene': s.set_views(v)
                elif k == 'done': s.busy = False; s.prog = 1.0; s.draw_prog(); s.btn.config(bg=AC2); s.stat(v)
                elif k == 'stat': s.stat(v)
                elif k == 'error': s.busy = False; s.btn.config(bg=AC2); s.stat('Failed'); messagebox.showerror('EmpireK14', v)
        except queue.Empty: pass
        s.after(100, s.poll)

    def stat(s, t): s.v_stat.set(t)

    # -------------------------------------------------------------- pickers
    def pick_base(s):
        p = filedialog.askopenfilename(title='Base 2K14 .pac', filetypes=[('PAC', '*.pac'), ('All', '*.*')])
        if p: s.v_base.set(p)

    def pick_out(s):
        p = filedialog.asksaveasfilename(title='Save the 2K14 .pac', defaultextension='.pac', initialfile=os.path.basename(s.v_out.get()) or 'out.pac', filetypes=[('PAC', '*.pac')])
        if p: s.v_out.set(p)

    def pick_dir(s):
        p = filedialog.askdirectory(title='2K26 mod folder')
        if p: s.load_mod([p])

    def pick_zip(s):
        ps = filedialog.askopenfilenames(title='2K26 mod archive (select all parts of a split archive)', filetypes=[('Archives', '*.zip *.7z *.rar *.001 *.z01'), ('All', '*.*')])
        if ps: s.load_mod(list(ps))

    def open_pac(s):
        p = filedialog.askopenfilename(title='Open a 2K14 .pac', filetypes=[('PAC', '*.pac'), ('All', '*.*')])
        if p: s.show_pac(p)

    # -------------------------------------------------------------- mod
    def load_mod(s, paths):
        if s.busy: return
        s.busy = True; s.prog = .02; s.stat('Reading the mod ...'); s.sel = {}; s.logbox.config(state='normal'); s.logbox.delete('1.0', 'end'); s.logbox.config(state='disabled')
        def work():
            try:
                import porter_api as A
                s.log('reading the mod ...'); root = s.ES.extract_mod(paths)
                at = A.list_attires(root); ms = [list(m) for m in A.list_meshes(root, at[0] if len(at) > 1 else None)]
                name = os.path.basename(paths[0].rstrip('/\\')); import re; name = re.sub(r'(\.zip|\.7z|\.rar|\.\d{3}|\.z\d\d)+$', '', name, flags=re.I)
                s.q.put(('mod', (root, name, at if len(at) > 1 else [], ms, os.path.dirname(os.path.abspath(paths[0].rstrip('/\\'))))))
                s.q.put(('done', 'Mod ready'))
            except SystemExit as e: s.q.put(('error', str(e)))
            except Exception: s.log(traceback.format_exc()); s.q.put(('error', 'Could not read this mod - see the log.'))
        threading.Thread(target=work, daemon=True).start()

    def after_mod(s, v):
        root, name, at, ms, d = v; s.mod_root = root; s.mod_name = name; s.attires = at; s.meshes = ms; s.v_mod.set(name)
        if not s.v_out.get() or s.v_out.get().endswith('_2K14.pac'): s.v_out.set(os.path.join(d, name + '_2K14.pac'))
        if len(at) > 1: s.att_box['values'] = at; s.v_att.set(at[0]); s.att_row.pack(fill='x', after=s.v_mod_widget());
        else: s.att_row.pack_forget()
        s.render(); s.log('%d pieces found' % len(ms))

    def reload(s):
        if s.busy or not s.mod_root: return
        a = s.v_att.get() or None; s.busy = True; s.prog = .02; s.stat('Reading the attire ...'); s.sel = {}
        def work():
            try:
                import porter_api as A; s.q.put(('meshes', [list(m) for m in A.list_meshes(s.mod_root, a)])); s.q.put(('done', 'Attire ready'))
            except Exception: s.log(traceback.format_exc()); s.q.put(('error', 'Could not read the attire - see the log.'))
        threading.Thread(target=work, daemon=True).start()

    def render(s):
        for w in list(s.chars.winfo_children()) + list(s.pieces.winfo_children()): w.destroy()
        sep = s.o_sep.get(); ms = s.meshes
        for k, role, t in ms:
            if k not in s.sel:
                rv = tk.BooleanVar(value=True); ev = rv if role in CHAR else tk.BooleanVar(value=role in ('gear_shoes', 'gear_wrist')); s.sel[k] = (rv, ev)
        if not ms: tk.Label(s.chars, text='Choose a mod first.', bg=PANEL, fg=MUT, font=FS).pack(anchor='w')
        tk.Label(s.chars, text='Character', bg=PANEL, fg=TX, font=FB).pack(anchor='w', pady=(0, 4)) if ms else None
        for k, role, t in ms:
            if role in CHAR: Check(s.chars, '%s  (%d tris)' % (CHAR[role], t), s.sel[k][0]).pack(anchor='w')
        if ms: tk.Label(s.chars, text='Eyes, eyelashes, mouth, teeth and hair\nfollow the options below.', bg=PANEL, fg=MUT, font=FS, justify='left').pack(anchor='w', pady=(8, 0))
        gear = [m for m in ms if m[1] not in CHAR]
        if not gear: tk.Label(s.pieces, text='No attire pieces found in this mod.' if ms else '', bg=PANEL, fg=MUT, font=FS).pack(anchor='w'); return
        g = tk.Frame(s.pieces, bg=PANEL); g.pack(fill='x'); g.columnconfigure(0, weight=1)
        for c, t in enumerate(('Piece', 'Type', 'Tris', 'Ring') + (('Entrance',) if sep else ())): tk.Label(g, text=t, bg=PANEL, fg=MUT, font=FS, anchor='w').grid(row=0, column=c, padx=6, sticky='w')
        for r, (k, role, t) in enumerate(gear, 1):
            tk.Label(g, text=k, bg=PANEL, fg=TX, font=FONT, anchor='w').grid(row=r, column=0, padx=6, sticky='w'); tk.Label(g, text=role.replace('gear_', ''), bg=PANEL, fg=MUT, font=FS).grid(row=r, column=1, padx=6, sticky='w'); tk.Label(g, text=str(t), bg=PANEL, fg=MUT, font=FS).grid(row=r, column=2, padx=6, sticky='e')
            Check(g, '', s.sel[k][0]).grid(row=r, column=3, padx=6)
            if sep: Check(g, '', s.sel[k][1]).grid(row=r, column=4, padx=6)

    def setall(s, a, b):
        for k, role, t in s.meshes:
            if role not in CHAR: s.sel[k][0].set(bool(a)); s.sel[k][1].set(bool(b))

    # -------------------------------------------------------------- port
    def go(s):
        if s.busy: return
        if not s.mod_root or not s.meshes: return messagebox.showerror('EmpireK14', 'Choose a 2K26 mod first.')
        sep = s.o_sep.get(); ring = [k for k, r, t in s.meshes if s.sel[k][0].get()]; ent = [k for k, r, t in s.meshes if sep and s.sel[k][1].get()]
        if not ring and not ent: return messagebox.showerror('EmpireK14', 'Tick at least one piece.')
        base = s.v_base.get().strip() or s.bundled; out = s.v_out.get().strip()
        if not os.path.isfile(base): return messagebox.showerror('EmpireK14', 'Set the base .pac (step 1).')
        if not out: return messagebox.showerror('EmpireK14', 'Set the output .pac.')
        try: kw = dict(keep_skeleton=s.o_keep.get(), convert_eyes=s.o_eyes.get(), hair=s.o_hair.get(), max_quality=s.o_max.get(), fit_skeleton=s.o_fit.get(), hair_fill=int(s.o_fill.get() or 11), max_hair_verts=int(s.o_verts.get() or 64000), attire=s.v_att.get() or None)
        except ValueError: return messagebox.showerror('EmpireK14', 'Advanced options: the hair values must be numbers.')
        s.busy = True; s.prog = .02; s.btn.config(bg='#0c5a4d'); s.stat('Porting ...'); s.logbox.config(state='normal'); s.logbox.delete('1.0', 'end'); s.logbox.config(state='disabled')
        def work():
            try:
                import port14; os.makedirs(os.path.dirname(os.path.abspath(out)) or '.', exist_ok=True); s.log('porting to %s' % out)
                if ent: port14.run_pack(base, s.mod_root, out, set(ring), set(ent), log=s.log, **kw)
                else: port14.run_pack(base, s.mod_root, out, set(ring), set(), log=s.log, **kw)
                s.last_out = out; s.log('DONE - building the 3D view ...'); s.q.put(('scene', s.load_scenes(out))); s.q.put(('done', 'Saved: ' + os.path.basename(out)))
            except SystemExit as e: s.log('FAILED: %s' % e); s.q.put(('error', 'Porting failed: %s' % e))
            except Exception: s.log(traceback.format_exc()); s.q.put(('error', 'Porting failed - see the log.'))
        threading.Thread(target=work, daemon=True).start()

    # -------------------------------------------------------------- 3D
    def load_scenes(s, pac):
        import viewer_soft; from pac14 import read_pac
        secs = read_pac(open(pac, 'rb').read()); n = len(secs)
        return [(('Ring attire' if i == 0 else ('Entrance attire' if n == 2 else 'Attire %d' % (i + 1))), viewer_soft.SoftScene(secs, i)) for i in range(n)], os.path.basename(pac)

    def show_pac(s, p):
        if s.busy: return
        s.busy = True; s.stat('Building the 3D view ...'); s.prog = .3; s.draw_prog()
        def work():
            try: s.q.put(('scene', s.load_scenes(p))); s.q.put(('done', 'Ready'))
            except Exception: s.log(traceback.format_exc()); s.q.put(('error', 'Could not open this .pac - see the log.'))
        threading.Thread(target=work, daemon=True).start()

    def set_views(s, v):
        s.views, name = v; s.vname.config(text='(%s)' % name); s.cur = 0; s.tabs_draw(); s.use_view(0)

    def tabs_draw(s):
        for w in s.tabs.winfo_children(): w.destroy()
        if len(s.views) > 1:
            for i, (lab, sc) in enumerate(s.views): Flat(s.tabs, lab, (lambda i=i: s.use_view(i)), fg=AC if i == s.cur else TX, bg=BG, padx=8, pady=3).pack(side='left')

    def use_view(s, i):
        s.cur = i; sc = s.views[i][1]; s.tabs_draw()
        for w in s.ml.inner.winfo_children(): w.destroy()
        s.mvars = []
        for k, m in enumerate(sc.meshes):
            v = tk.BooleanVar(value=bool(sc.vis[k])); s.mvars.append(v)
            Check(s.ml.inner, m['name'], v, bg=PANEL, font=FS, command=(lambda k=k, v=v, sc=sc: (sc.vis.__setitem__(k, v.get()), s.vw.request(True)))).pack(anchor='w')
        s.vw.tex = s.v_tex.get(); s.vw.alpha = s.v_alpha.get(); s.vw.set_scene(sc)

    def make_viewer(s, soft):
        old = getattr(s, 'vw', None); sc = old.scene if old else None
        if old: old.grid_forget(); old.destroy()
        if HAVE_GL and not soft:
            s.vw = GLViewer(s.mid, on_fail=lambda m: s.after(10, lambda: s.gl_failed(m)), width=400, height=400)
        else: s.vw = Viewer(s.mid)
        s.vw.grid(row=0, column=0, sticky='nsew'); s.vw.tex = s.v_tex.get(); s.vw.alpha = s.v_alpha.get(); s.vw.spin = s.v_spin.get()
        if sc: s.vw.set_scene(sc)

    def gl_failed(s, m):
        s.log('GPU view failed (%s) - using the software view' % m[:120]); s.make_viewer(True)

    def init_gpu(s):
        s.log('3D view: OpenGL GPU' if HAVE_GL and isinstance(s.vw, GLViewer) else '3D view: software renderer (install PyOpenGL + pyopengltk for the GPU view)')

    def quit_app(s):
        try: import shutil; shutil.rmtree(s.work, ignore_errors=True)
        except Exception: pass
        s.destroy()


if __name__ == '__main__':
    App().mainloop()
