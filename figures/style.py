import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COL = (3.003, 1.5)
COL_TALL = (3.003, 1.9)
COL_HALF = (1.641, 1.30)
PAGE = (6.3, 1.7)

PAGE_PT = {
    "fig_ceiling_gini.pdf": (153.064, 112.889), "fig_ceiling_k.pdf": (152.894, 107.554),
    "fig_ceiling_legend.pdf": (375.663, 19.512), "fig_ceiling_len.pdf": (152.919, 107.387),
    "fig_drift.pdf": (216.153, 135.468), "fig_e2e_cal.pdf": (118.809, 101.369),
    "fig_e2e_em.pdf": (118.845, 97.004), "fig_e2e_legend.pdf": (211.998, 37.1199),
    "fig_invariance.pdf": (241.541, 140.553), "fig_ladder.pdf": (216.909, 124.241),
    "fig_methods.pdf": (217.65, 113.025), "fig_metric_mass.pdf": (155.557, 112.169),
    "fig_metric_recall.pdf": (155.557, 111.19), "fig_metric_within.pdf": (156.258, 109.525),
    "fig_pareto_bytes.pdf": (118.845, 94.0), "fig_pareto_legend.pdf": (232.165, 46.8),
    "fig_pareto_recall.pdf": (118.845, 94.0), "fig_running_conc.pdf": (118.46, 92.8267),
    "fig_running_diff.pdf": (118.46, 92.8267), "fig_wallclock_lat.pdf": (116.389, 80.588),
    "fig_wallclock_legend.pdf": (248.821, 26.9308), "fig_wallclock_rec.pdf": (118.845, 80.588),
    "fig_rulegap.pdf": (237.69, 101.168), "fig_gaplen.pdf": (223.224, 136.582),
}


def _pdf_size_pt(fig_, **kw):
    import io, re
    buf = io.BytesIO()
    fig_.savefig(buf, format="pdf", **kw)
    m = re.search(rb"/MediaBox \[\s*([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s*\]",
                  buf.getvalue())
    x0, y0, x1, y1 = map(float, m.groups())
    return x1 - x0, y1 - y0


def _fix_mathtext_xheight():
    from matplotlib import _mathtext as mt
    if getattr(mt.TruetypeFonts.get_xheight, "_pclt_fixed", False):
        return
    orig = mt.TruetypeFonts.get_xheight

    def get_xheight(self, fontname, fontsize, dpi):
        font = self._get_font(fontname)
        font.set_size(fontsize, dpi)
        pclt = font.get_sfnt_table("pclt")
        if pclt is None:
            return orig(self, fontname, fontsize, dpi)
        return pclt["xHeight"] / font.units_per_EM * fontsize * dpi / 72.0
    get_xheight._pclt_fixed = True
    mt.TruetypeFonts.get_xheight = get_xheight


def setup():
    _fix_mathtext_xheight()
    plt.rcParams.update({
        "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 8.5,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8.5,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial", "mathtext.sf": "Arial",
        "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
        "mathtext.cal": "Arial:italic",
        "mathtext.fallback": "stixsans",
        "lines.linewidth": 1.8, "lines.markersize": 6,
        "axes.grid": True, "axes.axisbelow": True,
        "grid.alpha": 0.35, "grid.color": "0.7", "grid.linewidth": 0.7,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "0.2", "axes.linewidth": 1.0,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.045,
    })


def _e(color, marker, ls, label, mfc=None, ms=6, lw=1.8, mec=None):
    return dict(color=color, marker=marker, ls=ls, label=label,
                mfc=(color if mfc is None else mfc), mec=(color if mec is None else mec),
                ms=ms, lw=lw)

STYLE = {
    "full":         _e("0.0", "",  "-",  "full attention", lw=2.0),
    "exact":        _e("0.0", "*", "-",  "exact top-$k$ (oracle)", ms=10, lw=2.0),
    "oracle":       _e("0.0", "*", "-",  "exact top-$k$ (oracle)", ms=10, lw=2.0),
    "sq8":          _e("0.0", "o", "-",  "SQ int8", mfc="0.0"),
    "sq4":          _e("0.0", "o", "-",  "SQ int4", mfc="white", mec="0.0"),
    "pq_M8_b8":     _e("0.3", "s", "-",  "PQ", mfc="0.3"),
    "opq_M8_b8":    _e("0.3", "s", "-",  "OPQ", mfc="white", mec="0.3"),
    "rvq_M8_b4":    _e("0.45", "D", "-", "RVQ 8x4b", ms=5),
    "rvq_M4_b8":    _e("0.45", "D", "-", "RVQ 4x8b", mfc="white", mec="0.45", ms=5),
    "pca_r32":      _e("0.25", "^", "-", "PCA r32"),
    "pca_r16":      _e("0.25", "^", "-", "PCA r16", mfc="white", mec="0.25"),
    "rabitq":       _e("0.55", "p", "-", "RaBitQ (1-bit)", ms=7),
    "ivf_l64_p8":   _e("0.0",  "P", "--", "IVF", mfc="0.62", ms=8),
    "hnsw_M32_ef128": _e("0.4", "v", "--", "HNSW"),
    "lsh_128":      _e("0.55", "X", "--", "LSH-128", mfc="white", mec="0.55", ms=7),
    "lsh_256":      _e("0.55", "X", "--", "LSH-256", mfc="0.55", ms=7),
    "ivfpq_l64_p8_M8":  _e("0.0",  "P", "--", "IVFPQ", mfc="white", mec="0.0", ms=8),
    "hnswsq_M32_ef128": _e("0.4",  ">", "--", "HNSWSQ", mfc="white", mec="0.4"),
    "random":       _e("0.6", ".", ":",  "random"),
    "recent":       _e("0.6", "1", ":",  "recent-window", ms=8),
    "streamingllm": _e("0.55", "x", ":",  "StreamingLLM", ms=7, lw=1.6),
    "h2o":          _e("0.2",  "h", "-.", "H2O", ms=7),
    "snapkv":       _e("0.4",  "<", "-.", "SnapKV", mfc="white", mec="0.4"),
    "quest":        _e("0.3",  "+", "-.", "Quest", ms=8),
    "adakv":        _e("0.0",  "H", "-.", "Ada-KV", mfc="white", mec="0.0", ms=7),
    "flat_exact":   _e("0.0",  "*", "-",  "flat exact (CPU)", ms=10, lw=2.0),
    "gpu_dense":    _e("0.0",  "d", "-",  "GPU dense", mfc="white", mec="0.0", ms=7),
}


def sget(name):
    if name in STYLE:
        return dict(STYLE[name])
    for k in STYLE:
        if name.startswith(k):
            return dict(STYLE[k])
    return _e("0.5", "o", "-", name)


def plot_series(ax, x, y, name, **kw):
    st = sget(name); st.update(kw)
    label = st.pop("label")
    return ax.plot(x, y, label=kw.get("label", label), **st)


def legend_above(ax, ncol, **kw):
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=ncol,
              frameon=False, columnspacing=1.0, handletextpad=0.4,
              handlelength=1.6, borderaxespad=0.05, **kw)


def _row_handles(names, marker_only=False):
    import matplotlib.lines as mlines
    hs, labs = [], []
    for n in names:
        if isinstance(n, tuple):
            n, lab_override = n
        else:
            lab_override = None
        st = sget(n); lab = st.pop("label")
        if marker_only:
            st["ls"] = ""
        hs.append(mlines.Line2D([], [], **st))
        labs.append(lab_override or lab)
    return hs, labs


def legend_rows_above(ax, rows, y0=1.02, dy=0.185, dy_in=None, **kw):
    from matplotlib.legend import Legend
    from matplotlib.transforms import ScaledTranslation
    opts = dict(frameon=False, columnspacing=1.0, handletextpad=0.4,
                handlelength=1.6, borderaxespad=0.02)
    opts.update(kw)
    fig_ = ax.figure
    if not hasattr(fig_, "_extra_legends"):
        fig_._extra_legends = []
    for i, (hs, labs) in enumerate(rows):
        up = len(rows) - 1 - i
        if dy_in is None:
            anchor, trans = (0.5, y0 + dy * up), ax.transAxes
        else:
            anchor = (0.5, y0)
            trans = ax.transAxes + ScaledTranslation(0, dy_in * up, fig_.dpi_scale_trans)
        leg = Legend(ax, hs, labs, loc="lower center", bbox_to_anchor=anchor,
                     bbox_transform=trans, ncol=len(hs), **opts)
        ax.add_artist(leg)
        fig_._extra_legends.append(leg)


def legend_strip(names, out, ncol=None, width=3.2):
    setup()
    fig, ax = plt.subplots(figsize=(width, 0.30))
    ax.axis("off")
    for n in names:
        st = sget(n); lab = st.pop("label")
        ax.plot([], [], label=lab, **st)
    ax.legend(loc="center", ncol=(ncol or len(names)), frameon=False,
              columnspacing=1.0, handletextpad=0.35, handlelength=1.4)
    save_strip(fig, out)
    plt.close(fig)


def legend_strip_rows(rows, out, width=3.2, row_h=0.19, marker_only=False,
                      fontsize=None, **kw):
    from matplotlib.legend import Legend
    setup()
    fig, ax = plt.subplots(figsize=(width, row_h * len(rows) + 0.04))
    ax.axis("off")
    opts = dict(frameon=False, columnspacing=0.8, handletextpad=0.3,
                handlelength=1.3, borderaxespad=0)
    if fontsize:
        opts["fontsize"] = fontsize
    opts.update(kw)
    legs = []
    for i, names in enumerate(rows):
        hs, labs = _row_handles(names, marker_only=marker_only)
        leg = Legend(ax, hs, labs, loc="center",
                     bbox_to_anchor=(0.5, 1 - (i + 0.5) / len(rows)),
                     ncol=len(hs), **opts)
        ax.add_artist(leg)
        legs.append(leg)
    save_strip(fig, out, extra=legs)
    plt.close(fig)


def fig(size=COL):
    setup()
    return plt.subplots(figsize=size)


def save(fig_, out, pad=0.3):
    extra = getattr(fig_, "_extra_legends", None)
    fig_.tight_layout(pad=pad)
    target = PAGE_PT.get(os.path.basename(out))
    if target is not None:
        for _ in range(8):
            w, h = _pdf_size_pt(fig_, bbox_extra_artists=extra)
            dw, dh = target[0] - w, target[1] - h
            if abs(dw) < 0.05 and abs(dh) < 0.05:
                break
            fw, fh = fig_.get_size_inches()
            fig_.set_size_inches(fw + dw / 72, fh + dh / 72)
            fig_.tight_layout(pad=pad)
    fig_.savefig(out, bbox_extra_artists=extra)
    plt.close(fig_)


def save_strip(fig_, out, extra=None, pad_inches=0.02):
    from matplotlib.transforms import Bbox
    target = PAGE_PT.get(os.path.basename(out))
    if target is None:
        fig_.savefig(out, bbox_inches="tight", pad_inches=pad_inches,
                     bbox_extra_artists=extra)
        return
    bb = fig_.get_tightbbox(fig_.canvas.get_renderer(), bbox_extra_artists=extra)
    w, h = target[0] / 72, target[1] / 72
    if bb.width > w or bb.height > h:
        print(f"WARNING {os.path.basename(out)}: content {bb.width*72:.1f}x{bb.height*72:.1f}pt"
              f" exceeds committed page {target[0]:.1f}x{target[1]:.1f}pt")
    cx, cy = (bb.x0 + bb.x1) / 2, (bb.y0 + bb.y1) / 2
    fig_.savefig(out, bbox_inches=Bbox.from_bounds(cx - w / 2, cy - h / 2, w, h),
                 bbox_extra_artists=extra)
