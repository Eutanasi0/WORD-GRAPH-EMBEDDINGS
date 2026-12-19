"""
Genera las figuras 2 a 9 (capítulos V y VI) de la tesis a partir de los
datos y resultados reales del proyecto.

Uso (desde la raíz del proyecto):
    python figures/generar_figuras.py

Salida: figures/figura_N.png (300 ppp) y figures/figura_N.pdf (vectorial).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

# ------------------------------------------------------------------ estilo
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#595959",
    "axes.linewidth": 0.8,
    "xtick.color": "#404040",
    "ytick.color": "#404040",
    "grid.color": "#E0E0E0",
    "grid.linewidth": 0.6,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
    "mathtext.fontset": "stix",
})

AZUL = "#1F4E79"          # mismo azul de la Figura 1
AZUL_MEDIO = "#2E75B6"
AZUL_CLARO = "#DEE7F1"
GRIS_OSC = "#595959"
GRIS_MED = "#A6A6A6"
GRIS_CLARO = "#D0D0D0"
GRIS_FONDO = "#F2F2F2"
TEXTO = "#1A1A1A"
FLECHA = "#3A3A3A"
ANCHO = 6.3               # ancho útil de una página A4 (pulgadas)


def coma(x, dec=2):
    """Número con coma decimal y espacio fino como separador de miles."""
    if abs(x) < 0.5 * 10 ** (-dec):
        x = 0.0
    s = f"{x:,.{dec}f}"
    return s.replace(",", " ").replace(".", ",").replace("-", "−")


def miles(x):
    return f"{int(round(x)):,}".replace(",", " ")


def guardar(fig, nombre):
    fig.savefig(OUT / f"{nombre}.png")
    fig.savefig(OUT / f"{nombre}.pdf")
    plt.close(fig)
    print(f"  -> figures/{nombre}.png / .pdf")


# Palabras funcionales del inglés y numerales escritos con letras (text8
# sustituye las cifras por palabras). Solo se excluyen en las figuras
# ilustrativas 4 y 5; no afectan a ningún resultado.
STOPWORDS = set("""
a about above after again against all am an and any are as at be because been
before being below between both but by can could did do does doing down during
each few for from further had has have having he her here hers herself him
himself his how i if in into is it its itself just me more most my myself no nor
not now of off on once only or other our ours ourselves out over own same she
should so some such than that the their theirs them themselves then there these
they this those through to too under until up very was we were what when where
which while who whom why will with would you your yours yourself yourselves also
may many much one two three four five six seven eight nine zero ten hundred
thousand million first second third s th b c d e f g h j k l m n o p q r t u v w
x y z became become later used use known since another however although well
within without among upon including like often new part called made several even
still last though became
""".split())

MODELOS = ["Word2Vec", "GloVe", "DeepWalk", "Hibrido concatenacion",
           "Hibrido suma ponderada", "Hibrido PCA"]
ETIQ = {
    "Word2Vec": "Word2Vec", "GloVe": "GloVe", "DeepWalk": "DeepWalk",
    "Hibrido concatenacion": "F1\n(concat.)",
    "Hibrido suma ponderada": "F2\n(suma pond.)",
    "Hibrido PCA": "F3\n(PCA)",
}
CORTA = {
    "Word2Vec": "Word2Vec", "GloVe": "GloVe", "DeepWalk": "DeepWalk",
    "Hibrido concatenacion": "F1", "Hibrido suma ponderada": "F2",
    "Hibrido PCA": "F3",
}
COLOR_MODELO = {
    "Word2Vec": GRIS_OSC, "GloVe": GRIS_MED, "DeepWalk": GRIS_CLARO,
    "Hibrido concatenacion": AZUL, "Hibrido suma ponderada": AZUL,
    "Hibrido PCA": AZUL,
}


# ------------------------------------------------------ utilidades diagramas
def caja(ax, x, y, w, h, texto, estilo="oscuro", fs=9.5, bold=None, ls="-"):
    """Caja redondeada centrada en (x, y) con el estilo de la Figura 1."""
    fc, ec, tc, b = {
        "oscuro": (AZUL, AZUL, "white", True),
        "claro": (AZUL_CLARO, AZUL, TEXTO, False),
        "gris": (GRIS_FONDO, "#7F7F7F", TEXTO, False),
        "blanco": ("white", AZUL, TEXTO, False),
    }[estilo]
    if bold is not None:
        b = bold
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle="round,pad=0,rounding_size=1.5",
                                fc=fc, ec=ec, lw=1.3, ls=ls, zorder=2))
    ax.text(x, y, texto, ha="center", va="center", color=tc, fontsize=fs,
            fontweight="bold" if b else "normal", zorder=3, linespacing=1.3)


def flecha(ax, p0, p1, color=FLECHA, lw=1.2, ls="-", conn="arc3",
           shrinkA=0, shrinkB=0, ms=11, z=1):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms,
                                 color=color, lw=lw, ls=ls, zorder=z,
                                 shrinkA=shrinkA, shrinkB=shrinkB,
                                 connectionstyle=conn))


def poli(ax, pts, color=FLECHA, lw=1.2, ls="-"):
    """Polilínea ortogonal terminada en flecha."""
    xs, ys = zip(*pts)
    ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, ls=ls, zorder=1)
    ax.plot([xs[-2], xs[-1]], [ys[-2], ys[-1]], color=color, lw=lw, ls=ls,
            zorder=1)
    flecha(ax, pts[-2], pts[-1], color=color, lw=lw)


# ======================================================================
# Figura 2 - Flujo de desarrollo del sistema experimental
# ======================================================================
def figura_2():
    fig, ax = plt.subplots(figsize=(ANCHO, 7.6))
    ax.set_xlim(0, 120)
    ax.set_ylim(0, 152)
    ax.axis("off")

    caja(ax, 36, 144, 44, 11, "Corpus text8\n17 005 207 tokens",
         "claro")
    caja(ax, 60, 122, 66, 16,
         "Fase 1 · Preprocesamiento\n"
         "Vocabulario común: 10 000 palabras\n"
         "Corpus filtrado: 15 268 026 tokens", "oscuro")
    poli(ax, [(36, 138.5), (36, 134), (60, 134), (60, 130)])

    # Tres ramas desde el corpus filtrado
    caja(ax, 26, 96, 40, 16,
         "Fase 2 · Grafo de\nco-ocurrencia\n10 000 nodos · 7,4 M aristas",
         "oscuro", fs=9)
    caja(ax, 76, 96, 30, 16, "Fase 4\nWord2Vec\nSkip-gram · 100 d", "claro",
         fs=9)
    caja(ax, 107, 96, 24, 16, "Fase 4\nGloVe\n100 d", "claro", fs=9)
    ax.plot([26, 107], [109, 109], color=FLECHA, lw=1.2, zorder=1)
    ax.plot([60, 60], [114, 109], color=FLECHA, lw=1.2, zorder=1)
    for xc in (26, 76, 107):
        flecha(ax, (xc, 109), (xc, 104))

    caja(ax, 26, 71, 40, 16,
         "Fase 3 · Recorridos\naleatorios + DeepWalk\n"
         "50 000 recorridos · 100 d", "oscuro", fs=9)
    flecha(ax, (26, 88), (26, 79))

    # Híbridos
    ax.add_patch(FancyBboxPatch((10, 37), 76, 20,
                                boxstyle="round,pad=0,rounding_size=1.5",
                                fc="white", ec=AZUL, lw=1.2, ls=(0, (4, 2)),
                                zorder=0.5))
    ax.text(48, 53.6, "Fase 4 · Modelos híbridos (Word2Vec + DeepWalk)",
            ha="center", va="center", fontsize=9, color=AZUL,
            fontweight="bold")
    for xc, t in [(24, "F1\nConcatenación\n200 d"),
                  (48, "F2\nSuma ponderada\n100 d"),
                  (72, "F3\nConcat. + PCA\n100 d")]:
        caja(ax, xc, 44, 22.5, 11.5, t, "oscuro", fs=8.2)
    flecha(ax, (26, 63), (26, 57))
    poli(ax, [(76, 88), (76, 62), (64, 62), (64, 57)])

    # Evaluación y análisis
    caja(ax, 60, 21, 114, 14,
         "Fase 5 · Evaluación de los seis modelos\n"
         "SimLex-999 (similitud) · SC53 (categorización) · "
         "Google Analogy (analogías)", "claro", fs=9, bold=True)
    flecha(ax, (48, 37), (48, 28))
    # Modelos que también se evalúan por separado
    poli(ax, [(6, 71), (3.5, 71), (3.5, 34), (6, 34), (6, 28)],
         ls=(0, (3, 2)))
    ax.plot([6, 3.5], [71, 71], color=FLECHA, lw=1.2)
    poli(ax, [(91, 96), (93.5, 96), (93.5, 28)], ls=(0, (3, 2)))
    flecha(ax, (107, 88), (107, 28))

    caja(ax, 60, 4.5, 104, 9,
         "Fase 6 · Análisis estadístico (permutación, McNemar, Holm)",
         "oscuro", fs=9)
    flecha(ax, (60, 14), (60, 9))

    ax.legend(handles=[
        Line2D([], [], color=FLECHA, lw=1.2, label="Flujo de datos"),
        Line2D([], [], color=FLECHA, lw=1.2, ls=(0, (3, 2)),
               label="Modelo evaluado de forma individual"),
    ], loc="upper right", bbox_to_anchor=(1.0, 1.0), frameon=False,
        fontsize=8, handlelength=2.6)
    guardar(fig, "figura_2")


# ======================================================================
# Figura 3 - Distribución de frecuencias del vocabulario (Zipf)
# ======================================================================
def figura_3():
    voc = pd.read_csv(ROOT / "data/processed/vocabulary.txt", sep="\t",
                      header=None, names=["palabra", "freq"],
                      keep_default_na=False, quoting=3)
    voc = voc.sort_values("freq", ascending=False).reset_index(drop=True)
    rango = np.arange(1, len(voc) + 1)
    f = voc["freq"].to_numpy()

    # Ajuste de una ley de potencias f = C·r^(-s) por mínimos cuadrados en log
    pend, inter = np.polyfit(np.log10(rango), np.log10(f), 1)
    s = -pend
    r2 = np.corrcoef(np.log10(rango), np.log10(f))[0, 1] ** 2

    fig, ax = plt.subplots(figsize=(ANCHO, 3.9))
    ax.loglog(rango, f, color=AZUL, lw=2, label="Frecuencia observada")
    ax.loglog(rango, 10 ** inter * rango ** pend, color=GRIS_MED, lw=1.3,
              ls=(0, (5, 3)),
              label="Ajuste de Zipf: $f \\propto r^{-"
                    + f"{s:.2f}".replace(".", "{,}") + "}$ "
                    + f"($R^2$ = {coma(r2, 3)})")
    ax.grid(True, which="major", axis="both")
    ax.set_xlabel("Rango de la palabra (escala logarítmica)")
    ax.set_ylabel("Frecuencia absoluta (escala logarítmica)")
    ax.set_xlim(0.8, 13000)

    for i, ty in [(0, 60000), (1, 25000), (2, 10000)]:
        ax.annotate(f"«{voc.palabra[i]}» ({miles(f[i])})", (rango[i], f[i]),
                    xytext=(1.5, ty), textcoords="data", fontsize=8.5,
                    va="center", color=TEXTO,
                    arrowprops=dict(arrowstyle="-", color=GRIS_MED, lw=0.7,
                                    shrinkA=1, shrinkB=3))
        ax.plot(rango[i], f[i], "o", ms=4, color=AZUL)
    i = len(voc) - 1
    ax.plot(rango[i], f[i], "o", ms=4, color=AZUL)
    ax.annotate(f"«{voc.palabra[i]}» ({miles(f[i])}), rango {miles(rango[i])}",
                (rango[i], f[i]), xytext=(4000, 160), textcoords="data",
                ha="right", va="center", fontsize=8.5,
                arrowprops=dict(arrowstyle="-", color=GRIS_MED, lw=0.7,
                                shrinkA=1, shrinkB=3))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: miles(v)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: miles(v)))
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    guardar(fig, "figura_3")
    return s, r2


# ======================================================================
# Carga parcial del grafo (solo aristas que tocan un conjunto de palabras)
# ======================================================================
def aristas_de(palabras):
    palabras = set(palabras)
    partes = []
    for ch in pd.read_csv(ROOT / "graph/cooccurrence_edges.csv",
                          chunksize=2_000_000, keep_default_na=False,
                          dtype={"word1": str, "word2": str,
                                 "weight": np.int64}):
        m = ch.word1.isin(palabras) | ch.word2.isin(palabras)
        partes.append(ch[m])
    return pd.concat(partes, ignore_index=True)


def vecinos(edges, w, excluir=STOPWORDS):
    e = edges[(edges.word1 == w) | (edges.word2 == w)].copy()
    e["vec"] = np.where(e.word1 == w, e.word2, e.word1)
    e = e[~e.vec.isin(excluir)]
    return e.sort_values("weight", ascending=False)[["vec", "weight"]]


# ======================================================================
# Figura 4 - Subgrafo ilustrativo de co-ocurrencia ("king")
# ======================================================================
def figura_4(edges, central="king", k=14):
    v = vecinos(edges, central).head(k).reset_index(drop=True)
    grado = int(((edges.word1 == central) | (edges.word2 == central)).sum())

    ang = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi, k, endpoint=False)
    pos = {central: (0.0, 0.0)}
    for (_, r), a in zip(v.iterrows(), ang):
        pos[r.vec] = (1.25 * np.cos(a), np.sin(a))

    wmax, wmin = v.weight.max(), v.weight.min()
    fig, ax = plt.subplots(figsize=(ANCHO, 4.9))
    ax.set_aspect("equal")
    ax.axis("off")

    for _, r in v.iterrows():
        x, y = pos[r.vec]
        lw = 1.0 + 7.0 * (r.weight - wmin) / (wmax - wmin)
        ax.plot([0, x], [0, y], color=AZUL_MEDIO, lw=lw, alpha=0.8,
                solid_capstyle="butt", zorder=1)
        ax.text(0.5 * x, 0.5 * y, miles(r.weight), fontsize=8,
                ha="center", va="center", color=TEXTO, zorder=4,
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none"))
    ax.text(0, 0, central, color="white", fontsize=12, fontweight="bold",
            ha="center", va="center", zorder=5,
            bbox=dict(boxstyle="round,pad=0.5", fc=AZUL, ec="white", lw=2))
    for _, r in v.iterrows():
        x, y = pos[r.vec]
        ax.text(x, y, r.vec, fontsize=10, ha="center", va="center", zorder=5,
                color=TEXTO, bbox=dict(boxstyle="round,pad=0.35",
                                       fc=AZUL_CLARO, ec=AZUL, lw=1.1))
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.18, 1.15)
    ax.legend(handles=[
        Line2D([], [], color=AZUL_MEDIO, lw=1.2, label=f"{miles(wmin)}"),
        Line2D([], [], color=AZUL_MEDIO, lw=8, label=f"{miles(wmax)}"),
    ], title="Peso de la arista (co-ocurrencias con «king»)",
        title_fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, 0.0),
        ncol=2, frameon=False, fontsize=8.5, handlelength=3)
    guardar(fig, "figura_4")
    return grado, list(zip(v.vec, v.weight))


# ======================================================================
# Figura 5 - Ejemplo de recorrido aleatorio sobre el grafo
# ======================================================================
def elegir_recorrido(n=6):
    """Primer recorrido real cuyos n primeros nodos son palabras de contenido
    distintas entre sí."""
    with open(ROOT / "graph/random_walks.txt", encoding="utf-8") as fh:
        for num, linea in enumerate(fh, start=1):
            t = linea.split()
            ini = t[:n]
            if (len(set(ini)) == n and not any(w in STOPWORDS for w in ini)
                    and all(len(w) > 3 for w in ini)):
                return num, t
    raise RuntimeError("No se encontró un recorrido adecuado")


def figura_5(n=6):
    num, walk = elegir_recorrido(n)
    camino = walk[:n]
    edges = aristas_de(camino)

    # Para cada nodo del recorrido, dos vecinos de contexto reales (no usados)
    contexto = {}
    usados = set(camino)
    for w in camino:
        vv = vecinos(edges, w)
        vv = vv[~vv.vec.isin(usados)].head(2)
        contexto[w] = list(vv.vec)
        usados.update(vv.vec)

    # Disposición en zigzag
    xs = np.linspace(0, 10, n)
    ys = np.array([0, 1.2, 0, 1.2, 0, 1.2][:n])
    pos = {w: (x, y) for w, x, y in zip(camino, xs, ys)}
    for i, w in enumerate(camino):
        x, y = pos[w]
        sgn = -1 if y == 0 else 1
        for j, c in enumerate(contexto[w]):
            pos[c] = (x + (-0.75 if j == 0 else 0.75), y + sgn * 1.15)

    nodos = list(pos)
    sub = edges[edges.word1.isin(nodos) & edges.word2.isin(nodos)]
    peso = {frozenset((a, b)): w for a, b, w in
            zip(sub.word1, sub.word2, sub.weight)}
    grado = {w: int(((edges.word1 == w) | (edges.word2 == w)).sum())
             for w in camino}
    camino_set = {frozenset((camino[i], camino[i + 1])) for i in range(n - 1)}

    fig = plt.figure(figsize=(ANCHO, 4.3))
    ax = fig.add_axes([0, 0.2, 1, 0.8])
    ax.axis("off")
    # Solo aristas reales entre cada nodo del recorrido y sus vecinos de
    # contexto (el grafo completo tiene ~1 482 vecinos por nodo)
    for w in camino:
        for c in contexto[w]:
            (x0, y0), (x1, y1) = pos[w], pos[c]
            ax.plot([x0, x1], [y0, y1], color=GRIS_MED, lw=0.8, zorder=0)

    for i in range(n - 1):
        a, b = camino[i], camino[i + 1]
        flecha(ax, pos[a], pos[b], color=AZUL_MEDIO, lw=2.2, shrinkA=10,
               shrinkB=12, ms=14, z=6)
        mx = (pos[a][0] + pos[b][0]) / 2
        my = (pos[a][1] + pos[b][1]) / 2
        sube = pos[b][1] > pos[a][1]
        sx = -1 if sube else 1       # lado "superior" perpendicular al tramo
        ax.text(mx, my, str(i + 1), fontsize=8.5,
                fontweight="bold", color="white", ha="center", va="center",
                zorder=7, bbox=dict(boxstyle="circle,pad=0.22", fc=AZUL,
                                    ec="white", lw=1.5))
        ax.text(mx - sx * 0.5, my - 0.22,
                f"w = {peso[frozenset((a, b))]}", fontsize=7.5,
                ha="center", va="center", color=AZUL, style="italic",
                zorder=5)
    for w, (x, y) in pos.items():
        en = w in camino
        ax.text(x, y, w, ha="center", va="center", zorder=4,
                fontsize=9 if en else 8,
                color="white" if en else "#404040",
                fontweight="bold" if en else "normal",
                bbox=dict(boxstyle="round,pad=0.35",
                          fc=AZUL if en else GRIS_FONDO,
                          ec=AZUL if en else "#9E9E9E", lw=1))
    for w in camino:
        x, y = pos[w]
        dy = -0.36 if y == 0 else 0.36
        ax.text(x, y + dy, f"deg = {miles(grado[w])}", fontsize=7.2,
                ha="center", va="center", color="#404040", zorder=5,
                bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none"))
    ax.set_xlim(-1.3, 11.3)
    ax.set_ylim(-1.55, 2.75)

    # "Oración" resultante
    ax2 = fig.add_axes([0, 0, 1, 0.2])
    ax2.axis("off")
    ax2.set_xlim(0, 100)
    ax2.set_ylim(0, 20)
    ax2.text(50, 16.5, f"Secuencia resultante (recorrido n.º {miles(num)} de "
                       f"random_walks.txt), tal como la recibe Skip-gram:",
             ha="center", va="center", fontsize=8.8, style="italic")
    frase = camino + walk[n:n + 2]
    cola = f"… ({len(walk)} palabras)"
    anchos = [len(w) * 0.95 + 1.6 for w in frase]
    sep = 2.2
    total = sum(anchos) + sep * len(frase) + len(cola) * 0.95
    x = 50 - total / 2
    for i, (w, a) in enumerate(zip(frase, anchos)):
        en = i < n
        ax2.text(x + a / 2, 5.5, w, ha="center", va="center",
                 fontsize=8.5, color="white" if en else TEXTO,
                 bbox=dict(boxstyle="round,pad=0.3",
                           fc=AZUL if en else GRIS_FONDO,
                           ec=AZUL if en else "#9E9E9E"))
        x += a + sep
    ax2.text(x, 5.5, cola, ha="left", va="center", fontsize=8.5)
    guardar(fig, "figura_5")
    return num, camino, {k: v for k, v in peso.items() if k in camino_set}


# ======================================================================
# Figura 6 - Estrategias de integración de representaciones
# ======================================================================
def vector(ax, x, y, n, color, w=1.0, h=7.0, etiqueta=None, fs=8.5):
    """Dibuja un vector como una columna de n celdas."""
    hc = h / n
    for i in range(n):
        ax.add_patch(plt.Rectangle((x - w / 2, y - h / 2 + i * hc), w, hc,
                                   fc=color, ec="white", lw=0.6, zorder=3))
    if etiqueta:
        ax.text(x, y - h / 2 - 1.3, etiqueta, ha="center", va="top",
                fontsize=fs, linespacing=1.2)


def figura_6():
    fig, ax = plt.subplots(figsize=(ANCHO, 4.2))
    ax.set_xlim(0, 120)
    ax.set_ylim(0, 74)
    ax.axis("off")

    # Entradas
    vector(ax, 5, 50, 10, AZUL, etiqueta="Word2Vec\n$w_x$ (100 d)")
    vector(ax, 5, 24, 10, GRIS_MED, etiqueta="DeepWalk\n$d_x$ (100 d)")

    # Preparación
    ax.add_patch(FancyBboxPatch((12, 6), 48, 62,
                                boxstyle="round,pad=0,rounding_size=1.5",
                                fc="#FAFAFA", ec=GRIS_MED, lw=1,
                                ls=(0, (4, 2)), zorder=0))
    ax.text(36, 64, "Preparación de los espacios", ha="center",
            fontsize=9, fontweight="bold", color=GRIS_OSC)
    caja(ax, 23, 37, 17, 34, "Normali-\nzación L2\n\n$\\|v\\| = 1$", "claro",
         fs=8.8)
    caja(ax, 45, 24, 17, 15, "Rotación de\nProcrustes\n$d_x \\rightarrow d_x R$",
         "oscuro", fs=8.5)
    flecha(ax, (7, 50), (14.5, 50))
    flecha(ax, (7, 24), (14.5, 24))
    flecha(ax, (31.5, 50), (55.5, 50))
    flecha(ax, (31.5, 24), (36.5, 24))
    flecha(ax, (53.5, 24), (55.5, 24))
    ax.text(43, 51.2, "$w_x$ normalizado", fontsize=8.5, ha="center",
            va="bottom", color=AZUL)
    vector(ax, 57, 50, 10, AZUL, w=1.0, h=7)
    vector(ax, 57, 24, 10, AZUL_MEDIO, w=1.0, h=7)

    # Unión y ramas de fusión
    jx, jy = 66, 37
    ax.plot([58, 62, jx], [50, 50, jy], color=FLECHA, lw=1.2, zorder=1)
    ax.plot([58, 62, jx], [24, 24, jy], color=FLECHA, lw=1.2, zorder=1)
    ax.plot(jx, jy, "o", ms=4.5, color=FLECHA, zorder=2)
    filas = [
        (61, "F1 · Concatenación\n$[\\,w_x\\,;\\,d_xR\\,]$", "200 d"),
        (37, "F2 · Suma ponderada\n$\\alpha\\, w_x + (1-\\alpha)\\, d_xR$\n"
             "$\\alpha = 0{,}5$ y renormalización", "100 d"),
        (13, "F3 · Concatenación + PCA\n100 componentes\n"
             "(94,5 % de la varianza)", "100 d"),
    ]
    for y, txt, dim in filas:
        flecha(ax, (jx, jy), (70, y))
        caja(ax, 86, y, 32, 16, txt, "oscuro", fs=8)
        flecha(ax, (102, y), (106, y))
        ax.text(112, y, dim, va="center", ha="left", fontsize=9.5,
                fontweight="bold")
    vector(ax, 108.5, 64.6, 10, AZUL, w=1.8, h=7)
    vector(ax, 108.5, 57.4, 10, AZUL_MEDIO, w=1.8, h=7)
    vector(ax, 108.5, 37, 10, "#4F6F95", w=1.8, h=8)
    vector(ax, 108.5, 13, 10, "#6C8EB5", w=1.8, h=8)

    ax.legend(handles=[
        Patch(fc=AZUL, label="Componente semántica (Word2Vec)"),
        Patch(fc=GRIS_MED, label="Componente estructural (DeepWalk)"),
        Patch(fc=AZUL_MEDIO, label="DeepWalk alineado ($d_xR$)"),
    ], loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=3, frameon=False,
        fontsize=8, handlelength=1.2, columnspacing=1.2)
    guardar(fig, "figura_6")


# ======================================================================
# Figura 7 - Rendimiento de los modelos en las tres tareas
# ======================================================================
def figura_7():
    sim = pd.read_csv(ROOT / "results/simlex_results.csv").set_index("modelo")
    cat = pd.read_csv(ROOT / "results/categorization_results.csv") \
        .set_index("modelo")
    ana = pd.read_csv(ROOT / "results/analogy_results.csv").set_index("modelo")
    paneles = [
        ("SimLex-999", sim["spearman"], "Correlación de Spearman (ρ)", False,
         (0, 0.30)),
        ("SC53", cat["accuracy"] * 100, "Exactitud (%)", True, (0, 85)),
        ("Google Analogy", ana["accuracy"] * 100, "Exactitud (%)", True,
         (0, 63)),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(ANCHO, 3.5))
    x = np.arange(len(MODELOS))
    for ax, (tit, serie, ylab, pct, ylim) in zip(axes, paneles):
        vals = serie.reindex(MODELOS).to_numpy()
        mejor = int(np.argmax(vals))
        ax.bar(x, vals, width=0.72, color=[COLOR_MODELO[m] for m in MODELOS],
               edgecolor="white", linewidth=0.8, zorder=2)
        ax.axhline(vals[0], color=GRIS_OSC, lw=0.8, ls=(0, (3, 2)), zorder=1)
        for i, v in enumerate(vals):
            txt = coma(v, 1) if pct else coma(v, 3)
            ax.text(i, v + ylim[1] * 0.015, txt, ha="center", va="bottom",
                    fontsize=6.8, zorder=4,
                    fontweight="bold" if i == mejor else "normal",
                    bbox=dict(boxstyle="square,pad=0.05", fc="white",
                              ec="none"))
        ax.set_title(tit, fontweight="bold")
        ax.set_ylabel(ylab)
        ax.set_ylim(*ylim)
        ax.set_xticks(x)
        ax.set_xticklabels([CORTA[m] for m in MODELOS], rotation=55,
                           ha="right", rotation_mode="anchor", fontsize=8.5)
        ax.yaxis.grid(True, zorder=0)
        ax.set_axisbelow(True)
        ax.yaxis.set_major_formatter(
            FuncFormatter(lambda v, _, p=pct: coma(v, 0 if p else 2)))
    fig.legend(handles=[
        Patch(fc=GRIS_OSC, label="Word2Vec"),
        Patch(fc=GRIS_MED, label="GloVe"),
        Patch(fc=GRIS_CLARO, label="DeepWalk"),
        Patch(fc=AZUL, label="Híbridos (F1, F2, F3)"),
        Line2D([], [], color=GRIS_OSC, lw=0.8, ls=(0, (3, 2)),
               label="Nivel de Word2Vec"),
    ], loc="lower center", ncol=5, frameon=False, fontsize=8,
        bbox_to_anchor=(0.5, -0.09), handlelength=1.4, columnspacing=1.0)
    fig.tight_layout(w_pad=1.2)
    guardar(fig, "figura_7")


# ======================================================================
# Pruebas estadísticas (Figuras 8 y 9)
# ======================================================================
def cargar_pruebas():
    st = pd.read_csv(ROOT / "results/statistical_tests.csv")
    st["sig"] = st["significativo_0.05"].astype(str).str.lower() == "true"
    st["comp"] = st.modelo_referencia + " vs. " + st.modelo_comparado.map(CORTA)
    return st


ORDEN_COMP = ["Word2Vec vs. GloVe", "Word2Vec vs. DeepWalk",
              "Word2Vec vs. F1", "Word2Vec vs. F2", "Word2Vec vs. F3",
              "GloVe vs. F1", "GloVe vs. F2", "GloVe vs. F3"]


def fmt_p(p):
    return "< 0,001" if p < 0.001 else coma(p, 3)


def figura_8(st):
    d = st[st.tarea == "SimLex-999"].set_index("comp").loc[ORDEN_COMP]
    fig, ax = plt.subplots(figsize=(ANCHO, 3.9))
    fig.subplots_adjust(left=0.25, right=0.58)
    tr = ax.get_yaxis_transform()        # x en fracción del eje, y en datos
    COLS = (1.17, 1.62, 2.07)
    ypos = np.array([0, 1, 2, 3, 4, 5.6, 6.6, 7.6])
    for y, (comp, r) in zip(ypos, d.iterrows()):
        col = AZUL if r.sig else GRIS_MED
        ax.plot([r.ic95_inferior, r.ic95_superior], [y, y], color=col, lw=2,
                solid_capstyle="butt", zorder=2)
        for xe in (r.ic95_inferior, r.ic95_superior):
            ax.plot([xe, xe], [y - 0.14, y + 0.14], color=col, lw=1.4,
                    zorder=2)
        ax.plot(r.diferencia, y, "o" if r.sig else "o", ms=7,
                mfc=col if r.sig else "white", mec=col, mew=1.8, zorder=3)
        peso = "bold" if r.sig else "normal"
        dif = ("+" if r.diferencia > 0 else "") + coma(r.diferencia, 3)
        for xc, t in [(COLS[0], dif),
                      (COLS[1], f"[{coma(r.ic95_inferior, 3)}; "
                                f"{coma(r.ic95_superior, 3)}]"),
                      (COLS[2], fmt_p(r.p_value_holm))]:
            ax.text(xc, y, t, va="center", ha="center", fontsize=8.3,
                    fontweight=peso, clip_on=False, transform=tr)
    for xc, t in zip(COLS, ["Δρ", "IC 95 % bootstrap", "p Holm"]):
        ax.text(xc, -1.0, t, fontsize=8.5, va="center", ha="center",
                fontweight="bold", clip_on=False, transform=tr)
    ax.axvline(0, color=GRIS_OSC, lw=0.9, zorder=1)
    ax.axhline(4.8, color=GRIS_CLARO, lw=0.8)
    ax.set_yticks(ypos)
    ax.set_yticklabels(ORDEN_COMP)
    ax.set_ylim(8.2, -1.5)
    ax.set_xlim(-0.26, 0.19)
    ax.set_xlabel("Δρ (modelo comparado − referencia)")
    ax.xaxis.grid(True, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xticks([-0.2, -0.1, 0, 0.1])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: coma(v, 1)))
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(handles=[
        Line2D([], [], color=AZUL, marker="o", mfc=AZUL, ms=6, lw=2,
               label="Significativa (p Holm < 0,05)"),
        Line2D([], [], color=GRIS_MED, marker="o", mfc="white", ms=6, lw=2,
               label="No significativa"),
    ], loc="upper center", bbox_to_anchor=(1.0, -0.17), ncol=2,
        frameon=False, fontsize=8.5)
    guardar(fig, "figura_8")


def figura_9(st):
    tareas = ["SimLex-999", "SC53", "Google Analogy Test"]
    cols = ["SimLex-999\n(Δρ)", "SC53\n(Δ exactitud)",
            "Google Analogy\n(Δ exactitud)"]
    VERDE, ROJO, GRIS = "#A9D18E", "#F4B183", "#EDEDED"
    fig, ax = plt.subplots(figsize=(ANCHO, 4.6))
    for j, t in enumerate(tareas):
        d = st[st.tarea == t].set_index("comp")
        for i, comp in enumerate(ORDEN_COMP):
            r = d.loc[comp]
            if r.sig and r.diferencia > 0:
                fc, sim = VERDE, "▲ "
            elif r.sig:
                fc, sim = ROJO, "▼ "
            else:
                fc, sim = GRIS, ""
            ax.add_patch(plt.Rectangle((j, i), 1, 1, fc=fc, ec="white",
                                       lw=2.5))
            if t == "SimLex-999":
                val = f"{'+' if r.diferencia > 0 else '−'}" \
                      f"{coma(abs(r.diferencia), 3)}"
            else:
                val = f"{'+' if r.diferencia > 0 else '−'}" \
                      f"{coma(abs(r.diferencia) * 100, 1)} pp"
            ax.text(j + 0.5, i + 0.4, sim + val, ha="center", va="center",
                    fontsize=9.3, fontweight="bold" if r.sig else "normal")
            ax.text(j + 0.5, i + 0.72, f"p Holm {fmt_p(r.p_value_holm)}",
                    ha="center", va="center", fontsize=7.6, color="#404040")
    ax.set_xlim(0, 3)
    ax.set_ylim(len(ORDEN_COMP), 0)
    ax.set_xticks(np.arange(3) + 0.5)
    ax.set_xticklabels(cols, fontweight="bold")
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(len(ORDEN_COMP)) + 0.5)
    ax.set_yticklabels(ORDEN_COMP)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.axhline(5, color=GRIS_OSC, lw=1.2)
    ax.legend(handles=[
        Patch(fc=VERDE, label="▲ Comparado significativamente mejor"),
        Patch(fc=ROJO, label="▼ Comparado significativamente peor"),
        Patch(fc=GRIS, label="Sin diferencia significativa"),
    ], loc="upper center", bbox_to_anchor=(0.42, -0.02), ncol=3,
        frameon=False, fontsize=8, handlelength=1.2, columnspacing=1.0)
    guardar(fig, "figura_9")


# ======================================================================
if __name__ == "__main__":
    print("Figura 2");  figura_2()
    print("Figura 3");  s, r2 = figura_3()
    print(f"     exponente de Zipf s = {s:.3f}, R2 = {r2:.4f}")
    print("Figura 4 (leyendo aristas de 'king')")
    g, vec = figura_4(aristas_de(["king"]))
    print(f"     grado de king = {g}; vecinos mostrados: {vec}")
    print("Figura 5 (leyendo aristas del recorrido)")
    num, cam, pesos = figura_5()
    print(f"     recorrido n.º {num}: {cam}")
    print(f"     pesos del camino: { {tuple(sorted(k)): v for k, v in pesos.items()} }")
    print("Figura 6");  figura_6()
    print("Figura 7");  figura_7()
    st = cargar_pruebas()
    print("Figura 8");  figura_8(st)
    print("Figura 9");  figura_9(st)
