import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import MaxNLocator
from shiny import App, reactive, render, ui

AQUI = Path(__file__).parent
A = json.loads((AQUI / "ajustes.json").read_text(encoding="utf-8"))
r = pd.read_csv(AQUI / "resultados.csv", dtype={"grupo": str, "respuesta": str, "cve_ent": str})
ESTADOS = json.loads((AQUI / "estados.json").read_text()) if A["mapa"] else []
TINTA, OLIVO, GRIS = "#1E2416", "#4E5A2E", "#9A9A90"
corta = lambda x: re.sub(r"^P?\d[\w.]*[.]? +", "", x)


def limpio(c):
    t = corta(A["titulos"].get(c, c))
    return {"nacional": "Todo el país", "cve_ent": "Estado", "ent": "Estado", "entidad": "Estado", "sexo": "Sexo"}.get(c, t if len(t) < 45 else c)


num = lambda x: f"{x:,.1f}"
app_ui = ui.page_sidebar(
    ui.sidebar(
        ui.input_select("p", "Pregunta", {p: corta(A["titulos"][p]) for p in dict.fromkeys(r["pregunta"])}),
        ui.input_select("c", "Ver por", {c: limpio(c) for c in dict.fromkeys(r["corte"])}),
        ui.input_select("x", "Respuesta", []),
        ui.download_button("baja", "Bajar los datos"),
        width=320, open={"desktop": "open", "mobile": "always-above"}),
    ui.tags.style(f"body{{color:{TINTA};font-family:system-ui,sans-serif}} h2{{font-size:1.35rem;margin:0}} .btn{{border-color:{OLIVO};color:{TINTA}}}"),
    ui.h2(ui.output_text("t")), ui.output_text("n"), ui.output_ui("cuerpo"),
    ui.p(f"Fuente: {A['fuente']}. Las líneas son intervalos de confianza al 90 %. Las estimaciones de precisión baja se ven en gris.", style="color:#5B604F;font-size:.9rem"),
    title=A["titulo"], fillable=False)


def server(input, output, session):
    @reactive.calc
    def de():
        return r[(r["pregunta"] == input.p()) & (r["corte"] == input.c())]

    @reactive.effect
    def _():
        ui.update_select("x", choices=list(dict.fromkeys(r.loc[r["pregunta"] == input.p(), "respuesta"])))

    @reactive.calc
    def sel():
        return de()[de()["respuesta"] == input.x()]

    @render.text
    def t():
        return corta(A["titulos"][input.p()])

    @render.text
    def n():
        d = r[(r["pregunta"] == input.p()) & (r["corte"] == "nacional") & (r["respuesta"] == input.x())]
        if d.empty:
            return ""
        d = d.iloc[0]
        return f"Todo el país: {num(d.estimacion)}" if input.x() == "Valor" else f"{input.x()}: {num(d.estimacion)} % en todo el país, entre {num(d.li)} y {num(d.ls)}"

    @render.ui
    def cuerpo():
        k = de()["respuesta"].nunique() if input.c() == "nacional" else de()["grupo"].nunique()
        barras = ui.output_plot("barras", height=f"{max(220, 26 * k + 50)}px")
        return ui.layout_columns(barras, ui.output_plot("mapa", height="480px"), col_widths={"sm": 12, "lg": (5, 7)}) if A["mapa"] and de()["cve_ent"].notna().any() else barras

    @render.plot(alt="Estimaciones con su intervalo de confianza")
    def barras():
        d = de().assign(grupo=de()["respuesta"])[::-1] if input.c() == "nacional" else sel().sort_values("estimacion")
        fig, ax = plt.subplots(dpi=80, layout="tight")
        if d.empty:
            return fig
        y, c = np.arange(len(d)), np.where(d["precision"] == "baja", GRIS, OLIVO)
        ax.hlines(y, d["li"], d["ls"], color=c, alpha=.35, lw=5)
        ax.scatter(d["estimacion"], y, color=c, s=34, zorder=3)
        ancho = d["ls"].max() - d["li"].min()
        for i, a, z in zip(y, d["ls"], d["estimacion"]):
            ax.text(a + ancho * .03, i, num(z), va="center", size=10.5, color=TINTA)
        ax.set_xlim(d["li"].min() - ancho * .04, d["ls"].max() + ancho * .22)
        ax.set_yticks(y, d["grupo"], size=11)
        ax.set_ylim(-.7, len(d) - .3)
        ax.tick_params(length=0, colors=TINTA, labelsize=11)
        ax.grid(axis="x", color="#E6E6E0")
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        if input.x() != "Valor":
            ax.set_xlabel("%", size=11)
        return fig

    @render.plot(alt="Mapa por estado")
    def mapa():
        v = dict(zip(sel()["cve_ent"], sel()["estimacion"]))
        fig, ax = plt.subplots(dpi=80, layout="tight")
        if not v:
            return fig
        m, nor = LinearSegmentedColormap.from_list("o", ["#E9ECD8", "#38431C"]), Normalize(min(v.values()), max(v.values()))
        pol = [(p, m(nor(v[k])) if k in v else "#DDDDDD") for k, ps in ESTADOS for p in ps]
        ax.add_collection(PolyCollection([p for p, _ in pol], facecolors=[c for _, c in pol], edgecolors="white", linewidths=.6))
        ax.autoscale_view()
        ax.set_aspect("equal")
        ax.set_axis_off()
        cb = fig.colorbar(ScalarMappable(nor, m), cax=ax.inset_axes([.3, 1.02, .4, .018]), orientation="horizontal")
        cb.outline.set_visible(False)
        cb.ax.tick_params(length=0, labelsize=10)
        return fig

    @render.download(filename=lambda: f"{input.p()}_{input.c()}.csv")
    def baja():
        yield de().to_csv(index=False).encode("utf-8-sig")


app = App(app_ui, server)
