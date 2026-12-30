"""Tablas y figuras para artículos."""
import numpy as np
import pandas as pd
import pytest

import encuestasMX as em
import paperMX as pp
from territorioMX import ErrorMx

pytest.importorskip("docx")


@pytest.fixture
def datos():
    a = np.random.default_rng(1)
    d = pd.DataFrame({"x": a.normal(size=200), "g": pd.Categorical(a.choice(["Rural", "Urbano"], 200)), "e": pd.Categorical(a.choice(["Primaria", "Secundaria", "Superior"], 200)), "w": a.uniform(1, 3, 200)})
    d["y"] = 1 + 2 * d["x"] + (d["g"] == "Urbano") + a.normal(size=200)
    d.loc[:4, "x"] = np.nan
    return d


def test_descriptivos(datos):
    t = pp.tabla_descriptivos(datos, ["y", "e"], por="g", etiquetas={"y": "Ingreso"})
    assert t.cuerpo.iloc[0, 0] == "Ingreso" and t.grupo == {1} and t.sangria == {2, 3, 4}
    assert "Welch" in t.nota and "p" in t.cuerpo
    s = pp.tabla_descriptivos(datos, ["x"])
    assert s.cuerpo.iloc[0]["n"] == "195" and s.cuerpo.iloc[0]["Sin dato"] == "5"
    assert float(s.cuerpo.iloc[0]["DE"]) == round(datos["x"].std(), 2)
    with pytest.raises(ErrorMx, match="No encuentro"):
        pp.tabla_descriptivos(datos, ["zzz"])


def test_modelos(datos):
    smf = pytest.importorskip("statsmodels.formula.api")
    a, b = smf.ols("y ~ x", datos).fit(), smf.ols("y ~ x * g + e", datos).fit()
    t = pp.tabla_modelos({"A": a, "B": b}, etiquetas={"x": "Edad", "e": "Escolaridad"})
    c = t.cuerpo.set_index("Variable")
    assert c.loc["Edad", "A"].startswith(f"{a.params['x']:.2f}***")
    assert "Escolaridad (ref.: Primaria)" in c.index and "Edad × Urbano" in c.index
    assert c.loc["Observaciones", "A"] == "195"
    pp.idioma("en")
    try:
        assert "Standard errors" in pp.tabla_modelos(a).nota and pp.tabla_modelos(a).cuerpo.columns[1] == "Model 1"
    finally:
        pp.idioma("es")
    with pytest.raises(ErrorMx, match="fit"):
        pp.tabla_modelos(smf.ols("y ~ x", datos))


def test_confianza_de_estimar(datos):
    d = em.disenar(datos.assign(upm=range(200), est=1), upm="upm", estrato="est", factor="w", mensajes=False)
    assert "IC 90 %" in pp.tabla_estimaciones(em.estimar(d, "y", mensajes=False)).cuerpo
    assert "IC 95 %" in pp.tabla_estimaciones(em.estimar(d, "y", confianza=.95, mensajes=False)).cuerpo
    assert "ponderados" in pp.tabla_descriptivos(d, ["y", "e"], por="g").nota


def test_word_y_figuras(datos, tmp_path):
    from docx import Document
    from PIL import Image
    plt = pytest.importorskip("matplotlib.pyplot")
    f, ax = plt.subplots()
    ax.plot([1, 2])
    a = pp.en_word(pp.tabla_correlaciones(datos[["x", "y"]], titulo="Uno"), datos.head(3), pp.figura(f, "Dos", "Nota corta"), archivo=tmp_path / "r", mensajes=False)
    d = Document(a)
    tx = [p.text for p in d.paragraphs]
    assert len(d.tables) == 2 and len(d.inline_shapes) == 1 and "Uno" in tx and "Tabla 2" in tx and "Figura 1" in tx
    r = pp.guardar_figura(f, tmp_path / "f", ["png", "tiff", "jpg", "pdf", "svg"], ancho="columna", dpi=600, mensajes=False)
    for x in r[:3]:
        i = Image.open(x)
        assert abs(i.width - 8.5 / 2.54 * 600) < 2 and round(i.info["dpi"][0]) == 600
    with pytest.raises(ErrorMx, match="formato"):
        pp.guardar_figura(f, tmp_path / "f", "bmp")


def test_cuadricula():
    pytest.importorskip("geopandas")
    import contextoMX as cx
    f = pp.con_cuadricula(cx.mapa_rapido("pct_viv_agua_entubada", estado="CDMX"))
    tx = [t.get_text() for t in f.axes[0].get_xticklabels()]
    assert "99° O" in tx and any("km" in t.get_text() for t in f.axes[0].texts)


def test_sem(ref):
    s = em.disenar(pd.DataFrame(ref("sem")["d"]), upm="cl", estrato="st", factor="w", mensajes=False)
    m = em.ajustar_sem(s, "f =~ p1 + p2 + p3 + p4\ng =~ p5 + p6 + p7\ng ~ f", True, mensajes=False)
    t = pp.tabla_sem(m, etiquetas={"f": "Confianza", "g": "Apoyo"})
    v = list(t.cuerpo["Variable"])
    assert v[0] == "Confianza" and "Confianza → Apoyo" in v and t.cuerpo.iloc[1]["EE"] == "—" and "CFI = " in t.nota
