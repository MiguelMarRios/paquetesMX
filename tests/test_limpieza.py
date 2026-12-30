"""Lo que antes salía mal sin avisar: factores, UPM, vacíos, decimales y errores en cero."""
import numpy as np
import pandas as pd
import pytest

import encuestasMX as en
import hwiseMX as hw


@pytest.fixture
def x():
    r = np.random.default_rng(1)
    n = 400
    return pd.DataFrame({"upm": np.repeat(range(1, 41), 10), "est_dis": np.repeat(range(1, 5), 100), "factor": r.uniform(50, 2000, n).round(2),
                         "ing_cor": r.lognormal(10, 1, n), "g": ["a", "b"] * 200, "si": r.binomial(1, .3, n)})


def m(d, ed=2024):
    return en.marcar_encuesta(d, "enigh", ed, "concentrado")


def test_factor_en_texto_o_categoria(x):
    v = np.average(x["ing_cor"], weights=x["factor"])
    for f in (x["factor"].astype(str), x["factor"].astype("category"), x["factor"].astype(str).astype("category")):
        assert en.estimar(en.disenar(m(x.assign(factor=f)), mensajes=False), "ing_cor", mensajes=False)["estimacion"][0] == pytest.approx(v)
    for f in (x["factor"].map("{:,.2f}".format), x["factor"].astype(str).str.replace(".", ",")):
        with pytest.raises(ValueError, match="no se pueden leer como número"):
            en.disenar(m(x.assign(factor=f)))


def test_upm_y_estrato_vacios(x):
    for c in ("upm", "est_dis"):
        y = x.astype({c: object})
        y.loc[:4, c] = None
        with pytest.raises(ValueError, match="vacía en 5 registros"):
            en.disenar(m(y))


def test_vacios_se_avisan(x, capsys):
    y = x.copy()
    y.loc[:99, "ing_cor"] = np.nan
    d = en.disenar(m(y), mensajes=False)
    en.estimar(d, "ing_cor", tipo="total")
    s = capsys.readouterr().out
    assert "100 casos" in s and "por debajo del real" in s
    y = x.astype({"g": object})
    y.loc[:9, "g"] = None
    en.estimar(en.disenar(m(y), mensajes=False), "si", por="g")
    assert "10 casos" in capsys.readouterr().out


def test_error_cero_no_es_precision(x):
    y = x.assign(g=np.where(x["upm"] == 1, "una", np.where(x["upm"].between(2, 12), "iguales", "resto")))
    y.loc[y["g"] == "iguales", "si"] = 1
    r = en.estimar(en.disenar(m(y), mensajes=False), "si", por="g", mensajes=False).set_index("g")
    assert r.loc[["una", "iguales"], "error_estandar"].isna().all()
    assert list(r.loc[["una", "iguales"], "precision"]) == ["sin dato"] * 2
    assert r.loc["resto", "error_estandar"] > 0
    assert r["li"].min() >= 0 and r["ls"].max() <= 100


def test_apilar_mezcla_tipos_y_total(x, capsys):
    a = m(x.assign(sexo_jefe=1), 2022)
    b = m(x.assign(sexo_jefe="1"))
    z = en.apilar_ediciones(a, b, mensajes=False)
    assert z["sexo_jefe"].nunique() == 1
    en.estimar(en.disenar(z, mensajes=False), "ing_cor", tipo="total")
    assert "el total las suma" in capsys.readouterr().out
    z.loc[(z["_edicion"] == "2022") & (z["g"] == "b"), "g"] = None
    r = en.comparar_ediciones(z, "ing_cor", por="g", mensajes=False)
    assert r["significativa"].isna().sum() == 1


def test_margenes_y_pesos(x):
    p = pd.DataFrame({"sexo": ["Mujer", "Hombre"] * 5, "w": pd.Series(["100", "900"] * 5).astype("category")})
    mg = pd.DataFrame({"variable": "sexo", "categoria": ["Mujer", "Hombre"], "pct": [.5, .5]})
    with pytest.raises(ValueError, match="sumar 100"):
        en.calibrar(p, mg)
    assert en.calibrar(p, mg.assign(pct=50), peso="w", mensajes=False)["peso"].sum() == pytest.approx(10)
    with pytest.raises(ValueError):
        en.tamano_efectivo([1, np.nan])


def test_areas_repetidas():
    r = np.random.default_rng(2)
    d = pd.DataFrame({"area": [f"A{i}" for i in range(20)], "estimacion": r.normal(50, 5, 20), "error_estandar": 2., "x": r.normal(size=20)})
    with pytest.raises(ValueError, match="repetidas"):
        en.estimar_areas(pd.concat([d, d.iloc[[1]]]), "x")


def test_hwise(x, capsys):
    h = pd.DataFrame({"cve_ent": np.repeat(["09", "15"], 200), "est": np.repeat(range(4), 100), "upm": list(np.repeat(range(10), 10)) * 4, "w": x["factor"], "ins": x["si"].astype(float)})
    r = hw.estimar_agua(h, "ins", estrato="est", ponderador="w", mensajes=False)
    assert list(r["upms"]) == [20, 20]
    h.loc[:9, "ins"] = np.nan
    hw.estimar_agua(h, "ins", estrato="est", ponderador="w")
    assert "10 hogares" in capsys.readouterr().out
    h.loc[h["cve_ent"] == "09", "ins"] = 1
    r = hw.estimar_agua(h, "ins", estrato="est", ponderador="w", mensajes=False)
    assert np.isnan(r["ee"][0]) and r["precision"][0] == "baja"
    h["est"] = h["est"].astype(object)
    h.loc[0, "est"] = None
    with pytest.raises(ValueError, match="estrato"):
        hw.estimar_agua(h, "ins", estrato="est", ponderador="w")
