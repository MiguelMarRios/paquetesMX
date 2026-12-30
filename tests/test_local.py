"""Estimaciones por AGEB y manzana, con una ciudad inventada."""
import numpy as np
import pandas as pd
import pytest

import contextoMX as cx
import encuestasMX as em
from territorioMX import ErrorMx


@pytest.fixture
def ciudad(tmp_path):
    a = np.random.default_rng(3)
    n = 200
    k = np.array([f"09{2 + i // 20:03d}0001{i + 1:04d}" for i in range(n)])
    x = a.uniform(20, 95, n)
    b = np.clip(x * .5 + a.normal(15, 12, n), 2, 98)
    A = pd.DataFrame({"cvegeo": k, "cve_ent": "09", "cvegeo_mun": [q[:5] for q in k], "poblacion": 1200.0, "viviendas": 400.0, "pct_viv_internet": x, "pct_viv_auto": b})
    M = A.loc[A.index.repeat(5)].reset_index(drop=True)
    M.insert(3, "cvegeo_ageb", M["cvegeo"])
    M["cvegeo"] += np.tile([f"{i:03d}" for i in range(1, 6)], n)
    M["viviendas"] = 80.0
    for c in ("pct_viv_internet", "pct_viv_auto"):
        M[c] = np.clip(M[c] + np.tile([-8, -4, 0, 4, 8], n), 0, 100)
    A.to_pickle(tmp_path / "censo_local_09_ageb_v2.pkl")
    M.to_pickle(tmp_path / "censo_local_09_manzana_v2.pkl")
    v = .3 * x + .4 * b + 5 + a.normal(0, 4, n)
    i = np.repeat(np.sort(a.choice(n, 90, replace=False)), 25)
    it, au = a.random(len(i)) < x[i] / 100, a.random(len(i)) < b[i] / 100
    p = np.clip((v[i] + 30 * (it - x[i] / 100) + 40 * (au - b[i] / 100)) / 100, 0, 1)
    H = pd.DataFrame({"upm": k[i], "est": 1, "w": a.uniform(1, 3, len(i)), "internet": np.where(it, "Sí", "No"), "auto": au.astype(int), "y": (a.random(len(i)) < p).astype(int)})
    cx.opciones["carpeta"] = str(tmp_path)
    yield cx.censo_local("CDMX", mensajes=False), cx.censo_local("CDMX", nivel="manzana", mensajes=False), em.disenar(H, upm="upm", estrato="est", factor="w", mensajes=False), v
    cx.opciones["carpeta"] = None


PU = {"pct_viv_internet": lambda d: d["internet"] == "Sí", "pct_viv_auto": "auto == 1"}


def test_ageb(ciudad):
    A, M, d, v = ciudad
    e = em.estimar_local(d, "y", A, ageb="upm", mensajes=False)
    s = (e["origen"] == "modelo").to_numpy()
    r = np.corrcoef(e["estimacion"][s], v[s])[0, 1]
    assert (~s).sum() == 90 and r > .8 and abs(e.attrs["acierto"] - r) < .15
    assert ((v >= e["li"]) & (v <= e["ls"])).mean() > .82
    q = em.estimar_local(d, "y", A, ageb="upm", ajustar_a=pd.DataFrame({"cve_ent": [9], "estimacion": [50.0]}), mensajes=False)
    assert np.average(q["estimacion"], weights=q["viviendas"]) == pytest.approx(50, abs=.5)


def test_puente_y_manzana(ciudad):
    A, M, d, v = ciudad
    with pytest.raises(ErrorMx, match="puente"):
        em.estimar_local(d, "y", A, mensajes=False)
    e = em.estimar_local(d, "y", A, puente=PU, mensajes=False)
    assert e.attrs["modelo"]["camino"] == "puente" and np.corrcoef(e["estimacion"], v)[0, 1] > .8
    a, m = (em.estimar_local(d, "y", t, ageb="upm", puente=PU, mensajes=False) for t in (A, M))
    p = m.groupby(m["cvegeo"].str[:13])["estimacion"].mean().to_numpy()
    s = a["estimacion"].between(12, 88).to_numpy()
    np.testing.assert_allclose(p[s], a["estimacion"][s], rtol=1e-6)
    with pytest.raises(ErrorMx, match="no están en"):
        em.estimar_local(d, "y", A, puente={"otra": "auto"}, mensajes=False)


def test_lugares():
    with pytest.raises(ErrorMx, match="No reconozco"):
        cx.censo_local("Narnia")
    with pytest.raises(ErrorMx, match="No reconozco"):
        cx.censo_local("CDMX", "Xoxoxo")
