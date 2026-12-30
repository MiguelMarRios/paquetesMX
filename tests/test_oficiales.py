"""Cifras publicadas por el INEGI y el INSP. Descarga cientos de MB: sólo corre con PAQUETESMX_VALIDAR=true."""
import os

import pytest

import encuestasMX as em
import ensanutMX as en

pytestmark = pytest.mark.skipif(os.environ.get("PAQUETESMX_VALIDAR") != "true", reason="PAQUETESMX_VALIDAR=true para verificar cifras oficiales")
q = dict(mensajes=False)


def ind(e, a, t, i, tri=None, **k):
    return em.calcular_indicador(em.leer_encuesta(e, a, t, tri, **q, **k), i, **q)["estimacion"][0]


@pytest.mark.parametrize("a,k,dec,valor", [
    (("enigh", 2024, "concentrado"), ("ingreso_corriente",), 0, 77864), (("enigh_tradicional", 2014, "concentrado"), ("ingreso_corriente",), 0, 39719),
    (("enoe", 2025, "sdem"), ("tasa_desocupacion", 4), 1, 2.5), (("enoe", 2025, "sdem"), ("tasa_participacion", 4), 1, 59.3), (("enoe", 2025, "sdem"), ("tasa_informalidad", 4), 1, 55.0),
    (("enoe", 2019, "sdem"), ("tasa_desocupacion", 4), 1, 3.4), (("enoe", 2021, "sdem"), ("tasa_desocupacion", 4), 2, 3.66),
    (("envipe", 2026, "tper_vic1"), ("percepcion_inseguridad_entidad",), 1, 74.0), (("envipe", 2015, "tper_vic1"), ("percepcion_inseguridad_entidad",), 1, 73.2),
    (("envipe", 2019, "tper_vic1"), ("percepcion_inseguridad_entidad",), 1, 78.9), (("envipe", 2023, "tper_vic1"), ("percepcion_inseguridad_entidad",), 1, 74.6),
    (("endutih", 2024, "usuarios"), ("usuarios_internet",), 1, 83.1), (("endutih", 2025, "usuarios"), ("usuarios_computadora",), 1, 38.1),
    (("ensu", 2025, "cb"), ("percepcion_inseguridad_ciudad", 4), 1, 63.8), (("ensu", 2026, "cb"), ("percepcion_inseguridad_ciudad", 3), 1, 58.1),
    (("encig", 2025, "principal"), ("satisfaccion_agua",), 1, 51.4), (("enbiare", 2021, "tenbiare"), ("satisfaccion_vida",), 2, 8.45),
    (("mopradef", 2024, "tmopradef"), ("activa_fisicamente",), 1, 41.1)])
def test_inegi(a, k, dec, valor):
    assert round(ind(*a, *k), dec) == valor


def test_totales():
    assert round(ind("enadid", 2023, "tsdem", "poblacion") / 1e6, 1) == 129.5
    assert round(ind("intercensal", 2025, "personas", "poblacion", estado="Colima")) == 758987


def test_enigh_en_el_tiempo():
    x = em.apilar_ediciones(em.leer_encuesta("enigh", 2022, "concentrado", **q), em.leer_encuesta("enigh", 2024, "concentrado", **q), variables=["ing_cor", "ubica_geo"], **q)
    x["cve_ent"] = x["ubica_geo"].astype(str).str.zfill(5).str[:2]
    f = 70391 / 63695.46
    assert round(em.comparar_ediciones(x, "ing_cor", deflactor=f, **q)["cambio_pct"][0], 1) == 10.6
    e = em.comparar_ediciones(x, "ing_cor", por="cve_ent", deflactor=f, **q).set_index("cve_ent")
    assert round(e.loc["09", "cambio_pct"], 1) == 12.1 and round(e.loc["07", "cambio_pct"], 1) == -6.7
    # El INEGI marca Aguascalientes y Chihuahua como cambios no significativos
    assert not e.loc["01", "significativa"] and not e.loc["08", "significativa"] and e.loc["07", "significativa"]


def test_series_que_no_se_comparan():
    with pytest.raises(em.ErrorMx, match="series distintas"):
        em.apilar_ediciones(em.leer_encuesta("enigh_tradicional", 2014, "concentrado", **q), em.leer_encuesta("enigh", 2016, "concentrado", **q), variables=["ing_cor"], **q)


def _hwise(x, por=None):
    return em.estimar(em.disenar(x, **q), "hwise12_inseguro", por=por, **q)


@pytest.mark.parametrize("a,p,rural,n,miles", [(2021, 16.3, 15.2, 12463, 36256.7), (2022, 16.5, 17.2, 10356, 37092.7)])
def test_hwise_un_anio(a, p, rural, n, miles):
    """doi:10.21149/14788"""
    h = en.agregar_hwise(en.leer_ensanut(a, **q), **q)
    r, z = _hwise(h), _hwise(h, "ambito").set_index("ambito")["estimacion"]
    assert (round(r["estimacion"][0], 1), r["n_muestra"][0], round(z["Rural"], 1)) == (p, n, rural)
    assert round(h.loc[h["hwise12_inseguro"].notna(), "ponde_f"].sum() / 1000, 1) == miles


def test_hwise_cuatro_anios():
    """doi:10.21149/17044"""
    p = en.agregar_hwise(en.apilar_ensanut(range(2021, 2025), **q), **q)
    assert round(_hwise(p)["estimacion"][0], 1) == 16.1
    e = _hwise(p, "estado").set_index("estado")["estimacion"].round(1)
    assert [e[k] for k in ("Guerrero", "Baja California Sur", "Oaxaca", "México", "Ciudad de México")] == [30.6, 29.0, 22.3, 23.3, 16.9]
