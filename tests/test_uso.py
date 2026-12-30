"""Lo que se espera de cada función, sin descargar nada."""
import json
import urllib.request

import numpy as np
import pandas as pd
import pytest

import hwiseMX as hw
import contextoMX as cx
import encuestasMX as em
import ensanutMX as en
import graficasMX as gr
import territorioMX as tx
from encuestasMX._leer import leer_csv


@pytest.fixture
def endutih():
    rng = np.random.default_rng(1)
    n = 600
    return em.marcar_encuesta(pd.DataFrame({"upm": np.repeat(range(60), 10), "viv_sel": 1, "hogar": 1, "n_ren": range(n), "upm_dis": np.repeat(range(60), 10), "est_dis": np.repeat(range(12), 50),
                                            "fac_per": rng.uniform(10, 90, n).round(), "p7_1": rng.choice(["1", "2"], n), "p7_2": rng.choice(["1", "2", "9", ""], n), "sexo": rng.choice(["1", "2"], n),
                                            "edad": rng.integers(6, 90, n).astype(str)}), "endutih", 2025, "usuarios")


def test_nombres_mal_escritos():
    assert tx.limpiar_municipios(["cuautitlan izcalli", "Ecatepec", "Tolucca"], "edomex", mensajes=False) == ["Cuautitlán Izcalli", "Ecatepec de Morelos", "Toluca"]
    assert tx.as_cve_ent(["edomex", "NUEVO LEON", 9, None, "zzz"]) == ["15", "19", "09", None, None]
    assert tx.as_cvegeo("Benito Juárez") is None and tx.as_cvegeo("Benito Juárez", "CDMX") == "09014"
    d = tx.completar_territorio(pd.DataFrame({"municipio": ["toluca"], "estado": ["mex"], "v": [1]}, index=[7]), mensajes=False)
    assert d.loc[7, "cvegeo"] == "15106" and d.loc[7, "v"] == 1
    with pytest.raises(tx.ErrorMx, match="No reconozco|No se reconoce"):
        tx.nombres_municipios("zzz")


def test_contexto_y_mapas(tmp_path):
    d = cx.obtener_contexto("Edomex", variables=["pct_viv_internet"], geometria=True, mensajes=False)
    assert len(d) == 125 and d.crs is not None
    p = cx.guardar_mapa(cx.mapa_rapido("pct_viv_internet", "Edomex", anio=2025), tmp_path / "a.png", puntos=50)
    assert p.stat().st_size > 5000
    cx.mapa_flujos(cx.obtener_flujos(destino="CDMX", minimo=5000, mensajes=False))
    assert cx.guardar_para_creador(d, tmp_path / "x", mensajes=False).suffix == ".geojson"
    with pytest.raises(cx.ErrorMx, match="Intercensal"):
        cx.obtener_contexto(nivel="ageb", anio=2025)


def test_codificar_y_estimar(endutih):
    c = em.codificar(endutih, mensajes=False)
    assert list(c["p7_1"].cat.categories) == ["Sí", "No"] and "fac_per" in c and pd.api.types.is_numeric_dtype(c["edad"])
    r = em.estimar(em.disenar(c, mensajes=False), "p7_1", por="sexo", mensajes=False)
    assert r.groupby("sexo")["estimacion"].sum().round(6).eq(100).all()
    w = endutih["fac_per"]
    assert r.query("sexo == 'Mujer' and respuesta == 'Sí'")["estimacion"].iloc[0] == pytest.approx(100 * w[(endutih.sexo == "2") & (endutih.p7_1 == "1")].sum() / w[endutih.sexo == "2"].sum())
    a = em.estimar(em.disenar(c, "edad >= 60", mensajes=False), "p7_1", mensajes=False)
    assert a["n_muestra"][0] == (endutih["edad"].astype(int) >= 60).sum()
    with pytest.raises(em.ErrorMx, match="codificada"):
        em.calcular_indicador(c, "usuarios_internet")


def test_la_marca_sobrevive_a_pandas(endutih):
    d = endutih[endutih["sexo"] == "1"].copy()
    d["x"] = 1
    assert em.disenar(d, mensajes=False).marca["encuesta"] == "endutih"
    json.dumps(d.attrs)


def test_revisar_y_corregir(endutih):
    d = endutih.copy()
    d["entidad"] = "9"
    d["p_esp"] = "COMUNICACIÃ“N "
    d.loc[0, "fac_per"] = 9e6
    r = em.revisar_datos(d, mensajes=False)
    assert {"cero", "acentos", "factor"} <= set(r["tipo"])
    c = em.corregir_datos(d, "todo", mensajes=False)
    assert c["entidad"].unique() == ["09"] and c["p_esp"].iloc[0].strip() == "COMUNICACIÓN" and c["fac_per"][0] == 9e6
    assert len(em.ver_correcciones(c)) >= 2 and d["entidad"][0] == "9"


def test_csv_raros():
    d = leer_csv('\ufeff"A ","b"\r\n"Sí\r","1"\r\n"No","2"\r\n'.encode())
    assert list(d.columns) == ["A", "b"] and list(d.iloc[:, 0]) == ["Sí", "No"]
    assert list(leer_csv("a,b\r1,ñ\r2,é\r".encode("latin-1"))["b"]) == ["ñ", "é"]


def test_sugerencias(endutih):
    e = {"d": endutih, "s": em.disenar(em.codificar(endutih, mensajes=False), mensajes=False)}
    de = lambda t: [a for a, _ in em.sugerir(t, e)]
    assert de('em.leer_encuesta("interne')[0] == "endutih"
    assert de('leer_encuesta("endutih", ')[0] == "2025"
    assert "usuarios" in de('leer_encuesta("endutih", 2025, "')
    assert "p7_1" in de('em.estimar(s, "internet') and '"sexo"' in de('em.estimar(s, "p7_1", por=')
    assert "Sí" in de("em.disenar(s, \"p7_1 == 'S")
    assert "edad" in de('d["eda') and de("print(") == []


def test_hwise():
    h = hw.hogares_ejemplo
    c = {f"h08{i:02d}": n for i, n in enumerate(hw.items_hwise()["item"], 1)}
    r = hw.calcular_hwise(h, {v: k for k, v in c.items()}, codigos=hw.CODIGOS_ENSANUT, codigos_faltantes=(88, 99), mensajes=False)
    assert r["hwise12_puntaje"].max() <= 36 and (r["hwise12_inseguro"].dropna() == (r["hwise12_puntaje"].dropna() >= 12)).all()
    q = r[r["hwise12_inseguro"].notna()].assign(cve_ent=lambda d: d["upm"].astype(str).str.zfill(13).str[:2])
    e = hw.estimar_agua(q, "hwise12_inseguro", upm="upm", estrato="estrato", ponderador="ponde_f", tuberia="entubada", mensajes=False)
    hw.mapa_agua(e), hw.mapa_brecha(e), hw.mapa_interactivo(e)
    assert "tubería" in repr(hw.brecha_agua(q, "hwise12_inseguro", "entubada", ponderador="ponde_f"))
    with pytest.raises(hw.ErrorMx, match="sin puntaje"):
        hw.calcular_hwise(h, {v: k for k, v in c.items()})


def test_ensanut_sin_descargar():
    assert "hogar" in set(en.ensanut_disponible(2022)["tabla"])
    assert len(en.buscar_ensanut("agua horas", mensajes=False)) > 0
    with pytest.raises(en.ErrorMx, match="Se parecen|Algunas"):
        en.descargar_ensanut(2022, "hogarr")


def test_editor_de_graficas():
    u = gr.graficar(pd.DataFrame({"a": ["x", "y"], "b": [1, np.nan]}), en="nada")
    d = json.load(urllib.request.urlopen(u.split("?")[0] + "datos"))
    assert d["f"] == [["x", "y"], [1, None]]
    r = urllib.request.Request(u.split("?")[0] + "codigo", data="g = 1".encode(), headers={"Origin": "http://otro.com"})
    with pytest.raises(urllib.error.HTTPError):
        urllib.request.urlopen(r)
    gr.cerrar_graficas(mensajes=False)


def test_sql(tmp_path, monkeypatch, endutih):
    at = pytest.importorskip("atajosMX")
    pytest.importorskip("duckdb")
    monkeypatch.chdir(tmp_path)
    c = em.codificar(endutih, mensajes=False)
    at.tabla_a_sql(c, "u")
    p = at.sql("SELECT pct(p7_1 = 'Sí', fac_per) AS p FROM u")["p"][0]
    assert p == pytest.approx(em.estimar(em.disenar(c, mensajes=False), "p7_1", mensajes=False)["estimacion"][0])
    assert "p7_1" in set(at.buscar_sql("INTERNET")["variable"])
    at.cerrar_sql()


def test_elecciones_y_cuenta_publica():
    import cuentapublicaMX as cp
    import eleccionesMX as el
    assert obtener(el, nivel="estado", formato="votos").total.sum() == 59900728
    assert len(el.elecciones_disponibles()) == 49
    assert el.obtener_votos(estado="edomex", municipio="Toluca").cvegeo.tolist() == ["15106"]
    assert cp.obtener_presupuesto(2027).monto.sum() == 10636488100000
    assert cp.obtener_gasto_estados(2026, 3, 'Nuevo León', 'pesos').gasto_total.iloc[0] == 130749660019
    assert len(cp.obtener_finanzas(2023, nivel='estado')) == 31
    a = cp.obtener_auditorias()
    assert abs(a[a.cvegeo.str[:2] == "07"].observado.sum() / 1e3 - 2667136.5) < 1
    assert cp.obtener_finanzas(2023, municipio="15106", formato="pesos").gasto_total.iloc[0] == 5336019685
    assert cp._monto("por un monto de 434.3 miles de pesos") == 434300


def obtener(el, **k):
    return el.obtener_votos("presidencia", 2024, **k)
