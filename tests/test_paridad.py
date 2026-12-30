"""Los mismos datos dan lo mismo que en R (survey, lavaan y los paquetes originales)."""
import numpy as np
import pandas as pd
import pytest

import encuestasMX as em


@pytest.fixture(scope="module")
def s(ref):
    return em.disenar(pd.DataFrame(ref("sem")["d"]), upm="cl", estrato="st", factor="w", mensajes=False)


def test_policoricas(s, ref):
    r, p = em.correlacion_policorica(s, ["p1", "p2", "p5", "b1"]), pd.DataFrame(ref("sem")["pol"])
    for c in ("correlacion", "error_estandar", "li", "ls", "efecto_diseno"):
        np.testing.assert_allclose(r[c], p[c], rtol=1e-5)


def test_total_con_un_estrato_de_una_sola_upm(s, ref):
    t, r = em.estimar(s.filtrar("p1 == 2"), "x1", tipo="total", mensajes=False), ref("sem")["tot"]
    np.testing.assert_allclose([t["estimacion"][0], t["error_estandar"][0]], [r["total"][0], r["x1"][0]] if isinstance(r["total"], list) else [r["total"], r["x1"]], rtol=1e-9)


M1 = "f =~ p1 + p2 + p3 + p4"
M2 = M1 + "\ng =~ p5 + p6 + p7"


@pytest.mark.parametrize("k,modelo,ordinal", [("m1", M1, True), ("m2", M2 + "\ng ~ f", True), ("m3", M2 + "\np1 ~~ p2", True), ("c1", M1.replace("p", "x"), None),
                                              ("c2", (M2 + "\ng ~ f").replace("p", "x"), None), ("b", "f =~ b1 + b2 + b3 + b4", True)])
def test_sem(s, ref, k, modelo, ordinal):
    q, r = em.ajustar_sem(s, modelo, ordinal, mensajes=False), ref("sem")["sem"][k]
    for a, b in (("chi2", "chisq"), ("gl", "df"), ("chi2_escalada", "chisq.scaled"), ("cfi_escalado", "cfi.scaled"), ("tli_escalado", "tli.scaled"), ("rmsea_escalado", "rmsea.scaled"), ("srmr", "srmr")):
        assert q.indices[a] == pytest.approx(r["fm"][b], abs=1e-4)
    j = q.parametros.merge(pd.DataFrame(r["std"]), left_on=["izquierda", "op", "derecha"], right_on=["lhs", "op", "rhs"])
    np.testing.assert_allclose(j["estandarizado"], j["est.std"], atol=1e-4)
    # Con ordinales, lavaan usa otro peso sólo en los errores: difieren menos de 2 %
    j = j[j["ee_estandarizado"] > 1e-6]
    np.testing.assert_allclose(j["ee_estandarizado"], j["se"], rtol=.02 if ordinal else 1e-4)


def test_error_de_la_carga_es_el_sandwich(s):
    q = em.ajustar_sem(s, M1, True, mensajes=False).parametros
    np.testing.assert_allclose(q["error_estandar"][1:4], [0.03378948, 0.04022546, 0.02666252], rtol=1e-4)


def test_calibrar_y_propension(ref):
    z = ref("cal")
    d, g = pd.DataFrame(z["pz"]), em.margenes_mx("Edomex")
    assert list(g["total"]) == list(pd.DataFrame(z["g"])["total"])
    a = em.calibrar(d, g, mensajes=False)
    np.testing.assert_allclose(a["peso"], z["w1"], rtol=1e-5)
    np.testing.assert_allclose(em.calibrar(d, g, peso="w0", limites=(.3, 3), mensajes=False)["peso"], z["w2"], rtol=1e-4)
    e, r = em.estimar(em.disenar_calibrado(a), "y", mensajes=False), pd.DataFrame({k: np.atleast_1d(v) for k, v in z["e1"].items()})
    np.testing.assert_allclose(e["error_estandar"], r["error_estandar"], rtol=1e-6)
    np.testing.assert_allclose(em.ponderar_propension(d, pd.DataFrame(z["rf"]), ["sexo", "y"], "pr", mensajes=False)["peso_propension"], z["pp"], rtol=1e-6)


def test_areas_pequenas(ref):
    z = ref("areas")
    a, r = em.estimar_areas(pd.DataFrame(z["D"]), ["pct_viv_internet", "escolaridad_promedio"], areas="todas", mensajes=False), pd.DataFrame(z["A"])
    for c in ("eblup", "ee_eblup"):
        np.testing.assert_allclose(a[c], r[c], rtol=1e-5)
