"""Indicadores que reproducen cifras publicadas."""
import re

import numpy as np
import pandas as pd

from territorioMX import as_nombre_estado
from territorioMX._comun import alto, avisar, como_lista, leer_json, pl, y_lista

from . import _base as b
from ._codificar import exige_crudos
from ._diseno import disenar, estimar

_SI = {"percepcion_inseguridad_ciudad": ("bp1_1", (2,)), "usuarios_internet": ("p7_1", (1,)), "usuarios_computadora": ("p6_1", (1,)), "hogares_internet": ("p4_4", (1,)),
       "percepcion_corrupcion": ("p3_2", (1, 2)), "satisfaccion_agua": ("p4_1a", (1, 2)), "activa_fisicamente": ("p1", (1,)), "percepcion_inseguridad_entidad": ("ap4_3_3", (2,)),
       "percepcion_inseguridad_municipio": ("ap4_3_2", (2,)), "percepcion_inseguridad_colonia": ("ap4_3_1", (2,)), "pct_mujeres": ("sexo", (3,))}
_MEDIA = {"ingreso_corriente": "ing_cor", "gasto_corriente_monetario": "gasto_mon", "satisfaccion_vida": "pa1"}


def indicadores_disponibles(encuesta=None):
    """Indicadores ya definidos, con su cálculo y la cifra oficial que reproducen."""
    x = pd.DataFrame(leer_json("encuestasMX", "indicadores"))
    return x if encuesta is None else x[x["encuesta"].isin([e.lower() for e in como_lista(encuesta)])].reset_index(drop=True)


def _ent(datos):
    f = next((c for c in ("cve_ent", "ubica_geo", "cvegeo", "ent") if c in datos.columns), None)
    if f is None:
        return None
    if f in ("ubica_geo", "cvegeo"):
        return b.clave_municipal(datos[f]).str[:2]
    n, largo = b.numeros(datos[f]), 2
    return pd.Series([None if v != v else str(int(v)).zfill(largo)[:2] for v in n], index=datos.index, dtype=object)


def calcular_indicador(datos, indicador, por=None, confianza=0.90, mensajes=True):
    """Calcula un indicador con la definición oficial. Mira cuáles hay con indicadores_disponibles()."""
    exige_crudos(datos, "calcular_indicador")
    a = b.marca(datos)
    fam = b.registro_de(a, a["tabla"])["familia"]
    cat = pd.DataFrame(leer_json("encuestasMX", "indicadores"))
    i = cat[(cat["indicador"] == indicador) & (cat["encuesta"] == fam)]
    if i.empty:
        alto(f"La {fam.upper()} no tiene el indicador {indicador!r}.", f"Tiene: {y_lista(cat.loc[cat['encuesta'] == fam, 'indicador'])}.")
    i = i.iloc[0]
    if i["tabla"] != a["tabla"] and not (fam == "ensu" and a["tabla"] == "cb_sec1_2_3"):
        alto(f"Ese indicador se calcula con la tabla {i['tabla']!r}, no con {a['tabla']!r}.")
    ed = como_lista(a["edicion"])
    if indicador == "activa_fisicamente" and max(ed) > 2024:
        alto("En 2025 el MOPRADEF cambió su muestra y su definición.", "Este indicador reproduce la cifra del INEGI hasta 2024.")
    por = como_lista(por)
    n = lambda c: b.numeros(datos[c])
    v, tipo, den, universo = {}, "media", None, None
    if fam == "enoe":
        universo = (n("r_def") == 0) & np.isin(n("c_res"), (1, 3)) & (n("eda") >= 15) & (n("eda") <= 97)
        pea, ocu, des = n("clase1") == 1, n("clase2") == 1, n("clase2") == 2
        inf = ocu & (n("emp_ppal") == 1)
        y, den = {"tasa_participacion": (pea, np.ones(len(datos))), "tasa_desocupacion": (des, pea), "tasa_informalidad": (inf, ocu), "poblacion_economicamente_activa": (pea, None)}[indicador]
        tipo = "media" if den is not None else "total"
    elif indicador in _MEDIA:
        y = n(_MEDIA[indicador])
    elif indicador in _SI:
        c, vals = _SI[indicador]
        y = np.isin(n(c), vals)
    elif indicador == "poblacion":
        y, tipo = np.ones(len(datos)), "total"
    else:
        y = ~np.isin(n("dhsersal1"), (9, 99))
    reg = b.registro_de(a)
    # Sólo las columnas que se usan: con millones de registros ahorra casi toda la memoria
    v = {c: datos[c] for c in (reg["upm"], reg["estrato"], reg["factor"], "_edicion", *por) if c in datos.columns}
    if "cve_ent" in por:
        v["cve_ent"] = _ent(datos)
    v["_y"] = np.asarray(y, float)
    if den is not None:
        v["_den"] = np.asarray(den, float)
    t = pd.DataFrame(v, index=datos.index)
    if universo is not None:
        t["_u"] = universo
    t.attrs = dict(datos.attrs)
    d = disenar(t, mensajes=False)
    if universo is not None:
        d = d.filtrar(d.datos["_u"])
    r = estimar(d, "_y", por=por, tipo=tipo, denominador="_den" if den is not None else None, confianza=confianza, mensajes=False)
    if "cve_ent" in por:
        r.insert(list(r.columns).index("cve_ent") + 1, "nombre_estado", as_nombre_estado(r["cve_ent"]))
    r.insert(0, "indicador", indicador)
    if mensajes:
        avisar(True, "✔", f"{i['descripcion']} ({i['unidad']}), {b.etiqueta_encuesta(a)}.")
        propia = a["encuesta"] == fam and i["oficial"] and re.search(str(ed[0]), str(i["oficial"])) and not (fam == "ensu" and a.get("trimestre") != 3) and not (fam == "enoe" and a.get("trimestre") != 4)
        if propia:
            avisar(True, "ℹ", f"Cifra oficial de referencia: {i['oficial']}.")
        nb = int((r["precision"] == "baja").sum())
        if nb:
            avisar(True, "!", f"{nb} {pl(nb, 'estimación tiene', 'estimaciones tienen')} precisión baja.")
    return r
