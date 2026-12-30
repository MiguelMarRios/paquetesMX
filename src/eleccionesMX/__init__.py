"""Resultados electorales de México por municipio, 1991 a 2024 (INE).

    import eleccionesMX as el
    d = el.obtener_votos("presidencia", 2024, estado="Edomex")
    el.comparar_votos("presidencia", 2018, 2024, "participacion", nivel="estado")

Los votos de coaliciones con un solo emblema están en `coalicion` y no se pueden repartir entre partidos.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

import territorioMX as tx
from territorioMX._comun import ErrorMx, avisar

__version__ = "0.5.2"
__all__ = ["elecciones_disponibles", "obtener_votos", "calcular_competencia", "comparar_votos", "historia_votos", "mapa_votos", "ErrorMx"]
PARTIDOS = ["morena", "pan", "pri", "prd", "pvem", "pt", "mc", "independientes", "otros", "coalicion"]
TIPOS = ["presidencia", "senadurias", "diputaciones", "gubernatura", "diputaciones_locales", "ayuntamientos"]


@lru_cache(maxsize=None)
def _votos():
    return pd.read_csv(Path(__file__).parent / "datos" / "votos_municipio.csv.gz", dtype={"cvegeo": str})


def __getattr__(n):
    if n == "votos_municipio":
        return _votos().copy()
    raise AttributeError(f"eleccionesMX no tiene {n!r}")


def _lista(x):
    return None if x is None else [x] if isinstance(x, (str, int)) else list(x)


def _elige(eleccion, anio):
    if eleccion not in TIPOS:
        raise ErrorMx(f"eleccion debe ser una de: {', '.join(TIPOS)}")
    hay = sorted(_votos().loc[_votos().eleccion == eleccion, "anio"].unique())
    anio = max(hay) if anio is None else anio
    if anio not in hay:
        raise ErrorMx(f"No hay {eleccion} de {anio}. Hay de {', '.join(map(str, hay))}")
    return int(anio)


def _filtra(d, estado, municipio):
    if municipio is not None:
        n = _lista(municipio)
        m = [tx.as_cvegeo(x, estado=estado) if estado is not None else tx.as_cvegeo(x) for x in n]
        malos = [a for a, b in zip(n, m) if not isinstance(b, str)]
        if malos:
            raise ErrorMx(f"No reconozco {', '.join(map(str, malos))}. Si el nombre se repite, agrega estado=")
        return d[d.cvegeo.isin(m)]
    if estado is not None:
        n = _lista(estado)
        e = [tx.as_cve_ent(x) for x in n]
        malos = [a for a, b in zip(n, e) if not isinstance(b, str)]
        if malos:
            raise ErrorMx(f"No reconozco el estado {', '.join(map(str, malos))}")
        return d[d.cvegeo.str[:2].isin(e)]
    return d


def elecciones_disponibles():
    """Qué elecciones hay, con cuántos municipios y qué parte del voto quedó en coaliciones sin repartir."""
    v = _votos()
    r = v.assign(ent=v.cvegeo.str[:2]).groupby(["eleccion", "anio"]).agg(municipios=("cvegeo", "size"), estados=("ent", "nunique"), votos=("total", "sum"), c=("coalicion", "sum")).reset_index()
    r["pct_coalicion"] = (100 * r.pop("c") / r.votos).round(1)
    r["o"] = r.eleccion.map(TIPOS.index)
    return r.sort_values(["o", "anio"]).drop(columns="o").reset_index(drop=True)


def obtener_votos(eleccion="presidencia", anio=None, estado=None, municipio=None, nivel="municipio", formato="porcentaje", mensajes=True):
    """Resultados de una elección. nivel: municipio o estado. formato: porcentaje (del total) o votos."""
    anio = _elige(eleccion, anio)
    v = _votos()
    d = _filtra(v[(v.eleccion == eleccion) & (v.anio == anio)], estado, municipio).copy()
    if d.empty:
        raise ErrorMx(f"En {anio} no hubo {eleccion} en ese lugar, o el INE no la publica")
    ent = d.cvegeo.str[:2]
    if nivel == "estado":
        d = d.groupby(ent.rename("cve_ent"))[PARTIDOS + ["nulos", "total", "lista_nominal"]].sum(min_count=1).reset_index()
        d.insert(0, "eleccion", eleccion); d.insert(1, "anio", anio)
        d.insert(3, "nombre_estado", [tx.as_nombre_estado(e) for e in d.cve_ent])
    else:
        m = tx.municipios.set_index("cvegeo").nombre_municipio
        N = {e: tx.as_nombre_estado(e) for e in ent.unique()}
        d.insert(3, "nombre_estado", ent.map(N)); d.insert(4, "nombre_municipio", d.cvegeo.map(m))
    d = d.drop(columns=[p for p in PARTIDOS if not d[p].fillna(0).any()])
    d["participacion"] = (100 * d.total / d.lista_nominal.where(d.lista_nominal > 0)).round(1)
    co = round(100 * d.coalicion.sum() / d.total.sum(), 1) if "coalicion" in d else 0
    if formato == "porcentaje":
        for p in [x for x in PARTIDOS + ["nulos"] if x in d]:
            d[p] = (100 * d[p] / d.total.where(d.total > 0)).round(1)
    if co >= 1:
        avisar(mensajes, "!", f"{co}% de los votos fue a coaliciones con un solo emblema: están en coalicion, no en cada partido.")
    return d.reset_index(drop=True)


def calcular_competencia(datos):
    """Número efectivo de partidos (Laakso y Taagepera, 1979) y lectura del margen."""
    p = [x for x in PARTIDOS if x in datos]
    if not p:
        raise ErrorMx("datos debe venir de obtener_votos()")
    m = datos[p].fillna(0)
    s = m.sum(axis=1)
    r = datos.copy()
    r["partidos_efectivos"] = (1 / (m.div(s.where(s > 0), axis=0) ** 2).sum(axis=1).replace(0, np.nan)).round(2)
    if "margen" in r:
        r["competencia"] = pd.cut(r.margen, [-np.inf, 5, 10, 25, np.inf], right=False, labels=["muy cerrada", "cerrada", "holgada", "sin competencia"])
    return r


def comparar_votos(eleccion, de, a, que="participacion", estado=None, municipio=None, nivel="municipio"):
    """Cambio en puntos entre dos elecciones del mismo tipo."""
    k = "cve_ent" if nivel == "estado" else "cvegeo"
    T = {y: obtener_votos(eleccion, y, estado, municipio, nivel, mensajes=False) for y in (de, a)}
    for y, t in T.items():
        if que not in t:
            raise ErrorMx(f"{que} no tiene votos propios en {y}")
        if que in PARTIDOS and "coalicion" in t and (t.coalicion >= 5).any():
            avisar(True, "!", f"En {y} hay votos de coalición sin repartir: el cambio de {que} puede ser sólo por eso.")
    n = [c for c in (k, "nombre_estado", "nombre_municipio") if c in T[de]]
    r = T[de][n + [que]].merge(T[a][[k, que]], on=k, suffixes=(f"_{de}", f"_{a}"))
    r["cambio"] = (r[f"{que}_{a}"] - r[f"{que}_{de}"]).round(1)
    return r.sort_values("cambio", ascending=False).reset_index(drop=True)


def historia_votos(eleccion="presidencia", estado=None, municipio=None, nivel="municipio"):
    """La historia electoral de un lugar: una fila por año."""
    _elige(eleccion, None)
    v = _filtra(_votos()[_votos().eleccion == eleccion], estado, municipio)
    if v.empty:
        raise ErrorMx(f"No hay {eleccion} en ese lugar")
    return pd.concat([obtener_votos(eleccion, int(y), estado, municipio, nivel, mensajes=False) for y in sorted(v.anio.unique())], ignore_index=True)


def mapa_votos(datos, que="participacion", titulo=None):
    """Mapa por municipio con contextoMX. que: participacion, margen, cambio o un partido."""
    import contextoMX as cx
    import matplotlib.pyplot as plt
    g = cx.municipios_geo
    g = g[g.cvegeo.isin(datos.cvegeo)].merge(datos[["cvegeo", que]], on="cvegeo")
    lim = dict(cmap="PRGn", vmin=-g[que].abs().max(), vmax=g[que].abs().max()) if que == "cambio" else dict(cmap="BuPu")
    f, ax = plt.subplots(figsize=(7, 7))
    g.plot(que, ax=ax, legend=True, edgecolor="white", linewidth=.2, legend_kwds={"shrink": .5, "label": que}, **lim)
    ax.set_axis_off(); ax.set_title(titulo or "", loc="left", weight="bold")
    f.text(.12, .08, "Fuente: INE. Límites: INEGI.", fontsize=8, color="#5A5A5A")
    return f
