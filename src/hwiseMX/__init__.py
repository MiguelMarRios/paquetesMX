"""Inseguridad hídrica: escala HWISE, estimaciones con el diseño de la encuesta y mapas.

    import hwiseMX as hw
    d = hw.calcular_hwise(datos, version="12")
    hw.estimar_agua(d, "hwise12_inseguro", upm="upm", estrato="est_sel", ponderador="ponde_f")
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

import territorioMX as tx
from territorioMX._comun import ErrorMx, alto, avisar, como_lista, datos_del_paquete, exige_tabla, leer_json, necesita, num, pl, ver, y_lista

__version__ = "0.5.3"
_DATOS = ["hogares_ejemplo", "cobertura_mx", "estados_mx", "fondo_mx"]
__getattr__ = datos_del_paquete("hwiseMX", _DATOS)
__all__ = ["items_hwise", "calcular_hwise", "comparar_hwise", "leer_ensanut_agua", "consultar_claves_ensanut", "guia_descarga_ensanut", "items_ensanut", "revisar_ponderador",
           "territorio_desde_upm", "estimar_agua", "brecha_agua", "mapa_agua", "mapa_brecha", "mapa_interactivo", *_DATOS, "ErrorMx"]

_ITEMS = {"12": ["preocupacion", "interrupcion", "ropa", "planes", "comida", "manos", "cuerpo", "beber", "enojo", "dormir", "sin_agua", "verguenza"],
          "4": ["preocupacion", "planes", "manos", "beber"], "5": ["ropa", "planes", "comida", "manos", "cuerpo"]}
_CORTE = {"12": 12, "4": 4, "5": 3}
CODIGOS_ENSANUT = {"1": 0, "2": 1, "3": 2, "4": 3, "5": 3}


# --- HWISE ---------------------------------------------------------------------------------

def items_hwise():
    """Las 12 preguntas de la escala y cuáles usan las versiones cortas."""
    return pd.DataFrame(leer_json("hwiseMX", "items_hwise"))


def _recodifica(s, codigos, faltantes, columna):
    texto = lambda v: re.sub(r"^(\d+)\.0+$", r"\1", str(v).strip())
    vacios = {"", *(texto(x) for x in como_lista(faltantes))}
    m, malos = {}, []
    s = s.astype(object)
    for v in s.unique():
        if v is None or v != v or texto(v) in vacios:
            continue
        if texto(v) in codigos:
            m[v] = float(codigos[texto(v)])
        else:
            malos.append(v)
    if malos:
        alto(f"La columna {columna} tiene valores sin puntaje: {', '.join(map(str, malos[:5]))}{'…' if len(malos) > 5 else ''}.", "Agrégalos a codigos o a codigos_faltantes.")
    return s.map(m).to_numpy(float, na_value=np.nan)


def _codigos(c):
    c = {str(k): v for k, v in (c or {"0": 0, "1": 1, "2": 2, "3": 3}).items()}
    if not all(v in (0, 1, 2, 3) for v in c.values()):
        alto("codigos debe dar un puntaje de 0 a 3 a cada respuesta.", 'Por ejemplo: {"1": 0, "2": 1, "3": 2, "4": 3, "5": 3}')
    return c


def _ubica(items, version, columnas):
    falta = _ITEMS[version]
    if items is None:
        items = falta if set(falta) <= set(columnas) else [f"hwise_{i}" for i in falta]
    if not isinstance(items, dict):
        items = list(items)
        if all(i in _ITEMS["12"] for i in items):
            items = dict(zip(items, items))
        elif len(items) != len(falta):
            alto(f"La HWISE-{version} necesita {len(falta)} preguntas y diste {len(items)}.")
        else:
            items = dict(zip(falta, items))
    faltan = [i for i in falta if i not in items]
    if faltan:
        alto(f"Faltan preguntas de la HWISE-{version}: {y_lista(faltan)}.")
    items = {i: items[i] for i in falta}
    if len(set(items.values())) < len(items):
        alto("items usa la misma columna para dos preguntas.")
    aus = [c for c in items.values() if c not in columnas]
    if aus:
        alto(f"Estas columnas no están en los datos: {y_lista(aus)}.", "Indica cuáles son con items=, por ejemplo {'preocupacion': 'p1', ...}")
    return items


def calcular_hwise(datos, items=None, version="12", codigos=None, codigos_faltantes=None, corte=None, faltantes="na", max_faltantes=1, nombre=None, mensajes=True):
    """Puntaje de la HWISE-12, 4 o 5 y si el hogar tiene inseguridad hídrica.

    items: {"preocupacion": "tu_columna", ...}, o una lista en el orden de items_hwise().
    codigos: el puntaje de cada respuesta. faltantes="prorratear" acepta hasta max_faltantes preguntas sin contestar.
    """
    exige_tabla(datos)
    version = str(version)
    if version not in _ITEMS:
        alto("version debe ser 12, 4 o 5.")
    if faltantes not in ("na", "prorratear"):
        alto("faltantes debe ser na o prorratear.")
    it, codigos = _ubica(items, version, datos.columns), _codigos(codigos)
    k = len(it)
    corte = _CORTE[version] if corte is None else corte
    if not 0 < corte <= 3 * k:
        alto(f"corte debe ser un número mayor que 0 y hasta {3 * k}.")
    if not 0 <= max_faltantes < k:
        alto(f"max_faltantes debe estar entre 0 y {k - 1}.")
    nombre = nombre or f"hwise{version}"
    m = np.column_stack([_recodifica(datos[c], codigos, codigos_faltantes, c) for c in it.values()])
    resp = (~np.isnan(m)).sum(1)
    ok = k - resp <= (0 if faltantes == "na" else max_faltantes)
    p = np.where(ok, np.nansum(m, 1) * k / np.maximum(resp, 1), np.nan)
    ins = pd.array(np.where(np.isnan(p), None, p >= corte), dtype="boolean")
    out = datos.assign(**{f"{nombre}_puntaje": p, f"{nombre}_inseguro": ins, f"{nombre}_respondidas": resp})
    out.attrs = dict(datos.attrs)
    if mensajes:
        n, s, n0 = int(ok.sum()), int((p >= corte).sum()), int((~ok).sum())
        avisar(True, "ℹ", f"HWISE-{version}: {num(s)} de {num(n)} hogares ({100 * s / max(n, 1):.1f} %) con inseguridad hídrica, con puntaje de {corte} o más.")
        if n0:
            avisar(True, "!", f"{num(n0)} {pl(n0, 'hogar', 'hogares')} sin puntaje por preguntas sin respuesta.")
        avisar(True, "✔", f"Columnas agregadas: {nombre}_puntaje, {nombre}_inseguro y {nombre}_respondidas.")
        q = int((ok & (resp < k)).sum())
        if q:
            avisar(True, "ℹ", f"Se prorratearon {num(q)} hogares. Repórtalo en tu método.")
    return out


class _Comparacion(dict):
    def __repr__(self):
        c = self["cortes"]
        return "\n".join(["HWISE-12 y HWISE-4 en los mismos hogares", f"  • {num(self['n'])} hogares" + (f" ({num(self['excluidos'])} excluidos por preguntas sin respuesta)" if self["excluidos"] else "")
                          + ". " + ("Ponderado." if self["ponderado"] else "Sin ponderar."), f"  • Inseguridad con HWISE-12 ({c[0]} o más): {100 * self['prevalencia']['hwise12']:.1f} %",
                          f"  • Inseguridad con HWISE-4 ({c[1]} o más): {100 * self['prevalencia']['hwise4']:.1f} %",
                          f"  • Clasificados igual: {100 * self['acuerdo']:.1f} %. Kappa: {self['kappa']:.2f}. Correlación: {self['correlacion']:.2f}."])


def comparar_hwise(datos, items=None, codigos=None, codigos_faltantes=None, ponderador=None, cortes=(12, 4)):
    """¿La versión corta clasifica igual que la larga? Prevalencias, acuerdo, kappa y correlación."""
    it = _ubica(items, "12", datos.columns)
    a = calcular_hwise(datos, it, "12", codigos, codigos_faltantes, cortes[0], nombre="a", mensajes=False)
    c = calcular_hwise(datos, {i: it[i] for i in _ITEMS["4"]}, "4", codigos, codigos_faltantes, cortes[1], nombre="b", mensajes=False)
    w = np.ones(len(datos)) if ponderador is None else pd.to_numeric(datos[ponderador]).to_numpy(float)
    if np.isnan(w).any() or (w < 0).any():
        alto("El ponderador debe ser numérico, sin vacíos ni negativos.")
    ok = a["a_puntaje"].notna().to_numpy() & (w > 0)
    if ok.sum() < 2:
        alto("No hay suficientes hogares con las 12 preguntas contestadas.")
    x, y, w = a["a_puntaje"].to_numpy()[ok], c["b_puntaje"].to_numpy()[ok], w[ok] / w[ok].sum()
    i, j = x >= cortes[0], y >= cortes[1]
    t = np.array([[w[(i == p) & (j == q)].sum() for q in (False, True)] for p in (False, True)])
    po, pe = np.trace(t), t.sum(1) @ t.sum(0)
    cw = lambda u, v: (w * (u - w @ u) * (v - w @ v)).sum()
    return _Comparacion(n=int(ok.sum()), excluidos=int((~ok).sum()), prevalencia={"hwise12": float(w[i].sum()), "hwise4": float(w[j].sum())}, acuerdo=float(po),
                        kappa=float((po - pe) / (1 - pe)) if pe < 1 else np.nan, correlacion=float(cw(x, y) / np.sqrt(cw(x, x) * cw(y, y))),
                        tabla=pd.DataFrame(t, index=["12: segura", "12: insegura"], columns=["4: segura", "4: insegura"]), ponderado=ponderador is not None, cortes=tuple(cortes))


# --- ENSANUT -------------------------------------------------------------------------------

def _anio(a):
    if any(x not in range(2021, 2026) for x in como_lista(a)):
        alto(f"No hay claves revisadas para {y_lista(x for x in como_lista(a) if x not in range(2021, 2026))}.", "Renombra las preguntas tú y usa calcular_hwise().")


def consultar_claves_ensanut(anio=None):
    """Qué clave tiene cada pregunta de la HWISE en la ENSANUT de 2021 a 2025."""
    if anio is not None:
        _anio(anio)
    return pd.DataFrame([{"anio": a, "cuestionario": "Hogar", "item": i, "clave": f"h08{j:02d}", "verificada": True, "fuente": f"Diccionario de la base de Hogar, ENSANUT {a}"}
                         for a in (range(2021, 2026) if anio is None else como_lista(anio)) for j, i in enumerate(_ITEMS["12"], 1)])


def items_ensanut():
    """Los nombres que deja leer_ensanut_agua(), listos para items=."""
    return {i: f"hwise_{i}" for i in _ITEMS["12"]}


def leer_ensanut_agua(ruta, anio, ponderador=None, upm=None, codigos=None, codigos_faltantes=(88, 99), decimal=".", mensajes=True):
    """Lee la base de Hogar que bajaste del INSP y califica las 12 preguntas de 0 a 3. ensanutMX.leer_ensanut() la baja por ti."""
    _anio(anio)
    p = Path(ruta)
    if not p.exists():
        alto(f"No encuentro el archivo {ruta}.", "Ver guia_descarga_ensanut().")
    if p.suffix.lower() == ".dta":
        d = pd.read_stata(p, convert_categoricals=False)
    elif p.suffix.lower() == ".csv":
        from encuestasMX._leer import leer_csv
        d = leer_csv(p)
    else:
        alto("Usa un archivo .csv o .dta.")
    d.columns = [str(c).strip().lower() for c in d.columns]
    claves = [f"h08{j:02d}" for j in range(1, 13)]
    aus = [c for c in claves if c not in d.columns]
    if aus:
        alto(f"El archivo no trae estas preguntas HWISE de {anio}: {y_lista(aus)}.", "Revisa que sea la base de Hogar.")
    n = {c: _recodifica(d[c], _codigos(codigos or CODIGOS_ENSANUT), codigos_faltantes, c) for c in claves}
    d = d.assign(**n, anio=int(anio)).rename(columns=dict(zip(claves, items_ensanut().values())))
    avisar(mensajes, "✔", f"Leí {num(len(d))} hogares de la ENSANUT {anio} y califiqué las 12 preguntas de 0 a 3.")
    if ponderador:
        ponderador = ponderador.lower()
        f = [c for c in (ponderador, (upm or ponderador).lower()) if c not in d.columns]
        if f:
            alto(f"Estas columnas no están en el archivo: {y_lista(f)}.")
        s = d[ponderador].astype(str).str.strip()
        mal = ~s.str.fullmatch(rf"-?\d+({re.escape(decimal)}\d+)?") & (s != "")
        if mal.any() and not pd.api.types.is_numeric_dtype(d[ponderador]):
            alto(f"La columna {ponderador} tiene números que no usan {decimal!r} como decimal, como {s[mal].iloc[0]!r}.", "Cambia decimal= o revisa el archivo.")
        d[ponderador] = pd.to_numeric(s.str.replace(",", "."), errors="coerce")
        revisar_ponderador(d[ponderador], d[upm.lower()] if upm else None, mensajes=mensajes)
    return d


def guia_descarga_ensanut():
    """Cómo bajar la ENSANUT a mano."""
    print("Cómo descargar la ENSANUT (INSP)\n"
          "  1. Entra a https://ensanut.insp.mx/ y elige la encuesta y el año.\n"
          "  2. En Descargas, baja la base de Hogar y su catálogo. Ahí vienen las 12 preguntas sobre agua.\n"
          "  3. No abras ni guardes el CSV en Excel: puede quitarle el punto decimal al ponderador.\n"
          '  4. Léela con leer_ensanut_agua("tu_archivo.csv", anio=2021).\n'
          "O deja que lo haga el paquete: ensanutMX.leer_ensanut(2022).\n"
          "Respeta las condiciones de uso del INSP y no publiques los microdatos.")


def revisar_ponderador(ponderador, upm=None, poblacion=None, tolerancia=0.05, mensajes=True):
    """Busca factores que perdieron el punto decimal, vacíos o fuera de lugar en su UPM."""
    s = pd.Series(ponderador)
    if not pd.api.types.is_numeric_dtype(s):
        alto("El ponderador debe ser numérico.", "Si se leyó como texto, revisa el separador decimal del archivo.")
    w = s.to_numpy(float, na_value=np.nan)
    if upm is not None and len(upm) != len(w):
        alto("upm y ponderador deben tener el mismo largo.")
    usa = np.isfinite(w) & (w > 0)
    if usa.sum() < 2:
        alto("Hay menos de dos factores positivos.")
    p = []
    if (~np.isfinite(w)).any():
        p.append(f"{num((~np.isfinite(w)).sum())} factores vacíos o no finitos.")
    if (w <= 0).any():
        p.append(f"{num((w <= 0).sum())} factores en cero o negativos.")
    v = w[usa]
    deff, razon = len(v) * (v**2).sum() / v.sum() ** 2, v.max() / v.min()
    if razon > 1000:
        p.append(f"El factor más grande es {num(razon)} veces el más chico. Revisa si se perdieron puntos decimales.")
    sos = []
    if upm is not None:
        g = pd.Series(np.where(usa, w, np.nan)).groupby(pd.Series(upm).astype(object).to_numpy()).transform("median").to_numpy()
        r = w / g
        sos = list(np.flatnonzero(usa & ((r > 7) | (r < 1 / 7))))
        if sos:
            p.append(f"{num(len(sos))} factores son más de 7 veces mayores o menores que la mediana de su UPM.")
    if poblacion:
        d = v.sum() / poblacion
        if abs(d - 1) > tolerancia:
            p.append(f"Los factores suman {d:.3g} veces la población.")
    if mensajes:
        avisar(True, "ℹ", f"{num(len(v))} casos, suman {num(v.sum())}. Efecto de Kish: {deff:.2f}, equivalente a {num(len(v) / deff)} casos.")
        for x in p:
            avisar(True, "!", x)
        if not p:
            avisar(True, "✔", "No se encontró nada raro.")
    return {"n": len(v), "suma": float(v.sum()), "efecto_diseno": float(deff), "n_efectivo": float(len(v) / deff), "razon": float(razon), "sospechosos": sos, "problemas": p}


# --- Estimar -------------------------------------------------------------------------------

def territorio_desde_upm(upm, mensajes=True):
    """Estado y municipio a partir de la UPM de 13 dígitos."""
    s = pd.Series(upm).astype(object)
    f = lambda v: None if v is None or v != v else str(int(v)) if isinstance(v, (int, float, np.integer, np.floating)) else str(v).strip()
    x = s.map({v: f(v) for v in s.unique() if v is not None and v == v})
    mal = x.notna() & ~x.astype(str).str.fullmatch(r"\d{12,13}")
    if mal.any():
        alto(f"La UPM debe tener 13 dígitos, o 12 si perdió el cero inicial. Encontré: {x[mal].iloc[0]}.")
    n = int((x.astype(str).str.len() == 12).sum())
    if n:
        avisar(mensajes, "ℹ", f"Devolví el cero inicial a {num(n)} UPM.")
    k = tx.formatear_cvegeo(x.map(lambda v: v.zfill(13)[:5], na_action="ignore"), mensajes)
    m = ver("territorioMX", "municipios").set_index("cvegeo", drop=False)[["cve_ent", "nombre_estado", "cvegeo", "nombre_municipio"]].reindex(list(k))
    m.index = s.index
    return m


def _cero_uno(s, nombre):
    x = pd.to_numeric(s.astype(object).map({True: 1, False: 0}).where(s.astype(object).isin([True, False]), s), errors="coerce").to_numpy(float, na_value=np.nan)
    if (s.notna().to_numpy() & ~np.isin(x, (0, 1))).any():
        alto(f"{nombre} debe tener sólo 0 y 1, o verdadero y falso.")
    return x


def _diseno(datos, ins, tub, por, w, upm, est):
    from encuestasMX._diseno import Diseno
    exige_tabla(datos)
    f = [c for c in (ins, tub, por, w, upm, est) if c is not None and c not in datos.columns]
    if f:
        alto(f"Estas columnas no están en datos: {y_lista(f)}.")
    from encuestasMX._base import llave, numero_seguro
    peso = np.ones(len(datos)) if w is None else numero_seguro(datos[w], w)
    if np.isnan(peso).any() or (peso < 0).any() or not (peso > 0).any():
        alto("El ponderador debe ser numérico, sin vacíos ni negativos.", "Revísalo con revisar_ponderador().")
    for v, q in ((upm, "upm"), (est, "estrato")):
        if v is not None and any(llave(z) is None for z in datos[v].array):
            alto(f"{q} tiene valores vacíos.")
    datos, peso = datos[peso > 0], peso[peso > 0]
    t = pd.DataFrame({"ins": _cero_uno(datos[ins], ins), "tub": np.nan if tub is None else _cero_uno(datos[tub], tub),
                      "por": "total" if por is None else datos[por].astype(object).to_numpy()})
    return Diseno(t, peso, datos[upm].astype(object).to_numpy(), np.zeros(len(t)) if est is None else datos[est].astype(object).to_numpy(), None, w or "1")


def _prop(d, y, m):
    from encuestasMX._diseno import influencia
    e, i, u = influencia(d, y, None, m, "media")
    return e, float(np.sqrt(d.varianza(i, u)[0, 0])) if u.any() else np.nan


def _sin_dato(d, que, donde, de=None):
    if que.any():
        k, w = int(que.sum()), d.peso
        avisar(True, "!", f"{num(k)} {pl(k, 'hogar', 'hogares')} ({100 * w[que].sum() / w[slice(None) if de is None else de].sum():.1f} %) sin dato en {donde}: no {pl(k, 'entra', 'entran')} al cálculo.")


def _ic(p, se):
    if not (0 < p < 1) or np.isnan(se):
        return np.nan, np.nan
    h, l = 1.96 * se / (p * (1 - p)), np.log(p / (1 - p))
    return 1 / (1 + np.exp(h - l)), 1 / (1 + np.exp(-h - l))


def estimar_agua(datos, inseguro, por="cve_ent", upm="upm", estrato=None, ponderador=None, tuberia=None, mensajes=True):
    """Proporción de hogares con inseguridad hídrica por estado o grupo, con error, intervalo y precisión.

    tuberia= agrega la inseguridad oculta: de los hogares inseguros, cuántos sí tienen tubería.
    """
    d = _diseno(datos, inseguro, tuberia, por, ponderador, upm, estrato)
    t = d.datos
    y, tub = t["ins"].to_numpy(), t["tub"].to_numpy()
    if mensajes:
        _sin_dato(d, np.isnan(y), "la escala")
        _sin_dato(d, t["por"].isna().to_numpy() & ~np.isnan(y), por, ~np.isnan(y))
    f = []
    for g in sorted(t.loc[t["ins"].notna() & t["por"].notna(), "por"].unique(), key=str):
        m = (t["por"] == g).to_numpy(bool) & ~np.isnan(y)
        u = len(np.unique(d.upm[m]))
        p, se = _prop(d, y, m)
        # Una UPM, o todos iguales: el error cero no es precisión, es que no se puede medir
        se = se if u > 1 and se > 1e-9 else np.nan
        li, ls = _ic(p, se)
        cv = se / p if p > 0 else np.nan
        r = [g, int(m.sum()), u, p, se, li, ls, cv, "baja" if not cv < .30 else "moderada" if cv >= .15 else "alta"]
        if tuberia:
            o, eo = _prop(d, tub, m & (y == 1))
            r += [o, eo if eo > 1e-9 else np.nan]
        f.append(r)
    out = pd.DataFrame(f, columns=[por or "total", "n", "upms", "inseguridad", "ee", "li", "ls", "cv", "precision"] + (["oculta", "oculta_ee"] if tuberia else []))
    if mensajes:
        avisar(True, "ℹ", f"Estimé la inseguridad hídrica en {len(out)} áreas con {num(out['n'].sum())} hogares" + (", sin ponderar: describe la muestra, no la población." if ponderador is None else ", con el diseño de la encuesta."))
        b = list(out.loc[out["precision"] == "baja", out.columns[0]])
        if b:
            if all(tx.es_cve_ent(b)):
                b = tx.as_nombre_estado(b)
            avisar(True, "!", f"Precisión baja en {len(b)}: {y_lista(b)}. Usa esas cifras con cuidado.")
    return out


class _Brecha(dict):
    def __repr__(self):
        o, p = self["oculta"], lambda z: f"{100 * z:.1f} %"
        return "\n".join([f"De cada 100 hogares con inseguridad hídrica, {round(100 * o['proporcion'])} sí tienen tubería (IC 95 %: {p(o['li'])} a {p(o['ls'])}).", ""]
                         + [f"  {p(x):>7}  {g}" for g, x in zip(self["grupos"]["grupo"], self["grupos"]["proporcion"])]
                         + ["", f"{num(self['n'])} hogares. " + ("Resultados ponderados." if self["ponderado"] else "Sin ponderar: describe la muestra, no al país.")])


def brecha_agua(datos, inseguro, tuberia, upm="upm", estrato=None, ponderador=None):
    """Tener tubería no es tener agua: cruza las dos cosas."""
    d = _diseno(datos, inseguro, tuberia, None, ponderador, upm, estrato)
    y, t = d.datos["ins"].to_numpy(), d.datos["tub"].to_numpy()
    m = ~np.isnan(y) & ~np.isnan(t)
    _sin_dato(d, np.isnan(y), "la escala")
    _sin_dato(d, np.isnan(t) & ~np.isnan(y), "la tubería", ~np.isnan(y))
    if not (y[m] == 1).any():
        alto("No hay hogares con inseguridad hídrica en datos.")
    g = [("Con tubería y segura", 0, 1), ("Con tubería e insegura", 1, 1), ("Sin tubería y segura", 0, 0), ("Sin tubería e insegura", 1, 0)]
    gr = pd.DataFrame([(n, *_prop(d, ((y == i) & (t == j)).astype(float), m)) for n, i, j in g], columns=["grupo", "proporcion", "ee"])
    o, se = _prop(d, t, m & (y == 1))
    li, ls = _ic(o, se)
    ri = pd.DataFrame([(bool(j), *_prop(d, y, m & (t == j))) for j in (0, 1) if (m & (t == j)).any()], columns=["tuberia", "inseguridad", "ee"])
    return _Brecha(grupos=gr, oculta={"proporcion": o, "ee": se, "li": li, "ls": ls}, riesgo=ri, n=int(m.sum()), ponderado=ponderador is not None)


# --- Mapas ---------------------------------------------------------------------------------

_ROJOS = ["#F6E9CF", "#E9B872", "#CF7A3C", "#9C3F23", "#5A1A17"]
_LCC = "+proj=lcc +lat_1=17.5 +lat_2=29.5 +lat_0=12 +lon_0=-102 +x_0=2500000 +y_0=0 +ellps=GRS80 +units=m"
_COL = ("cve_ent", "nombre_estado", "estado", "entidad")


def _unir(est, valor):
    necesita("geopandas", "matplotlib")
    c = next((x for x in _COL if isinstance(est, pd.DataFrame) and x in est.columns), None)
    if c is None or valor not in est.columns:
        alto(f"La tabla debe tener una columna de estado (cve_ent o nombre_estado) y {valor}.", "Ver estimar_agua().")
    k = list(tx.as_cve_ent(est[c]))
    if None in k:
        alto(f"No reconozco estos estados: {y_lista(v for v, z in zip(est[c], k) if z is None)}.")
    if len(set(k)) < len(k):
        alto("La tabla tiene más de una fila para el mismo estado.")
    return ver("hwiseMX", "estados_mx").merge(est.drop(columns=[x for x in _COL if x in est.columns]).assign(cve_ent=k), on="cve_ent", how="left")


def _base(s, titulo, subtitulo, pie, fondo):
    import matplotlib.pyplot as plt
    s = s.to_crs(_LCC)
    x0, y0, x1, y1 = s.total_bounds + np.array([-6e4, -6e4, 6e4, 6e4])
    an = 9.0
    sup, inf = .3 + (.32 if titulo else 0) + (.26 if subtitulo else 0), .2 + (.17 * (pie.count("\n") + 1) + .08 if pie else 0)
    al = (an - .4) * (y1 - y0) / (x1 - x0) + sup + inf
    fig = plt.figure(figsize=(an, al), dpi=150, facecolor="white")
    plt.close(fig)
    y = 1 - .2 / al
    for t, tam, p, c, h in ((titulo, 14, "bold", "#1E2416", .32), (subtitulo, 10, "normal", "#444444", 0)):
        if t:
            fig.text(.2 / an, y, t, size=tam, weight=p, color=c, va="top")
            y -= h / al
    if pie:
        fig.text(.2 / an, .14 / al, pie, size=7.5, color="#5A5A5A", va="bottom", linespacing=1.3)
    ax = fig.add_axes([.2 / an, inf / al, 1 - .4 / an, 1 - (sup + inf) / al], facecolor="#DCE7EA")
    ver("hwiseMX", "fondo_mx").to_crs(_LCC).plot(ax=ax, color=fondo, edgecolor="#CFCFCA", linewidth=.6)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    import geopandas as gpd
    for x, la, t in ((-93.3, 24.2, "Golfo de\nMéxico"), (-104.6, 16.2, "Océano\nPacífico")):
        p = gpd.GeoSeries(gpd.points_from_xy([x], [la]), crs=4326).to_crs(_LCC)[0]
        ax.text(p.x, p.y, t, size=8, style="italic", color="#5F7C87", ha="center", va="center")
    return fig, ax, s


def _cortes(v, n=5):
    from matplotlib.ticker import MaxNLocator
    return np.round(MaxNLocator(n, steps=[1, 2, 5, 10]).tick_values(np.nanmin(v), np.nanmax(v)), 6)


def mapa_agua(est, valor="inseguridad", titulo=None, subtitulo=None, fuente=None, leyenda="Hogares con inseguridad hídrica"):
    """Mapa por estado; las estimaciones poco precisas salen rayadas."""
    from matplotlib.colors import LinearSegmentedColormap, to_hex
    from matplotlib.patches import Patch
    s = _unir(est, valor)
    v = pd.to_numeric(s[valor]).to_numpy(float, na_value=np.nan)
    if np.isnan(v).all() or np.nanmin(v) < 0 or np.nanmax(v) > 1:
        alto(f"{valor} debe tener proporciones de 0 a 1.")
    br = _cortes(v)
    m = LinearSegmentedColormap.from_list("r", _ROJOS)
    n = len(br) - 1
    pal = [to_hex(m(i / max(n - 1, 1))) for i in range(n)]
    baja = (s["precision"] == "baja").to_numpy() if "precision" in s else np.zeros(len(s), bool)
    if baja.any():
        fuente = "Rayado: estimación poco precisa (coeficiente de variación de 30 % o más)." + (f"\n{fuente}" if fuente else "")
    fig, ax, s = _base(s, titulo, subtitulo, fuente, "#EFEFEC")
    i = np.where(np.isnan(v), -1, np.clip(np.searchsorted(br, v, side="left") - 1, 0, n - 1))
    s.plot(ax=ax, color=[pal[k] if k >= 0 else "#BDBDBD" for k in i], edgecolor="white", linewidth=.7)
    ax.set(xlabel="", ylabel="")
    if baja.any():
        s[baja].plot(ax=ax, facecolor="none", edgecolor="#2B2B2B", hatch="////", linewidth=0)
        ax.set(xlabel="", ylabel="")
    f = lambda x: f"{100 * x:.10g}"
    ley = [Patch(color=c, label=f"{f(a)} a {f(z)} %") for c, a, z in zip(pal, br, br[1:])] + ([Patch(color="#BDBDBD", label="Sin dato")] if (i < 0).any() else [])
    ax.legend(handles=ley, title=leyenda, loc="lower left", frameon=False, fontsize=8.5, title_fontsize=8.5, alignment="left")
    return fig


_BRECHA = {(1, 1): "#E6E6E2", (2, 1): "#B3CBD1", (3, 1): "#5F9BAA", (1, 2): "#E5C39A", (2, 2): "#A9A28F", (3, 2): "#5A7F80", (1, 3): "#CC6A2B", (2, 3): "#94572F", (3, 3): "#3B3A36"}


def mapa_brecha(est, titulo=None, subtitulo=None, fuente=None):
    """Dos problemas en un mapa: falta de tubería (Censo 2020) e inseguridad hídrica."""
    from matplotlib.patches import Rectangle
    s = _unir(est, "inseguridad")
    c = ver("hwiseMX", "cobertura_mx")
    sin = (c["sin_agua_entubada"] * c["poblacion"]).groupby(c["cve_ent"]).sum() / c["poblacion"].groupby(c["cve_ent"]).sum()
    ter = lambda x: np.minimum(3, np.ceil(3 * x.rank() / x.notna().sum()))
    a, z = ter(s["cve_ent"].map(sin)), ter(pd.to_numeric(s["inseguridad"]))
    fig, ax, s = _base(s, titulo, subtitulo, fuente, "#F4F4F2")
    s.plot(ax=ax, color=["white" if q != q else _BRECHA[(int(p), int(q))] for p, q in zip(a, z)], edgecolor="white", linewidth=.7)
    ax.set(xlabel="", ylabel="")
    k = ax.inset_axes([.05, .1, .17, .17 * ax.get_position().width * fig.get_figwidth() / (ax.get_position().height * fig.get_figheight())])
    for (p, q), col in _BRECHA.items():
        k.add_patch(Rectangle((p, q), .95, .95, color=col))
    k.set_xlim(1, 4)
    k.set_ylim(1, 4)
    k.set_xticks([])
    k.set_yticks([])
    k.spines[:].set_visible(False)
    k.patch.set_alpha(0)
    k.set_xlabel("Más hogares\nsin tubería →", size=8)
    k.set_ylabel("Más inseguridad\nhídrica →", size=8)
    return fig


def mapa_interactivo(est, valor="inseguridad", leyenda="Hogares con inseguridad hídrica"):
    """Mapa para explorar en el cuaderno o guardar como página: mapa.save("mapa.html")."""
    necesita("folium")
    import folium
    s = _unir(est, valor)
    v = pd.to_numeric(s[valor]).to_numpy(float, na_value=np.nan)
    pc = lambda z: "sin dato" if z != z else f"{100 * z:.1f} %"
    pop = []
    for f, x in zip(s.to_dict("records"), v):
        t = f"<b>{f['nombre_estado']}</b><br>{leyenda}: <b>{pc(x)}</b>"
        if valor == "inseguridad" and "li" in f:
            t += f"<br>Intervalo de 95 %: {pc(f['li'])} a {pc(f['ls'])}"
        if "oculta" in f:
            t += f"<br>De ellos, con tubería: {pc(f['oculta'])}"
        if "precision" in f:
            t += f"<br>Precisión {f['precision']}, {num(f['n']) if f.get('n') == f.get('n') and 'n' in f else '0'} hogares"
        pop.append(t)
    g = s[["cve_ent", "nombre_estado", "geometry"]].assign(cifra=[pc(x) for x in v], popup=pop, v=v)
    m = folium.Map(location=[23.8, -102.3], zoom_start=5, min_zoom=4, tiles=None)
    folium.TileLayer("OpenStreetMap", name="Calles").add_to(m)
    from branca.colormap import LinearColormap
    br = _cortes(v)
    esc = LinearColormap(_ROJOS, vmin=100 * br[0], vmax=100 * br[-1], caption=leyenda + " (%)").to_step(index=[100 * x for x in br])
    folium.GeoJson(g, name=leyenda, control=False, style_function=lambda f: {"fillColor": "#BDBDBD" if f["properties"]["v"] is None else esc(100 * f["properties"]["v"]), "fillOpacity": .72, "color": "white", "weight": 1},
                   highlight_function=lambda f: {"weight": 2.5, "color": "#222222"}, tooltip=folium.GeoJsonTooltip(["nombre_estado", "cifra"], labels=False),
                   popup=folium.GeoJsonPopup(["popup"], labels=False)).add_to(m)
    esc.add_to(m)
    return m
