"""Registro de encuestas, diccionarios y la marca que lleva cada tabla."""
import re
from functools import lru_cache

import numpy as np
import pandas as pd

from territorioMX._comun import alto, avisar, leer_json, plano, vacio, y_lista, num


class Ligero(dict):
    """Un dict que pandas no copia cada vez que toca la tabla."""

    def __deepcopy__(self, memo):
        return self

    def __copy__(self):
        return self

    def con(self, **cambios):
        return Ligero({**self, **cambios})


# --- Registro ----------------------------------------------------------------------------

@lru_cache(maxsize=None)
def registro():
    r = pd.DataFrame(leer_json("encuestasMX", "registro"))
    r = r.astype(object)
    r = r.where(r.notna(), None)
    return r.astype({"edicion": int, "diseno": bool, "panel": bool, "validada": bool})


def encuestas_disponibles(encuesta=None):
    """Una fila por tabla: ediciones, unidad, llaves y variables del diseño muestral."""
    r = registro()
    if encuesta is not None:
        e = [x.lower() for x in ([encuesta] if isinstance(encuesta, str) else encuesta)]
        malas = [x for x in e if x not in set(r["encuesta"])]
        if malas:
            alto(f"No conozco {y_lista(malas)}.", f"Por ahora el paquete trae: {y_lista(r['encuesta'])}.")
        r = r[r["encuesta"].isin(e)]
    return r.reset_index(drop=True)


def rango_texto(x):
    x = sorted(set(int(v) for v in x))
    return f"{x[0]} a {x[-1]}" if len(x) > 6 and all(np.diff(x) == 1) else y_lista(x)


def resumen_encuestas():
    """Una fila por encuesta: de qué trata, qué ediciones hay y si trae diccionario."""
    r = registro()
    nombre, tema = leer_json("encuestasMX", "nombres_encuestas"), leer_json("encuestasMX", "temas_encuestas")
    con = set(variables_dic()["encuesta"].unique()) | {"ensanut"}
    return pd.DataFrame([{"encuesta": e, "nombre": nombre[e], "tema": tema[e], "ediciones": rango_texto(g["edicion"]),
                          "tablas": g["tabla"].nunique(), "diccionario": e in con} for e, g in r.groupby("encuesta", sort=False)])


def buscar_registro(encuesta, edicion, tabla, trimestre=None):
    r = registro()
    de = r[r["encuesta"] == encuesta]
    if de.empty:
        alto(f"No conozco la encuesta {encuesta!r}.", f"Disponibles: {y_lista(r['encuesta'])}.")
    f = de[(de["edicion"] == edicion) & (de["tabla"] == tabla)]
    if f.empty:
        alto(f"No tengo registrada la tabla {tabla!r} de la {encuesta.upper()} {edicion}.",
             f"Ediciones: {rango_texto(de['edicion'])}. Tablas: {y_lista(de['tabla'])}.")
    if len(f) > 1 or f["trimestres"].iloc[0] is not None:
        t = str(trimestre or 1)
        g = f[[t in str(x).split(",") for x in f["trimestres"]]]
        if g.empty:
            alto(f"No hay microdatos de la tabla {tabla!r} de la {encuesta.upper()} {edicion}, trimestre {t}.",
                 "En el segundo trimestre de 2020 el INEGI levantó la ETOE, por teléfono, que no es comparable." if encuesta == "enoe"
                 else f"Mira los trimestres de cada tabla con encuestas_disponibles({encuesta!r}).")
        f = g
    return Ligero(f.iloc[0].to_dict())


def marca(datos, obligatoria=True):
    a = getattr(datos, "attrs", {}).get("encuestasMX")
    if a is None and obligatoria:
        alto("No sé de qué encuesta es esta tabla.", "Léela con leer_encuesta() o márcala con marcar_encuesta(). Si la perdió al transformarla, usa marcar_encuesta() otra vez.")
    return a


def registro_de(a, tabla=None):
    if a.get("registro"):
        return a["registro"]
    if a.get("apilada"):
        a = a["base"]
    return buscar_registro(a["encuesta"], a["edicion"], tabla or a.get("diseno_de") or a["tabla"], a.get("trimestre"))


def llaves_de(reg):
    return [x.strip() for x in str(reg["llaves"]).split(",")]


def etiqueta_encuesta(a):
    nombre = leer_json("encuestasMX", "nombres_encuestas")[a["encuesta"]]
    if a.get("apilada"):
        return f"{nombre} {y_lista(a['olas'])}"
    if a["encuesta"] == "enoe" and a["edicion"] in (2020, 2021, 2022) and a.get("trimestre") != 1:
        nombre = "ENOEN"
    return f"{nombre} {a['edicion']}" + (f", trimestre {a['trimestre']}" if a.get("trimestre") else "")


def revisar_diseno(datos, reg):
    if reg["diseno"]:
        faltan = [v for v in (reg["upm"], reg["estrato"], reg["factor"]) if v not in datos.columns]
        if faltan:
            alto(f"La tabla no trae las variables del diseño muestral que esperaba: {y_lista(faltan)}.")


def marcar_encuesta(datos, encuesta, edicion, tabla, trimestre=None):
    """Le dice al paquete de qué encuesta es una tabla que leíste por tu cuenta."""
    encuesta, tabla = encuesta.lower(), tabla.lower()
    reg = buscar_registro(encuesta, edicion, tabla, trimestre)
    datos = datos.rename(columns=lambda c: str(c).lower())
    revisar_diseno(datos, reg)
    datos.attrs["encuestasMX"] = Ligero(encuesta=encuesta, edicion=int(edicion), tabla=tabla, trimestre=trimestre)
    return datos


# --- Diccionarios --------------------------------------------------------------------------

@lru_cache(maxsize=None)
def variables_dic():
    d = leer_json("encuestasMX", "dic_variables")
    return pd.DataFrame({k: pd.Categorical.from_codes(v["i"], [str(x) for x in v["n"]]) if k not in ("edicion", "codigos")
                         else np.array(v["n"], dtype=object)[v["i"]] for k, v in d.items()})


@lru_cache(maxsize=256)
def buscar_dic(encuesta, edicion, tabla, trimestre=None):
    """{"variables": tabla, "codigos": tabla, "aviso": texto} o None"""
    v = variables_dic()
    v = v[(v["encuesta"] == encuesta) & (v["tabla"] == tabla)]
    if v.empty:
        return None
    aviso = None
    if encuesta == "enoe":
        # El primer trimestre lleva el cuestionario ampliado y los demás, el básico
        hay = v[["edicion", "trimestre"]].drop_duplicates()
        hay = [(int(e), int(t)) for e, t in zip(hay["edicion"], hay["trimestre"])]
        if edicion < min(e for e, _ in hay):
            return None
        t = trimestre or 1
        mismos = [h for h in hay if (h[1] == 1) == (t == 1)] or hay
        e = min(mismos, key=lambda h: abs(h[0] + h[1] / 10 - edicion - t / 10))
        v = v[(v["edicion"] == e[0]) & (v["trimestre"] == str(e[1]))]
        if e[0] != edicion:
            aviso = f"{e[0]}, trimestre {e[1]}"
    else:
        v = v[v["edicion"] == edicion]
        if trimestre:
            v = v[v["trimestre"] == str(trimestre)]
        if v.empty:
            return None
    codigos = leer_json("encuestasMX", "dic_codigos")
    c = []
    for nombre, k in zip(v["variable"], v["codigos"]):
        if k is not None and k == k:
            c += [(nombre, *p.split("\x1f")[:2]) for p in codigos[int(k) - 1].split("\x1e")]
    c += [(n, x, "No especificado") for n, x in zip(v["variable"], v["ne"]) if x]
    variables = pd.DataFrame({k: v[k].astype(object).to_numpy() for k in ("variable", "descripcion", "tipo", "rango")})
    return {"variables": variables, "codigos": pd.DataFrame(c, columns=["variable", "valor", "etiqueta"], dtype=object), "aviso": aviso}


def dic_de(datos, obligatorio=True):
    propio = datos.attrs.get("diccionario")
    if propio is not None:
        return {"variables": pd.DataFrame(propio["variables"], dtype=object), "codigos": pd.DataFrame(propio["codigos"], dtype=object, columns=list(propio["codigos"])), "aviso": None}
    a = marca(datos, obligatorio)
    if a is None:
        return None
    if a.get("apilada"):
        a = a["base"]
    d = buscar_dic(a["encuesta"], a["edicion"], a["tabla"], a.get("trimestre"))
    if d is None and obligatorio:
        alto(f"No tengo el diccionario de la {etiqueta_encuesta(a)}, tabla {a['tabla']!r}.",
             "resumen_encuestas() dice qué encuestas traen diccionario. También puedes dar el tuyo con poner_diccionario().")
    return d


def guardar_dic(datos, variables, codigos):
    datos.attrs["diccionario"] = Ligero(variables={c: list(variables[c]) for c in variables.columns}, codigos={c: list(codigos[c]) for c in codigos.columns})
    return datos


def poner_diccionario(datos, variables, codigos):
    """Usa tu propio diccionario: variables(variable, descripcion) y codigos(variable, valor, etiqueta)."""
    if not {"variable", "descripcion"} <= set(variables.columns):
        alto("variables necesita las columnas variable y descripcion.")
    if not {"variable", "valor", "etiqueta"} <= set(codigos.columns):
        alto("codigos necesita las columnas variable, valor y etiqueta.")
    v = variables.reindex(columns=["variable", "descripcion", "tipo", "rango"]).fillna("").astype(str)
    c = codigos[["variable", "valor", "etiqueta"]].astype(str)
    if v["variable"].duplicated().any():
        alto("Hay variables repetidas en variables.")
    if c.duplicated(["variable", "valor"]).any():
        alto("Hay códigos repetidos para una misma variable.")
    return guardar_dic(datos.copy(), v, c)


def codigos_por_variable(d):
    return {k: (list(g["valor"]), list(g["etiqueta"])) for k, g in d["codigos"].groupby("variable", sort=False)}


def consultar_diccionario(datos, buscar=None):
    """Qué es cada columna y qué significa cada código. buscar= filtra por palabras, con o sin acentos."""
    d = dic_de(datos)
    r = {}
    for v, (val, et) in codigos_por_variable(d).items():
        t = [f"{a} = {b}" for a, b in zip(val, et)]
        r[v] = "; ".join(t[:12]) + (f"; y {len(t) - 12} más" if len(t) > 12 else "")
    out = d["variables"][["variable", "descripcion"]].copy()
    out["respuestas"] = [r.get(v, "") for v in out["variable"]]
    if buscar:
        p = plano(buscar).split()
        ok = [all(z in t for z in p) for t in (plano(" ".join(map(str, f))) for f in out.itertuples(index=False))]
        out = out[ok]
        if out.empty:
            avisar(True, "ℹ", f"Nada en el diccionario menciona “{buscar}”.")
    return out.reset_index(drop=True)


# --- Códigos -------------------------------------------------------------------------------

_COSA = "(edad|anos|parentesco|pais|mes|dia|grado|municipio|entidad federativa|renglon|lengua|lengua indigena|campo de formacion academica|ocupaciones|region|sexo)"
_NO_SABE = re.compile(r"^no (sabe|supo|responde|respondio|contesto|especificad[oa]|especifico|recuerda|quiso dar|quiso responder|quiso contestar)\b|^(ns|nr|ns/nr|n/e|ne)$"
                      rf"|^sin informacion$|^ignorad[oa]$|^{_COSA} no especificad[oa]s?\b|^no especificad[oa] (edad|anos)\b")
_NO_APLICA = re.compile(r"^no aplica\b|^blanco\b|^n/a$")


@lru_cache(maxsize=100_000)
def clase_especial(etiqueta):
    """'no_sabe', 'no_aplica' o ''. Las reglas son estrechas: "Hospitales no especificados" sí es una actividad."""
    e = plano(etiqueta)
    return "no_sabe" if _NO_SABE.search(e) else "no_aplica" if _NO_APLICA.search(e) else ""


_ENTERO = re.compile(r"^-?\d+(\.0+)?$", re.A)
_NUMERO = re.compile(r"^-?\d*\.?\d+([eE][-+]?\d+)?$", re.A)


def llave(v):
    """"01", 1 y 1.0 son el mismo código."""
    if v is None or v is pd.NA or v != v:
        return None
    s = str(v).strip()
    if s in ("", "NA", "."):
        return None
    if _ENTERO.match(s):
        s = s.split(".")[0]
        neg, s = s.startswith("-"), s.lstrip("-").lstrip("0") or "0"
        return ("-" if neg else "") + s
    return s


def llaves_columna(s):
    """La llave de cada renglón, sobre los valores distintos."""
    if isinstance(s.dtype, pd.CategoricalDtype):
        s = s.astype(object)
    cod, u = pd.factorize(s, use_na_sentinel=True)
    k = np.array([llave(v) for v in u] + [None], dtype=object)
    return k[cod]


def es_numero(v):
    return v is None or bool(_NUMERO.match(v))


def a_num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def es_medida(valores, etiquetas, presentes):
    """Una cantidad cuyo catálogo sólo trae códigos especiales, o etiquetas que repiten el número."""
    sp = [clase_especial(e) != "" for e in etiquetas]
    esp = {v for v, s in zip(valores, sp) if s}
    v = [x for x, s in zip(valores, sp) if not s]
    e = [x for x, s in zip(etiquetas, sp) if not s]
    pres = [x for x in presentes if x is not None and x not in esp]
    if not all(es_numero(x) for x in pres):
        return False
    if not v:
        return True
    if len(v) > 5:
        rep = 1 - len(set(e)) / len(e)
        anos = np.mean([bool(re.search(r"\banos?\b", plano(x))) and not re.search(r"\d", x) for x in e])
        if rep > .7 or anos > .7:
            return True
        if np.mean([a_num(re.sub(r"\D", "", b)) == a_num(a) for a, b in zip(v, e)]) > .5:
            return True
    return len(pres) > 10 and np.mean([x in set(v) for x in pres]) < .3


def intocables(datos):
    """Llaves, diseño y claves geográficas nunca se codifican."""
    x = {"cve_ent", "cve_mun", "cvegeo", "ent", "mun", "ubica_geo", "entidad", "municipio", "folio_i", "folio_int"}
    a = marca(datos, False)
    if a is not None:
        try:
            reg = registro_de(a, None if a.get("apilada") else a["tabla"])
            x |= {*llaves_de(reg), reg["upm"], reg["estrato"], reg["factor"]}
        except ValueError:
            pass
    return x | {c for c in datos.columns if re.match(r"^_|^(fac|ponde)(_|$)|^factor", str(c))}


def a_numero(s, nombre):
    """La columna como número; se detiene si trae textos."""
    if pd.api.types.is_bool_dtype(s):
        return s.astype(float).to_numpy(float, na_value=np.nan)
    if isinstance(s.dtype, pd.CategoricalDtype):
        s = s.astype(object)
    if pd.api.types.is_numeric_dtype(s):
        return s.to_numpy(float, na_value=np.nan)
    y = pd.to_numeric(s, errors="coerce").to_numpy(float, na_value=np.nan)
    vacias = np.array([vacio(v) for v in s.array]) if np.isnan(y).any() else np.zeros(len(y), bool)
    if (np.isnan(y) & ~vacias).any():
        alto(f"La variable {nombre} no es numérica.", "Para una proporción conviértela antes en verdadero y falso, por ejemplo: d['mujer'] = d['sexo'] == '2'.")
    return y


def numeros(s):
    """Como as.numeric() de R: lo que no es número queda vacío."""
    if isinstance(s.dtype, pd.CategoricalDtype):
        s = s.astype(object)
    return pd.to_numeric(s, errors="coerce").to_numpy(float, na_value=np.nan)


def numero_seguro(s, nombre):
    """La columna como número. Se detiene ante "1,250.4" en vez de dejarlo vacío: así se pierden los ponderadores."""
    s = pd.Series(s)
    if isinstance(s.dtype, pd.CategoricalDtype):
        s = s.astype(object)
    if pd.api.types.is_numeric_dtype(s):
        y = s.to_numpy(float, na_value=np.nan)
    else:
        t = s.map(lambda v: v.strip() if isinstance(v, str) else v)
        y = pd.to_numeric(t, errors="coerce").to_numpy(float, na_value=np.nan)
        mal = np.isnan(y) & ~np.array([llave(v) is None for v in t.array], bool)
        if mal.any():
            k = int(mal.sum())
            alto(f"La columna {nombre} trae {num(k)} {'valor' if k == 1 else 'valores'} que no se pueden leer como número, como {t[mal].iloc[0]!r}.",
                 "Revisa la coma decimal o de miles. revisar_datos() y corregir_datos() ayudan.")
    if np.isinf(y).any():
        alto(f"La columna {nombre} trae valores infinitos.")
    return y


def clave_municipal(s):
    """Municipio de 5 dígitos desde ubica_geo, que en ediciones viejas trae 9 (con localidad)."""
    n = numeros(s)
    largo = 9 if np.nanmax(np.r_[0, n]) > 99999 or any(isinstance(v, str) and len(v.strip()) > 5 for v in s.array) else 5
    return pd.Series([None if v != v else str(int(v)).zfill(largo)[:5] for v in n], index=s.index, dtype=object)
