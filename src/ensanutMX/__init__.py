"""ENSANUT Continua 2020 a 2025: descargar, con nombres claros y respuestas en español.

    import ensanutMX as en
    h = en.agregar_hwise(en.leer_ensanut(2022))
"""
import base64
import os
import re
import time
import urllib.parse
import urllib.request
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

import encuestasMX as em
from encuestasMX import _base as b
from encuestasMX._leer import _reparar
from territorioMX._comun import ErrorMx, alto, avisar, como_lista, leer_json, num, pl, plano, ver, y_lista

__version__ = "0.5.2"
__all__ = ["ensanut_disponible", "buscar_ensanut", "descargar_ensanut", "leer_ensanut", "apilar_ensanut", "preguntas_ensanut", "agregar_hwise", "menciono", "guardar_ensanut", "ErrorMx"]
opciones = {"carpeta": None}
_NUEVAS = leer_json("ensanutMX", "nuevas_columnas")


def _anio(anio):
    a = como_lista(anio)
    if not a or not all(isinstance(x, (int, np.integer)) for x in a):
        alto("anio debe ser un año, como 2022.")
    mal = [x for x in a if not 2020 <= x <= 2025]
    if mal:
        alto(f"La ENSANUT Continua disponible va de 2020 a 2025; no hay {y_lista(mal)}.")
    return a


def ensanut_disponible(anio=None):
    """Qué tablas hay cada año."""
    d = pd.DataFrame(leer_json("ensanutMX", "tablas_ensanut"))
    return d if anio is None else d[d["anio"].isin(_anio(anio))].reset_index(drop=True)


def _tabla(anio, tabla):
    d = leer_json("ensanutMX", "tablas_ensanut")
    hay = [t for t, a in zip(d["tabla"], d["anio"]) if a == anio]
    t = plano(tabla.strip())
    t = {"residentes": "integrantes", "hogares": "hogar", "ninos": "menores", "personas": "integrantes"}.get(t, t)
    if t not in hay:
        import difflib
        cerca = difflib.get_close_matches(t, hay, 5, .6) or [h for h in hay if h.startswith(t[:4])]
        alto(f"La ENSANUT {anio} no tiene una tabla {tabla!r}.", f"{'Se parecen' if cerca else 'Algunas son'}: {y_lista(cerca or hay[:8])}. Todas en ensanut_disponible({anio}).")
    return t


# --- Descargar -----------------------------------------------------------------------------

_CARPETAS = [("indice de bienestar.*residentes", "bienestar_integrantes"), ("indice de bienestar", "bienestar"), ("informacion sobre el hogar", "hogar"), ("informacion sobre los residentes", "integrantes"),
             ("casa por casa", "salud_casa"), ("utilizadores", "utilizadores"), ("salud de adultos", "adultos"), ("salud de adolescentes", "adolescentes"), ("salud de (ninos|menores)", "menores"),
             ("antropometria", "antropometria"), ("actividad fisica.*ninos", "actividad_fisica_menores"), ("actividad fisica", "actividad_fisica_adultos"), ("consumo en preescolares", "frecuencia_preescolares"),
             ("consumo en escolares", "frecuencia_escolares"), ("frecuencia de consumo", "frecuencia_adultos"), ("revisita del recordatorio", "r24h_revisita"), ("recordatorio de 24", "r24h"),
             ("lactancia", "lactancia"), ("plomo", "plomo"), ("etiquetado", "etiquetado"), ("muestras sanguineas", "sangre")]
_ALIMENTOS = [("- alimentos", "_alimentos"), ("tortilla", "_tortillas"), ("suplementos", "_suplementos"), ("descripcion", "_descripcion"), ("obtencion", "_obtencion")]
_SANGRE = [(x, "_" + x) for x in ("diabetes", "covid", "hepatitis", "glucosa", "hemoglobina", "micronutrimentos")]


def _id_tabla(ruta):
    """Nombre corto a partir de las carpetas del INSP, que son más estables que el nombre del archivo."""
    p = plano(ruta.rpartition("/")[0])
    base = next((n for r, n in _CARPETAS if re.search(r, p)), "otra")
    u = p.rpartition("/")[2]
    extra = _ALIMENTOS if base in ("frecuencia_preescolares", "frecuencia_escolares", "frecuencia_adultos", "r24h", "r24h_revisita") else _SANGRE if base == "sangre" else []
    return base + next((n for r, n in extra if r in u), "")


def _pedir(url, cuerpo=None):
    r = urllib.request.Request(url, data=cuerpo, headers={"User-Agent": "ensanutMX (paquete de Python)"})
    for i in range(3):
        try:
            with urllib.request.urlopen(r, timeout=600) as f:
                return f.read()
        except OSError:
            if i == 2:
                return None
            time.sleep(2 * (i + 1))


def descargar_ensanut(anio, tabla="hogar", carpeta=None, otra_vez=False, mensajes=True):
    """Baja una tabla del sitio del INSP (una sola vez) y dice dónde quedó."""
    if len(_anio(anio)) != 1:
        alto("Descarga un año a la vez, o usa apilar_ensanut().")
    tabla = _tabla(anio, tabla)
    carpeta = Path(carpeta or opciones["carpeta"] or os.environ.get("ENSANUTMX_CARPETA") or em.carpeta_cache("ensanutMX"))
    carpeta.mkdir(parents=True, exist_ok=True)
    destino = carpeta / f"ensanut_{anio}_{tabla}.zip"
    if destino.exists() and not otra_vez:
        return destino
    url = f"https://ensanut.insp.mx/encuestas/ensanutcontinua{anio}/descargas.php"
    ayuda = f'Puedes bajarla a mano de {url} (columna csv) y leerla con leer_ensanut({anio}, "{tabla}", archivo="el_archivo.zip").'
    pagina = _pedir(url)
    if pagina is None:
        alto("El sitio de la ENSANUT no respondió.", ayuda)
    boton = None
    # Cada archivo es un botón cuyo nombre lleva la ruta en base64
    for n in re.findall(r"name='(ArchId[A-Za-z0-9+/=_-]+)'", pagina.decode("utf-8", "replace")):
        x = n[6:].rstrip("=")
        ruta = base64.b64decode(x + "=" * (-len(x) % 4)).decode("utf-8", "replace")
        if ruta.endswith(".csv.zip") and _id_tabla(ruta) == tabla:
            boton = n, ruta
            break
    if boton is None:
        alto(f"No encontré la tabla {tabla!r} en la página de {anio}. Quizá el INSP la movió.", ayuda)
    avisar(mensajes, "ℹ", f"Descargando {boton[1].rpartition('/')[2]} del INSP...")
    r = _pedir(url, (urllib.parse.quote(boton[0], safe="") + "=").encode())
    if r is None or r[:2] != b"PK":
        alto("La descarga no se completó.", ayuda)
    destino.write_bytes(r)
    avisar(mensajes, "✔", f"Guardé la ENSANUT {anio}, tabla {tabla} ({len(r) / 1e6:.1f} MB).")
    return destino


# --- Leer ----------------------------------------------------------------------------------

def _csv(crudo):
    import io
    linea = crudo.split(b"\n", 1)[0]
    d = pd.read_csv(io.BytesIO(crudo), dtype=str, sep=";" if linea.count(b";") > linea.count(b",") else ",", encoding="latin-1", keep_default_na=False, na_filter=False, index_col=False, low_memory=False)
    d.columns = [_reparar(c).replace("\ufeff", "").replace('"', "").strip().lower() for c in d.columns]
    d = d.loc[:, ~d.columns.duplicated()]
    sep = ";" if linea.count(b";") > linea.count(b",") else ","
    n = {}
    for c in d.columns:
        i, u = pd.factorize(d[c])
        # El archivo usa un espacio para lo que se saltó por pase
        n[c] = pd.Series(np.array([_reparar(v) or None for v in u] + [None], dtype=object)[i], index=d.index, dtype=object)
    o = pd.DataFrame(n)
    o.attrs["sep"] = sep
    return o


def _armar_dic(variable, etiqueta, tipo, cv, cx, ce):
    # "H0112 ¿Esta vivienda...": la clave repetida al inicio estorba. "8.a.3." también.
    desc = [re.sub(r"^\d[.][a-z][.][0-9A-Z.]*(ESP)?[.]? *", "", re.sub(r"^[Hh]\d[0-9A-Za-z_]*[.]? +", "", str(e or "")).strip()).strip() for e in etiqueta]
    e = []
    for v, t in zip(cx, ce):
        t = re.sub(r"^.*,,,, *", "", str(t or "")).replace("_", " ").strip()
        if re.fullmatch(r"¿.*\?", t):
            t = t[1:-1]
        elif t.endswith("?") and "¿" not in t:
            t = t.rstrip("?").strip()
        t = t[:1].upper() + t[1:]
        # "<ninguno>": 88 y 99 significan lo mismo en todo el cuestionario
        if t == "<ninguno>":
            t = {"88": "No responde", "888": "No responde", "99": "No sabe", "999": "No sabe"}.get(str(v).strip(), t)
        e.append(t)
    var = pd.DataFrame({"variable": [str(v).lower() for v in variable], "descripcion": [re.sub(" +", " ", x) for x in desc], "tipo": ["N" if t in ("number", "integer") else "C" for t in tipo], "rango": ""}, dtype=object)
    var["original"] = var["variable"]
    cod = pd.DataFrame({"variable": [str(v).lower() for v in cv], "valor": [str(v).strip() for v in cx], "etiqueta": e}, dtype=object)
    return var.drop_duplicates("variable").reset_index(drop=True), cod[cod["etiqueta"] != "<ninguno>"].reset_index(drop=True)


def _abrir(archivo):
    archivo = Path(archivo)
    if not archivo.exists():
        alto(f"No existe {archivo}.")
    ext = archivo.suffix.lower()
    if ext == ".zip":
        with zipfile.ZipFile(archivo) as z:
            f = {n: n for n in z.namelist() if "__MACOSX" not in n}
            base = [n for n in f if re.search(r"[.]csv$", n, re.I) and not re.search(r"_(valores|variables)[.]csv$", n, re.I)]
            if base:
                raiz = base[0][:-4]
                lee = lambda n: _csv(z.read(n))
                dic = (lee(raiz + "_variables.csv"), lee(raiz + "_valores.csv")) if {raiz + "_variables.csv", raiz + "_valores.csv"} <= set(f) else None
                return lee(base[0]), dic
            otro = [n for n in f if n.lower().endswith((".dta", ".sav"))]
            if not otro:
                alto("El zip no trae una base en csv, dta o sav.")
            import tempfile
            with tempfile.TemporaryDirectory() as t:
                return _abrir(z.extract(otro[0], t))
    if ext == ".csv":
        r = str(archivo)[:-4]
        v, k = Path(r + "_variables.csv"), Path(r + "_valores.csv")
        return _csv(archivo.read_bytes()), (_csv(v.read_bytes()), _csv(k.read_bytes())) if v.exists() and k.exists() else None
    if ext == ".dta":
        with pd.io.stata.StataReader(archivo, convert_categoricals=False) as r:
            d = r.read()
            et, vals, juegos = r.variable_labels(), r.value_labels(), dict(zip(d.columns, getattr(r, "_lbllist", [])))
        d.columns = [c.lower() for c in d.columns]
        cod = [(c.lower(), str(x), t) for c, j in juegos.items() if j in vals for x, t in vals[j].items()]
        return d, _armar_dic(d.columns, list(et.values()), ["number" if pd.api.types.is_numeric_dtype(t) else "string" for t in d.dtypes], *(zip(*cod) if cod else ((), (), ())))
    alto("Usa un archivo .zip, .csv o .dta.", "Para .sav instala pyreadstat, conviértelo a .csv y pásalo aquí.")


def _dic(par):
    if par is None or len(par) == 2 and "original" in getattr(par[0], "columns", []):
        return par
    v, k = par
    return _armar_dic(v["variable"], v["etiqueta"], v["tipo"], k["variable"], k["valor"], k["etiqueta"])


def _completar(var, cod, tabla, d):
    """Respuestas que el diccionario del INSP omite y que se comprobaron contra otras tablas."""
    cod = cod.copy()
    hay = set(var["variable"])
    tiene = set(cod["variable"])
    mas = []
    if tabla == "integrantes":
        par = set(zip(cod["variable"], cod["valor"]))
        pre = [x for x in (("h0317a", "0", "Ninguno"), ("h0303", "999", "No sabe")) if x[0] in hay and x[:2] not in par]
        cod = pd.concat([pd.DataFrame(pre, columns=["variable", "valor", "etiqueta"], dtype=object), cod], ignore_index=True)
        tiene |= {x[0] for x in pre}
    falta = lambda *x: [v for v in x if v in hay and v not in tiene]
    pon = lambda vs, vals: mas.extend((v, str(a), e) for v in vs for a, e in vals)
    pon(falta("sexo", "h0302", "sexo_j"), [(1, "Hombre"), (2, "Mujer")])
    r = falta(*[f"resultado_{i}" for i in range(1, 5)])
    if r:
        c = cod[(cod["variable"] == "completa") & cod["valor"].map(b.es_numero)]
        if len(c) > 1:
            c = c.drop_duplicates("valor")
            pon(r, [(0, "No hizo falta otra visita")] + [(v, re.sub(r" *[(]Favor de continuar[)]", "", e)) for v, e in zip(c["valor"], c["etiqueta"]) if v != "0"])
    if tabla == "adultos":
        pon(falta("h0406"), [(1, "Sí"), (2, "No, o no tuvo necesidad de salud")])
    if tabla == "utilizadores":
        pon(falta("uh0310_m"), list(zip([*range(1, 12), 99], ["IMSS", "ISSSTE", "ISSSTE estatal", "PEMEX", "Defensa", "Marina", "IMSS Bienestar", "Seguro privado", "Otra institución", "Ninguna",
                                                              "Tenía Seguro Popular en 2018 o usa centros de salud", "No sabe"])))
    # Marcas de 0 y 1: "seleccionado para...", "registro con..."
    m = [v for v, t in zip(var["variable"], var["descripcion"]) if re.search("^(selec|registro con|hogar (con|sin) disc)", plano(t)) and v not in tiene and v in d.columns]
    pon([v for v in m if d[v].notna().any() and set(b.numeros(d[v])[d[v].notna()]) <= {0.0, 1.0}], [(0, "No"), (1, "Sí")])
    cod = pd.concat([cod, pd.DataFrame(mas, columns=["variable", "valor", "etiqueta"], dtype=object)], ignore_index=True)
    # Columnas que pegan varias respuestas en un número: 12 es "1 y 2", 0609 es "06 y 09"
    jun = []
    for z, g in cod.groupby("variable", sort=False):
        if z not in d.columns or not ((z + "a" in d.columns and z + "b" in d.columns) or z in ("h0409", "a0207")):
            continue
        v = dict(zip(reversed(list(g["valor"])), reversed(list(g["etiqueta"]))))
        w = max([len(x) for x in v if x not in ("77", "88", "99")] or [0])
        if w not in (1, 2):
            continue
        for y in d[z].dropna().map(lambda q: str(int(q)) if isinstance(q, float) and q.is_integer() else str(q)).unique():
            if y in v or not y.isdigit() or len(y) <= w or len(y) % w:
                continue
            p = [y[i:i + w] for i in range(0, len(y), w)]
            if all(q in v for q in p) and all(int(a) < int(c) for a, c in zip(p, p[1:])):
                jun.append((z, y, " + ".join(v[q] for q in p)))
    return pd.concat([cod, pd.DataFrame(jun, columns=["variable", "valor", "etiqueta"], dtype=object)], ignore_index=True)


def _diseno_de(d, tabla):
    n = list(d.columns)
    una = lambda *v: next((x for x in v if x in n), None)
    upm, est = una("upm", "mi_upm"), una("est_sel", "est_var")
    fac = una("ponde_f") or next((x for x in n if re.match("(ponde|pondef|ponderador|w_)", x)), None)
    k = "folio_i" if tabla in ("hogar", "bienestar") else ", ".join(x for x in ("folio_i", "folio_int") if x in n)
    # En los cuestionarios de alimentos cada persona ocupa muchos renglones
    if re.search("_(alimentos|tortillas|suplementos|descripcion|obtencion)$", tabla):
        k += ", _renglon"
    ok = None not in (upm, est, fac)
    return upm, b.Ligero(encuesta="ensanut", familia="ensanut", tabla=tabla, unidad="hogares" if tabla == "hogar" else "personas", llaves=k, diseno=ok, upm="upm" if ok else None, estrato=est, factor=fac,
                         niveles="nacional, región, urbano y rural; por entidad, sólo al juntar 2020 a 2024", serie="ENSANUT Continua (desde 2020)", panel=False, validada=tabla == "hogar")


def _geografia(d, anio):
    una = lambda *v: next((x for x in v if x in d.columns), None)
    dos = lambda s, w: pd.Series([None if v != v else str(int(v)).zfill(w) for v in b.numeros(s)], index=d.index, dtype=object)
    e, m = una("entidad", "entidad1"), una("municipio", "municipio1")
    d["anio"] = anio
    if e:
        d["cve_ent"] = dos(d[e], 2)
        x = ver("territorioMX", "estados")
        d["estado"] = d["cve_ent"].map(dict(zip(x["cve_ent"], x["nombre_estado"])))
        if m:
            d["cvegeo"] = d["cve_ent"] + dos(d[m], 3)
        if "region" in d.columns:
            d = d.rename(columns={"region": "region_original"})
        r = leer_json("ensanutMX", "regiones_ensanut")
        d["region"] = pd.Categorical(d["cve_ent"].map({k: n for n, l in r.items() for k in l.split(",")}), list(r))
    if "estrato" in d.columns:
        t = ["Rural", "Urbano", "Metropolitano"]
        d["ambito"] = pd.Categorical([t[int(v) - 1] if v in (1, 2, 3) else None for v in b.numeros(d["estrato"])], t)
    return d


@lru_cache(maxsize=None)
def _pregunta(x):
    """El texto de una pregunta sin acentos ni signos, para compararlo entre años."""
    return re.sub(" +", " ", re.sub("[?¿\"]", " ", plano(str(x).replace("¿", " ")))).strip()


@lru_cache(maxsize=None)
def _nombres():
    return pd.DataFrame(leer_json("ensanutMX", "nombres_ensanut"))


def _nombrar(d, var, cod, anio, tabla):
    p = leer_json("ensanutMX", "patrones_ensanut").get(tabla, {})
    q = [_pregunta(t) for t in var["descripcion"]]
    v = list(var["variable"])
    cambios = {}
    for nuevo, patron in p.items():
        i = [j for j, t in enumerate(q) if v[j] in d.columns and v[j] not in cambios.values() and re.search(patron, t)]
        # Sólo si una pregunta coincide y nada más una; ante la duda se queda la clave
        if len(i) == 1 and nuevo not in d.columns:
            cambios[nuevo] = v[i[0]]
    # Las horas de cada día repiten la misma pregunta: se reconocen por la clave vecina
    for dia in [n for n in cambios if re.fullmatch("agua_(lunes|martes|miercoles|jueves|viernes|sabado|domingo)", n)]:
        k = re.sub("^h08a04", "h08a05", cambios[dia])
        if k in d.columns and k in v and "cuantas horas al dia" in q[v.index(k)]:
            cambios[dia + "_horas"] = k
    t = _nombres()
    t = t[(t["tabla"] == tabla) & (t["anio"] == anio)].drop_duplicates("clave")
    lista = {c: (n, _pregunta(x)) for c, n, x in zip(t["clave"], t["nombre"], t["pregunta"])}
    usados = set(cambios.values())
    for c, texto in zip(v, q):
        # Si el INSP cambió el texto, se queda la clave
        if c in lista and lista[c][1] == texto and c in d.columns and c not in usados:
            n = lista[c][0]
            cambios[f"{n}_{c}" if n in d.columns or n in cambios else n] = c
    ren = {c: n for n, c in cambios.items()}
    d = d.rename(columns=ren)
    var, cod = var.assign(variable=var["variable"].map(lambda x: ren.get(x, x))), cod.assign(variable=cod["variable"].map(lambda x: ren.get(x, x)))
    return d.drop(columns=[c for c in d.columns if c.startswith("nota") and d[c].nunique() < 2]), var, cod, len(cambios)


def leer_ensanut(anio, tabla="hogar", codificar=True, nombres="claros", archivo=None, carpeta=None, mensajes=True):
    """Descarga y lee una tabla, con nombres claros, respuestas en español, claves geográficas y su diseño muestral.

    nombres="originales" conserva las claves del INSP; codificar=False, los códigos.
    """
    if len(_anio(anio)) != 1:
        alto("Para juntar varios años usa apilar_ensanut().")
    if nombres not in ("claros", "originales"):
        alto("nombres debe ser claros u originales.")
    anio, tabla = int(como_lista(anio)[0]), _tabla(como_lista(anio)[0], tabla)
    d, dic = _abrir(archivo or descargar_ensanut(anio, tabla, carpeta, mensajes=mensajes))
    if dic is None:
        avisar(mensajes, "ℹ", "El archivo no trae diccionario; uso el del INSP.")
        dic = _abrir(descargar_ensanut(anio, tabla, carpeta, mensajes=mensajes))[1]
    var, cod = _dic(dic)
    cod = _completar(var, cod, tabla, d)
    # Sólo pasa a número lo que el diccionario llama numérico y se deja leer completo
    for v in var.loc[var["tipo"] == "N", "variable"]:
        if v in d.columns and d[v].dtype == object:
            i, u = pd.factorize(d[v])
            u = [str(x) for x in u]
            # En un archivo separado por ";" la coma es decimal; en uno separado por "," sólo puede ser de miles
            if any("," in x for x in u):
                if d.attrs.get("sep") != ",":
                    u = [x.replace(",", ".", 1) for x in u]
                elif all(re.fullmatch(r"-?\d{1,3}(,\d{3})*(\.\d+)?|-?\d*\.?\d+", x) for x in u):
                    u = [x.replace(",", "") for x in u]
            if all(b.es_numero(x) for x in u):
                d[v] = np.array([float(x) for x in u] + [np.nan])[i]
    d.attrs.pop("sep", None)
    upm, reg = _diseno_de(d, tabla)
    if upm == "mi_upm":
        d = d.rename(columns={"mi_upm": "upm"})
        var["variable"] = var["variable"].replace("mi_upm", "upm")
    d = _geografia(d.copy(), anio)
    avisar(mensajes, "✔", f"ENSANUT {anio}, tabla {tabla}: {num(len(d))} registros y {d.shape[1]} columnas.")
    if nombres == "claros":
        d, var, cod, n = _nombrar(d, var, cod, anio, tabla)
        avisar(mensajes, "✔", f"Puse nombre claro a {n} preguntas; preguntas_ensanut() dice qué es cada columna.")
    b.guardar_dic(d, var, cod)
    d.attrs["encuestasMX"] = b.Ligero(encuesta="ensanut", edicion=anio, tabla=tabla, trimestre=None, registro=reg)
    if codificar:
        d = em.codificar(d, mensajes=mensajes)
    else:
        avisar(mensajes, "ℹ", "Son los códigos originales. revisar_datos() busca errores y codificar() pone las respuestas.")
    return d


def preguntas_ensanut(datos, buscar=None):
    """Qué pregunta es cada columna, con su clave del INSP y sus respuestas."""
    x = em.consultar_diccionario(datos, buscar)
    v = datos.attrs["diccionario"]["variables"]
    o = dict(zip(v["variable"], v.get("original", v["variable"])))
    return pd.DataFrame({"variable": x["variable"], "clave_insp": x["variable"].map(o), "pregunta": x["descripcion"], "respuestas": x["respuestas"]})


def buscar_ensanut(palabras, tabla=None, anio=None, mensajes=True):
    """Busca una pregunta en todos los años y tablas, sin descargar nada."""
    w = plano(" ".join(como_lista(palabras))).split()
    if not w:
        alto("Escribe al menos una palabra.")
    n = _nombres()
    if anio is not None:
        n = n[n["anio"].isin(_anio(anio))]
    if tabla is not None:
        mal = [t for t in como_lista(tabla) if t not in set(_nombres()["tabla"])]
        if mal:
            alto(f"No hay una tabla llamada {y_lista(mal)}. Míralas en ensanut_disponible().")
        n = n[n["tabla"].isin(como_lista(tabla))]
    n = n[[all(z in t for z in w) for t in (a.replace("_", " ") + " " + _pregunta(q) for a, q in zip(n["nombre"], n["pregunta"]))]].copy()
    # hogar e integrantes tienen además nombres cortos puestos a mano
    for (t, a), g in n.groupby(["tabla", "anio"]):
        p = leer_json("ensanutMX", "patrones_ensanut").get(t)
        if p:
            x = _nombres()
            x = x[(x["tabla"] == t) & (x["anio"] == a)]
            q = [_pregunta(z) for z in x["pregunta"]]
            for nuevo, patron in p.items():
                i = [c for c, z in zip(x["clave"], q) if re.search(patron, z)]
                if len(i) == 1:
                    n.loc[(n["tabla"] == t) & (n["anio"] == a) & (n["clave"] == i[0]), "nombre"] = nuevo
    f = [(t, m, _rango(g["anio"]), g.sort_values("anio")["pregunta"].iloc[-1]) for (t, m), g in n.groupby(["tabla", "nombre"], sort=False)]
    out = pd.DataFrame(f, columns=["tabla", "nombre", "anios", "pregunta"]).sort_values("tabla", kind="stable").reset_index(drop=True)
    avisar(mensajes, "ℹ", f"{len(out)} {pl(len(out), 'pregunta', 'preguntas')} con “{' '.join(como_lista(palabras))}”.")
    return out


def _rango(a):
    a, g = sorted(set(a)), []
    for x in a:
        if g and x == g[-1][-1] + 1:
            g[-1].append(x)
        else:
            g.append([x])
    return y_lista(t for x in g for t in ([f"{x[0]} a {x[-1]}"] if len(x) > 2 else x))


# --- Varios años ----------------------------------------------------------------------------

def apilar_ensanut(anios=range(2021, 2025), tabla="hogar", todas=False, carpeta=None, mensajes=True):
    """Junta varios años con el ponderador dividido entre ellos, como lo hace el INSP. Con 2021 a 2024 ya se puede estimar por estado."""
    anios = sorted(set(_anio(list(anios) if not isinstance(anios, int) else anios)))
    if len(anios) < 2:
        alto("Para un solo año usa leer_ensanut().")
    L = [leer_ensanut(a, tabla, carpeta=carpeta, mensajes=False) for a in anios]
    regs = [b.marca(x)["registro"] for x in L]
    sin = [a for a, r in zip(anios, regs) if not r["diseno"]]
    if sin:
        alto(f"La tabla {tabla!r} no trae el diseño muestral en {y_lista(sin)}.")
    preg, claras = [], {"folio_i", "folio_int", "upm", "est_sel", "ponde_f", "ponde_f_anual", "estrato", "_edicion", *leer_json("ensanutMX", "patrones_ensanut").get(tabla, {}), *_NUEVAS}
    dics = [x.attrs["diccionario"] for x in L]
    for i, (x, r, a) in enumerate(zip(L, regs, anios)):
        v = dics[i]["variables"]
        preg.append({k: _pregunta(t)[:60] for k, t in zip(v["variable"], v["descripcion"])})
        claras |= {k for k, o in zip(v["variable"], v["original"]) if k != o}
        x = x.rename(columns={r["factor"]: "ponde_f", r["estrato"]: "est_sel"})
        w = b.numeros(x["ponde_f"])
        # La clave se deja como viene: la de la UPM urbana es la de su AGEB, y el cero inicial es el estado
        texto = lambda c, x=x, a=a: str(a) + " " + (x[c].astype(object).where(x[c].notna(), "").astype(str) if not pd.api.types.is_numeric_dtype(x[c]) else pd.Series(b.llaves_columna(x[c]), index=x.index).astype(str))
        L[i] = x.assign(ponde_f_anual=w, ponde_f=w / len(anios), upm=texto("upm"), est_sel=texto("est_sel"))
    cols = list(dict.fromkeys(c for x in L for c in x.columns)) if todas else [c for c in L[0].columns if all(c in x.columns for x in L)]
    # Una columna sin nombre claro es una clave, y la misma clave puede ser otra pregunta: se comparan sus textos
    fuera = [c for c in cols if c not in claras and len({p[c] for p in preg if c in p}) > 1]
    cols = [c for c in cols if c not in fuera]
    n = {}
    for c in cols:
        p = [x[c] if c in x.columns else pd.Series([None] * len(x), dtype=object) for x in L]
        if any(isinstance(s.dtype, pd.CategoricalDtype) for s in p):
            n[c] = _unir_respuestas(p)
        elif all(pd.api.types.is_numeric_dtype(s) or s.isna().all() for s in p):
            n[c] = np.concatenate([b.numeros(s) for s in p])
        else:
            n[c] = np.concatenate([s.astype(object).where(s.notna(), None).to_numpy(object) for s in p])
    out = pd.DataFrame(n)
    out["anio"] = out["anio"].astype(int)
    out["_edicion"] = out["anio"].astype(str)
    out = out.copy()
    reg = regs[-1].con(factor="ponde_f", estrato="est_sel", upm="upm")
    out.attrs["encuestasMX"] = b.Ligero(encuesta="ensanut", edicion=anios, tabla=_tabla(anios[-1], tabla), trimestre=None, registro=reg, codificada=True, apilada=True, olas=[str(a) for a in anios])
    v, k = (pd.DataFrame(dics[-1][z]) for z in ("variables", "codigos"))
    b.guardar_dic(out, v[v["variable"].isin(cols)], k[k["variable"].isin(cols)])
    if mensajes:
        avisar(True, "✔", f"Junté {len(anios)} años ({y_lista(anios)}): {num(len(out))} registros y {len(cols)} columnas en común.")
        avisar(True, "ℹ", f"Los ponderadores están divididos entre {len(anios)}: los totales son de un año promedio.")
        if fuera:
            avisar(True, "!", f"Dejé fuera {len(fuera)} {pl(len(fuera), 'clave que en otro año es', 'claves que en otro año son')} otra pregunta: {y_lista(fuera[:5])}{', entre otras' if len(fuera) > 5 else ''}.")
        if not {2021, 2022, 2023, 2024} <= set(anios):
            avisar(True, "!", "Para estimar por estado el INSP junta de 2020 o 2021 a 2024. Con estos años, usa regiones.")
    return out


def _unir_respuestas(p):
    """"Sí", "SI" y "sí." son la misma respuesta; se queda la redacción del año más reciente."""
    k = lambda x: re.sub("[^a-z0-9]", "", re.sub(r"[aeo]\([aeo]\)", "", plano(x)).replace("companer", "pareja").replace("percibieron", "perciben"))
    niv = {}
    for s in reversed(p):
        for x in (s.cat.categories if isinstance(s.dtype, pd.CategoricalDtype) else s.dropna().unique()):
            niv.setdefault(k(x), str(x))
    # El diccionario de algunos años corta las respuestas largas: "...cemento o concret"
    a = {}
    for q in niv:
        j = [z for z in niv if z.startswith(q) and len(z) > len(q)] if len(q) >= 40 else []
        a[q] = j[0] if len(j) == 1 else q
    cat = [niv[q] for q in niv if q in set(a.values())]
    v = np.concatenate([s.astype(object).where(s.notna(), None).to_numpy(object) for s in p])
    m = {x: niv[a[k(x)]] for x in pd.unique(v) if x is not None and x == x}
    return pd.Categorical([m.get(x) for x in v], cat)


# --- HWISE y otras --------------------------------------------------------------------------

def _califica(s):
    """De código (1 a 5, 88, 99) o de respuesta ("Nunca (0 veces...)") a 0-3."""
    def f(x):
        if x is None or x != x:
            return np.nan
        t = re.sub(r"[.]0+$", "", plano(x).strip())
        if t in ("88", "99", "", "na") or re.match("no (sabe|aplica|responde)", t):
            return np.nan
        for v, cod, ini in ((0, "1", "nunca"), (1, "2", "(raramente|rara vez)"), (2, "3", "a veces"), (3, "[45]", "(frecuentemente|siempre)")):
            if re.fullmatch(cod, t) or re.match(ini, t):
                return v
        alto(f"Hay respuestas de la HWISE que no reconozco: {x}.")
    s = s.astype(object)
    return s.map({x: f(x) for x in s.unique() if x is not None and x == x}).astype(float)


def agregar_hwise(hogares, version="12", mensajes=True):
    """Agrega el puntaje de la HWISE y si el hogar tiene inseguridad hídrica."""
    import hwiseMX
    version = str(version)
    if version not in ("12", "4"):
        alto("version debe ser 12 o 4.")
    a = b.marca(hogares, False)
    ed = como_lista(a["edicion"]) if a else []
    if 2020 in ed:
        alto("La ENSANUT 2020 no preguntó la escala HWISE.", "Sus claves h0801 a h0816 son de inseguridad alimentaria. La HWISE empieza en 2021.")
    item = list(hwiseMX.items_hwise()["item"])
    cols = next((c for c in ([f"hwise_{i}" for i in item], [f"h08{i:02d}" for i in range(1, 13)]) if set(c) <= set(hogares.columns)), None)
    if cols is None:
        alto("No encuentro las 12 preguntas de la HWISE.", 'Usa la tabla "hogar" de leer_ensanut().')
    t = pd.DataFrame({i: _califica(hogares[c]) for i, c in zip(item, cols)})
    r = hwiseMX.calcular_hwise(t, version=version, mensajes=mensajes)
    out = hogares.assign(**{c: r[c] for c in r.columns if c not in item})
    out.attrs = dict(hogares.attrs)
    if 2021 in ed and len(ed) > 1:
        avisar(mensajes, "!", "La pregunta 11 cambió de redacción en 2022: menciónalo si comparas 2021 con los demás años.")
    return out


def menciono(datos, pregunta, respuesta):
    """En preguntas de varias respuestas, quién mencionó una. Verdadero, falso, o vacío si no se le preguntó."""
    cols = [c for c in datos.columns if re.fullmatch(re.escape(pregunta) + r"(_resp_\d+)?", c)]
    if not cols:
        hay = list(dict.fromkeys(re.sub(r"_resp_\d+$", "", c) for c in datos.columns if re.search(r"_resp_\d+$", c)))
        alto(f"No hay una pregunta de varias respuestas llamada {pregunta!r}.", f"En esta tabla están, entre otras: {y_lista(hay[:6])}." if hay else None)
    r = plano(respuesta)
    m = np.column_stack([datos[c].astype(object).map({x: float(r in plano(x)) for x in datos[c].astype(object).dropna().unique()}).to_numpy(float, na_value=np.nan) for c in cols])
    if not (m == 1).any():
        avisar(True, "!", f"Nadie dio una respuesta que contenga “{respuesta}”. Revisa cómo está escrita.")
    return pd.Series(pd.array([None if np.isnan(f).all() else bool(np.nansum(f)) for f in m], dtype="boolean"), index=datos.index)


def guardar_ensanut(datos, archivo, mensajes=True):
    """Guarda la tabla en un CSV que Excel abre bien, con su diccionario al lado."""
    archivo = str(archivo)
    if not archivo.lower().endswith(".csv"):
        alto("El archivo debe terminar en .csv.")
    datos.to_csv(archivo, index=False, encoding="utf-8-sig")
    f = [archivo]
    if "diccionario" in datos.attrs:
        f.append(archivo[:-4] + "_diccionario.csv")
        preguntas_ensanut(datos).to_csv(f[1], index=False, encoding="utf-8-sig")
    avisar(mensajes, "✔", f"Guardé {num(len(datos))} registros en {f[0]}{' y su diccionario al lado' if len(f) > 1 else ''}.")
    return f
