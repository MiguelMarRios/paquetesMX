"""Sugerencias con Tab en Jupyter e IPython: encuestas, años, tablas, variables y respuestas."""
import re

import pandas as pd

from territorioMX._comun import avisar, leer_json, plano

from . import _base as b
from ._diseno import Diseno

_VARS = {"variable", "variables", "por", "denominador", "columnas", "preguntas", "ordinales"}
_FIRMAS = {}


def _firma(nombre):
    if not _FIRMAS:
        import importlib
        import inspect
        for m in ("encuestasMX", "ensanutMX", "atajosMX"):
            try:
                mod = importlib.import_module(m)
            except ImportError:
                continue
            for f in getattr(mod, "__all__", []):
                o = getattr(mod, f, None)
                if inspect.isfunction(o):
                    _FIRMAS.setdefault(f, list(inspect.signature(o).parameters))
    return _FIRMAS.get(nombre)


def _llamada(txt):
    """La llamada abierta donde está el cursor, y lo que se lleva escrito dentro de las comillas."""
    pila, com, ini, pal, i = [], "", 0, "", 0
    while i < len(txt):
        x = txt[i]
        if com:
            if x == "\\":
                i += 1
            elif x == com:
                com = ""
        elif x in "\"'":
            com, ini, pal = x, i + 1, ""
        elif x == "#":
            while i < len(txt) and txt[i] != "\n":
                i += 1
            pal = ""
        elif x in "([{":
            pila.append([x, pal, i + 1, []])
            pal = ""
        elif x in ")]}":
            if pila:
                pila.pop()
            pal = ""
        elif x == "," and pila:
            pila[-1][3].append(i)
            pal = ""
        else:
            pal = pal + x if re.match(r"[\w.]", x) else pal if x == " " and False else ""
        i += 1
    if not pila:
        return None
    # Una lista dentro de un argumento sigue siendo ese argumento
    while len(pila) > 1 and pila[-1][0] in "[(" and not pila[-1][1]:
        pila.pop()
    tipo, fn, desde, cortes = pila[-1]
    lim = [desde - 1, *cortes, len(txt)]
    args = [txt[a + 1:c].strip() for a, c in zip(lim, lim[1:])]
    nom, val = [], []
    for a in args:
        m = re.match(r"([A-Za-z_]\w*)\s*=(?!=)\s*(.*)$", a, re.S)
        nom.append(m[1] if m else "")
        val.append(m[2] if m else a)
    return {"tipo": tipo, "fn": fn.split(".")[-1], "duenio": fn.rpartition(".")[0], "nombres": nom, "valores": val, "comillas": bool(com), "parcial": txt[ini:] if com else pal, "antes": txt}


def _opciones(claves, temas, parcial):
    """Primero lo que empieza igual, luego lo que habla del tema."""
    p = plano(parcial).split()
    pares = [(str(c), "" if t is None else str(t)) for c, t in zip(claves, temas)]
    if not p:
        return pares
    uno = [x for x in pares if len(p) == 1 and plano(x[0]).startswith(p[0])]
    dos = [x for x in pares if x not in uno and all(re.search(rf"(^|[^a-z0-9]){re.escape(z)}", plano(x[0].replace("_", " ") + " " + x[1])) for z in p)]
    return uno + dos


def _corta(t, n=64):
    t = re.sub(r"^P?\d[\w.]*[.]? +", "", t).strip()
    return t if len(t) <= n else t[:24] + "… " + t[-(n - 26):]


def sugerir(texto, espacio=None):
    """[(opción, qué es)] para el código escrito hasta el cursor. espacio: las variables de la sesión."""
    f = _llamada(texto)
    if f is None:
        return []
    espacio = espacio or {}
    if f["tipo"] == "[":
        o = espacio.get(f["fn"]) if not f["duenio"] else None
        return _variables(o, f["parcial"]) if f["comillas"] and isinstance(o, pd.DataFrame) and o.attrs.get("encuestasMX") else []
    firma = _firma(f["fn"])
    if not f["fn"] or firma is None:
        return []
    libres = [a for a in firma if a not in f["nombres"]]
    posic = [i for i, n in enumerate(f["nombres"]) if not n]

    def valor(cual):
        if cual in f["nombres"]:
            v = f["valores"][f["nombres"].index(cual)]
        else:
            j = libres.index(cual) if cual in libres else 99
            v = f["valores"][posic[j]] if j < len(posic) else ""
        return v.strip().strip("\"'")
    k = len(f["valores"]) - 1
    arg = f["nombres"][k] or (libres[posic.index(k)] if posic.index(k) < len(libres) else "")
    p, com = f["parcial"], f["comillas"]
    da = lambda r, texto_=True: r if com else [(f'"{a}"', t) for a, t in r] if texto_ else r
    if com and arg in ("edicion", "trimestre", "anio"):
        return []
    r = b.registro()
    if f["fn"] in ("leer_encuesta", "marcar_encuesta", "encuestas_disponibles", "indicadores_disponibles", "encuesta_a_sql"):
        if arg == "encuesta":
            t, n = leer_json("encuestasMX", "temas_encuestas"), leer_json("encuestasMX", "nombres_encuestas")
            e = list(dict.fromkeys(r["encuesta"]))
            return da([(c, t[c]) for c, _ in _opciones(e, [f"{n[x]} {t[x]}" for x in e], p)])
        r = r[r["encuesta"] == valor("encuesta").lower()]
        if arg == "edicion":
            return [(str(x), "") for x in sorted(set(r["edicion"]), reverse=True) if str(x).startswith(p)]
        r = r[r["edicion"].astype(str) == valor("edicion")]
        if arg == "tabla":
            r = r.drop_duplicates("tabla")
            return da(_opciones(r["tabla"], r["unidad"], p))
        if arg == "trimestre":
            r = r[r["tabla"] == valor("tabla")] if valor("tabla") else r
            return [(t, "") for t in sorted({t for x in r["trimestres"] if x for t in x.split(",")}) if t.startswith(p)]
        return []
    if f["fn"] in ("leer_ensanut", "descargar_ensanut", "apilar_ensanut") and arg == "tabla":
        t = pd.DataFrame(leer_json("ensanutMX", "tablas_ensanut"))
        y = valor("anio")
        t = (t[t["anio"].astype(str) == y] if y in set(t["anio"].astype(str)) else t).drop_duplicates("tabla")
        return da(_opciones(t["tabla"], t["descripcion"], p))
    if arg == "indicador":
        i = pd.DataFrame(leer_json("encuestasMX", "indicadores"))
        a = _marca(espacio.get(valor(firma[0])))
        if a:
            i = i[(i["encuesta"] == a["encuesta"].split("_")[0]) & (i["tabla"] == a["tabla"])]
        return da(_opciones(i["indicador"], i["descripcion"], p))
    o = espacio.get(valor(firma[0]) if f["valores"] and firma else "")
    if _marca(o) is None:
        m = re.findall(r"leer_encuesta\(([^()]*)\)", f["antes"])
        o = _leida(m[-1]) if m else None
        if o is None:
            return []
    if arg == "filtro" and com:
        m = re.search(r"([A-Za-z_]\w*)\s*(==|!=|in)\s*\[?(?:[^\"'\]]*[\"'][^\"']*[\"']\s*,\s*)*[\"']([^\"']*)$", p)
        if m:
            return [(c, "") for c in _respuestas(o, m[1]) if plano(c).startswith(plano(m[3])) or plano(m[3]) in plano(c)]
        return _variables(o, re.search(r"\w*$", p)[0])
    return da(_variables(o, p)) if arg in _VARS else []


def _marca(o):
    return o.marca if isinstance(o, Diseno) else getattr(o, "attrs", {}).get("encuestasMX") if isinstance(o, pd.DataFrame) else o if isinstance(o, b.Ligero) else None


def _leida(args):
    a = [re.sub(r"^\w+\s*=\s*", "", x.strip()).strip("\"'") for x in args.split(",")]
    try:
        return b.Ligero(encuesta=a[0].lower(), edicion=int(a[1]), tabla=a[2].lower(), trimestre=int(a[3]) if len(a) > 3 and a[3].isdigit() else None)
    except (IndexError, ValueError):
        return None


def _dic(o):
    if isinstance(o, b.Ligero):
        return b.buscar_dic(o["encuesta"], o["edicion"], o["tabla"], o.get("trimestre"))
    return b.dic_de(o.datos if isinstance(o, Diseno) else o, False)


def _variables(o, parcial):
    d = _dic(o)
    t = dict(zip(d["variables"]["variable"], d["variables"]["descripcion"])) if d else {}
    cols = list(t) if isinstance(o, b.Ligero) else [str(c) for c in (o.datos if isinstance(o, Diseno) else o).columns]
    return _opciones(cols, [t.get(c, "") for c in cols], parcial)


def _respuestas(o, v):
    d = o.datos if isinstance(o, Diseno) else o
    if isinstance(d, pd.DataFrame) and v in d.columns:
        if isinstance(d[v].dtype, pd.CategoricalDtype):
            return [str(c) for c in d[v].cat.categories]
        return [str(c) for c in d[v].dropna().unique()[:60]]
    k = _dic(o)
    return [] if k is None else list(k["codigos"].loc[k["codigos"]["variable"] == v, "etiqueta"])


_estado = {"puesto": None}


def activar_sugerencias(encender=True, mensajes=True):
    """Enciende las sugerencias con Tab en JupyterLab, Jupyter, VS Code o IPython."""
    try:
        from IPython import get_ipython
        ip = get_ipython()
    except ImportError:
        ip = None
    if ip is None:
        return avisar(mensajes, "!", "Las sugerencias con Tab funcionan dentro de Jupyter o IPython.")
    lista = ip.Completer.custom_matchers
    if _estado["puesto"] in lista:
        lista.remove(_estado["puesto"])
    if not encender:
        return avisar(mensajes, "✔", "Tab vuelve a ser el de siempre.")
    from IPython.core.completer import SimpleCompletion, context_matcher

    @context_matcher(identifier="encuestasMX", priority=1000)
    def completar(ctx):
        try:
            lineas = ctx.full_text.split("\n")
            hasta = "\n".join(lineas[:ctx.cursor_line] + [lineas[ctx.cursor_line][:ctx.cursor_position]])
            r = sugerir(hasta, ip.user_ns)
            f = _llamada(hasta)
        except Exception:
            r = []
        if not r:
            return {"completions": [], "suppress": False}
        frag = f["parcial"]
        if f["comillas"] and (m := re.search(r"[\"']([^\"']*)$", frag)):
            frag = m[1]
        elif f["comillas"] and "filtro" in f["nombres"][-1:] + [""] or (f["comillas"] and re.search(r"[=<>&|]", frag)):
            frag = re.search(r"\w*$", frag)[0]
        return {"completions": [SimpleCompletion(text=a, type=_corta(t).replace(" ", "\u00a0") or "respuesta") for a, t in r[:400]], "matched_fragment": frag, "suppress": True, "ordered": True}
    lista.append(completar)
    _estado["puesto"] = completar
    avisar(mensajes, "✔", "Listo. Presiona Tab dentro de leer_encuesta(), estimar(), disenar() y las demás.")
