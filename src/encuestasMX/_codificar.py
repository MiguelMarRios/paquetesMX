"""Cambiar códigos por respuestas, y revisar y corregir los datos."""
import re
import sys

import numpy as np
import pandas as pd

from territorioMX._comun import alto, avisar, exige_tabla, lista_corta, num, pl, plano, vacio, y_lista

from . import _base as b


def _ajeno(raro, hay):
    """Si casi ningún valor está en el catálogo, el catálogo es de otra cosa."""
    return raro > .5 * hay


def _catalogo(cod, v):
    """Valores (como llave) y etiquetas, sin repetir."""
    d = {}
    for x, e in zip(*cod[v]):
        k = b.llave(x)
        if k is not None:
            d.setdefault(k, e)
    return d


def codificar(datos, variables=None, no_respuesta="vacio", mensajes=True):
    """Pone la respuesta en lugar del código, con el diccionario del INEGI.

    "No sabe" y "no aplica" quedan vacíos; con no_respuesta="conservar" se quedan como respuesta.
    """
    if no_respuesta not in ("vacio", "conservar"):
        alto("no_respuesta debe ser vacio o conservar.")
    d = b.dic_de(datos)
    if variables is not None:
        variables = [variables] if isinstance(variables, str) else list(variables)
        faltan = [v for v in variables if v not in datos.columns]
        if faltan:
            alto(f"Estas columnas no están en los datos: {y_lista(faltan)}.")
    if d["aviso"]:
        avisar(mensajes, "ℹ", f"Uso el diccionario de la ENOE de {d['aviso']}, el más cercano con el mismo cuestionario.")
    fuera = b.intocables(datos)
    en = [v for v in (variables or datos.columns) if v not in fuera]
    tipo = dict(zip(d["variables"]["variable"], d["variables"]["tipo"]))
    cod = b.codigos_por_variable(d)
    nuevas, log, ceros = {}, [], []
    quita = no_respuesta == "vacio"
    for v in en:
        x = datos[v]
        if v not in tipo or isinstance(x.dtype, pd.CategoricalDtype) or pd.api.types.is_bool_dtype(x):
            continue
        texto = not pd.api.types.is_numeric_dtype(x)
        i, u = pd.factorize(x)
        k = [b.llave(z) for z in u]
        n = np.bincount(i[i >= 0], minlength=len(k))
        cuenta = lambda f: int(sum(c for z, c in zip(k, n) if z is not None and f(z)))
        poner = lambda valores, tipo_: pd.Series(np.append(np.array(valores, dtype=tipo_), np.nan if tipo_ is float else -1)[i], index=x.index)
        if v not in cod:
            # Sin códigos: sólo pasa a número si el diccionario dice que lo es
            if texto and tipo[v] == "N" and all(b.es_numero(z) for z in k):
                nuevas[v] = poner([b.a_num(z) for z in k], float)
            log.append((v, "sin códigos", 0, 0, 0))
            continue
        c = _catalogo(cod, v)
        medida = b.es_medida(list(c), list(c.values()), list(dict.fromkeys(k)))
        esp = {z: b.clase_especial(e) for z, e in c.items()}
        if medida and esp.get("0") == "no_aplica":
            # Un 0 "No aplica" en una cantidad mezcla a quien tiene cero con a quien no se le preguntó
            esp["0"] = ""
        if not medida and _ajeno(cuenta(lambda z: z not in c), cuenta(lambda z: True)):
            log.append((v, "sin códigos", 0, 0, 0))
            continue
        # Un 0 sin explicación cuando las respuestas empiezan en 1: a esa persona no le tocó la pregunta
        if not medida and "0" not in c and "1" in c and "0" in k:
            c["0"], esp["0"] = "No aplica (0 sin explicación en el diccionario)", "no_aplica"
            ceros.append(v)
        ns, na = cuenta(lambda z: esp.get(z) == "no_sabe"), cuenta(lambda z: esp.get(z) == "no_aplica")
        raros = [] if medida else [z for z in dict.fromkeys(k) if z is not None and z not in c]
        if medida:
            nuevas[v] = poner([float("nan") if quita and esp.get(z) else b.a_num(z) for z in k], float)
        else:
            usar = [z for z in c if not (quita and esp[z])]
            rep = pd.Series(list(c.values())).duplicated(keep=False)
            et = {z: f"{e} ({z})" if r else e for (z, e), r in zip(c.items(), rep)}
            et.update({z: f"Código {z} (no está en el diccionario)" for z in raros})
            niv = usar + raros
            # En catálogos largos (ocupaciones, municipios) sólo quedan los que aparecen
            if len(niv) > 40:
                niv = [z for z in niv if z in set(k)]
            pos = {z: j for j, z in enumerate(niv)}
            nuevas[v] = pd.Series(pd.Categorical.from_codes(np.append([pos.get(z, -1) for z in k], -1).astype(int)[i], [et[z] for z in niv]), index=x.index)
        log.append((v, "cantidad" if medida else "respuestas", ns, na, cuenta(lambda z: z in set(raros))))
    out = datos.assign(**nuevas) if nuevas else datos.copy()
    out.attrs = dict(datos.attrs)
    a = b.marca(datos, False)
    if a is not None:
        out.attrs["encuestasMX"] = a.con(codificada=True)
    log = pd.DataFrame(log, columns=["variable", "tipo", "no_sabe", "no_aplica", "desconocidos"])
    out.attrs["codificacion"] = b.Ligero({c: log[c].tolist() for c in log})
    if mensajes:
        r, m = int((log["tipo"] == "respuestas").sum()), int((log["tipo"] == "cantidad").sum())
        avisar(True, "✔", f"Codifiqué {r} {pl(r, 'variable', 'variables')} con sus respuestas" + (f" y dejé {m} como cantidades" if m else "") + ".")
        if quita and log["no_sabe"].sum():
            s = log[log["no_sabe"] > 0].sort_values("no_sabe", ascending=False, kind="stable")
            avisar(True, "ℹ", f"{num(s['no_sabe'].sum())} respuestas “no sabe” o “no especificado” quedaron vacías; las que más: "
                   + y_lista(f"{f.variable} ({num(f.no_sabe)})" for f in s.head(4).itertuples()) + ".")
        if ceros:
            avisar(True, "ℹ", f"{len(ceros)} {pl(len(ceros), 'variable trae', 'variables traen')} un 0 que el diccionario no explica: {lista_corta(ceros)}. "
                   "Lo tomé como “no aplica”, que es como el INEGI suele marcar a quien no le toca la pregunta.")
        s = log[log["desconocidos"] > 0]
        if len(s):
            avisar(True, "!", f"{len(s)} {pl(len(s), 'variable trae', 'variables traen')} códigos que no están en el diccionario: {lista_corta(s['variable'])}. Los conservé señalados.")
    return out


def exige_crudos(datos, funcion):
    a = b.marca(datos, False)
    if a is not None and a.get("codificada"):
        alto(f"{funcion}() necesita los códigos originales y esta tabla ya está codificada.", f"Usa {funcion}() antes de codificar(), o vuelve a leer la tabla.")


# --- Revisar -------------------------------------------------------------------------------

_ROTO = re.compile("Ã[\u0080-\u00bf\u2018-\u203a]|Â[\u00a0-\u00bf]|\ufffd")
_ANCHO = {"cvegeo": 5, "ubica_geo": 5, "cve_mun": 3, "mun": 3, "municipio": 3, "cve_ent": 2, "ent": 2, "entidad": 2}


def _limpio(x):
    return re.sub("^[\ufeff\"' ]+|[\"' ]+$", "", str(x))


def _escala(c):
    """Escala ordenada: un 99 pesaría como si fuera respuesta."""
    return sum(bool(re.match(r"(nunca|rara|a veces|casi|siempre|frecuente|poco|algo|mucho|nada|muy )", plano(e))) for e in c.values()) >= 3


def revisar_datos(datos, variables=None, mensajes=True):
    """Busca errores sin tocar nada: factores raros, llaves repetidas, claves sin cero, acentos rotos y códigos especiales."""
    exige_tabla(datos)
    a, d, r = b.marca(datos, False), b.dic_de(datos, False), []

    def pon(tipo, gravedad, variable, problema, casos, ejemplo, propuesta, corregible=True):
        r.append((tipo, gravedad, variable, problema, int(casos), str(ejemplo), propuesta, corregible))

    en = list(datos.columns) if variables is None else [v for v in ([variables] if isinstance(variables, str) else variables) if v in datos.columns]
    sucios = [c for c in datos.columns if str(c) != _limpio(c)]
    if sucios and variables is None:
        pon("nombre", "leve", "(nombres)", "Nombres de columna con espacios, comillas o marcas invisibles", len(sucios), repr(sucios[0]), "Limpiarlos")
    reg = None
    if a is not None:
        try:
            reg = b.registro_de(a)
        except ValueError:
            pass
    fac = [v for v in en if (reg and reg["diseno"] and v == reg["factor"]) or re.match(r"(factor|fac|ponde)(_|$)", str(v), re.I)]
    for v in fac:
        _factor(datos[v], v, pon)
    if reg and a["tabla"] not in ("ingresos", "tmod_vic"):
        k = b.llaves_de(reg)
        if a["encuesta"] == "enoe":
            k += [c for c in ("tipo", "mes_cal") if c in datos.columns]
        if a.get("apilada"):
            k.append("_edicion")
        if all(c in datos.columns for c in k):
            dup = datos.duplicated(k, keep=False)
            if dup.any():
                pon("duplicado", "grave", " + ".join(k), "Renglones con la misma llave: la tabla está repetida o mal unida", dup.sum(),
                    "-".join(map(str, datos.loc[dup, k].iloc[0])), "Quitar sólo los renglones idénticos; los demás, revísalos tú")
    cod = b.codigos_por_variable(d) if d else {}
    no = b.intocables(datos)
    for v in en:
        x = datos[v]
        cat = isinstance(x.dtype, pd.CategoricalDtype)
        if cat:
            u, n = list(x.cat.categories), np.bincount(x.cat.codes[x.cat.codes >= 0], minlength=len(x.cat.categories))
        else:
            i, u = pd.factorize(x)
            n = np.bincount(i[i >= 0], minlength=len(u))
        cuenta = lambda f: int(sum(c for z, c in zip(u, n) if f(z)))
        if v in _ANCHO:
            w = _ANCHO[v]
            corta = lambda z: re.fullmatch(r"\d+", str(z).strip()) and len(str(z).strip()) in ((4,) if w == 5 else range(w))
            if cuenta(corta):
                ej = next(z for z in u if corta(z))
                pon("cero", "media", v, f"Claves sin el cero inicial (deben tener {w} dígitos)", cuenta(corta), ej, f"Escribir {str(ej).strip().zfill(w)}")
        for tipo, grav, f, prob, prop in (
                ("acentos", "media", lambda z: isinstance(z, str) and bool(_ROTO.search(z)), "Acentos rotos: el archivo se leyó con otra codificación", "Repararlos"),
                ("espacios", "leve", lambda z: isinstance(z, str) and z != z.strip() and z.strip() != "", "Espacios de sobra: “Sí” y “Sí ” se contarían aparte", "Quitarlos")):
            if any(f(z) for z in u):
                ej = next(z for z in u if f(z))
                pon(tipo, grav, v, prob, cuenta(f), repr(ej[:40]) if tipo == "espacios" else ej[:40], prop, not any(isinstance(z, str) and "\ufffd" in z for z in u))
        if v not in cod or v in no or cat or pd.api.types.is_bool_dtype(x):
            continue
        c = _catalogo(cod, v)
        k = {z: b.llave(z) for z in u}
        hay, raro = cuenta(lambda z: k[z] is not None), cuenta(lambda z: k[z] is not None and k[z] not in c)
        medida = b.es_medida(list(c), list(c.values()), list(dict.fromkeys(k.values())))
        if not medida and _ajeno(raro, hay):
            continue
        esp = {z: b.clase_especial(e) for z, e in c.items()}
        if medida and esp.get("0") == "no_aplica":
            z0 = cuenta(lambda z: k[z] == "0")
            if z0:
                pon("cero_dudoso", "media", v, "0 etiquetado “No aplica” en una cantidad: puede mezclar a quien tiene cero con a quien no se le preguntó", z0,
                    "0 = No aplica", "Decide tú a quién incluir, por ejemplo filtrando por edad", False)
            esp["0"] = ""
        for que in ("no_sabe", "no_aplica"):
            m = cuenta(lambda z: esp.get(k[z]) == que)
            if m:
                pon(que, "grave" if medida or _escala(c) else "media" if que == "no_sabe" else "leve", v,
                    "“No sabe” o “no especificado” guardado como un código: entraría a los cálculos" if que == "no_sabe" else "“No aplica” guardado como un código: la pregunta no le tocaba a esos casos",
                    m, y_lista(f"{k[z]} = {c[k[z]]}" for z in u if esp.get(k[z]) == que), "Dejarlos vacíos")
        if raro and not medida:
            pon("catalogo", "media", v, "Códigos que no están en el diccionario", raro, y_lista([k[z] for z in u if k[z] is not None and k[z] not in c][:4]),
                "Dejarlos vacíos, si confirmas que son errores de captura")
    out = pd.DataFrame(r, columns=["tipo", "gravedad", "variable", "problema", "casos", "ejemplo", "propuesta", "corregible"])
    if len(out):
        out["_g"] = out["gravedad"].map({"grave": 0, "media": 1, "leve": 2})
        out["_t"] = pd.factorize(out["tipo"])[0]
        out = out.sort_values(["_g", "_t", "casos"], ascending=[True, True, False], kind="stable").drop(columns=["_g", "_t"])
    out = out.reset_index(drop=True)
    out.insert(0, "id", np.arange(1, len(out) + 1))
    if mensajes:
        _mostrar(out, len(datos))
        if d is None:
            avisar(True, "ℹ", "Sin diccionario no puedo revisar los códigos de respuesta. Ver poner_diccionario().")
    return out


def _mostrar(x, n):
    if x.empty:
        return avisar(True, "✔", f"No encontré problemas en {num(n)} registros.")
    for (_, g, p), s in x.groupby(["tipo", "gravedad", "problema"], sort=False):
        ids = list(s["id"])
        rango = f"{ids[0]}:{ids[-1]}" if len(ids) > 1 and ids[-1] - ids[0] == len(ids) - 1 else ", ".join(map(str, ids))
        avisar(True, {"grave": "✖", "media": "!", "leve": "ℹ"}[g], f"[{rango}] {p}" + (f" ({len(s)} variables)" if len(s) > 1 else ""))
        f = s.iloc[0]
        print("   ", lista_corta([f"{v} ({num(c)})" for v, c in zip(s["variable"], s["casos"])], 6) + (f". Ejemplo: {f['ejemplo']}" if f["ejemplo"] else ""))
        print("   ", ("Se puede corregir" if f["corregible"] else "No se corrige solo") + f": {f['propuesta']}.")
    c = list(x.loc[x["corregible"], "id"][:2])
    if c:
        print(f'Corrige con corregir_datos(datos, "todo"), o por número: corregir_datos(datos, {[int(i) for i in c]}).')


def _factor(x, v, pon):
    if isinstance(x.dtype, pd.CategoricalDtype):
        x = x.astype(object)
    if not pd.api.types.is_numeric_dtype(x):
        y = x.astype(object).where(x.notna(), "").astype(str).str.strip()
        coma = y.str.fullmatch(r"\d+,\d+")
        if coma.any():
            ej = y[coma].iloc[0]
            pon("coma", "grave", v, "Factor con coma decimal: Python no lo lee como número", coma.sum(), ej, f"Cambiarla por punto ({ej.replace(',', '.')})")
            y = y.where(~coma, y.str.replace(",", ".", n=1))
        texto = (y != "") & ~y.map(b.es_numero)
        if texto.any():
            pon("factor", "grave", v, "Factor que no es un número", texto.sum(), y[texto].iloc[0], "Vuelve a leer el archivo original", False)
        x = pd.to_numeric(y, errors="coerce")
    w = x.to_numpy(float, na_value=np.nan)
    malo = ~(w > 0)
    if malo.any() and not malo.all():
        pon("factor", "media", v, "Factor vacío o en cero: esos casos no representan a nadie", malo.sum(), "", "Ninguna: disenar() los deja fuera y lo avisa", False)
    ok = w[~malo]
    if len(ok) > 20:
        ref = np.median(ok)
        lejos = ok[(ok > 1000 * ref) | (ok < ref / 1e5)]
        if len(lejos):
            pon("factor", "grave", v, "Factores miles de veces mayores o menores que el resto: probablemente perdieron el punto decimal", len(lejos), f"{lejos[0]:,.15g}",
                "Vuelve a leer el archivo original; adivinar dónde iba el punto no es seguro", False)


# --- Corregir ------------------------------------------------------------------------------

def corregir_datos(datos, cuales=None, mensajes=True):
    """Aplica las correcciones que elijas: "todo", o los números de revisar_datos(). Sin cuales=, pregunta una por una."""
    rev = revisar_datos(datos, mensajes=False)
    if rev.empty:
        avisar(mensajes, "✔", "No hay nada que corregir.")
        return datos
    se = rev[rev["corregible"]]
    if cuales is None:
        if not (sys.stdin and sys.stdin.isatty()) and "ipykernel" not in sys.modules:
            alto("Dime qué corregir.", 'Usa cuales="todo" o los números de revisar_datos().')
        cuales = _preguntar(se)
    elif isinstance(cuales, str) and cuales == "todo":
        # Los códigos fuera de catálogo pueden ser válidos: sólo se borran si se piden por número
        cuales = list(se.loc[se["tipo"] != "catalogo", "id"])
    else:
        cuales = [int(cuales)] if np.isscalar(cuales) else [int(c) for c in cuales]
        malos = [c for c in cuales if c not in set(rev["id"])]
        if malos:
            alto(f"No hay problemas con el número {y_lista(malos)}. Ve la lista con revisar_datos().")
        fijos = [c for c in cuales if c not in set(se["id"])]
        if fijos:
            avisar(True, "!", f"Estos no tienen corrección segura y los dejo igual: {y_lista(fijos)}.")
    hacer = se[se["id"].isin(cuales)]
    hacer = hacer.assign(_o=hacer["tipo"].map({"nombre": 2, "duplicado": 1}).fillna(0)).sort_values("_o", kind="stable").drop(columns="_o")
    out = datos.copy()
    d = b.dic_de(datos, False)
    cod = b.codigos_por_variable(d) if d else {}
    for f in hacer.itertuples():
        out = _aplicar(out, f.tipo, f.variable, cod)
    out.attrs = dict(datos.attrs)
    previas = datos.attrs.get("correcciones") or {}
    cols = ["variable", "problema", "casos", "ejemplo", "propuesta"]
    out.attrs["correcciones"] = b.Ligero({c: list(previas.get(c, [])) + hacer[c].tolist() for c in cols})
    if mensajes:
        n = len(hacer)
        if n:
            avisar(True, "✔", f"{n} {pl(n, 'corrección aplicada', 'correcciones aplicadas')}: {num(hacer['casos'].sum())} valores. El detalle está en ver_correcciones().")
        q = rev[~rev["id"].isin(hacer["id"])]
        if len(q):
            avisar(True, "!", f"{len(q)} {pl(len(q), 'problema quedó', 'problemas quedaron')} sin corregir: {lista_corta(q['variable'], 5)}.")
    return out


def _preguntar(se):
    si = []
    for p, s in se.groupby("problema", sort=False):
        print(f"\n! {p}\n  En {lista_corta(s['variable'], 5)}: {num(s['casos'].sum())} casos. Ejemplo: {s['ejemplo'].iloc[0]}. Propuesta: {s['propuesta'].iloc[0]}.")
        r = plano(input("¿Lo corrijo? (s = sí, n = no" + (", u = elegir una por una" if len(s) > 1 else "") + "): ").strip())[:1]
        if r == "s":
            si += list(s["id"])
        elif r == "u":
            si += [f.id for f in s.itertuples() if plano(input(f"  {f.variable}, {num(f.casos)} casos ({f.ejemplo}) (s/n): ").strip())[:1] == "s"]
    return si


def _arregla_acentos(z):
    if not isinstance(z, str) or not re.search("Ã|Â", z):
        return z
    try:
        return z.encode("cp1252").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        try:
            return z.encode("latin-1").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            return z


def _aplicar(d, tipo, v, cod):
    if tipo == "nombre":
        return d.rename(columns=_limpio)
    if tipo == "duplicado":
        return d[~d.duplicated()]
    x = d[v]
    if tipo in ("no_sabe", "no_aplica", "catalogo"):
        c = _catalogo(cod, v)
        k = b.llaves_columna(x)
        quita = np.array([z is not None and (z not in c if tipo == "catalogo" else z in c and b.clase_especial(c[z]) == tipo) for z in k])
        d[v] = x.mask(quita)
        return d
    f = {"coma": lambda z: re.sub(r"^(\d+),(\d+)$", r"\1.\2", str(z).strip()), "espacios": lambda z: z.strip() if isinstance(z, str) else z, "acentos": _arregla_acentos,
         "cero": lambda z: str(z).strip().zfill(_ANCHO[v]) if re.fullmatch(r"\d+", str(z).strip()) else z}[tipo]
    if isinstance(x.dtype, pd.CategoricalDtype):
        niv = [f(z) for z in x.cat.categories]
        d[v] = pd.Categorical(x.astype(object).map(dict(zip(x.cat.categories, niv))), categories=list(dict.fromkeys(niv)))
        return d
    y = x.map({z: f(z) for z in x.unique() if not vacio(z)})
    if tipo == "coma" and all(b.es_numero(z) for z in y.dropna().unique()):
        y = pd.to_numeric(y)
    d[v] = y if tipo == "coma" else y.where(y.notna(), x)
    return d


def ver_correcciones(datos):
    """Qué se cambió con corregir_datos(), para tu nota metodológica."""
    return pd.DataFrame(datos.attrs.get("correcciones") or {c: [] for c in ("variable", "problema", "casos", "ejemplo", "propuesta")})
