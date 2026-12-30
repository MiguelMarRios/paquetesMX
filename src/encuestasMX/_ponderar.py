"""Ponderar una encuesta propia: márgenes del Censo, raking y propensión."""
import numpy as np
import pandas as pd

from territorioMX import as_cve_ent
from territorioMX._comun import alto, avisar, como_lista, num, pl, tabla, y_lista

from ._base import numero_seguro
from ._diseno import Diseno


def margenes_mx(estado=None, variables=None):
    """Población de 18 años o más por sexo, edad, escolaridad y tamaño de localidad (Censo 2020)."""
    m = tabla("encuestasMX", "margenes_poblacion")
    if estado is not None:
        e = como_lista(estado)
        k = as_cve_ent(e)
        if None in k:
            alto(f"No reconozco estos estados: {y_lista(x for x, c in zip(e, k) if c is None)}.")
        m = m[m["cve_ent"].isin(k)]
    if variables is not None:
        variables = como_lista(variables)
        malas = [v for v in variables if v not in set(m["variable"])]
        if malas:
            alto(f"No hay márgenes de {y_lista(malas)}. Hay: {y_lista(m['variable'])}.")
        m = m[m["variable"].isin(variables)]
    out = m.groupby(["variable", "categoria"], sort=False, as_index=False)["total"].sum()
    out["pct"] = (100 * out["total"] / out.groupby("variable")["total"].transform("sum")).round(2)
    return out


def grupos_edad(edad):
    """Edad en los cuatro grupos que usan los márgenes."""
    s = pd.Series(edad)
    r = pd.cut(pd.to_numeric(s.astype(object), errors="coerce"), [17, 29, 44, 59, np.inf], labels=["18 a 29", "30 a 44", "45 a 59", "60 y más"], ordered=False)
    return r


def tamano_efectivo(pesos):
    """Cuántos casos sin ponderar darían la misma precisión (Kish)."""
    w = numero_seguro(pd.Series(pesos), "pesos")
    if not len(w) or not (w >= 0).all():
        alto("Los pesos no pueden estar vacíos ni ser negativos.")
    return float(w.sum() ** 2 / (w**2).sum())


def _revisa_columnas(datos, vars_):
    f = [v for v in vars_ if v not in datos.columns]
    if f:
        alto(f"Tus datos no tienen las columnas {y_lista(f)}.")


def _composicion(cods, cats, vars_, w, metas):
    f = []
    for v in vars_:
        n = len(cats[v])
        a, p, o = np.bincount(cods[v], minlength=n), np.bincount(cods[v], w, n), metas[v]
        f += [(v, c, *z) for c, *z in zip(cats[v], 100 * a / a.sum(), 100 * p / p.sum(), 100 * o / o.sum())]
    return pd.DataFrame(f, columns=["variable", "categoria", "pct_muestra", "pct_ponderado", "pct_objetivo"])


def calibrar(datos, margenes, peso=None, limites=None, nombre="peso", mensajes=True):
    """Pesos por raking para que tu muestra se parezca a la población.

    margenes: tabla con variable, categoria y total o pct (margenes_mx() ya la da).
    limites=(0.2, 5) acota los pesos respecto a su promedio.
    """
    if not {"variable", "categoria"} <= set(margenes.columns) or not {"total", "pct"} & set(margenes.columns):
        alto("margenes debe tener variable, categoria y total o pct.")
    vars_ = list(dict.fromkeys(margenes["variable"]))
    _revisa_columnas(datos, vars_)
    n = len(datos)
    w = np.ones(n) if peso is None else numero_seguro(datos[peso], peso)
    if not (w > 0).all():
        alto("Los pesos iniciales deben ser positivos y sin vacíos.")
    if "total" not in margenes:
        su = margenes.groupby("variable", sort=False)["pct"].sum(min_count=1)
        if margenes["pct"].isna().any() or ((su - 100).abs() > 1).any():
            alto("pct debe sumar 100 en cada variable y suma: " + y_lista(f"{k} ({z:.1f})" for k, z in su.items()) + ".", "Si son proporciones de 0 a 1, multiplícalas por 100.")
    if not (margenes["total" if "total" in margenes else "pct"] > 0).all():
        alto("Los márgenes deben ser números positivos, sin vacíos.")
    cods, cats, metas = {}, {}, {}
    for v in vars_:
        o = margenes[margenes["variable"] == v]
        cats[v] = [str(c) for c in o["categoria"]]
        metas[v] = o["total"].to_numpy(float) if "total" in o else o["pct"].to_numpy(float) / 100 * n
        x = datos[v].astype(object)
        if x.isna().any():
            alto(f"La variable {v} tiene {int(x.isna().sum())} casos sin dato.", "Impútalos o quítalos antes: el raking necesita la categoría de cada persona.")
        x = x.astype(str)
        sobran = [c for c in x.unique() if c not in cats[v]]
        if sobran:
            alto(f"Estas categorías de {v} no están en los márgenes: {y_lista(sobran)}.", f"Los márgenes usan: {y_lista(cats[v])}.")
        vacias = [c for c in cats[v] if c not in set(x)]
        if vacias:
            alto(f"Nadie en la muestra está en {y_lista(vacias)} ({v}).", "No se puede ponderar una categoría sin casos: júntala con otra en los datos y en los márgenes.")
        cods[v] = pd.Categorical(x, cats[v]).codes.astype(int)
        if len(metas) > 1:
            metas[v] = metas[v] / metas[v].sum() * metas[vars_[0]].sum()
    converge = [True]

    def rastrillar(w):
        w = w.copy()
        for _ in range(100):
            antes = w.copy()
            for v in vars_:
                w *= (metas[v] / np.bincount(cods[v], w, len(metas[v])))[cods[v]]
            if max(np.abs(np.bincount(cods[v], w, len(metas[v])) - metas[v]).max() for v in vars_) <= 1e-7 * w.sum() or np.abs(w - antes).max() < 1e-13 * w.max():
                return w
        converge[0] = False
        return w
    w = rastrillar(w)
    if not converge[0]:
        avisar(True, "!", "El raking no convergió en 100 vueltas: revisa categorías con muy pocos casos o márgenes que se contradicen.")
    recortados = 0
    if limites is not None:
        if len(limites) != 2 or not 0 <= limites[0] < 1 < limites[1]:
            alto("limites debe tener un mínimo menor a 1 y un máximo mayor a 1, por ejemplo (0.2, 5).")
        piso, techo = limites[0] * w.mean(), limites[1] * w.mean()
        recortados = int(((w < piso) | (w > techo)).sum())
        mal = lambda w: ((w < piso * (1 - 1e-4)) | (w > techo * (1 + 1e-4))).any()
        # Alterna recorte y raking hasta que los pesos cumplen los límites y los márgenes a la vez
        for _ in range(200):
            if not mal(w):
                break
            w = rastrillar(np.clip(w, piso, techo))
        if mal(w):
            total = w.sum()
            for _ in range(500):
                w = np.clip(w, piso, techo)
                falta = total - w.sum()
                if abs(falta) < 1e-9 * total:
                    break
                libres = w < techo if falta > 0 else w > piso
                w[libres] *= 1 + falta / w[libres].sum()
            w = np.clip(w, piso, techo)
    comp = _composicion(cods, cats, vars_, w, metas)
    out = datos.assign(**{nombre: w})
    out.attrs = {**datos.attrs, "calibracion": {"peso": nombre, "variables": vars_, "categorias": cats}}
    if mensajes:
        ne, k = tamano_efectivo(w), len(vars_)
        if datos.attrs.get("encuestasMX"):
            avisar(True, "!", "Esta tabla es de una encuesta con UPM y estratos, pero disenar_calibrado() no los toma en cuenta: el error saldría más chico de lo que es.")
        avisar(True, "✔", f"Calibré {num(n)} casos a {k} {pl(k, 'variable', 'variables')} ({y_lista(vars_)}); los pesos suman {num(w.sum())}.")
        err = (comp["pct_ponderado"] - comp["pct_objetivo"]).abs().max()
        if err > .5:
            avisar(True, "!", f"Algunas categorías quedaron a más de 0.5 puntos del objetivo (máximo {err:.1f}): los límites son muy estrechos para esta muestra.")
        avisar(True, "ℹ", f"Tamaño de muestra efectivo: {num(ne)} de {num(n)} (efecto de diseño {n / ne:.2f}). Peso máximo: {w.max() / w.mean():.1f} veces el promedio.")
        if recortados:
            avisar(True, "ℹ", f"Recorté {recortados} {pl(recortados, 'peso extremo', 'pesos extremos')} a los límites indicados.")
        p = comp.loc[(comp["pct_muestra"] - comp["pct_objetivo"]).abs().idxmax()]
        avisar(True, "ℹ", f"La mayor corrección fue en {p['variable']} = {p['categoria']}: {p['pct_muestra']:.1f} % en la muestra contra {p['pct_objetivo']:.1f} % en la población.")
    return out


def comparar_composicion(datos, margenes, peso=None):
    """Tu muestra contra la población, categoría por categoría."""
    vars_ = list(dict.fromkeys(margenes["variable"]))
    _revisa_columnas(datos, vars_)
    f = []
    for v in vars_:
        o = margenes[margenes["variable"] == v]
        meta = (o["total"] if "total" in o else o["pct"]).to_numpy(float)
        c = pd.Categorical(datos[v].astype(object).map(str, na_action="ignore"), [str(x) for x in o["categoria"]]).codes
        ok = c >= 0
        sobran = [str(z) for z in datos[v].dropna().unique() if str(z) not in {str(x) for x in o["categoria"]}]
        if sobran:
            avisar(True, "!", f"Estas categorías de {v} no están en los márgenes y quedan fuera: {y_lista(sobran)}.")
        if not ok.all():
            avisar(True, "!", f"{num((~ok).sum())} {pl((~ok).sum(), 'caso', 'casos')} sin categoría válida en {v}: los porcentajes son sobre el resto.")
        w = np.ones(ok.sum()) if peso is None else numero_seguro(datos[peso], peso)[ok]
        if not (w >= 0).all():
            alto("Los pesos no pueden estar vacíos ni ser negativos.")
        a, p = np.bincount(c[ok], minlength=len(meta)), np.bincount(c[ok], w, len(meta))
        f += [(v, k, *z) for k, *z in zip(o["categoria"], 100 * a / a.sum(), 100 * p / p.sum(), 100 * meta / meta.sum())]
    out = pd.DataFrame(f, columns=["variable", "categoria", "pct_muestra", "pct_ponderado", "pct_objetivo"])
    out["diferencia"] = out["pct_ponderado"] - out["pct_objetivo"]
    return out.round(2)


def ponderar_propension(panel, referencia, variables, peso_referencia, nombre="peso_propension", mensajes=True):
    """Pesos para un panel en línea, con una encuesta probabilística como referencia."""
    variables = como_lista(variables)
    for v in variables:
        for t, q in ((panel, "El panel"), (referencia, "La referencia")):
            if v not in t.columns:
                alto(f"{q} no tiene la variable {v!r}.")
    if peso_referencia not in referencia.columns:
        alto(f"La referencia no tiene la columna {peso_referencia!r}.")
    wr = numero_seguro(referencia[peso_referencia], peso_referencia)
    if not (wr > 0).all():
        alto(f"{peso_referencia} debe ser positivo y sin vacíos en la referencia.")
    np_, cols = len(panel), [np.ones(len(panel) + len(referencia))]
    for v in variables:
        a, r = panel[v].astype(object), referencia[v].astype(object)
        if a.isna().any() or r.isna().any():
            alto("Hay valores sin dato en las variables explicativas.")
        if pd.api.types.is_numeric_dtype(panel[v]) and pd.api.types.is_numeric_dtype(referencia[v]):
            x = np.r_[a.to_numpy(float), r.to_numpy(float)]
            cols.append((x - x.mean()) / (x.std() or 1))
            continue
        niv = list(dict.fromkeys(r.astype(str)))
        sobran = [z for z in a.astype(str).unique() if z not in niv]
        if sobran:
            alto(f"Categorías de {v} que no existen en la referencia: {y_lista(sobran)}.")
        x = np.r_[a.astype(str).to_numpy(object), r.astype(str).to_numpy(object)]
        cols += [(x == z).astype(float) for z in niv[1:]]
    X, y = np.column_stack(cols), np.r_[np.ones(np_), np.zeros(len(referencia))]
    w = np.r_[np.ones(np_), wr * np_ / wr.sum()]
    be = np.zeros(X.shape[1])
    # Regresión logística ponderada
    for _ in range(100):
        p = 1 / (1 + np.exp(-np.clip(X @ be, -30, 30)))
        h = w * p * (1 - p)
        paso = np.linalg.lstsq(X.T @ (X * h[:, None]), X.T @ (w * (y - p)), rcond=None)[0]
        be += paso
        if np.abs(paso).max() < 1e-10:
            break
    p = np.clip(1 / (1 + np.exp(-(X[:np_] @ be))), 1e-4, 1 - 1e-4)
    q = (1 - p) / p
    q *= wr.sum() / q.sum()
    out = panel.assign(**{nombre: q})
    if mensajes:
        ne = tamano_efectivo(q)
        avisar(True, "✔", f"Pesos por propensión para {num(np_)} panelistas con {y_lista(variables)}; suman {num(q.sum())}.")
        avisar(True, "ℹ", f"Tamaño de muestra efectivo: {num(ne)} (efecto de diseño {np_ / ne:.2f}). Peso máximo: {q.max() / q.mean():.1f} veces el promedio.")
        if q.max() / q.mean() > 10:
            avisar(True, "!", "Hay pesos muy grandes: grupos casi ausentes del panel. Considera calibrar(limites=...).")
    return out


def disenar_calibrado(datos):
    """El diseño de una muestra calibrada, listo para estimar(): el error toma en cuenta el raking."""
    c = datos.attrs.get("calibracion")
    if c is None:
        alto("Usa la salida de calibrar().")
    d = datos.reset_index(drop=True)
    w = d[c["peso"]].to_numpy(float)
    m = [(pd.Categorical(d[v].astype(object).astype(str), c["categorias"][v]).codes.astype(int), w) for v in c["variables"]]
    return Diseno(d, w, np.arange(len(d)), np.zeros(len(d), int), None, c["peso"], margenes=m)
