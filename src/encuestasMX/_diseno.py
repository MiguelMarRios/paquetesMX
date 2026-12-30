"""Diseño muestral y estimaciones con su error.

La varianza usa linealización de Taylor con estratos y UPM, igual que el paquete survey de R:
los estratos con una sola UPM se centran en la media, y al filtrar se conserva el diseño completo.
"""
import copy

import numpy as np
import pandas as pd
from scipy import stats

from territorioMX._comun import alto, avisar, como_lista, num, pl, y_lista

from . import _base as b


class Diseno:
    """Una tabla con su diseño muestral. Se arma con disenar()."""

    def __init__(self, datos, peso, upm, estrato, marca=None, factor="", margenes=None):
        self.datos, self.peso, self.marca, self.factor = datos, np.asarray(peso, float), marca, factor
        est, _ = pd.factorize(estrato)
        # La clave de la UPM sólo es única dentro de su estrato
        self.upm = pd.factorize(pd.MultiIndex.from_arrays([est, pd.factorize(upm)[0]]))[0] if len(est) else est
        self.estrato = est
        self.n_upm, self.n_est = int(self.upm.max(initial=-1)) + 1, int(est.max(initial=-1)) + 1
        self.est_de_upm = np.zeros(self.n_upm, int)
        self.est_de_upm[self.upm] = est
        self.upm_por_est = np.bincount(self.est_de_upm, minlength=self.n_est)
        self.dentro = np.ones(len(est), bool)
        self.margenes = margenes

    def __repr__(self):
        t = f"{b.etiqueta_encuesta(self.marca)}: " if self.marca else ""
        f = "" if self.dentro.all() else f" (filtrado de {num(len(self.dentro))})"
        return f"<Diseño> {t}{num(self.dentro.sum())} registros{f}, {num(self.n_upm)} UPM en {num(self.n_est)} estratos, factor {self.factor}"

    def __len__(self):
        return int(self.dentro.sum())

    def filtrar(self, condicion):
        """Una subpoblación, sin perder el diseño. condicion: texto como "edad >= 18", o verdaderos y falsos."""
        if isinstance(condicion, str):
            condicion = self.datos.eval(condicion, engine="python")
        elif callable(condicion):
            condicion = condicion(self.datos)
        c = pd.Series(condicion)
        if len(c) != len(self.datos):
            alto("El filtro no tiene el mismo largo que los datos.")
        k = int((c.isna().to_numpy() & self.dentro).sum())
        if k:
            avisar(True, "!", f"{num(k)} {pl(k, 'registro no tiene', 'registros no tienen')} el dato que pide el filtro y {pl(k, 'quedó', 'quedaron')} fuera.")
        nuevo = copy.copy(self)
        nuevo.dentro = self.dentro & c.fillna(False).astype(bool).to_numpy()
        return nuevo

    def varianza(self, z, dentro=None):
        """Matriz de varianzas de los totales de z (una columna por estimación, cero fuera del grupo)."""
        z = np.asarray(z, float)
        z = z[:, None] if z.ndim == 1 else z
        if self.margenes:
            for _ in range(10):
                for cod, w in self.margenes:
                    k = np.bincount(cod)
                    u = z / w[:, None]
                    z = z - w[:, None] * np.column_stack([(np.bincount(cod, u[:, j]) / k)[cod] for j in range(z.shape[1])])
        t = np.column_stack([np.bincount(self.upm, z[:, j], self.n_upm) for j in range(z.shape[1])])
        n = self.upm_por_est
        media = np.column_stack([np.bincount(self.est_de_upm, t[:, j], self.n_est) for j in range(t.shape[1])]) / n[:, None]
        sola = n == 1
        if sola.any():
            hay = np.ones(self.n_est, bool) if dentro is None else np.bincount(self.estrato[dentro], minlength=self.n_est) > 0
            media[sola] = np.where(hay[sola, None], z.sum(0) / n[hay].sum(), 0)
        c = np.where(sola, 1.0, n / np.maximum(n - 1, 1))
        r = (t - media[self.est_de_upm]) * np.sqrt(c[self.est_de_upm])[:, None]
        return r.T @ r


def disenar(datos, filtro=None, upm=None, estrato=None, factor=None, mensajes=True):
    """Declara el diseño muestral: UPM, estratos y factor de expansión.

    filtro= deja una subpoblación ("edad >= 18") sin perder el diseño, para que el error salga bien.
    Con tus propios datos, di cuáles son las columnas con upm=, estrato= y factor=.
    """
    if upm is None and factor is None:
        a = b.marca(datos)
        reg = b.registro_de(a)
        if not reg["diseno"]:
            r = b.registro()
            e = a["edicion"] if np.isscalar(a["edicion"]) else a["edicion"][0]
            con = r.loc[(r["encuesta"] == a["encuesta"]) & (r["edicion"] == e) & r["diseno"].astype(bool), "tabla"]
            if con.empty:
                alto(f"El INEGI no publicó las variables del diseño muestral de la {b.etiqueta_encuesta(a)}.",
                     "Puedes describir la muestra con su factor de expansión, pero no calcular bien los errores.")
            alto(f"La tabla {a['tabla']!r} no trae las variables del diseño muestral.", f"Únela con unir_tablas() a una que sí las trae: {y_lista(con)}.")
        upm, estrato, factor = reg["upm"], reg["estrato"], reg["factor"]
        # En encuestas transversales cada edición es otra muestra; en las de panel (ENOE) las mismas UPM vuelven
        junta = bool(a.get("apilada")) and not (reg["panel"] and a.get("panel_unido"))
    else:
        a, junta = b.marca(datos, False), False
        faltan = [v for v in (upm, estrato, factor) if v is not None and v not in datos.columns]
        if faltan:
            alto(f"No encontré estas columnas: {y_lista(faltan)}.")
    w = b.numero_seguro(datos[factor], factor) if factor else np.ones(len(datos))
    ok = w > 0
    if not ok.all():
        datos = datos[ok]
        w = w[ok]
    datos = datos.reset_index(drop=True)
    n = len(datos)
    if not n:
        alto(f"Ningún registro tiene factor de expansión en {factor}.")
    # pandas.factorize() da -1 a lo vacío, y ese -1 caería en el último estrato
    for v in (upm, estrato):
        k = sum(b.llave(z) is None for z in datos[v].array) if v else 0
        if k:
            alto(f"{v} está vacía en {num(k)} {pl(k, 'registro', 'registros')} con factor de expansión.",
                 "Sin UPM y estrato el error estándar sale mal. Revisa la lectura del archivo antes de seguir.")
    texto = lambda v: datos[v].astype(object).to_numpy() if v else np.zeros(n, int)
    e, u = texto(estrato), datos[upm].astype(object).to_numpy() if upm else np.arange(n)
    if junta:
        ola = datos["_edicion"].astype(object).to_numpy()
        e = pd.MultiIndex.from_arrays([pd.factorize(ola)[0], pd.factorize(e)[0]])
    d = Diseno(datos, w, u, e, a, factor or "1")
    if mensajes:
        avisar(True, "✔", (f"{b.etiqueta_encuesta(a)}: " if a else "") + f"{num(d.n_upm)} UPM en {num(d.n_est)} estratos, factor {d.factor}.")
        if not ok.all():
            k = int((~ok).sum())
            avisar(True, "ℹ", f"Quité {num(k)} {pl(k, 'registro', 'registros')} sin factor de expansión.")
    return d if filtro is None else d.filtrar(filtro)


# --- Estimar -------------------------------------------------------------------------------

NIVELES = ["alta", "moderada", "baja", "sin dato"]


def calificar(cv):
    """Alta (menos de 15 %), moderada (15 a 30 %) o baja (más de 30 %), como lo hace el INEGI."""
    cv = np.asarray(cv, float)
    return pd.Categorical(np.select([np.isnan(cv), cv < 15, cv <= 30], ["sin dato", "alta", "moderada"], "baja"), NIVELES, ordered=True)


def exige_diseno(d):
    if not isinstance(d, Diseno):
        alto("El primer argumento debe venir de disenar().")


def influencia(d, y, den, g, tipo):
    """Estimación e influencia de cada caso en el grupo g. Fuera del grupo, cero."""
    m = g & ~np.isnan(y) & (True if den is None else ~np.isnan(den))
    w = np.where(m, d.peso, 0.0)
    yy = np.where(m, y, 0.0)
    if not m.any():
        return np.nan, np.zeros(len(y)), m
    if tipo == "total":
        return float(w @ yy), w * yy, m
    dd = np.where(m, 1.0 if den is None else den, 0.0)
    bajo = w @ dd
    if bajo == 0:
        return np.nan, np.zeros(len(y)), m
    e = float(w @ yy / bajo)
    return e, w * (yy - e * dd) / bajo, m


def grupos_de(datos, dentro, por):
    """[(valores, renglones)] en orden; si la columna es de respuestas, en el orden del cuestionario."""
    if not por:
        return [((), dentro)]
    cod, niv = [], []
    for p in por:
        c = datos[p]
        c = c.cat.remove_unused_categories() if isinstance(c.dtype, pd.CategoricalDtype) else c.astype("category")
        cod.append(c.cat.codes.to_numpy())
        niv.append(list(c.cat.categories))
    ok = dentro & np.all([c >= 0 for c in cod], axis=0)
    junto = np.zeros(len(datos), np.int64)
    for c, n in zip(reversed(cod), reversed(niv)):
        junto = junto * (len(n) + 1) + c
    out = []
    for j in np.unique(junto[ok]):
        m = ok & (junto == j)
        i = int(np.argmax(m))
        # 4.0 se lee mejor como 4
        out.append((tuple(int(z) if isinstance(z, float) and z.is_integer() else z for z in (n[c[i]] for c, n in zip(cod, niv))), m))
    return out


def avisar_faltantes(diseno, variable, denominador, por, tipo):
    """Dice qué casos quedan fuera del cálculo y cuánta población representan."""
    v, m, w, a = diseno.datos, diseno.dentro, diseno.peso, diseno.marca
    vacio = lambda c: np.array([b.vacio(z) for z in v[c].array], bool) if v[c].dtype == object else v[c].isna().to_numpy()

    def dice(que, donde, cola):
        que = que & m
        if que.any() and not que[m].all():
            k = int(que.sum())
            avisar(True, "!", f"{num(k)} {pl(k, 'caso', 'casos')} ({100 * w[que].sum() / w[m].sum():.1f} % de la población) sin dato en {y_lista(donde)}: {cola}")
    cols = [variable, *([denominador] if denominador else [])]
    falta = np.any([vacio(c) for c in cols], axis=0)
    dice(falta, cols, "el total no los cuenta, así que queda por debajo del real." if tipo == "total" else "no entran al cálculo.")
    if por:
        dice(~falta & np.any([v[p].isna().to_numpy() for p in por], axis=0), por, "no aparecen en ningún grupo.")
    if a is None:
        return
    if tipo == "total" and a.get("apilada") and a["encuesta"] != "ensanut" and "_edicion" not in por and v.loc[m, "_edicion"].nunique() > 1:
        avisar(True, "!", 'Hay varias ediciones juntas y el total las suma. Usa por="_edicion" para verlas por separado.')
    # Códigos como 9 o 99 "no sabe" entrarían al promedio como si fueran cantidades
    if not a.get("codificada"):
        t = pd.DataFrame()
        t.attrs = {k: z for k, z in v.attrs.items()} | {"encuestasMX": a}
        dic = b.dic_de(t, False)
        for c in cols if dic else []:
            k = dic["codigos"][dic["codigos"]["variable"] == c]
            k = {b.llave(x) for x, e in zip(k["valor"], k["etiqueta"]) if b.clase_especial(e) != ""} - {None, "0"}
            n = sum(b.llave(z) in k for z in v.loc[m, c].array) if k else 0
            if n:
                avisar(True, "!", f"{num(n)} {pl(n, 'caso trae', 'casos traen')} en {c} un código de “no sabe” o “no aplica” ({y_lista(sorted(k))}) y {pl(n, 'está', 'están')} entrando como número. Usa codificar() antes de disenar().")


def estimar(diseno, variable, por=None, tipo="media", denominador=None, escala=None, confianza=0.90, mensajes=True):
    """Media, porcentaje, total o razón, con error, intervalo y precisión.

    Una variable de codificar() da el porcentaje de cada respuesta; una de 0 y 1 (o verdadero y falso), el porcentaje.
    por= una columna o una lista. tipo="total" suma; denominador= calcula una razón.
    """
    exige_diseno(diseno)
    por = como_lista(por)
    tipo = "razon" if denominador is not None else tipo
    if tipo not in ("media", "total", "razon"):
        alto("tipo debe ser media, total o razon.")
    v = diseno.datos
    for x in [variable, *([denominador] if denominador else []), *por]:
        if x not in v.columns:
            alto(f"No encontré la variable {x!r}.")
    if mensajes:
        avisar_faltantes(diseno, variable, denominador, por, tipo)
    a = diseno.marca
    if a and a["encuesta"] == "ensanut" and set(por) & {"entidad", "cve_ent", "estado", "desc_ent"} and not {2021, 2022, 2023, 2024} <= set(como_lista(a["edicion"])):
        avisar(True, "!", "La ENSANUT de un solo año no representa a los estados: el INSP junta 2020 o 2021 a 2024. Usa ensanutMX.apilar_ensanut(range(2021, 2025)), o estima por region.")
    grupos = grupos_de(v, diseno.dentro, por)
    respuestas = isinstance(v[variable].dtype, pd.CategoricalDtype) and tipo == "media"
    if respuestas:
        c = v[variable].cat
        cod = c.codes.to_numpy()
        hay = np.bincount(cod[diseno.dentro & (cod >= 0)], minlength=len(c.categories)) > 0
        niveles = [(i, z) for i, z in enumerate(c.categories) if hay[i]]
        if not niveles:
            alto(f"{variable} no tiene respuestas válidas.")
        if len(niveles) > 60:
            alto(f"{variable} tiene {len(niveles)} respuestas distintas.", "Agrúpalas antes de estimar.")
        ys = [((z,), np.where(cod < 0, np.nan, (cod == i).astype(float))) for i, z in niveles]
        escala = 100 if escala is None else escala
        binaria = True
    else:
        y = b.a_numero(v[variable], variable)
        binaria = bool(np.isin(y[diseno.dentro & ~np.isnan(y)], (0, 1)).all())
        ys = [((), y)]
        if escala is None:
            escala = 100 if tipo == "razon" or (tipo == "media" and binaria) else 1
    den = b.a_numero(v[denominador], denominador) if denominador else None
    f, sin_error = [], 0
    for g, m in grupos:
        for z, y in ys:
            e, inf, usa = influencia(diseno, y, den, m, tipo)
            se = np.sqrt(max(diseno.varianza(inf, usa)[0, 0], 0)) if usa.any() else np.nan
            # Una sola UPM, o todos con la misma respuesta, da error cero. No es precisión perfecta: es que no se puede medir
            if usa.any() and ((diseno.n_upm < len(v) and len(np.unique(diseno.upm[usa])) < 2) or not se > 1e-9 * abs(e)):
                se = np.nan
                sin_error += 1
            f.append((*g, *z, e * escala, se * escala, int((m & ~np.isnan(y)).sum())))
    out = pd.DataFrame(f, columns=[*por, *(["respuesta"] if respuestas else []), "estimacion", "error_estandar", "n_muestra"])
    q = stats.norm.ppf(1 - (1 - confianza) / 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["cv"] = 100 * out["error_estandar"] / out["estimacion"].abs()
    out["li"], out["ls"] = out["estimacion"] - q * out["error_estandar"], out["estimacion"] + q * out["error_estandar"]
    if tipo == "media" and binaria:
        out["li"], out["ls"] = out["li"].clip(lower=0), out["ls"].clip(upper=escala)
    out["precision"] = calificar(out["cv"])
    out = out[[*por, *(["respuesta"] if respuestas else []), "estimacion", "error_estandar", "cv", "li", "ls", "n_muestra", "precision"]]
    if mensajes:
        nb, nm = int((out["precision"] == "baja").sum()), int((out["precision"] == "moderada").sum())
        que = "Porcentaje de cada respuesta" if respuestas else {"media": "Proporción" if binaria else "Media", "total": "Total", "razon": "Razón"}[tipo]
        avisar(True, "✔", f"{que} de {variable}" + (f" entre {denominador}" if denominador else "") + (f" en {len(grupos)} grupos" if por else "") + f", con intervalos al {round(100 * confianza)} %.")
        if nb:
            avisar(True, "!", f"{nb} {pl(nb, 'estimación tiene', 'estimaciones tienen')} precisión baja (coeficiente de variación mayor a 30 %): no las publiques sin advertirlo.")
        if sin_error:
            avisar(True, "!", f"{sin_error} {pl(sin_error, 'estimación no tiene', 'estimaciones no tienen')} error estándar: hay una sola UPM o todos los casos son iguales. No significa que {pl(sin_error, 'sea exacta', 'sean exactas')}.")
        if nm:
            avisar(True, "ℹ", f"{nm} {pl(nm, 'estimación tiene', 'estimaciones tienen')} precisión moderada: úsalas con cautela.")
    return out


def ficha_metodologica(diseno, confianza=0.90):
    """Fuente, muestra, varianza y versiones, para copiar en tu nota metodológica."""
    import datetime
    import platform
    from . import __version__
    exige_diseno(diseno)
    a = diseno.marca or alto("La ficha necesita una encuesta leída con leer_encuesta().")
    reg = b.registro_de(a)
    m = diseno.dentro
    return pd.DataFrame([
        ("Fuente", ("INSP, " if a["encuesta"] == "ensanut" else "INEGI, ") + b.etiqueta_encuesta(a)), ("Tabla", a["tabla"]), ("Unidad de análisis", reg["unidad"]), ("Registros en el análisis", num(m.sum())),
        ("Población representada", num(diseno.peso[m].sum())), ("Unidades primarias de muestreo", num(len(np.unique(diseno.upm[m])))),
        ("Estratos", num(len(np.unique(diseno.estrato[m])))), ("Factor de expansión", reg["factor"]), ("Niveles de representatividad", reg["niveles"]), ("Comparabilidad", reg["serie"]),
        ("Varianza", "Linealización de Taylor con conglomerados y estratos; estratos con una sola UPM centrados en la media"), ("Nivel de confianza", f"{round(100 * confianza)} %"),
        ("Criterio de precisión", "CV < 15 % alta; 15 a 30 % moderada; > 30 % baja"), ("Fecha", datetime.date.today().isoformat()),
        ("Versiones", f"Python {platform.python_version()}, encuestasMX {__version__}, pandas {pd.__version__}, numpy {np.__version__}")], columns=["concepto", "valor"])
