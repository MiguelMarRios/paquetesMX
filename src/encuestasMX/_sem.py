"""Correlaciones policóricas y ecuaciones estructurales con el diseño de la encuesta.

Mismo método que ajustar_sem() en R: umbrales y correlaciones en dos pasos, su varianza por linealización con UPM y
estratos, y un ajuste por mínimos cuadrados con pesos diagonales (WLSMV). Con variables continuas, máxima verosimilitud
con errores robustos. Los índices que hay que reportar son los escalados.
"""
import re

import numpy as np
import pandas as pd
from scipy import optimize, stats

from territorioMX._comun import alto, avisar, como_lista, num, y_lista

from . import _base as b
from ._diseno import exige_diseno

_GL = np.polynomial.legendre.leggauss(48)


def _phi2(x, y, r):
    """Probabilidad acumulada normal bivariada."""
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    out = np.where((x == -np.inf) | (y == -np.inf), 0, np.where(x == np.inf, stats.norm.cdf(y), np.where(y == np.inf, stats.norm.cdf(x), 0.0)))
    f = np.isfinite(x) & np.isfinite(y)
    if f.any():
        a, c, s = x[f][:, None], y[f][:, None], np.arcsin(r)
        t = s * (_GL[0] + 1) / 2
        g = np.exp(-(a**2 + c**2 - 2 * a * c * np.sin(t)) / (2 * np.cos(t) ** 2))
        out[f] = stats.norm.cdf(x[f]) * stats.norm.cdf(y[f]) + (g @ _GL[1]) * s / 2 / (2 * np.pi)
    return out


def _dens2(x, y, r):
    f = np.isfinite(x) & np.isfinite(y)
    x, y = np.where(f, x, 0), np.where(f, y, 0)
    return np.where(f, np.exp(-(x**2 - 2 * r * x * y + y**2) / (2 * (1 - r**2))) / (2 * np.pi * np.sqrt(1 - r**2)), 0)


_dif = lambda m: np.diff(np.diff(m, axis=0), axis=1)


def _orden(s, v):
    y = s.cat.codes.replace(-1, np.nan).to_numpy(float) if isinstance(s.dtype, pd.CategoricalDtype) else b.numeros(s)
    if np.isnan(y).all():
        alto(f"No pude ordenar las respuestas de {v}: conviértela en pd.Categorical con sus categorías en orden.")
    u = np.unique(y[~np.isnan(y)])
    if len(u) < 2:
        alto(f"{v} tiene una sola respuesta.")
    if len(u) > 12:
        alto(f"{v} tiene {len(u)} valores distintos: trátala como continua.")
    return np.where(np.isnan(y), -1, np.searchsorted(u, np.nan_to_num(y, nan=u[0])))


def _policoricas(Y, w):
    """Correlaciones y la influencia de cada caso en ellas. Y: códigos 0..K-1 por columna."""
    n, p = Y.shape
    w = w / w.sum()
    K = Y.max(0) + 1
    tau = [stats.norm.ppf(np.cumsum(np.bincount(Y[:, j], w, K[j]))[:-1]) for j in range(p)]
    IT = [((Y[:, [j]] <= np.arange(K[j] - 1)) - stats.norm.cdf(tau[j])) / stats.norm.pdf(tau[j]) for j in range(p)]
    par = [(i, j) for i in range(p) for j in range(i + 1, p)]
    rho, IR = np.zeros(len(par)), np.zeros((n, len(par)))
    for h, (i, j) in enumerate(par):
        a, c = np.r_[-np.inf, tau[i], np.inf], np.r_[-np.inf, tau[j], np.inf]
        A, C = np.meshgrid(a, c, indexing="ij")
        T = np.bincount(Y[:, i] * K[j] + Y[:, j], w, K[i] * K[j]).reshape(K[i], K[j])
        f = lambda z: -(T * np.log(np.maximum(_dif(_phi2(A, C, np.tanh(z))), 1e-12))).sum()
        r = np.clip(np.tanh(optimize.minimize_scalar(f, bounds=(-3.8, 3.8), method="bounded", options={"xatol": 1e-9}).x), -.999, .999)
        rho[h] = r
        s = np.sqrt(1 - r**2)
        PI, dr = np.maximum(_dif(_phi2(A, C, r)), 1e-10), _dif(_dens2(A, C, r))
        q = dr / PI
        # Derivada de cada celda respecto a los umbrales
        B1 = np.array([(q[k] - q[k + 1]) @ (stats.norm.pdf(t) * np.diff(stats.norm.cdf((c - r * t) / s))) for k, t in enumerate(tau[i])])
        B2 = np.array([(q[:, k] - q[:, k + 1]) @ (stats.norm.pdf(t) * np.diff(stats.norm.cdf((a - r * t) / s))) for k, t in enumerate(tau[j])])
        IR[:, h] = (q[Y[:, i], Y[:, j]] - IT[i] @ B1 - IT[j] @ B2) / (dr * q).sum()
    return rho, IR * w[:, None], par


def _varianza(diseno, usa, U):
    Z = np.zeros((len(usa), U.shape[1]))
    Z[usa] = U
    return diseno.varianza(Z, usa)


def correlacion_policorica(diseno, variables, confianza=0.95):
    """Correlaciones entre variables ordinales, con error e intervalo del diseño."""
    exige_diseno(diseno)
    variables = list(dict.fromkeys(como_lista(variables)))
    falta = [v for v in variables if v not in diseno.datos.columns]
    if falta:
        alto(f"El diseño no tiene {y_lista(falta)}.")
    if len(variables) < 2:
        alto("Hacen falta al menos dos variables.")
    Y = np.column_stack([_orden(diseno.datos[v].where(diseno.dentro), v) for v in variables])
    usa = diseno.dentro & (Y >= 0).all(1)
    Y = np.column_stack([np.unique(y, return_inverse=True)[1] for y in Y[usa].T])
    w = diseno.peso[usa]
    r, U, par = _policoricas(Y, w)
    ee = np.sqrt(np.diag(_varianza(diseno, usa, U)))
    p = w / w.sum()
    simple = ((U / p[:, None]) ** 2 * p[:, None]).sum(0) / len(p)
    q = stats.norm.ppf((1 + confianza) / 2)
    return pd.DataFrame({"variable_1": [variables[i] for i, _ in par], "variable_2": [variables[j] for _, j in par], "correlacion": r, "error_estandar": ee,
                         "li": np.tanh(np.arctanh(r) - q * ee / (1 - r**2)), "ls": np.tanh(np.arctanh(r) + q * ee / (1 - r**2)), "efecto_diseno": ee**2 / simple})


# --- El modelo -----------------------------------------------------------------------------

def _leer_modelo(texto):
    """Sintaxis de lavaan: f =~ x1 + x2, y ~ f, x1 ~~ x2, con 1*x1, NA*x1 y etiquetas a*x1."""
    f = []
    for l in re.split(r"[\n;]", re.sub(r"[#!].*", "", texto)):
        if not l.strip():
            continue
        m = re.match(r"^(.*?)(=~|~~|~)(.*)$", l.strip())
        if not m or "|" in l or ":=" in l:
            alto(f"No entiendo esta línea del modelo: {l.strip()}", "Escribe, por ejemplo: f =~ p1 + p2 + p3")
        for izq in m[1].split("+"):
            for t in m[3].split("+"):
                *mod, der = [x.strip() for x in t.split("*")]
                if der == "1":
                    alto("Los interceptos y las medias latentes no están disponibles en Python; usa ajustar_sem() de R.")
                f.append((izq.strip(), m[2], der, mod[0] if mod else None))
    if not any(x[1] == "=~" for x in f):
        alto("El modelo necesita al menos un factor: f =~ p1 + p2 + p3.")
    return f


class ModeloSEM:
    """Resultado de ajustar_sem(): .parametros, .indices y .residuos."""

    def __init__(self, parametros, indices, residuos, n, texto):
        self.parametros, self.indices, self.residuos, self.n, self.texto = parametros, indices, residuos, n, texto

    def __repr__(self):
        i = self.indices
        return (f"{self.texto}\nχ²({i['gl']}) = {i['chi2_escalada']:.2f}, p = {i['p_escalada']:.4f} · CFI = {i['cfi_escalado']:.3f} · TLI = {i['tli_escalado']:.3f} · "
                f"RMSEA = {i['rmsea_escalado']:.3f} · SRMR = {i['srmr']:.3f}   (escalados)\n\n" + self.parametros.round(3).to_string(index=False))


def ajustar_sem(diseno, modelo, ordinales=None, confianza=0.95, mensajes=True):
    """Análisis factorial y ecuaciones estructurales con ponderador, estratos y UPM.

    modelo: con la sintaxis de lavaan ("f =~ p1 + p2 + p3"). ordinales=True trata todas las respuestas como ordinales.
    Un solo grupo y sin covariables observadas; para eso está la versión de R.
    """
    exige_diseno(diseno)
    M = _leer_modelo(modelo)
    lat = list(dict.fromkeys(x[0] for x in M if x[1] == "=~"))
    todas = list(dict.fromkeys(z for x in M for z in ((x[2], x[0]) if x[1] != "=~" else (x[2],))))
    ov = [z for z in dict.fromkeys(x[2] for x in M if x[1] == "=~") if z not in lat]
    ajenas = [z for z in todas if z not in lat and z not in ov]
    if ajenas:
        falta = [z for z in ajenas if z not in diseno.datos.columns]
        alto(f"El diseño no tiene {y_lista(falta)}." if falta else f"{y_lista(ajenas)} no es indicador de ningún factor.",
             None if falta else "Las covariables observadas sólo están en ajustar_sem() de R, con metodo = \"replicas\".")
    falta = [z for z in ov if z not in diseno.datos.columns]
    if falta:
        alto(f"El diseño no tiene {y_lista(falta)}.")
    if any(x[1] == "~" and (x[0] in ov or x[2] in ov) for x in M):
        alto("Las regresiones deben ser entre factores.", "Para regresiones con variables observadas usa ajustar_sem() de R.")
    ordinales = ov if ordinales is True else como_lista(ordinales) if ordinales else []
    mal = [z for z in ordinales if z not in ov]
    if mal:
        alto(f"Estas variables ordinales no están en el modelo: {y_lista(mal)}.")
    if ordinales and set(ordinales) != set(ov):
        alto("Todas las respuestas deben ser ordinales, o ninguna.", "Para mezclar usa ajustar_sem() de R, con metodo = \"replicas\".")
    p, q = len(ov), len(lat)
    dat = diseno.datos

    # Estadísticos de la muestra y su varianza con el diseño
    if ordinales:
        Y = np.column_stack([_orden(dat[v].where(diseno.dentro), v) for v in ov])
        usa = diseno.dentro & (Y >= 0).all(1)
    else:
        Y = np.column_stack([b.a_numero(dat[v], v) for v in ov])
        usa = diseno.dentro & ~np.isnan(Y).any(1)
    N, w = int(usa.sum()), diseno.peso[usa]
    if N < 50:
        alto(f"Quedan {N} casos completos: son muy pocos para este modelo.")
    if ordinales:
        s, U, par = _policoricas(np.column_stack([np.unique(y, return_inverse=True)[1] for y in Y[usa].T]), w)
    else:
        X = Y[usa]
        e = w / w.sum()
        X = X - e @ X
        par = [(i, j) for i in range(p) for j in range(i, p)]
        P = np.column_stack([X[:, i] * X[:, j] for i, j in par])
        s = e @ P
        U = (P - s) * e[:, None]
    I, J = np.array(par).T
    G = _varianza(diseno, usa, U) * N
    if (np.diag(G) <= 0).any():
        alto("Un estadístico no tiene varianza: revisa que cada variable tenga al menos dos respuestas con casos.")

    # Parámetros: una fila por cada uno, con su posición en las matrices
    filas, marcador = [], set()
    ya = {(x[0], x[1], x[2]) for x in M}
    for a, op, d, mod in M:
        fijo, etq = None, None
        if op == "=~" and a not in marcador:
            marcador.add(a)
            fijo = 1.0
        if mod is not None:
            if mod.upper() == "NA":
                fijo = None
            elif re.fullmatch(r"-?[\d.]+", mod):
                fijo = float(mod)
            else:
                fijo, etq = (fijo, mod)
        filas.append([a, op, d, fijo, etq])
    dep = {x[0] for x in M if x[1] == "~"}
    predice = {x[2] for x in M if x[1] == "~"}
    # Un factor que carga en otro factor lo hace depender de él
    dep |= {x[2] for x in M if x[1] == "=~" and x[2] in lat}
    libre = lambda x, y: (x, "~~", y) not in ya and (y, "~~", x) not in ya
    if not ordinales:
        filas += [[v, "~~", v, None, None] for v in ov if libre(v, v)]
    filas += [[f, "~~", f, None, None] for f in lat if libre(f, f)]
    exo, fin = [f for f in lat if f not in dep], [f for f in lat if f in dep and f not in predice and not any(x[1] == "=~" and x[0] == f and x[2] in lat for x in M)]
    for g in (exo, fin):
        filas += [[g[i], "~~", g[j], None, None] for i in range(len(g)) for j in range(i + 1, len(g)) if libre(g[i], g[j])]
    pos = {z: i for i, z in enumerate(ov + lat)}
    m = p + q
    clave, k = {}, []
    for i, x in enumerate(filas):
        k.append(-1 if x[3] is not None else clave.setdefault(x[4] or i, len(clave)))
    K = len(clave)

    def matrices(t):
        A, S = np.zeros((m, m)), np.zeros((m, m))
        for x, c in zip(filas, k):
            v, a, d = x[3] if c < 0 else t[c], pos[x[0]], pos[x[2]]
            if x[1] == "=~":
                A[d, a] = v
            elif x[1] == "~":
                A[a, d] = v
            else:
                S[a, d] = S[d, a] = v
        return A, S

    def sigma(t, todo=False):
        A, S = matrices(t)
        B = np.linalg.inv(np.eye(m) - A)
        C = B @ S @ B.T
        return C if todo else C[:p, :p]
    impl = lambda t: sigma(t)[I, J]

    def jac(f, t):
        h = 1e-6
        return np.column_stack([(f(t + h * z) - f(t - h * z)) / (2 * h) for z in np.eye(len(t))])
    SM = np.zeros((p, p))
    SM[I, J] = SM[J, I] = s
    if ordinales:
        np.fill_diagonal(SM, 1)
    t0 = np.zeros(K)
    for x, c in zip(filas, k):
        if c >= 0:
            a, d = x[0], x[2]
            if x[1] == "=~":
                t0[c] = 1.0
            elif x[1] == "~~" and a == d:
                ind_ = a if a in ov else next(z[2] for z in M if z[0] == a and z[1] == "=~")
                t0[c] = .5 * (SM[pos[ind_], pos[ind_]] if ind_ in ov else .6)
    if ordinales:
        W = np.diag(1 / np.diag(G))
        rw = np.sqrt(np.diag(W))
        o = optimize.least_squares(lambda t: rw * (impl(t) - s), t0, jac=lambda t: rw[:, None] * jac(impl, t), method="trf", xtol=1e-13, ftol=1e-13, gtol=1e-12, max_nfev=2000)
        t, bien = o.x, o.success
        chi = (N - 1) * float(2 * o.cost)
        W0, chi0 = W, (N - 1) * float((rw * s) @ (rw * s))
        fuera = np.ones(len(s), bool)
    else:
        def ml(t):
            Z = sigma(t)
            sg, ld = np.linalg.slogdet(Z)
            if sg <= 0 or np.linalg.eigvalsh(Z)[0] <= 1e-9:
                return 1e8
            return ld + np.trace(SM @ np.linalg.inv(Z)) - np.linalg.slogdet(SM)[1] - p

        def grad(t):
            Zi = np.linalg.inv(sigma(t))
            R = Zi - Zi @ SM @ Zi
            return jac(impl, t).T @ (R[I, J] * np.where(I == J, 1, 2))
        o = optimize.minimize(ml, t0, jac=grad, method="BFGS", options={"gtol": 1e-8, "maxiter": 2000})
        t, bien = o.x, o.fun < 1e7 and np.abs(grad(o.x)).max() < 1e-4
        chi = N * o.fun

        def normal(Z):
            Zi = np.linalg.inv(Z)
            f = np.where(I == J, 1, 2) / 2
            return .5 * (Zi[np.ix_(I, I)] * Zi[np.ix_(J, J)] + Zi[np.ix_(I, J)] * Zi[np.ix_(J, I)]) * np.outer(f, f) * 2
        W, W0 = normal(sigma(t)), normal(np.diag(np.diag(SM)))
        chi0 = N * (np.log(np.diag(SM)).sum() - np.linalg.slogdet(SM)[1])
        fuera = I != J
    D = jac(impl, t)
    H = np.linalg.pinv(D.T @ W @ D)
    BB = H @ D.T @ W
    V = BB @ G @ BB.T / N
    gl, gl0 = len(s) - K, int(fuera.sum())

    def escala(chi, W, D, gl):
        if gl <= 0:
            return 0.0, 1.0, 1.0
        UG = (W - W @ D @ np.linalg.pinv(D.T @ W @ D) @ D.T @ W) @ G if D is not None else W @ G
        t1, t2 = np.trace(UG), np.trace(UG @ UG)
        if ordinales:
            a = np.sqrt(gl / t2)
            x = chi * a + gl - np.sqrt(gl * t1**2 / t2)
        else:
            x = chi / (t1 / gl)
        return x, stats.chi2.sf(x, gl), chi / x if x else 1.0
    D0 = None if ordinales else np.eye(len(s))[:, I == J]
    xs, ps, _ = escala(chi, W, D, gl)
    x0, _, _ = escala(chi0, W0, D0, gl0)
    a, c = max(xs - gl, 0), max(x0 - gl0, xs - gl, 0)
    r = s - impl(t)
    RR = np.zeros((p, p))
    RR[I, J] = RR[J, I] = r if ordinales else r / np.sqrt(np.diag(SM)[I] * np.diag(SM)[J])
    ind = {"casos": N, "gl": gl, "chi2": chi, "chi2_escalada": xs, "p_escalada": ps if gl > 0 else np.nan, "cfi_escalado": 1 - a / c if c else 1.0,
           "tli_escalado": 1 - ((xs - gl) / gl) / ((x0 - gl0) / gl0) if gl > 0 else 1.0, "rmsea_escalado": np.sqrt(a / (gl * N)) if gl > 0 else 0.0,
           "srmr": float(np.sqrt((RR[np.triu_indices(p)] ** 2).sum() / (p * (p + 1) / 2))), "convergio": bool(bien)}

    def estandar(t):
        A, S = matrices(t)
        C = sigma(t, True)
        de = np.sqrt(np.r_[np.ones(p) if ordinales else np.diag(C)[:p], np.diag(C)[p:]])
        if ordinales:
            # Con respuestas ordinales la varianza residual es lo que le falta a cada una para llegar a 1
            S[range(p), range(p)] = 1 - np.diag(C)[:p]
        o = []
        for x in filas:
            i, j = pos[x[0]], pos[x[2]]
            v = {"=~": A[j, i], "~": A[i, j], "~~": S[i, j]}[x[1]]
            o.append(v * de[i] / de[j] if x[1] == "=~" else v * de[j] / de[i] if x[1] == "~" else v / (de[i] * de[j]) if i == j else
                     v / np.sqrt(abs(S[i, i] * S[j, j])) if S[i, i] and S[j, j] else v / (de[i] * de[j]))
        return np.array(o)
    est, JS = estandar(t), jac(estandar, t)
    ee_std = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", JS, V, JS), 0))
    z = stats.norm.ppf((1 + confianza) / 2)
    f = []
    for x, c, e, ee in zip(filas, k, est, ee_std):
        v, sv = (x[3], np.nan) if c < 0 else (t[c], np.sqrt(V[c, c]))
        f.append((x[0], x[1], x[2], v, sv, 2 * stats.norm.sf(abs(v / sv)) if sv > 0 else np.nan, e, ee, e - z * ee, e + z * ee))
    if ordinales:
        C = np.diag(sigma(t))
        for i, v in enumerate(ov):
            f.append((v, "~~", v, 1 - C[i], np.nan, np.nan, 1 - C[i], np.nan, np.nan, np.nan))
    par_ = pd.DataFrame(f, columns=["izquierda", "op", "derecha", "estimacion", "error_estandar", "p", "estandarizado", "ee_estandarizado", "li", "ls"])
    res = pd.DataFrame(RR, index=ov, columns=ov)
    texto = f"{'Correlaciones policóricas (WLSMV)' if ordinales else 'Variables continuas (ML)'}, {num(N)} casos, {num(len(np.unique(diseno.upm[usa])))} UPM y {num(len(np.unique(diseno.estrato[usa])))} estratos"
    if not bien:
        avisar(True, "!", "El modelo no convergió: no uses estas estimaciones.")
    if mensajes:
        avisar(True, "✔", f"Ajusté el modelo: {texto}.")
        fuera_ = int(diseno.dentro.sum()) - N
        if fuera_:
            avisar(True, "!", f"Quedaron fuera {num(fuera_)} casos con datos faltantes.")
        avisar(True, "ℹ", "Reporta los índices escalados: son los que toman en cuenta el diseño.")
    return ModeloSEM(par_, ind, res, N, texto)
