"""Editor de gráficas en el navegador para tus tablas de pandas, con el código de Python o R al final.

    import graficasMX as gr
    gr.graficar(d)
    print(gr.ultimo_codigo())
"""
import json
import secrets
import shutil
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd

from territorioMX._comun import ErrorMx, alto, avisar, exige_tabla, num, y_lista

__version__ = "0.5.3"
__all__ = ["graficar", "ultimo_codigo", "cerrar_graficas", "copiar_creador", "ErrorMx"]
_APP = Path(__file__).parent / "app" / "index.html"
_estado = {"servidor": None, "codigo": None}


def _empaca(d, nombre):
    if hasattr(d, "geometry") and hasattr(d, "to_crs"):
        d = pd.DataFrame(d.drop(columns=d.geometry.name))
    fuera, cols, niveles = [], [], {}
    for c in d.columns:
        s = d[c]
        if s.dtype == object and s.dropna().map(lambda v: isinstance(v, (list, dict, set, tuple, np.ndarray))).any():
            fuera.append(str(c))
            continue
        if isinstance(s.dtype, pd.CategoricalDtype):
            niveles[str(c)] = [str(x) for x in s.cat.categories]
        if pd.api.types.is_bool_dtype(s):
            v = [None if pd.isna(x) else "Sí" if x else "No" for x in s]
        elif pd.api.types.is_numeric_dtype(s):
            v = [float(x) if np.isfinite(x) else None for x in s.to_numpy(float, na_value=np.nan)]
        else:
            v = [None if pd.isna(x) else str(x)[:10] if isinstance(x, pd.Timestamp) else str(x) for x in s.astype(object)]
        cols.append((str(c), v))
    if fuera:
        avisar(True, "!", f"Quité {y_lista(fuera)}: no son de texto ni de números.")
    if not cols or not len(d):
        alto("La tabla está vacía.")
    if len(d) > 50000:
        avisar(True, "!", f"Son {num(len(d))} renglones y el navegador puede ir lento. Resume la tabla antes si puedes.")
    return json.dumps({"nombre": nombre, "c": [c for c, _ in cols], "niveles": niveles, "f": [v for _, v in cols]}, ensure_ascii=False).encode()


def _nombre_de(d):
    """Cómo se llama la tabla en tu cuaderno, para que el código la use."""
    f = sys._getframe(2)
    return next((k for k, v in {**f.f_globals, **f.f_locals}.items() if v is d and not k.startswith("_")), "datos")


def graficar(datos=None, nombre=None, en="auto", alto_px=720):
    """Abre el editor con tu tabla. en: "cuaderno", "navegador" o "auto"."""
    if en not in ("auto", "cuaderno", "navegador", "nada"):
        alto('en debe ser "auto", "cuaderno" o "navegador".')
    if datos is None:
        import webbrowser
        if en != "nada":
            webbrowser.open(_APP.as_uri())
        return None
    exige_tabla(datos)
    nombre = nombre or _nombre_de(datos)
    cuerpo, clave = _empaca(datos, nombre), secrets.token_urlsafe(18)
    cerrar_graficas(mensajes=False)

    class Atiende(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _manda(self, estado, tipo, b):
            self.send_response(estado)
            for k, v in (("Content-Type", tipo), ("Content-Length", str(len(b))), ("Cache-Control", "no-store"), ("X-Content-Type-Options", "nosniff"), ("Referrer-Policy", "no-referrer")):
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(b)

        def _ajeno(self):
            # Sólo contesta a la página que abrió graficar()
            p = self.server.server_address[1]
            casa = {f"127.0.0.1:{p}", f"localhost:{p}"}
            o = self.headers.get("Origin")
            return self.headers.get("Host") not in casa or (o is not None and o not in {f"http://{c}" for c in casa})

        def do_GET(self):
            r = self.path.split("?")[0]
            if self._ajeno():
                return self._manda(403, "text/plain", b"No")
            if r == f"/{clave}/":
                return self._manda(200, "text/html; charset=utf-8", _APP.read_bytes())
            if r == f"/{clave}/datos":
                return self._manda(200, "application/json; charset=utf-8", cuerpo)
            self._manda(404, "text/plain", b"No")

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            if self._ajeno() or self.path != f"/{clave}/codigo" or n > 5_000_000:
                return self._manda(403, "text/plain", b"No")
            # El código se guarda, nunca se ejecuta solo
            _estado["codigo"] = self.rfile.read(n).decode("utf-8")
            self._manda(200, "text/plain", b"ok")

    s = ThreadingHTTPServer(("127.0.0.1", 0), Atiende)
    s.daemon_threads = True
    threading.Thread(target=s.serve_forever, daemon=True).start()
    _estado["servidor"] = s
    url = f"http://127.0.0.1:{s.server_address[1]}/{clave}/?py=1"
    avisar(True, "✔", f"Editor abierto con {nombre}: {num(len(datos))} renglones. Al terminar, usa Mandar a Python en la pestaña Código y luego ultimo_codigo().")
    if en == "cuaderno" or (en == "auto" and "ipykernel" in sys.modules):
        from IPython.display import IFrame, display
        display(IFrame(url, "100%", alto_px))
        avisar(True, "ℹ", f"Si no se ve aquí, ábrelo en otra pestaña: {url}")
    elif en != "nada":
        import webbrowser
        webbrowser.open(url)
    return None if en != "nada" else url


def ultimo_codigo():
    """El código que mandaste desde el editor."""
    return _estado["codigo"]


def cerrar_graficas(mensajes=True):
    """Apaga el editor."""
    s, _estado["servidor"] = _estado["servidor"], None
    if s is not None:
        s.shutdown()
        s.server_close()
    avisar(mensajes, "ℹ", "Editor cerrado." if s else "No había ningún editor abierto.")


def copiar_creador(archivo, reemplazar=False):
    """Copia el editor como un archivo HTML que funciona solo, sin Python."""
    if Path(archivo).exists() and not reemplazar:
        alto(f"{archivo} ya existe. Usa reemplazar=True para escribir encima.")
    shutil.copyfile(_APP, archivo)
    return archivo
