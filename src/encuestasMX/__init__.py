"""Encuestas del INEGI y la ENSANUT: descargar, poner respuestas, estimar bien y comparar en el tiempo.

    import encuestasMX as em
    d = em.leer_encuesta("endutih", 2025, "usuarios", codificar=True)
    em.estimar(em.disenar(d), "p7_1", por="cve_ent")
"""
from territorioMX._comun import ErrorMx, datos_del_paquete

from ._areas import estimar_areas
from ._base import consultar_diccionario, encuestas_disponibles, marcar_encuesta, poner_diccionario, resumen_encuestas
from ._codificar import codificar, corregir_datos, revisar_datos, ver_correcciones
from ._diseno import Diseno, disenar, estimar, ficha_metodologica
from ._indicadores import calcular_indicador, indicadores_disponibles
from ._leer import carpeta_cache, leer_encuesta, opciones
from ._local import estimar_local
from ._ponderar import calibrar, comparar_composicion, disenar_calibrado, grupos_edad, margenes_mx, ponderar_propension, tamano_efectivo
from ._sem import ajustar_sem, correlacion_policorica
from ._sugerencias import activar_sugerencias, sugerir
from ._tiempo import apilar_ediciones, armonizar, comparar_ediciones, revisar_variables, unir_tablas

__version__ = "0.5.3"
__getattr__ = datos_del_paquete("encuestasMX", ["margenes_poblacion"])
__all__ = ["resumen_encuestas", "encuestas_disponibles", "leer_encuesta", "marcar_encuesta", "consultar_diccionario", "poner_diccionario", "codificar", "revisar_datos",
           "corregir_datos", "ver_correcciones", "disenar", "estimar", "estimar_areas", "estimar_local", "unir_tablas", "armonizar", "revisar_variables", "apilar_ediciones", "comparar_ediciones",
           "indicadores_disponibles", "calcular_indicador", "margenes_mx", "grupos_edad", "calibrar", "comparar_composicion", "tamano_efectivo", "ponderar_propension",
           "disenar_calibrado", "correlacion_policorica", "ajustar_sem", "ficha_metodologica", "activar_sugerencias", "sugerir", "carpeta_cache", "opciones", "Diseno", "ErrorMx"]
