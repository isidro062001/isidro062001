# -*- coding: utf-8 -*-
"""
Prototipo: búsqueda exacta del frente de Pareto (Z, HHI) de árboles de
segmentación de depósitos a plazo, con DATOS DE JUGUETE.

Entradas (dos CSV independientes, como en el modelo real)
--------------------------------------------------------
- df_vencidos: depósitos ya vencidos y preprocesados (exclusiones, etc. ya
  aplicadas fuera de este script). Una fila por acuerdo:
    CSB, Sub_acuerdo, Acuerdo, perInicio, Saldo_inicio, perVencimiento,
    Fijo_Variable, Sector, tipoPlazo, tipoSaldo, tipoRemuneracion,
    Saldo_final, TDRR      (TDRR = 1 - Saldo_final / Saldo_inicio; admite
                            reembolsos parciales)
  De aquí sale la salida del modelo y la métrica Z.
- df_vivos: stock vivo a FECHA_HHI (conjunto de "test" para el HHI):
    CSB, Acuerdo, Sub_acuerdo, perInicio, Saldo_acreedor, Fijo_Variable,
    Sector, tipoPlazo, tipoSaldo, tipoRemuneracion

Estructura del script
---------------------
1. Configuración.
2. Generación de los dos CSV de juguete (solo para probar; con datos reales
   se pone GENERAR_JUGUETE = False y se apuntan las rutas a vuestros CSV).
3. Representación de un árbol de segmentación y asignación de "grupo".
4. Lectura, salida del modelo (CSB, grupo, perInicio, Saldo_final,
   Saldo_inicial, TDRR) y métricas Z y HHI calculadas directamente.
5. Programación dinámica: frente de Pareto exacto por caja.
6. Árbol actual como referencia, verificación y resumen.

Ideas clave del algoritmo
-------------------------
- La raíz es fija: Fijo/Variable x Sector (10 raíces).
- Bajo cada raíz, un "nodo" es una combinación parcial de valores de las
  variables libres (tipoPlazo, tipoSaldo, tipoRemuneracion). Hay 4*4*3 = 48
  nodos por raíz (cada variable: fijada a uno de sus valores o sin fijar).
- En cada nodo hay dos opciones: dejarlo como hoja (un segmento) o partirlo
  por una variable libre aún no usada, por TODOS sus valores. El subárbol
  óptimo de cada hijo no depende de lo que pase fuera del nodo, porque Z y
  HHI son SUMAS por hoja:
      Z   = sum_hojas  Saldo_inicial de las cohortes con Saldo_final = 0
            (con Z_PONDERADA = False: nº de cohortes con Saldo_final = 0)
      Para comparar cajas se informa Z / Saldo_inicio total de la caja; como
      ese denominador es constante en cada caja, optimizar Z o el ratio es lo mismo.
      HHI = sum_hojas (100 * saldo_vivo_hoja / saldo_vivo_total_caja)^2
      P   = nº de particiones del árbol cuyos hijos NO difieren en TDRR
            (Mann-Whitney por pares + Holm). Solo en MODO_TEST = "penalizacion".
- El test compara solo hermanos (hijos de una misma partición), así que es
  local y la DP sigue siendo exacta. Si una partición por todos los valores no
  pasa, se prueban particiones con categorías hermanas fusionadas (12M | 24M+36M),
  que son nodos más de la DP (un nodo puede fijar una variable a una tupla).
  Por eso basta con guardar, por nodo, su frente de Pareto (Z, HHI, P) y
  combinar frentes de hijos (suma de Minkowski + filtro de dominados).
- HHI <= HHI_MAX es siempre una restricción. El test puede ser una penalización
  (P), un veto (versión anterior) o desactivarse: ver MODO_TEST.
"""

import time
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2, mannwhitneyu

# =============================================================================
# 1. CONFIGURACIÓN
# =============================================================================
DIR_DATOS = Path(__file__).resolve().parent / "datos_juguete"
RUTA_VENCIDOS = DIR_DATOS / "df_vencidos.csv"
RUTA_VIVOS = DIR_DATOS / "df_vivos.csv"
GENERAR_JUGUETE = True           # False con datos reales

FECHA_ANALISIS = 202512          # fecha de análisis de los vencidos (solo se usa para generar el juguete y para un aviso)
FECHA_HHI = 202509               # fecha del stock vivo
Z_PONDERADA = True               # Z = saldo inicial de las cohortes con Saldo_final 0 (False: nº de cohortes)
UMBRAL_SALDO_INICIAL = 1000      # cohortes con Saldo_inicial < umbral no cuentan en Z ni en el test (None = sin umbral)
# Test de diferencia entre los hijos (hermanos) de cada partición: Mann-Whitney por pares + Holm
# dentro de esa partición. Nunca se compara con segmentos de otras ramas.
#   "veto":         la partición que no pasa se prohíbe
#   "penalizacion": la partición que no pasa se permite y suma 1 a P, tercer objetivo del frente
#   "off":          no se aplica (los motivos se siguen contando en el diagnóstico)
MODO_TEST = "veto"
ALPHA = 0.05
# Fusión de categorías hermanas (p.ej. 12M | 24M+36M) como particiones candidatas:
#   "contiguas": solo grupos de valores consecutivos en el orden de VARS_LIBRES (12M<24M<36M, ALTO>MEDIO>BAJO)
#   "todas":     cualquier agrupación en 2 o más grupos (añade p.ej. ALTO+BAJO | MEDIO)
#   "ninguna":   solo la partición por todos los valores
FUSIONES = "contiguas"
FUSIONES_SOLO_SI_FALLA = True    # True: las fusiones solo se prueban si la partición completa no pasa el test
# Variables que se comparan entre hermanos (por cohorte) y cómo se combinan sus p-valores por par:
VARIABLES_TEST = ["TDRR"]        # añadir "Saldo_inicial" para un test combinado como el de producción
COMBINACION_PVALORES = "producto"  # "producto" (como en producción; NO es un p-valor válido) o "fisher" (supone independencia)
MIN_COHORTES_TEST = 5            # mínimo de cohortes válidas por hijo
MIN_COHORTES_VETO = True         # True: un hijo con menos cohortes prohíbe la partición en cualquier modo (salvo off);
                                 # False: en modo penalización cuenta como un fallo más (P + 1)
P_MAX = 5                        # modo penalización: se descartan árboles con más de P_MAX particiones que no pasan
                                 # (poda exacta; None = sin límite, el frente puede crecer mucho)
MAX_FILAS_FRENTE = 40            # filas del frente que se imprimen por caja
N_VERIFICAR_EXTRA = 20           # soluciones adicionales, al azar, que se verifican con el cálculo directo
HHI_MAX = 2500
SEMILLA = 42

COL_FV = "Fijo_Variable"
VALORES_FV = ["F", "V"]
SECTORES = ["FINANCIERO", "MAYORISTA", "MINORISTA", "PYME_MAY", "PYME_MIN"]
VARS_LIBRES = {
    "tipoPlazo": ["12M", "24M", "36M"],
    "tipoSaldo": ["ALTO", "MEDIO", "BAJO"],
    "tipoRemuneracion": ["REM", "NOREM"],
}
VARS_TODAS = [COL_FV, "Sector"] + list(VARS_LIBRES)
MESES_PLAZO = {"12M": 12, "24M": 24, "36M": 36}  # solo para el juguete

# Cajas de juguete: CSB -> (nº de acuerdos vencidos, nº de acuerdos vivos)
CAJAS_JUGUETE = {198: (3500, 600), 2048: (10000, 1700), 3058: (25000, 4000)}


# Utilidades de periodos YYYYMM <-> índice mensual
def ym_a_idx(ym):
    ym = np.asarray(ym)
    return (ym // 100) * 12 + (ym % 100) - 1


def idx_a_ym(idx):
    idx = np.asarray(idx)
    return (idx // 12) * 100 + (idx % 12) + 1


# =============================================================================
# 2. DATOS DE JUGUETE (dos CSV independientes)
# =============================================================================
def _atributos(n, rng):
    """Variables de segmentación y saldo de apertura de n acuerdos sintéticos."""
    fv = rng.choice(VALORES_FV, n, p=[0.8, 0.2])
    sector = rng.choice(SECTORES, n, p=[0.08, 0.10, 0.55, 0.10, 0.17])
    es_min = sector == "MINORISTA"
    # 36M existe en todos los sectores; fuera de minorista es menos frecuente
    plazo = np.where(es_min,
                     rng.choice(["12M", "24M", "36M"], n, p=[0.50, 0.30, 0.20]),
                     rng.choice(["12M", "24M", "36M"], n, p=[0.55, 0.30, 0.15]))
    tsaldo = rng.choice(["ALTO", "MEDIO", "BAJO"], n, p=[0.15, 0.35, 0.50])
    rem = rng.choice(["REM", "NOREM"], n, p=[0.6, 0.4]).astype(object)
    rem[fv == "V"] = np.nan  # los variables no tienen REM/NOREM (tipo referenciado)
    media_log = pd.Series(tsaldo).map({"ALTO": np.log(150_000), "MEDIO": np.log(25_000),
                                       "BAJO": np.log(4_000)}).to_numpy().astype(float)
    media_log += np.where(np.isin(sector, ["FINANCIERO", "MAYORISTA"]), np.log(20), 0)
    saldo = np.round(rng.lognormal(media_log, 0.6), 2)
    return fv, sector, plazo, tsaldo, rem, saldo


def generar_vencidos(csb, n, rng):
    fv, sector, plazo, tsaldo, rem, saldo = _atributos(n, rng)
    meses = pd.Series(plazo).map(MESES_PLAZO).to_numpy()
    # inicio tal que el vencimiento sea <= FECHA_ANALISIS
    ini = ym_a_idx(201601) + (rng.random(n) * (ym_a_idx(FECHA_ANALISIS) - meses - ym_a_idx(201601) + 1)).astype(int)

    # Probabilidad de reembolso TOTAL anticipado (logística). Hay señal real en
    # sector, plazo y saldo; tipoRemuneracion solo influye en F-MINORISTA.
    es_min = sector == "MINORISTA"
    score = pd.Series(sector).map({"FINANCIERO": 0.3, "MAYORISTA": 0.0, "MINORISTA": -1.6,
                                   "PYME_MAY": -0.6, "PYME_MIN": -0.9}).to_numpy().astype(float)
    score += pd.Series(plazo).map({"12M": -0.5, "24M": 0.0, "36M": 0.6}).to_numpy()
    score += np.where(es_min, pd.Series(tsaldo).map({"ALTO": 0.8, "MEDIO": 0.2, "BAJO": -0.3}).to_numpy(), 0)
    score += np.where(es_min & (fv == "F") & (rem == "NOREM"), 0.7, 0)
    score += np.where(fv == "V", 0.4, 0)
    score += rng.normal(0, 0.1)  # efecto caja
    p_total = 1 / (1 + np.exp(-score))

    total = rng.random(n) < p_total
    parcial = ~total & (rng.random(n) < 0.20)          # 20 % del resto: reembolso parcial
    fraccion_restante = np.where(total, 0.0, np.where(parcial, rng.uniform(0.2, 0.95, n), 1.0))
    saldo_final = np.round(saldo * fraccion_restante, 2)

    return pd.DataFrame({
        "CSB": csb,
        "Sub_acuerdo": rng.integers(1, 3, n),
        "Acuerdo": rng.choice(10**8, n, replace=False),
        "perInicio": idx_a_ym(ini),
        "Saldo_inicio": saldo,
        "perVencimiento": idx_a_ym(ini + meses),
        COL_FV: fv,
        "Sector": sector,
        "tipoPlazo": plazo,
        "tipoSaldo": tsaldo,
        "tipoRemuneracion": rem,
        "Saldo_final": saldo_final,
        "TDRR": 1 - saldo_final / saldo,
    })


def generar_vivos(csb, n, rng):
    """Stock vivo a FECHA_HHI, generado de forma independiente de los vencidos."""
    fv, sector, plazo, tsaldo, rem, saldo = _atributos(n, rng)
    meses = pd.Series(plazo).map(MESES_PLAZO).to_numpy()
    fecha = ym_a_idx(FECHA_HHI)
    ini = fecha - (rng.random(n) * meses).astype(int)   # vivo: fecha - meses < inicio <= fecha
    saldo = np.where(rng.random(n) < 0.10, np.round(saldo * rng.uniform(0.3, 0.95, n), 2), saldo)
    return pd.DataFrame({
        "CSB": csb,
        "Acuerdo": rng.choice(10**8, n, replace=False),
        "Sub_acuerdo": rng.integers(1, 3, n),
        "perInicio": idx_a_ym(ini),
        "Saldo_acreedor": saldo,
        COL_FV: fv,
        "Sector": sector,
        "tipoPlazo": plazo,
        "tipoSaldo": tsaldo,
        "tipoRemuneracion": rem,
    })


def escribir_csv_juguete():
    rng = np.random.default_rng(SEMILLA)
    DIR_DATOS.mkdir(exist_ok=True)
    venc = pd.concat([generar_vencidos(c, nv, rng) for c, (nv, _) in CAJAS_JUGUETE.items()], ignore_index=True)
    viv = pd.concat([generar_vivos(c, nvi, rng) for c, (_, nvi) in CAJAS_JUGUETE.items()], ignore_index=True)
    venc.to_csv(RUTA_VENCIDOS, index=False)
    viv.to_csv(RUTA_VIVOS, index=False)


# =============================================================================
# 3. ÁRBOLES DE SEGMENTACIÓN
# =============================================================================
# Una "segmentación" es un dict {(FV, Sector): subárbol}.
# Un subárbol es None (hoja) o una tupla (variable, {valor: subárbol}).
# El nombre del grupo es FV-SECTOR seguido de los valores en el orden del camino.

def etiqueta(val):
    """Una rama puede agrupar varios valores con una tupla, p.ej. ("24M", "36M").
    Solo se usa para describir el árbol actual; la optimización parte siempre por todos los valores."""
    return "+".join(val) if isinstance(val, tuple) else val


def mascara_cond(df, cond):
    """Máscara booleana de las filas que cumplen cond = {variable: valor o tupla de valores}."""
    m = np.ones(len(df), dtype=bool)
    for var, val in cond.items():
        m &= (df[var].isin(val) if isinstance(val, tuple) else df[var] == val).to_numpy()
    return m


def hojas(segmentacion):
    """Devuelve [(condiciones, nombre_grupo)] de todas las hojas."""
    salida = []

    def recorrer(sub, cond, nombre):
        if sub is None:
            salida.append((cond, nombre))
            return
        var, ramas = sub
        for val, hijo in ramas.items():
            recorrer(hijo, {**cond, var: val}, f"{nombre}-{etiqueta(val)}")

    for (fv, sec), sub in segmentacion.items():
        recorrer(sub, {COL_FV: fv, "Sector": sec}, f"{fv}-{sec}")
    return salida


def asignar_grupo(df, segmentacion):
    grupo = pd.Series(pd.NA, index=df.index, dtype="object")
    for cond, nombre in hojas(segmentacion):
        grupo[mascara_cond(df, cond)] = nombre
    assert grupo.notna().all(), "Hay depósitos sin segmento"
    return grupo


def imprimir_arbol(segmentacion, solo_partidas=True):
    """Imprime las raíces que se parten (las hojas-raíz se resumen en una línea)."""
    sin_partir = []

    def rec(sub, nivel):
        var, ramas = sub
        for val, hijo in ramas.items():
            print("    " * nivel + f"{var} = {etiqueta(val)}")
            if hijo is not None:
                rec(hijo, nivel + 1)

    for (fv, sec), sub in segmentacion.items():
        if sub is None:
            sin_partir.append(f"{fv}-{sec}")
        else:
            print(f"  {fv}-{sec}")
            rec(sub, 2)
    if sin_partir:
        print("  Sin partir: " + ", ".join(sin_partir))


# =============================================================================
# 4. LECTURA, SALIDA DEL MODELO Y MÉTRICAS CALCULADAS DIRECTAMENTE
# =============================================================================
def leer_datos():
    venc = pd.read_csv(RUTA_VENCIDOS)
    viv = pd.read_csv(RUTA_VIVOS)
    for nombre, df, cols in [("df_vencidos", venc, VARS_TODAS + ["CSB", "perInicio", "Saldo_inicio", "Saldo_final"]),
                             ("df_vivos", viv, VARS_TODAS + ["CSB", "Saldo_acreedor"])]:
        faltan = set(cols) - set(df.columns)
        assert not faltan, f"{nombre}: faltan columnas {faltan}"
        for var in VARS_TODAS:
            validos = VALORES_FV if var == COL_FV else SECTORES if var == "Sector" else VARS_LIBRES[var]
            raros = set(df[var].dropna().unique()) - set(validos)
            assert not raros, f"{nombre}.{var}: valores no previstos {raros}"
            # tipoRemuneracion: obligatorio en F y vacío en V; el resto, siempre informado
            debe_estar = (df[COL_FV] == "F") if var == "tipoRemuneracion" else pd.Series(True, index=df.index)
            assert df.loc[debe_estar, var].notna().all(), f"{nombre}.{var}: nulos donde no debería"
            if var == "tipoRemuneracion":
                assert df.loc[~debe_estar, var].isna().all(), f"{nombre}: hay V con tipoRemuneracion informado"
    if (venc["perVencimiento"] > FECHA_ANALISIS).any():
        print(f"AVISO: hay vencidos con perVencimiento > {FECHA_ANALISIS}")
    return venc, viv


def salida_modelo(venc, segmentacion):
    """Salida del modelo: (CSB, grupo, perInicio, Saldo_final, Saldo_inicial, TDRR)."""
    v = venc.assign(grupo=asignar_grupo(venc, segmentacion))
    out = (v.groupby(["CSB", "grupo", "perInicio"], as_index=False)
             .agg(Saldo_final=("Saldo_final", "sum"), Saldo_inicial=("Saldo_inicio", "sum")))
    out["TDRR"] = 1 - out["Saldo_final"] / out["Saldo_inicial"]
    return out


def z_cohortes(saldo_inicial, saldo_final):
    """Z de un conjunto de cohortes (ya filtradas por umbral). La usan la DP y el cálculo directo."""
    ceros = saldo_final == 0
    return float(saldo_inicial[ceros].sum()) if Z_PONDERADA else int(ceros.sum())


def calcular_Z(salida):
    s = salida
    if UMBRAL_SALDO_INICIAL is not None:
        s = s[s["Saldo_inicial"] >= UMBRAL_SALDO_INICIAL]
    return z_cohortes(s["Saldo_inicial"], s["Saldo_final"])


def n_cohortes_cero(salida):
    """Nº de filas de salida con Saldo_final 0 (la Z antigua), solo informativo."""
    s = salida
    if UMBRAL_SALDO_INICIAL is not None:
        s = s[s["Saldo_inicial"] >= UMBRAL_SALDO_INICIAL]
    return int((s["Saldo_final"] == 0).sum())


def calcular_HHI(viv, segmentacion):
    v = viv.assign(grupo=asignar_grupo(viv, segmentacion))
    cuotas = v.groupby("grupo")["Saldo_acreedor"].sum() / v["Saldo_acreedor"].sum()
    return float(((100 * cuotas) ** 2).sum())


# =============================================================================
# 5. PROGRAMACIÓN DINÁMICA
# =============================================================================
def preagregar(venc, viv):
    """Se hace UNA vez por caja: cohortes a nivel 5 variables x perInicio (de df_vencidos)
    y stock vivo a nivel 5 variables (de df_vivos)."""
    # dropna=False: tipoRemuneracion es NaN en los V y no deben perderse al agrupar
    cohortes = (venc.groupby(VARS_TODAS + ["perInicio"], as_index=False, dropna=False)
                    .agg(Si=("Saldo_inicio", "sum"), Sf=("Saldo_final", "sum")))
    stock = viv.groupby(VARS_TODAS, as_index=False, dropna=False)["Saldo_acreedor"].sum()
    return cohortes, stock


def domina_debil(a, b):
    """a, b = (Z, HHI, P, ...). True si a es <= que b en las tres métricas (con tolerancia en Z y HHI)."""
    return a[0] <= b[0] + 1e-9 and a[1] <= b[1] + 1e-9 and a[2] <= b[2]


def filtro_pareto(puntos, hhi_max=HHI_MAX, p_max=None):
    """puntos = [(Z, HHI, P, árbol)]. Devuelve los no dominados (menos es mejor en las tres métricas);
    si varios empatan en las tres, se queda uno. Con P siempre 0 (modos veto y off) equivale al
    filtro (Z, HHI) anterior.
    Poda (exacta, porque las tres métricas solo crecen al sumar): HHI > hhi_max y P > p_max."""
    p_max = P_MAX if p_max is None else p_max
    puntos = sorted((p for p in puntos if p[1] <= hhi_max + 1e-9 and (p_max is None or p[2] <= p_max)),
                    key=lambda p: (p[0], p[1], p[2]))
    # Recorriendo por Z creciente, p está dominado si algún punto ya aceptado con P' <= P tiene HHI' <= HHI.
    # min_hhi[k] = menor HHI aceptado con P = k. Como P es un entero pequeño, el coste es O(n * nº de P).
    frente, min_hhi = [], {}
    for p in puntos:
        if any(h <= p[1] + 1e-9 for k, h in min_hhi.items() if k <= p[2]):
            continue
        frente.append(p)
        min_hhi[p[2]] = min(min_hhi.get(p[2], np.inf), p[1])
    return frente


def suma_frentes(frente_a, frente_b, unir):
    """Suma de Minkowski de dos frentes + filtro. unir(árbol_a, árbol_b) combina las etiquetas."""
    return filtro_pareto([(za + zb, ha + hb, pa + pb, unir(ta, tb))
                          for za, ha, pa, ta in frente_a for zb, hb, pb, tb in frente_b])


def agrupaciones(var):
    """Particiones candidatas de los valores de var, como listas de grupos (un valor suelto o una
    tupla de valores fusionados). La primera es siempre la partición por todos los valores."""
    vals = VARS_LIBRES[var]
    completa = list(vals)
    if FUSIONES == "ninguna" or len(vals) < 3:
        return [completa]

    def particiones(xs):  # todas las particiones del conjunto xs (lista), conservando el orden
        if not xs:
            yield []
            return
        primero, resto = xs[0], xs[1:]
        for part in particiones(resto):
            yield [[primero]] + part
            for i in range(len(part)):
                yield part[:i] + [[primero] + part[i]] + part[i + 1:]

    candidatas = []
    for part in particiones(vals):
        if len(part) < 2 or len(part) == len(vals):
            continue  # un solo grupo no segmenta; todos sueltos = la completa
        if FUSIONES == "contiguas" and any(
                [vals.index(v) for v in g] != list(range(vals.index(g[0]), vals.index(g[0]) + len(g))) for g in part):
            continue
        grupos = sorted((g[0] if len(g) == 1 else tuple(g) for g in part),
                        key=lambda g: vals.index(g[0] if isinstance(g, tuple) else g))
        candidatas.append(grupos)
    return [completa] + candidatas


def p_valor_par(a, b):
    """p-valor de un par de hermanos. a, b = dicts {variable: array por cohorte}."""
    ps = []
    for var in VARIABLES_TEST:
        p = mannwhitneyu(a[var], b[var], alternative="two-sided").pvalue
        ps.append(1.0 if np.isnan(p) else p)
    if len(ps) == 1:
        return ps[0]
    if COMBINACION_PVALORES == "producto":
        return float(np.prod(ps))
    return float(chi2.sf(-2 * np.sum(np.log(ps)), 2 * len(ps)))  # Fisher


def evaluar_test(muestras):
    """Motivo de una partición. muestras = un dict {variable: array por cohorte válida} por hijo NO vacío.
      'un_hijo'      -> menos de 2 hijos con datos: partir no segmenta nada
      'min_cohortes' -> algún hijo con menos de MIN_COHORTES_TEST cohortes válidas
      'test_KdeM'    -> K de los M pares no son significativos tras Holm (alpha = ALPHA)
      'pasa'         -> todos los pares difieren"""
    if len(muestras) < 2:
        return "un_hijo"
    if any(len(m["TDRR"]) < MIN_COHORTES_TEST for m in muestras):
        return "min_cohortes"
    pvals = [p_valor_par(a, b) for a, b in combinations(muestras, 2)]
    # Holm descendente: se rechaza p_(k) mientras p_(k) <= alpha / (M - k + 1); al primer fallo se para
    pvals.sort()
    m = len(pvals)
    rechazadas = 0
    for k, pk in enumerate(pvals):
        if pk > ALPHA / (m - k):
            break
        rechazadas += 1
    no_sig = m - rechazadas
    return "pasa" if no_sig == 0 else f"test_{no_sig}de{m}"


def particion_permitida(motivo):
    """Devuelve (permitida, penalización) de una partición según MODO_TEST."""
    if motivo == "un_hijo":
        return False, 0
    if MODO_TEST == "off" or motivo == "pasa":
        return True, 0
    if MODO_TEST == "veto" or (motivo == "min_cohortes" and MIN_COHORTES_VETO):
        return False, 0
    return True, 1  # modo penalización: se permite y suma 1 a P


class OptimizadorCaja:
    def __init__(self, cohortes, stock):
        self.coh = cohortes
        self.stock = stock
        self.saldo_total = stock["Saldo_acreedor"].sum()
        self.memo = {}
        self.diag = Counter()         # motivos de las particiones completas evaluadas en optimizar(), una vez por (nodo, variable)
        self.diag_fusion = Counter()  # motivos de las particiones con categorías fusionadas

    def _filtrar(self, df, cond):
        return df[mascara_cond(df, cond)]

    def datos_nodo(self, cond):
        """Z y contribución al HHI si el nodo fuera hoja, y muestras por cohorte válida para el test."""
        c = self._filtrar(self.coh, cond).groupby("perInicio")[["Si", "Sf"]].sum()
        if UMBRAL_SALDO_INICIAL is not None:
            c = c[c["Si"] >= UMBRAL_SALDO_INICIAL]
        z = z_cohortes(c["Si"], c["Sf"])
        saldo = self._filtrar(self.stock, cond)["Saldo_acreedor"].sum()
        hhi = (100 * saldo / self.saldo_total) ** 2
        muestras = {"TDRR": (1 - c["Sf"] / c["Si"]).to_numpy(), "Saldo_inicial": c["Si"].to_numpy()}
        vacio = len(c) == 0 and saldo == 0
        return z, hhi, muestras, vacio

    def frente(self, cond):
        """Frente de Pareto [(Z, HHI, P, subárbol)] del nodo definido por cond (dict)."""
        clave = tuple(sorted(cond.items()))
        if clave in self.memo:
            return self.memo[clave]

        z, hhi, _, _ = self.datos_nodo(cond)
        candidatos = [(z, hhi, 0, None)]  # opción 1: hoja

        for var in VARS_LIBRES:  # opción 2: partir por una variable libre
            if var in cond:
                continue
            motivo_completa = None
            for i, grupos in enumerate(agrupaciones(var)):  # i = 0: todos los valores; i > 0: con fusiones
                if i > 0 and FUSIONES_SOLO_SI_FALLA and motivo_completa in ("pasa", "un_hijo"):
                    break
                hijos = []
                for grupo in grupos:
                    cond_h = {**cond, var: grupo}  # grupo = valor o tupla de valores fusionados
                    _, _, muestras_h, vacio = self.datos_nodo(cond_h)
                    # Ramas sin ningún depósito se ignoran. Así, en las raíces V los hijos REM y
                    # NOREM están vacíos (tipoRemuneracion es NaN) y la partición queda en 'un_hijo'.
                    if not vacio:
                        hijos.append((grupo, cond_h, muestras_h))
                motivo = evaluar_test([m for _, _, m in hijos])
                if i == 0:
                    motivo_completa = motivo
                    self.diag[motivo] += 1
                else:
                    self.diag_fusion[motivo] += 1
                permitida, pen = particion_permitida(motivo)
                if not permitida:
                    continue
                # Combinar los frentes de los hijos; la penalización de esta partición se suma una vez
                comb = [(0, 0.0, pen, {})]
                for grupo, cond_h, _ in hijos:
                    comb = suma_frentes(comb, self.frente(cond_h),
                                        lambda ramas, sub, g=grupo: {**ramas, g: sub})
                candidatos += [(zc, hc, pc, (var, ramas)) for zc, hc, pc, ramas in comb]

        resultado = filtro_pareto(candidatos)
        self.memo[clave] = resultado
        return resultado

    def optimizar(self):
        """Frente global: suma de los frentes de las 10 raíces."""
        total = [(0, 0.0, 0, {})]
        for fv in VALORES_FV:
            for sec in SECTORES:
                f = self.frente({COL_FV: fv, "Sector": sec})
                total = suma_frentes(total, f, lambda seg, sub, k=(fv, sec): {**seg, k: sub})
        return total  # ya filtrado por HHI <= HHI_MAX


# =============================================================================
# 6. ÁRBOL ACTUAL, VERIFICACIÓN Y RESUMEN
# =============================================================================
def arbol_actual():
    """Árbol vigente. Fuera de minorista se parte en 12M (<= 12 meses) y >12M;
    aquí la rama >12M se representa con la tupla ("24M", "36M")."""
    plazos = {p: None for p in VARS_LIBRES["tipoPlazo"]}
    saldos = lambda sub: ("tipoSaldo", {s: sub for s in VARS_LIBRES["tipoSaldo"]})
    seg = {}
    for fv in VALORES_FV:
        for sec in SECTORES:
            if sec != "MINORISTA":
                seg[(fv, sec)] = ("tipoPlazo", {"12M": None, ("24M", "36M"): None})
            elif fv == "F":
                seg[(fv, sec)] = ("tipoPlazo", {
                    "12M": saldos(("tipoRemuneracion", {"REM": None, "NOREM": None})),
                    "24M": saldos(None),
                    "36M": saldos(None),
                })
            else:
                seg[(fv, sec)] = ("tipoPlazo", dict(plazos))
    return seg


def fallos_test(seg, opt):
    """Particiones de un árbol que no pasan el test: [(nombre, motivo)]. Se usa para el árbol
    actual y para verificar la P de la DP; no toca opt.diag."""
    fallos = []

    def rec(sub, cond, nombre):
        if sub is None:
            return
        var, ramas = sub
        muestras = []
        for val in ramas:
            _, _, t, vacio = opt.datos_nodo({**cond, var: val})
            if not vacio:
                muestras.append(t)
        motivo = evaluar_test(muestras)
        if motivo != "pasa":
            fallos.append((f"{nombre} por {var}", motivo))
        for val, hijo in ramas.items():
            rec(hijo, {**cond, var: val}, f"{nombre}-{etiqueta(val)}")

    for (fv, sec), sub in seg.items():
        rec(sub, {COL_FV: fv, "Sector": sec}, f"{fv}-{sec}")
    return fallos


def resumen_motivos(motivos):
    """Counter -> texto ordenado: un_hijo, min_cohortes, test_* y pasa."""
    orden = ["un_hijo", "min_cohortes"] + sorted(k for k in motivos if k.startswith("test_")) + ["pasa"]
    return ", ".join(f"{k} = {motivos[k]}" for k in orden if motivos.get(k))


def main():
    if GENERAR_JUGUETE:
        escribir_csv_juguete()
    df_vencidos, df_vivos = leer_datos()
    actual = arbol_actual()

    print("df_vencidos (cabeza):")
    print(df_vencidos.head().to_string(index=False))
    print("\ndf_vivos (cabeza):")
    print(df_vivos.head().to_string(index=False))
    salida_actual = salida_modelo(df_vencidos, actual)
    print("\nSalida del modelo con el árbol actual (cabeza):")
    print(salida_actual.head().to_string(index=False))
    print(f"\nModo del test: {MODO_TEST}; mínimo de cohortes como veto: {MIN_COHORTES_VETO}; "
          f"fusiones: {FUSIONES} (solo si falla la completa: {FUSIONES_SOLO_SI_FALLA}); "
          f"variables del test: {VARIABLES_TEST}")

    for csb in sorted(df_vencidos["CSB"].unique()):
        venc = df_vencidos[df_vencidos["CSB"] == csb]
        viv = df_vivos[df_vivos["CSB"] == csb]
        opt = OptimizadorCaja(*preagregar(venc, viv))
        sal = salida_actual[salida_actual["CSB"] == csb]

        z_act, h_act = calcular_Z(sal), calcular_HHI(viv, actual)
        base_z = venc["Saldo_inicio"].sum() if Z_PONDERADA else 1   # denominador del ratio
        fmt_z = (lambda z: f"{100 * z / base_z:.2f} %") if Z_PONDERADA else str
        fallos_act = fallos_test(actual, opt)
        p_act = len(fallos_act) if MODO_TEST == "penalizacion" else 0  # P solo existe en modo penalización
        print("\n" + "=" * 78)
        print(f"CSB {csb}: {len(venc)} acuerdos vencidos, {len(viv)} vivos a {FECHA_HHI}")
        print(f"Árbol actual: Z = {fmt_z(z_act)}, cohortes a 0 = {n_cohortes_cero(sal)}, "
              f"HHI = {h_act:.0f}, {len(hojas(actual))} segmentos, {len(sal)} filas de salida")
        print(f"  Particiones del árbol actual que NO pasan el test: {len(fallos_act)}"
              + (f" ({resumen_motivos(Counter(m for _, m in fallos_act))})" if fallos_act else ""))

        t0 = time.time()
        frente = opt.optimizar()
        print(f"Diagnóstico de las particiones evaluadas en la DP: {resumen_motivos(opt.diag)}")
        if opt.diag_fusion:
            print(f"  Candidatas con categorías fusionadas: {resumen_motivos(opt.diag_fusion)}")
        print(f"Frente de Pareto (HHI <= {HHI_MAX}, modo {MODO_TEST}): {len(frente)} soluciones; "
              f"nodos evaluados: {len(opt.memo)}; {time.time() - t0:.1f} s")
        if not frente:
            print(f"  Ninguna segmentación admisible cumple HHI <= {HHI_MAX}.")
            continue

        # Resumen por P y nº de soluciones que dominan al actual (directo sobre el frente)
        dominan = sum(domina_debil(s_, (z_act, h_act, p_act)) and s_[:3] != (z_act, h_act, p_act) for s_ in frente)
        print(f"  Soluciones que dominan al árbol actual en (Z, HHI, P): {dominan}")
        if MODO_TEST == "penalizacion":
            res = pd.DataFrame([{"P": p, "Z": z, "HHI": h} for z, h, p, _ in frente]).groupby("P").agg(
                soluciones=("Z", "size"), Z_min=("Z", "min"), HHI_min=("HHI", "min"))
            res["Z_min"] = res["Z_min"].map(fmt_z)
            res["HHI_min"] = res["HHI_min"].round().astype(int)
            print("  Resumen por P (nº de particiones que no pasan el test):")
            print("    " + res.to_string().replace("\n", "\n    "))

        # Verificación: recalcular Z, HHI y P desde df_vencidos y df_vivos. El cálculo directo es lento
        # (una salida del modelo por árbol), así que se comprueban las filas que se imprimen y una muestra.
        rng = np.random.default_rng(0)
        mostrar = list(range(min(MAX_FILAS_FRENTE, len(frente))))
        resto = np.arange(len(mostrar), len(frente))
        muestra = sorted(rng.choice(resto, min(N_VERIFICAR_EXTRA, len(resto)), replace=False).tolist())
        filas = []
        for i in mostrar + muestra:
            z, h, p, seg = frente[i]
            sal_seg = salida_modelo(venc, seg)
            z2, h2 = calcular_Z(sal_seg), calcular_HHI(viv, seg)
            p2 = len(fallos_test(seg, opt)) if MODO_TEST == "penalizacion" else 0
            assert np.isclose(z, z2, rtol=1e-9, atol=1e-6) and abs(h - h2) < 1e-6 and p == p2, (z, z2, h, h2, p, p2)
            if i in mostrar:
                domina = domina_debil((z, h, p), (z_act, h_act, p_act)) and (z, h, p) != (z_act, h_act, p_act)
                filas.append({"Z": fmt_z(z), "cohortes a 0": n_cohortes_cero(sal_seg), "HHI": round(h),
                              "P": p, "segmentos": len(hojas(seg)), "domina al actual": "sí" if domina else ""})
        print(f"  Verificación OK en {len(mostrar) + len(muestra)} de {len(frente)} soluciones: "
              "la DP coincide con el cálculo directo (Z, HHI y P).")
        if len(frente) > len(mostrar):
            print(f"  Se muestran las {len(mostrar)} de menor Z:")
        print("    " + pd.DataFrame(filas).to_string(index=False).replace("\n", "\n    "))

        z, h, p, seg = frente[0]
        print(f"\n  Solución de mínimo Z (Z = {fmt_z(z)}, HHI = {h:.0f}, P = {p}):")
        imprimir_arbol(seg)
        sin_fallos = [s for s in frente if s[2] == 0]
        if sin_fallos and sin_fallos[0] is not frente[0]:
            z, h, p, seg = sin_fallos[0]
            print(f"\n  Solución de mínimo Z con P = 0 (Z = {fmt_z(z)}, HHI = {h:.0f}):")
            imprimir_arbol(seg)


if __name__ == "__main__":
    main()
