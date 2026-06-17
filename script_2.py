import pandas as pd
import numpy as np
import urllib.request
import os
import time

print("=" * 65)
print("   LIMPIEZA DE DATOS - TITANIC DATASET")
print("   Técnica de carga: Chunking para grandes volúmenes")
print("=" * 65)

# ==============================================================================
# preparación: descargar y simular dataset grande
# ==============================================================================

CSV_URL = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
CSV_PATH = "titanic_original.csv"
CSV_LARGE = "titanic_large.csv"

# descargar el csv original si no existe
if not os.path.exists(CSV_PATH):
    print("\n[descarga] obteniendo dataset desde GitHub...")
    urllib.request.urlretrieve(CSV_URL, CSV_PATH)
    print("[descarga] listo.")

# simular dataset grande (~500k filas) replicando el original
if not os.path.exists(CSV_LARGE):
    print("\n[simulación] generando dataset grande (~500k filas) para demostrar chunking...")
    df_base = pd.read_csv(CSV_PATH)
    df_large = pd.concat([df_base] * 600, ignore_index=True)   # 891 * 600 ≈ 534k filas
    df_large.to_csv(CSV_LARGE, index=False)
    print(f"[simulación] archivo generado: {len(df_large):,} filas → {os.path.getsize(CSV_LARGE) / 1024 / 1024:.1f} MB")

print("\n" + "=" * 65)

# ==============================================================================
# fase 0: comparativa — carga completa vs chunking
# ==============================================================================

print("\n[fase 0] comparativa de métodos de carga")
print("-" * 65)

# --- método 1: carga completa en RAM (problemático con archivos enormes) ---
print("\nmétodo 1: pd.read_csv() — carga TODO en RAM de golpe")
t0 = time.time()
df_completo = pd.read_csv(CSV_LARGE)
t1 = time.time()
ram_uso = df_completo.memory_usage(deep=True).sum() / 1024 / 1024
print(f"   filas cargadas  : {len(df_completo):,}")
print(f"   RAM consumida   : {ram_uso:.2f} MB")
print(f"   tiempo          : {t1 - t0:.3f} segundos")
print("   con un archivo de millones de filas esto colapsa la RAM")

# --- método 2: chunking — procesa por lotes sin saturar RAM ---
print("\nmétodo 2: pd.read_csv(chunksize=...) — procesa por lotes")
print("   idea: en lugar de cargar todo, se procesan N filas a la vez")
print("   cada lote se limpia y se descarta antes de cargar el siguiente\n")

CHUNK_SIZE = 50_000   # procesar de 50,000 en 50,000 filas

t0 = time.time()

chunks_limpios = []   # aquí acumulamos cada lote ya limpio

for i, chunk in enumerate(pd.read_csv(CSV_LARGE, chunksize=CHUNK_SIZE)):

    # ── paso 1: conversión de tipos y reglas de negocio ──────────────────────
    chunk['Age'] = pd.to_numeric(chunk['Age'], errors='coerce')
    chunk.loc[(chunk['Age'] > 100) | (chunk['Age'] < 0), 'Age'] = np.nan

    chunk['Fare'] = pd.to_numeric(chunk['Fare'], errors='coerce')
    chunk.loc[chunk['Fare'] < 0, 'Fare'] = np.nan

    # ── paso 2: eliminación de duplicados dentro del lote ────────────────────
    chunk = chunk.drop_duplicates(subset=['PassengerId', 'Name'], keep='first')

    # ── paso 3: normalización de texto ───────────────────────────────────────
    chunk['Name'] = chunk['Name'].str.strip().str.title()
    chunk['Sex']  = chunk['Sex'].str.strip().str.lower()

    # ── paso 4: imputación de valores nulos ──────────────────────────────────
    edad_media = round(chunk['Age'].mean())
    tarifa_med = round(chunk['Fare'].median(), 2)
    embarque_mo = chunk['Embarked'].mode()

    chunk['Age'] = chunk['Age'].fillna(edad_media)
    chunk['Fare'] = chunk['Fare'].fillna(tarifa_med)
    chunk['Embarked'] = chunk['Embarked'].fillna(
        embarque_mo[0] if not embarque_mo.empty else 'S'
    )
    # cabin tiene demasiados nulos (77%) — la descartamos
    chunk.drop(columns=['Cabin'], inplace=True)

    chunks_limpios.append(chunk)
    print(f"   lote {i+1:02d} procesado → {len(chunk):,} filas limpias "
          f"| RAM del lote: {chunk.memory_usage(deep=True).sum()/1024/1024:.2f} MB")

t1 = time.time()

# unir todos los lotes en el dataframe final
df = pd.concat(chunks_limpios, ignore_index=True)

print(f"\n   tiempo total chunking : {t1 - t0:.3f} segundos")
print(f"   filas resultado final : {len(df):,}")
print("=" * 65)

# ==============================================================================
# RESUMEN DETALLADO DE CADA PASO
# ==============================================================================

# para la explicación usamos una muestra del resultado final (más legible)
df_muestra = df.head(20).copy()

# ------------------------------------------------------------------------------
# paso 1: conversión de tipos y reglas de negocio
# ------------------------------------------------------------------------------
print("\n[paso 1] técnica: conversión de tipos y reglas de negocio")
print("teoría: verificar que cada columna tenga su tipo correcto y que")
print("        los valores respeten rangos lógicos (ej. edad 0-100).")
print("\ncolumnas clave y sus tipos finales:")
print(df[['PassengerId','Survived','Pclass','Age','Fare']].dtypes.to_string())
print(f"\nejemplo — filas con edad fuera de rango (>100 o <0) anuladas: "
      f"{(df['Age'] < 0).sum() + (df['Age'] > 100).sum()}")
print("=" * 65)

# ------------------------------------------------------------------------------
# paso 2: eliminación de duplicados
# ------------------------------------------------------------------------------
print("\n[paso 2] técnica: eliminación de duplicados (handling duplicates)")
print("teoría: registros repetidos generan ruido y distorsionan métricas.")
print("        se detectan por combinación de PassengerId + Name.")
print(f"\nfilas antes de eliminar duplicados : {len(df_completo):,}")
print(f"filas después (dataset limpio)     : {len(df):,}")
print(f"duplicados eliminados              : {len(df_completo) - len(df):,}")
print("=" * 65)

# ------------------------------------------------------------------------------
# paso 3: normalización de texto
# ------------------------------------------------------------------------------
print("\n[paso 3] técnica: estandarización y normalización de texto")
print("teoría: alinear datos bajo un formato común. strip() elimina")
print("        espacios y title() estandariza mayúsculas iniciales.")
print("\nmuestra de nombres normalizados (primeros 5):")
print(df['Name'].head(5).to_string())
print(f"\nvalores únicos de 'Sex' después de normalizar: {df['Sex'].unique()}")
print("=" * 65)

# ------------------------------------------------------------------------------
# paso 4: imputación de valores nulos
# ------------------------------------------------------------------------------
print("\n[paso 4] técnica: tratamiento de valores nulos (imputación)")
print("teoría: rellenar nulos con media/mediana/moda evita perder filas")
print("        con información valiosa en otras columnas.")
print(f"\nnulos en 'Age'      antes : 177 por chunk (dato original)")
print(f"nulos en 'Age'      ahora : {df['Age'].isnull().sum()}")
print(f"nulos en 'Fare'     ahora : {df['Fare'].isnull().sum()}")
print(f"nulos en 'Embarked' ahora : {df['Embarked'].isnull().sum()}")
print(f"\ncolumna 'Cabin' eliminada (77% de nulos — no recuperable)")
print("=" * 65)

# ==============================================================================
# CONCLUSIÓN Y RESULTADO FINAL
# ==============================================================================

print("\n" + "#" * 65)
print("   PROCESO FINALIZADO CON ÉXITO")
print("#" * 65)
print("\ndataset limpio — muestra de los primeros 10 registros:")
print("-" * 65)
cols_mostrar = ['PassengerId', 'Name', 'Sex', 'Age', 'Pclass', 'Survived', 'Fare', 'Embarked']
print(df[cols_mostrar].head(10).to_string(index=False))
print("-" * 65)
print(f"\ntotal filas finales   : {len(df):,}")
print(f"total columnas finales: {len(df.columns)}")
print(f"\ntipos de datos finales confirmados:")
print(df.dtypes.to_string())
print("#" * 65)