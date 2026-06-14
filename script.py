import pandas as pd
import numpy as np

print("="*60)
print(" iniciando práctica de limpieza de datos ")
print("="*60)

# ==============================================================================
# 0. dataset original (datos "sucios")
# ==============================================================================

# dataset original
data = {
    'id': [1, 2, 3, 1, 4, 5, 6, 7, 8, 9],
    'matricula': ["L532510170", "L532510177", "L532510196", "L532510170", "L532510201", "L532510202", "L532510191", "L532510208", "L532510179", "L532510184"],
    'nombre': [
        "ACOSTA PACHECO MANUEL ENRIQUE", 
        "  cAntu sanchez alejandro yoel ",  # espacios y minúsculas mixtas
        "  cArlos emManuel melendrez murrieta  ", # espacios extra y desorden
        "ACOSTA PACHECO MANUEL ENRIQUE", # duplicado exacto
        "portillo cota tania lizbeth", # todo en minúsculas
        "RODRIGUEZ DUARTE JUAN DANIEL", 
        "GUERRERO SALAZAR MIGUEL OCTAVIO", 
        "VEGA TONA JESUS OSWALDO",
        "  cisneros bojorquez HAROL adrian ", # desorden de texto masivo
        "FIERRO RIVERA XITZIA AIMARA GUADALUPE" # registro con edad errónea
    ],
    'edad': ["20", "19", np.nan, "20", "21", "250", np.nan, "20", np.nan, "-5"], # strings, nulos y outliers (250 y -5)
}

df = pd.DataFrame(data)

print("\n[fase 0] datos sin procesar (sucios y desordenados):")
print("-" * 75)
print(df)
print("-" * 75)
print(f"tipos de datos iniciales:\n{df.dtypes}")
print("=" * 60)

# ==============================================================================
# paso 1: conversión de tipos de datos y validación de reglas de negocio
# ==============================================================================
print("\n[paso 1] técnica: conversión de tipos y reglas de negocio")
print("teoría: asegurar el tipo de dato correcto y validar coherencia")
print("        numérica. ejemplo: si una edad es menor a 0 o mayor a 100, es un error.")

# primero convertimos la columna edad a numérica para poder operar con ella
df['edad'] = pd.to_numeric(df['edad'], errors='coerce')

# regla de negocio: si la edad es menor a 0 o mayor a 100, la consideramos un error de entrada (la convertimos a nan)
df.loc[(df['edad'] > 100) | (df['edad'] < 0), 'edad'] = np.nan

print("\nresultado paso 1 (las edades de 250 y -5 se anularon por regla de negocio):")
print(df)
print("=" * 60)

# ==============================================================================
# paso 2: gestión de data duplicada (garantía de consistencia)
# ==============================================================================
print("\n[paso 2] técnica: eliminación de duplicados (handling duplicates)")
print("teoría: identificar registros repetidos mediante ordenamiento o id únicos")
print("        para eliminarlos o consolidarlos y evitar ruido en datasets grandes.")

# keep='first' mantiene al primer manuel enrique y borra el segundo que está repetido
df_limpio = df.drop_duplicates(keep='first').copy()

print("\nresultado paso 2 (se eliminó el registro duplicado de manuel enrique):")
print(df_limpio)
print("=" * 60)

# ==============================================================================
# paso 3: garantía de consistencia (normalización de formatos de texto)
# ==============================================================================
print("\n[paso 3] técnica: estandarización y normalización de texto")
print("teoría: alinear los datos bajo un mismo formato común. corregir espacios")
print("        en blanco (strip) y estandarizar mayúsculas/minúsculas (title).")

# `.str.strip()` remueve los espacios invisibles en los extremos de los textos
# `.str.title()` convierte todo a formato de nombre propio limpio
df_limpio['nombre'] = df_limpio['nombre'].str.strip().str.title()

print("\nresultado paso 3 (todos los nombres corregidos con mayúsculas iniciales y sin espacios extras):")
print(df_limpio)
print("=" * 60)

# ==============================================================================
# paso 4: gestión de datos faltantes (handling missing data)
# ==============================================================================
print("\n[paso 4] técnica: tratamiento de valores nulos (método de imputación)")
print("teoría: reemplazar valores ausentes usando métricas estadísticas como la")
print("        media o mediana en lugar de borrar filas y perder información.")

# calculamos la media (promedio) de las edades reales del grupo escolar
media_edad = round(df_limpio['edad'].mean())
print(f"\n-> edad promedio calculada de los alumnos para la imputación: {media_edad} años.")

# rellenamos los nan (los vacíos y los dos outliers que anulamos en el paso 1) con la media
df_limpio['edad'] = df_limpio['edad'].fillna(media_edad).astype(int)

print("\nresultado paso 4 (valores nulos e inconsistentes corregidos con la media):")
print(df_limpio)
print("=" * 60)

# ==============================================================================
# conclusión y resultado final
# ==============================================================================
print("\n" + "#"*75)
print(" proceso finalizado con éxito ")
print("#"*75)
print("\ndataset de alumnos limpio y listo para analítica:")
print("-" * 75)
print(df_limpio.to_string(index=False))
print("-" * 75)
print(f"tipos de datos finales confirmados:\n{df_limpio.dtypes}")
print("#"*75)