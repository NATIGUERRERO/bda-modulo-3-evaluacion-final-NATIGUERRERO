# EDA programa de lealtad de aerolínea

Este proyecto realiza un análisis exploratorio de datos de un programa de fidelización de una aerolínea. El código carga dos archivos CSV, los une por número de cliente, limpia y transforma los datos, calcula estadísticas descriptivas, revisa outliers, analiza correlaciones y genera visualizaciones.

## Archivos de entrada esperados

El script usa como carpeta principal del proyecto esta ruta de Windows:

```text
C:\Users\nativ\OneDrive\Escritorio\ADALAB\promo67\Modulo_03\Modulo_03_evaluacion_final
```

```text
Modulo_03_evaluacion_final/
├── eda_lealtad_aerolinea_pathlib_readcsv.py
└── dataset/
    ├── Customer Flight Activity.csv
    └── Customer Loyalty History.csv
```

La lectura se mantiene exactamente con `pd.read_csv()` y rutas relativas de texto:

```python
flight_activity = pd.read_csv('dataset/Customer Flight Activity.csv')
loyalty_history = pd.read_csv('dataset/Customer Loyalty History.csv')

df = flight_activity.merge(
    loyalty_history,
    on='Loyalty Number',
    how='inner'
)
```

Para que la ruta funcione, se ejecuta el script desde la carpeta principal del proyecto: `Modulo_03_evaluacion_final`.

## Uso de pathlib

`pathlib` se usa para organizar las salidas. La lectura de CSV se mantiene con rutas relativas dentro de `pd.read_csv()`. Esto permite crear carpetas y guardar archivos de forma clara:

```text
outputs/
├── figures/
└── tables/
```

Así se conserva una carga sencilla con `pd.read_csv()`, pero se gana orden al guardar resultados.

## Librerías utilizadas

- `pandas`: carga, limpieza, unión, transformación y análisis de datos.
- `numpy`: soporte para cálculos numéricos.
- `matplotlib.pyplot`: creación y guardado de gráficos.
- `seaborn`: visualizaciones estadísticas.
- `scipy.stats`: correlaciones Pearson, Spearman y Kendall.
- `warnings`: ocultar avisos no críticos.
- `pathlib`: crear carpetas y organizar archivos de salida.

## Estructura del script

### 1. Librerías y configuración

Se importan las librerías necesarias y se configuran opciones visuales:

- Mostrar todas las columnas de los DataFrames.
- Ajustar tamaño de gráficos.
- Definir estilo de Seaborn.
- Crear carpetas de salida con `pathlib`.

### 2. Funciones auxiliares

El script incluye funciones para:

- Imprimir separadores y enunciados.
- Limpiar nombres de columnas.
- Guardar tablas en `outputs/tables`.
- Guardar gráficos en `outputs/figures`.
- Mostrar resúmenes iniciales de DataFrames.
- Calcular estadística descriptiva.
- Detectar outliers con IQR.
- Añadir etiquetas a barras.
- Calcular correlaciones bivariadas.
- Clasificar intensidad de vuelo.

### 3. Fase 1: carga, exploración y limpieza

En esta fase se realiza:

1. Carga de los dos CSV con `pd.read_csv()`.
2. Unión con `merge()` usando `Loyalty Number`.
3. Limpieza de nombres de columnas.
4. Exploración inicial con `head()`, `tail()`, `sample()`, `info()`, `describe()`, nulos y duplicados.
5. Eliminación de duplicados completos.
6. Tratamiento de nulos:
   - Los nulos de cancelación se interpretan como clientes activos.
   - `salary` se rellena con la mediana por grupo de `education` y `gender`.
7. Creación de columnas derivadas:
   - `date`
   - `has_redeemed_points`
   - `travelled_with_companions`
   - `flight_intensity`
8. Identificación de variables numéricas, categóricas y fechas.

### 4. Fase 2: estadística, outliers y correlaciones

Se calculan:

- Media
- Mediana
- Moda
- Varianza
- Desviación estándar
- Rango
- Q1
- Q3
- IQR
- Asimetría
- Percentiles 10, 25, 50, 75 y 90

También se detectan outliers mediante IQR y se generan matrices de correlación:

- Pearson
- Spearman
- Kendall

Además, se calcula una correlación concreta entre `distance` y `points_accumulated` usando `scipy.stats`.

### 5. Sección 13: visualizaciones del enunciado

El script incluye los gráficos del enunciado:

1. Distribución de vuelos reservados por mes.
2. Relación entre distancia y puntos acumulados con línea de tendencia.
3. Clientes únicos por provincia.
4. Salario promedio por nivel educativo.
5. Clientes por tipo de tarjeta de fidelidad.
6. Proporción de género dentro de cada estado civil con barras apiladas.

Cada gráfico se muestra en pantalla y se guarda en `outputs/figures`.

### 6. Sección 14: gráficos extra

Para enriquecer el EDA se añaden:

- Pie chart de tipos de tarjeta.
- Boxplot de CLV por tipo de tarjeta.
- Violinplot de salario por educación.
- Barplot con `hue` para vuelos por mes y género.
- Pointplot para media de vuelos por mes y tarjeta.
- Heatmap de correlación Pearson.

### 7. Fase 4: groupby, apply e insights

Se usan agrupaciones para obtener análisis por:

- Educación.
- Tipo de tarjeta.
- Mes.

También se generan insights automáticos, por ejemplo:

- Mes con más vuelos.
- Provincia con más clientes únicos.
- Nivel educativo con mayor salario promedio.
- Relación entre distancia y puntos acumulados.

## Archivos de salida

Al ejecutar el script se crean carpetas y archivos como:

```text
outputs/
|── figures/
│   ├── barplot_flights_booked_by_month.png
│   ├── regplot_distance_points.png
│   ├── barplot_customers_by_province.png
│   ├── barplot_salary_by_education.png
│   ├── countplot_loyalty_card.png
│   ├── stacked_bar_marital_status_gender.png
│   └── heatmap_correlation_pearson.png
└── tables/
    ├── customer_airline_clean.csv
    ├── variable_types.csv
    ├── numeric_descriptive_statistics.csv
    ├── numeric_percentiles.csv
    ├── outlier_summary_iqr.csv
    ├── correlation_pearson.csv
    ├── correlation_spearman.csv
    ├── correlation_kendall.csv
    └── insights_principales.csv
```

## Cómo ejecutarlo

Para ejecutarlo, se abre la terminal en la carpeta principal del proyecto y  lanzar:

```bash
python eda_lealtad_aerolinea_pathlib_readcsv.py
```

En VS Code, se abre la carpeta `Modulo_03_evaluacion_final` como carpeta de trabajo. Así las rutas `dataset/Customer Flight Activity.csv` y `dataset/Customer Loyalty History.csv` se abren correctamente.


