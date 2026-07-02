"""
**********************************************************************************
*                                                                                *
*         EDA: PROGRAMA DE LEALTAD DE AEROLÍNEA                                  *
*                                                                                *
*  Objetivo: Cargar, unir, limpiar, analizar y visualizar datos de clientes       *
*  Lectura con pd.read_csv y salidas organizadas con pathlib.                    *
*                                                                                *
**********************************************************************************

Archivos esperados dentro del proyecto:
- dataset/Customer_Flight_Activity.csv
- dataset/uploads/Customer_Loyalty_History.csv

Idea principal:
- La extracción se mantiene sencilla con pd.read_csv y rutas de texto.
- pathlib se usa para crear carpetas y guardar salidas: outputs, outputs/tables y outputs/figures.
- Los CSV de resultados se guardan sin índice como columna salvo tablas cruzadas donde el índice sí aporta significado.
- Los gráficos se muestran en pantalla y también se guardan como PNG.
"""

# =============================================================================
# 1. LIBRERÍAS
# =============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr, spearmanr, kendalltau
from pathlib import Path
import warnings

# =============================================================================
# 2. CONFIGURACIÓN GENERAL
# =============================================================================

pd.set_option("display.max_columns", None)
pd.set_option("display.width", None)

sns.set_style("whitegrid")
sns.set_palette("husl")
plt.rcParams["figure.figsize"] = (14, 8)
plt.rcParams["font.size"] = 10
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["axes.labelsize"] = 11

warnings.filterwarnings("ignore")

# Carpetas de salida con pathlib.
# pathlib se usa aquí porque hace más cómodo crear carpetas y guardar archivos.
OUTPUT_DIR = Path("outputs")
TABLES_DIR = OUTPUT_DIR / "tables"
FIGURES_DIR = OUTPUT_DIR / "figures"

OUTPUT_DIR.mkdir(exist_ok=True)
TABLES_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)

# Control de salidas.
MOSTRAR_GRAFICOS = True
GUARDAR_GRAFICOS = True
GUARDAR_TABLAS = True

# Muestra máxima para gráficos pesados.
# El dataset puede ser grande, así que scatterplot/regplot usan muestra para no ir lentos.
TAMANO_MUESTRA_GRAFICOS = 8000

print("Librerías importadas correctamente\n")


# =============================================================================
# 3. FUNCIONES AUXILIARES
# =============================================================================

def print_separator(title: str) -> None:
    """Imprime un separador visual para que la salida por consola sea más clara."""
    print("\n" + "─" * 120)
    print(title)
    print("─" * 120 + "\n")


def print_statement(number: str, question: str) -> None:
    """Imprime el enunciado antes de resolver cada bloque."""
    print("\n" + "=" * 100)
    print(f"ENUNCIADO {number}: {question}")
    print("=" * 100 + "\n")


def clean_column_names(dataframe: pd.DataFrame) -> pd.DataFrame:
    """
    Normaliza nombres de columnas para trabajar más cómodo.

    Ejemplo:
    'Flights Booked' pasa a 'flights_booked'.

    Esto evita errores por espacios, mayúsculas, paréntesis o símbolos raros.
    """
    dataframe = dataframe.copy()
    dataframe.columns = (
        dataframe.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
        .str.replace("/", "_", regex=False)
        .str.replace("(", "", regex=False)
        .str.replace(")", "", regex=False)
        .str.replace("%", "", regex=False)
        .str.replace("\n", "_", regex=False)
        .str.replace(":", "", regex=False)
    )
    return dataframe


def save_table(dataframe: pd.DataFrame, filename: str, index: bool = False) -> None:
    """
    Guarda una tabla como CSV dentro de outputs/tables.

    Por defecto index=False para evitar columnas fantasma.
    En tablas cruzadas puede tener sentido index=True.
    """
    if GUARDAR_TABLAS:
        output_path = TABLES_DIR / filename
        dataframe.to_csv(output_path, index=index)
        print(f"Tabla guardada: {output_path}")


def save_plot(filename: str | None = None) -> None:
    """
    Guarda y muestra un gráfico.

    - Si GUARDAR_GRAFICOS = True, guarda el PNG en outputs/figures.
    - Si MOSTRAR_GRAFICOS = True, muestra el gráfico en pantalla con plt.show().
    """
    plt.tight_layout()

    if GUARDAR_GRAFICOS and filename is not None:
        output_path = FIGURES_DIR / filename
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"Gráfico guardado: {output_path}")

    if MOSTRAR_GRAFICOS:
        plt.show()

    plt.close()


def get_sample(dataframe: pd.DataFrame, sample_size: int = TAMANO_MUESTRA_GRAFICOS) -> pd.DataFrame:
    """Devuelve una muestra reproducible para gráficos pesados."""
    if len(dataframe) <= sample_size:
        return dataframe.copy()
    return dataframe.sample(sample_size, random_state=42).copy()


def summarize_dataframe(dataframe: pd.DataFrame, name: str) -> None:
    """
    Muestra una exploración inicial del DataFrame.

    Es la radiografía inicial: tamaño, primeras filas, tipos, nulos y duplicados.
    """
    print_separator(f"EXPLORACIÓN INICIAL: {name}")
    print(f"Filas y columnas: {dataframe.shape}")

    print("\nPrimeras 5 filas:")
    print(dataframe.head())

    print("\nÚltimas 5 filas:")
    print(dataframe.tail())

    print("\nMuestra aleatoria de 5 filas:")
    print(dataframe.sample(5, random_state=42))

    print("\nColumnas:")
    print(dataframe.columns.tolist())

    print("\nTipos de datos:")
    print(dataframe.dtypes)

    print("\nValores nulos por columna:")
    print(dataframe.isna().sum().sort_values(ascending=False))

    print("\nValores no nulos por columna:")
    print(dataframe.notna().sum().sort_values(ascending=False))

    print(f"\nFilas completamente duplicadas: {dataframe.duplicated().sum()}")

    print("\nInformación general:")
    dataframe.info()

    print("\nEstadísticas descriptivas de variables numéricas:")
    print(dataframe.describe().T)


def mode_or_nan(series: pd.Series):
    """Devuelve la moda si existe; si no existe, devuelve NaN."""
    mode_values = series.mode(dropna=True)
    if mode_values.empty:
        return np.nan
    return mode_values.iloc[0]


def calculate_range(series: pd.Series) -> float:
    """Calcula el rango: máximo menos mínimo."""
    return series.max() - series.min()


def calculate_q1(series: pd.Series) -> float:
    """Calcula el primer cuartil."""
    return series.quantile(0.25)


def calculate_q3(series: pd.Series) -> float:
    """Calcula el tercer cuartil."""
    return series.quantile(0.75)


def calculate_iqr(series: pd.Series) -> float:
    """Calcula el rango intercuartílico."""
    return series.quantile(0.75) - series.quantile(0.25)


def descriptive_stats(dataframe: pd.DataFrame, numeric_columns: list[str]) -> pd.DataFrame:
    """
    Calcula medidas de centralización, dispersión y posición.

    - Media, mediana y moda: ayudan a entender el centro.
    - Varianza, desviación estándar, rango e IQR: ayudan a entender dispersión.
    """
    rows = []

    for column in numeric_columns:
        if column not in dataframe.columns:
            continue

        rows.append({
            "variable": column,
            "media": dataframe[column].mean(),
            "mediana": dataframe[column].median(),
            "moda": mode_or_nan(dataframe[column]),
            "varianza": dataframe[column].var(),
            "desviacion_estandar": dataframe[column].std(),
            "minimo": dataframe[column].min(),
            "maximo": dataframe[column].max(),
            "rango": calculate_range(dataframe[column]),
            "q1": calculate_q1(dataframe[column]),
            "q3": calculate_q3(dataframe[column]),
            "iqr": calculate_iqr(dataframe[column]),
            "asimetria": dataframe[column].skew(),
        })

    return pd.DataFrame(rows).round(2)


def iqr_outliers(dataframe: pd.DataFrame, column: str) -> pd.DataFrame:
    """
    Detecta outliers con el método IQR.

    Un valor se considera atípico si está por debajo de Q1 - 1.5*IQR
    o por encima de Q3 + 1.5*IQR.
    """
    q1 = dataframe[column].quantile(0.25)
    q3 = dataframe[column].quantile(0.75)
    iqr = q3 - q1
    lower_limit = q1 - 1.5 * iqr
    upper_limit = q3 + 1.5 * iqr
    outlier_mask = (dataframe[column] < lower_limit) | (dataframe[column] > upper_limit)
    outlier_count = outlier_mask.sum()

    return pd.DataFrame({
        "variable": [column],
        "q1": [q1],
        "q3": [q3],
        "iqr": [iqr],
        "limite_inferior": [lower_limit],
        "limite_superior": [upper_limit],
        "outliers": [outlier_count],
        "porcentaje_outliers": [round(outlier_count / len(dataframe) * 100, 2)],
    })


def add_bar_labels(ax) -> None:
    """Añade etiquetas numéricas a las barras cuando Matplotlib lo permite."""
    for container in ax.containers:
        ax.bar_label(container, fmt="%.0f", padding=3)


def calculate_pair_correlations(dataframe: pd.DataFrame, column_x: str, column_y: str) -> pd.DataFrame:
    """
    Calcula Pearson, Spearman y Kendall entre dos variables numéricas.

    Pearson mide relación lineal.
    Spearman y Kendall miden relación por rangos/orden.
    """
    data = dataframe[[column_x, column_y]].dropna()

    pearson_coef, pearson_pvalue = pearsonr(data[column_x], data[column_y])
    spearman_coef, spearman_pvalue = spearmanr(data[column_x], data[column_y])
    kendall_coef, kendall_pvalue = kendalltau(data[column_x], data[column_y])

    return pd.DataFrame({
        "metodo": ["Pearson", "Spearman", "Kendall"],
        "coeficiente": [pearson_coef, spearman_coef, kendall_coef],
        "p_value": [pearson_pvalue, spearman_pvalue, kendall_pvalue],
    }).round(6)


def fill_salary_by_group(dataframe: pd.DataFrame) -> pd.DataFrame:
    """
    Rellena Salary con la mediana por Education y Gender.

    La mediana es más robusta que la media cuando hay salarios extremos.
    """
    dataframe = dataframe.copy()

    if {"salary", "education", "gender"}.issubset(dataframe.columns):
        dataframe["salary_was_missing"] = dataframe["salary"].isna()
        group_medians = dataframe.groupby(["education", "gender"])["salary"].transform("median")
        dataframe["salary"] = dataframe["salary"].fillna(group_medians)
        dataframe["salary"] = dataframe["salary"].fillna(dataframe["salary"].median())

    return dataframe


def prepare_cancellation_columns(dataframe: pd.DataFrame) -> pd.DataFrame:
    """
    Convierte los nulos de cancelación en información útil.

    Si cancellation_year o cancellation_month están vacíos, normalmente significa
    que el cliente sigue activo. Por eso se crea is_cancelled.
    """
    dataframe = dataframe.copy()

    if "cancellation_year" in dataframe.columns:
        dataframe["is_cancelled"] = dataframe["cancellation_year"].notna()
        dataframe["cancellation_year"] = dataframe["cancellation_year"].fillna(0).astype(int)

    if "cancellation_month" in dataframe.columns:
        dataframe["cancellation_month"] = dataframe["cancellation_month"].fillna(0).astype(int)

    return dataframe


def classify_flight_intensity(total_flights: int) -> str:
    """Clasifica la intensidad de vuelo mensual del cliente."""
    if total_flights == 0:
        return "sin vuelos"
    if total_flights <= 4:
        return "baja"
    if total_flights <= 10:
        return "media"
    return "alta"


def build_variable_types_table(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Crea una tabla con el tipo técnico y el tipo analítico de cada variable."""
    numeric_columns = dataframe.select_dtypes(include=np.number).columns.tolist()

    rows = []
    for column in dataframe.columns:
        if column in numeric_columns:
            variable_type = "numérica"
        elif str(dataframe[column].dtype).startswith("datetime"):
            variable_type = "fecha"
        else:
            variable_type = "categórica"

        rows.append({
            "columna": column,
            "tipo_python": str(dataframe[column].dtype),
            "tipo_variable": variable_type,
        })

    return pd.DataFrame(rows)
# =============================================================================
# FASE 1. CARGA, EXPLORACIÓN Y LIMPIEZA
# =============================================================================

print_separator("FASE 1: CARGA, EXPLORACIÓN Y LIMPIEZA DE DATOS")

# -----------------------------------------------------------------------------
# 1.1 Carga de datos con pd.read_csv
# -----------------------------------------------------------------------------

print_statement(
    "1.1",
    "Cargar los dos CSV con pd.read_csv y unirlos por Loyalty Number usando inner merge."
)

# Estas son las líneas de extracción que queremos conservar.
flight_activity = pd.read_csv('dataset/Customer Flight Activity.csv')
loyalty_history = pd.read_csv('dataset/Customer Loyalty History.csv')
df = flight_activity.merge(loyalty_history, on='Loyalty Number', how='inner')

print(f"Dataset preparado: {df.shape[0]} registros, {df.shape[1]} columnas\n")
print(f"Flight Activity cargado: {flight_activity.shape[0]} filas, {flight_activity.shape[1]} columnas")
print(f"Loyalty History cargado: {loyalty_history.shape[0]} filas, {loyalty_history.shape[1]} columnas")

print("\nRESUMEN EJERCICIO 1:")
print("La carga se hace con pd.read_csv usando rutas de texto. La unión inner conserva registros que tienen coincidencia en ambos ficheros por Loyalty Number.")

# -----------------------------------------------------------------------------
# 1.2 Limpieza de nombres de columnas
# -----------------------------------------------------------------------------

print_statement(
    "1.2",
    "Explorar la estructura inicial y normalizar nombres de columnas para facilitar el análisis."
)

# Primero limpiamos los nombres después del merge para no romper la clave original Loyalty Number.
flight_activity = clean_column_names(flight_activity)
loyalty_history = clean_column_names(loyalty_history)
df = clean_column_names(df)

summarize_dataframe(flight_activity, "Customer Flight Activity")
summarize_dataframe(loyalty_history, "Customer Loyalty History")
summarize_dataframe(df, "Dataset unido")

print("\nRESUMEN EJERCICIO 2:")
print("Normalizar nombres evita errores por espacios, mayúsculas y símbolos. Así trabajamos con loyalty_number en vez de 'Loyalty Number'.")

# -----------------------------------------------------------------------------
# 1.3 Duplicados
# -----------------------------------------------------------------------------

print_statement(
    "1.3",
    "Revisar duplicados completos y decidir si se eliminan."
)

flight_duplicates = flight_activity.duplicated().sum()
loyalty_duplicates = loyalty_history.duplicated().sum()
df_duplicates = df.duplicated().sum()

print(f"Duplicados completos en flight_activity: {flight_duplicates}")
print(f"Duplicados completos en loyalty_history: {loyalty_duplicates}")
print(f"Duplicados completos en dataset unido: {df_duplicates}")

# Eliminamos únicamente filas idénticas al 100%.
flight_activity_clean = flight_activity.drop_duplicates().copy()
loyalty_history_clean = loyalty_history.drop_duplicates().copy()
df = df.drop_duplicates().copy()

loyalty_id_duplicates = loyalty_history_clean["loyalty_number"].duplicated().sum()
print(f"Loyalty Number duplicados en loyalty_history: {loyalty_id_duplicates}")

print("\nRESUMEN EJERCICIO 3:")
print("Se eliminan duplicados completos porque repiten exactamente la misma información. No se eliminan registros solo porque loyalty_number se repita en vuelos, porque un mismo cliente aparece en varios meses.")

# -----------------------------------------------------------------------------
# 1.4 Nulos
# -----------------------------------------------------------------------------

print_statement(
    "1.4",
    "Analizar valores nulos y decidir cómo tratarlos según su significado."
)

print("Nulos antes de limpieza en loyalty_history:")
print(loyalty_history_clean.isna().sum().sort_values(ascending=False))

print("\nNulos antes de limpieza en df unido:")
print(df.isna().sum().sort_values(ascending=False).head(15))

loyalty_history_clean = prepare_cancellation_columns(loyalty_history_clean)
df = prepare_cancellation_columns(df)

loyalty_history_clean = fill_salary_by_group(loyalty_history_clean)
df = fill_salary_by_group(df)

print("\nNulos después de limpieza en loyalty_history:")
print(loyalty_history_clean.isna().sum().sort_values(ascending=False))

print("\nNulos después de limpieza en df unido:")
print(df.isna().sum().sort_values(ascending=False).head(15))

print("\nRESUMEN EJERCICIO 4:")
print("Los nulos de cancelación significan cliente activo, por eso se crea is_cancelled. En salary se usa la mediana por education y gender para conservar datos y reducir el efecto de valores extremos.")

# -----------------------------------------------------------------------------
# 1.5 Columnas derivadas útiles
# -----------------------------------------------------------------------------

print_statement(
    "1.5",
    "Crear columnas derivadas para enriquecer el análisis."
)

if {"year", "month"}.issubset(df.columns):
    df["date"] = pd.to_datetime(dict(year=df["year"], month=df["month"], day=1))

if "points_redeemed" in df.columns:
    df["has_redeemed_points"] = df["points_redeemed"] > 0

if "flights_with_companions" in df.columns:
    df["travelled_with_companions"] = df["flights_with_companions"] > 0

if "total_flights" in df.columns:
    df["flight_intensity"] = df["total_flights"].apply(classify_flight_intensity)

columns_to_preview = [
    column for column in ["loyalty_number", "year", "month", "date", "flight_intensity"]
    if column in df.columns
]
print(df[columns_to_preview].head())

save_table(df, "customer_airline_clean.csv")

print("\nRESUMEN EJERCICIO 5:")
print("Las columnas derivadas convierten datos sueltos en variables de análisis: fecha mensual, uso de puntos, viajes con acompañantes e intensidad de vuelo.")

# -----------------------------------------------------------------------------
# 1.6 Tipos de variables
# -----------------------------------------------------------------------------

print_statement(
    "1.6",
    "Identificar qué variables son numéricas, categóricas o de fecha."
)

variable_types = build_variable_types_table(df)
print(variable_types)
save_table(variable_types, "variable_types.csv")

numeric_columns = df.select_dtypes(include=np.number).columns.tolist()
categorical_columns = df.select_dtypes(include=["object", "bool", "category"]).columns.tolist()

print("\nVariables numéricas:")
print(numeric_columns)

print("\nVariables categóricas:")
print(categorical_columns)

print("\nRESUMEN EJERCICIO 6:")
print("Separar variables numéricas y categóricas ayuda a elegir el gráfico correcto: histogramas, boxplots y correlaciones para números; countplots, barras y tablas de frecuencia para categorías.")


# =============================================================================
# FASE 2. ESTADÍSTICA DESCRIPTIVA, OUTLIERS Y CORRELACIONES
# =============================================================================

print_separator("FASE 2: ANÁLISIS ESTADÍSTICO")

main_numeric_columns = [
    "flights_booked",
    "flights_with_companions",
    "total_flights",
    "distance",
    "points_accumulated",
    "points_redeemed",
    "dollar_cost_points_redeemed",
    "salary",
    "clv",
]

main_numeric_columns = [column for column in main_numeric_columns if column in df.columns]

# -----------------------------------------------------------------------------
# 2.1 Medidas de centralización y dispersión
# -----------------------------------------------------------------------------

print_statement(
    "2.1",
    "Calcular media, mediana, moda, varianza, desviación estándar, rango, cuartiles e IQR."
)

stats_summary = descriptive_stats(df, main_numeric_columns)
print(stats_summary)
save_table(stats_summary, "numeric_descriptive_statistics.csv")

percentiles = df[main_numeric_columns].quantile([0.10, 0.25, 0.50, 0.75, 0.90]).T
percentiles = percentiles.reset_index().rename(columns={"index": "variable"})
print("\nPercentiles:")
print(percentiles)
save_table(percentiles, "numeric_percentiles.csv")

print("\nRESUMEN EJERCICIO 7:")
print("La media resume el promedio, pero la mediana suele ser más estable si hay valores extremos. El rango muestra extremos; el IQR se concentra en el 50% central.")

# -----------------------------------------------------------------------------
# 2.2 Outliers con IQR
# -----------------------------------------------------------------------------

print_statement(
    "2.2",
    "Detectar valores atípicos en variables numéricas usando el método IQR."
)

outlier_tables = [iqr_outliers(df, column) for column in main_numeric_columns]
outlier_summary = pd.concat(outlier_tables, ignore_index=True).round(2)
print(outlier_summary)
save_table(outlier_summary, "outlier_summary_iqr.csv")

print("\nRESUMEN EJERCICIO 8:")
print("Los outliers no se borran automáticamente. Primero se interpretan: pueden ser errores, clientes premium o comportamientos reales.")

# -----------------------------------------------------------------------------
# 2.3 Correlaciones Pearson, Spearman y Kendall
# -----------------------------------------------------------------------------

print_statement(
    "2.3",
    "Calcular correlaciones Pearson, Spearman y Kendall entre variables numéricas."
)

correlation_columns = [
    "flights_booked",
    "total_flights",
    "distance",
    "points_accumulated",
    "points_redeemed",
    "dollar_cost_points_redeemed",
    "salary",
    "clv",
]

correlation_columns = [column for column in correlation_columns if column in df.columns]

pearson_corr = df[correlation_columns].corr(method="pearson")
spearman_corr = df[correlation_columns].corr(method="spearman")
kendall_corr = df[correlation_columns].corr(method="kendall")

print("Matriz de correlación Pearson:")
print(pearson_corr.round(3))

save_table(pearson_corr.reset_index().rename(columns={"index": "variable"}), "correlation_pearson.csv")
save_table(spearman_corr.reset_index().rename(columns={"index": "variable"}), "correlation_spearman.csv")
save_table(kendall_corr.reset_index().rename(columns={"index": "variable"}), "correlation_kendall.csv")

if {"distance", "points_accumulated"}.issubset(df.columns):
    distance_points_corr = calculate_pair_correlations(df, "distance", "points_accumulated")
    print("\nCorrelación entre distance y points_accumulated:")
    print(distance_points_corr)
    save_table(distance_points_corr, "correlation_distance_points_scipy.csv")

print("\nRESUMEN EJERCICIO 9:")
print("Pearson mide relación lineal. Spearman y Kendall comparan rangos, por eso son útiles cuando la relación no es perfectamente lineal.")

# -----------------------------------------------------------------------------
# 2.4 Frecuencias categóricas
# -----------------------------------------------------------------------------

print_statement(
    "2.4",
    "Calcular frecuencias absolutas y relativas de variables categóricas."
)

categorical_focus = [
    "province",
    "gender",
    "education",
    "marital_status",
    "loyalty_card",
    "enrollment_type",
    "flight_intensity",
]

categorical_focus = [column for column in categorical_focus if column in df.columns]

for column in categorical_focus:
    frequency_table = df[column].value_counts(dropna=False).reset_index()
    frequency_table.columns = [column, "frecuencia_absoluta"]
    frequency_table["frecuencia_relativa_%"] = round(frequency_table["frecuencia_absoluta"] / len(df) * 100, 2)

    print(f"\nFrecuencias de {column}:")
    print(frequency_table.head(15))
    save_table(frequency_table, f"frequency_{column}.csv")

print("\nRESUMEN EJERCICIO 10:")
print("Las tablas de frecuencia permiten ver categorías dominantes y minoritarias. Son el mapa de tráfico de las variables cualitativas.")


# =============================================================================
# 13. VISUALIZACIONES DEL ENUNCIADO
# =============================================================================

print_separator("FASE 3 / SECCIÓN 13: VISUALIZACIONES DEL ENUNCIADO")

# -----------------------------------------------------------------------------
# 13.1 ¿Cómo se distribuye la cantidad de vuelos reservados por mes durante el año?
# -----------------------------------------------------------------------------

print_statement(
    "13.1",
    "¿Cómo se distribuye la cantidad de vuelos reservados por mes durante el año?"
)

if {"month", "flights_booked"}.issubset(df.columns):
    monthly_flights = df.groupby("month", as_index=False)["flights_booked"].sum()

    plt.figure()
    ax = sns.barplot(data=monthly_flights, x="month", y="flights_booked")
    plt.title("Vuelos reservados por mes")
    plt.xlabel("Mes")
    plt.ylabel("Total de vuelos reservados")
    add_bar_labels(ax)
    save_plot("barplot_flights_booked_by_month.png")

    print("\nINTERPRETACIÓN 13.1:")
    print("Este gráfico muestra la estacionalidad anual. Las barras más altas indican meses de mayor actividad y las más bajas muestran temporadas de menor demanda.")

# -----------------------------------------------------------------------------
# 13.2 Relación distancia y puntos acumulados con línea de tendencia visual
# -----------------------------------------------------------------------------

print_statement(
    "13.2",
    "Analizar la relación entre distancia recorrida y puntos acumulados."
)

if {"distance", "points_accumulated"}.issubset(df.columns):
    plt.figure()
    sns.regplot(
        data=get_sample(df),
        x="distance",
        y="points_accumulated",
        scatter_kws={"alpha": 0.25},
    )
    plt.title("Distancia vs puntos acumulados con tendencia")
    plt.xlabel("Distancia")
    plt.ylabel("Puntos acumulados")
    save_plot("regplot_distance_points.png")

    print("\nINTERPRETACIÓN 13.2:")
    print("El regplot permite observar si existe relación positiva entre la distancia recorrida y los puntos acumulados. La línea de tendencia ayuda a leer la relación general sin perdernos en la nube de puntos.")

# -----------------------------------------------------------------------------
# 13.3 Distribución por provincia
# -----------------------------------------------------------------------------

print_statement(
    "13.3",
    "Mostrar la distribución de clientes únicos por provincia."
)

if "province" in loyalty_history_clean.columns:
    province_customers = loyalty_history_clean["province"].value_counts().reset_index()
    province_customers.columns = ["province", "customers"]

    plt.figure()
    sns.barplot(data=province_customers, y="province", x="customers")
    plt.title("Clientes únicos por provincia")
    plt.xlabel("Clientes únicos")
    plt.ylabel("Provincia")
    save_plot("barplot_customers_by_province.png")

    save_table(province_customers, "customers_by_province.csv")

    print("\nINTERPRETACIÓN 13.3:")
    print("Las barras horizontales son cómodas para comparar provincias, especialmente si los nombres son largos. Este gráfico ayuda a localizar mercados fuertes y zonas con margen de crecimiento.")

# -----------------------------------------------------------------------------
# 13.4 Salario promedio por educación
# -----------------------------------------------------------------------------

print_statement(
    "13.4",
    "Comparar el salario promedio por nivel educativo."
)

if {"education", "salary"}.issubset(loyalty_history_clean.columns):
    salary_by_education = (
        loyalty_history_clean
        .groupby("education", as_index=False)["salary"]
        .mean()
        .sort_values("salary", ascending=False)
    )

    plt.figure()
    sns.barplot(data=salary_by_education, x="salary", y="education")
    plt.title("Salario promedio por nivel educativo")
    plt.xlabel("Salario promedio")
    plt.ylabel("Nivel educativo")
    save_plot("barplot_salary_by_education.png")

    save_table(salary_by_education, "salary_by_education.csv")

    print("\nINTERPRETACIÓN 13.4:")
    print("Este gráfico compara el salario medio por nivel educativo. Es útil para segmentar clientes, pero conviene recordar que la media puede verse afectada por salarios extremos.")

# -----------------------------------------------------------------------------
# 13.5 Proporción de tarjetas ya cubierta con pie. Añadimos countplot.
# -----------------------------------------------------------------------------

print_statement(
    "13.5",
    "Mostrar clientes por tipo de tarjeta de fidelidad con countplot."
)

if "loyalty_card" in loyalty_history_clean.columns:
    plt.figure()
    ax = sns.countplot(
        data=loyalty_history_clean,
        x="loyalty_card",
        order=loyalty_history_clean["loyalty_card"].value_counts().index,
    )
    plt.title("Clientes por tipo de tarjeta")
    plt.xlabel("Tarjeta de fidelidad")
    plt.ylabel("Clientes")
    add_bar_labels(ax)
    save_plot("countplot_loyalty_card.png")

    print("\nINTERPRETACIÓN 13.5:")
    print("El countplot muestra la frecuencia absoluta por tipo de tarjeta. Es más preciso que un gráfico circular cuando queremos comparar cantidades concretas.")

# -----------------------------------------------------------------------------
# 13.6 Estado civil y género: stacked bar chart
# -----------------------------------------------------------------------------

print_statement(
    "13.6",
    "Analizar la proporción de género dentro de cada estado civil con barras apiladas."
)

if {"marital_status", "gender"}.issubset(loyalty_history_clean.columns):
    marital_gender = pd.crosstab(
        loyalty_history_clean["marital_status"],
        loyalty_history_clean["gender"],
        normalize="index",
    ) * 100

    # En esta tabla sí guardamos el índice porque marital_status es parte del significado.
    save_table(marital_gender, "crosstab_marital_status_gender_percent.csv", index=True)

    marital_gender.plot(kind="bar", stacked=True, figsize=(10, 6))
    plt.title("Proporción de género dentro de cada estado civil")
    plt.xlabel("Estado civil")
    plt.ylabel("Porcentaje")
    plt.legend(title="Género", bbox_to_anchor=(1.05, 1), loc="upper left")
    save_plot("stacked_bar_marital_status_gender.png")

    print("\nINTERPRETACIÓN 13.6:")
    print("Las barras apiladas permiten comparar la composición porcentual de género dentro de cada estado civil. Al normalizar por filas, cada barra suma 100%.")

print("\nRESUMEN EJERCICIO 10:")
print("Para responder preguntas de negocio elegimos gráficos según la pregunta: barras para comparar cantidades, scatter/regplot para relaciones numéricas y barras apiladas para proporciones entre categorías.")


# =============================================================================
# 14. GRÁFICOS EXTRA PARA ENRIQUECER EL EDA
# =============================================================================

print_separator("SECCIÓN 14: GRÁFICOS EXTRA PARA ENRIQUECER EL EDA")

# -----------------------------------------------------------------------------
# 14.1 Pie chart: proporción de tipos de tarjeta
# -----------------------------------------------------------------------------

print_statement(
    "14.1",
    "Mostrar proporción de tipos de tarjeta de fidelidad con gráfico circular."
)

if "loyalty_card" in loyalty_history_clean.columns:
    loyalty_card_counts = loyalty_history_clean["loyalty_card"].value_counts()

    plt.figure(figsize=(8, 8))
    plt.pie(
        loyalty_card_counts,
        labels=loyalty_card_counts.index,
        autopct="%1.1f%%",
        startangle=90,
    )
    plt.title("Proporción de tipos de tarjeta de fidelidad")
    save_plot("pie_loyalty_card.png")

    print("\nINTERPRETACIÓN 14.1:")
    print("El pie chart permite ver proporciones rápidamente cuando hay pocas categorías. En este caso complementa al countplot de la sección 13.5.")

# -----------------------------------------------------------------------------
# 14.2 Boxplot: CLV por tipo de tarjeta
# -----------------------------------------------------------------------------

print_statement(
    "14.2",
    "Comparar la distribución de CLV por tipo de tarjeta con boxplot."
)

if {"loyalty_card", "clv"}.issubset(loyalty_history_clean.columns):
    plt.figure()
    sns.boxplot(data=loyalty_history_clean, x="loyalty_card", y="clv")
    plt.title("Distribución del CLV por tipo de tarjeta")
    plt.xlabel("Tarjeta de fidelidad")
    plt.ylabel("CLV")
    save_plot("boxplot_clv_by_loyalty_card.png")

    print("\nINTERPRETACIÓN 14.2:")
    print("El boxplot compara mediana, cuartiles y outliers de CLV por tarjeta. Es útil para ver si las tarjetas premium concentran clientes de mayor valor.")

# -----------------------------------------------------------------------------
# 14.3 Violinplot: salario por educación
# -----------------------------------------------------------------------------

print_statement(
    "14.3",
    "Mostrar la distribución del salario por nivel educativo con violinplot."
)

if {"education", "salary"}.issubset(loyalty_history_clean.columns):
    plt.figure()
    sns.violinplot(data=loyalty_history_clean, x="salary", y="education", inner="quartile")
    plt.title("Distribución del salario por nivel educativo")
    plt.xlabel("Salario")
    plt.ylabel("Nivel educativo")
    save_plot("violinplot_salary_by_education.png")

    print("\nINTERPRETACIÓN 14.3:")
    print("El violinplot muestra la forma completa de la distribución, no solo los cuartiles. Es útil para detectar concentración, dispersión o grupos internos.")

# -----------------------------------------------------------------------------
# 14.4 Barplot con hue: vuelos reservados por mes y género
# -----------------------------------------------------------------------------

print_statement(
    "14.4",
    "Comparar vuelos reservados por mes y género usando hue."
)

if {"month", "gender", "flights_booked"}.issubset(df.columns):
    monthly_gender = df.groupby(["month", "gender"], as_index=False)["flights_booked"].sum()

    plt.figure()
    sns.barplot(data=monthly_gender, x="month", y="flights_booked", hue="gender")
    plt.title("Vuelos reservados por mes y género")
    plt.xlabel("Mes")
    plt.ylabel("Vuelos reservados")
    save_plot("barplot_month_gender_flights.png")

    print("\nINTERPRETACIÓN 14.4:")
    print("El parámetro hue añade una segunda variable categórica. Aquí permite comparar si la actividad mensual cambia según género.")

# -----------------------------------------------------------------------------
# 14.5 Pointplot: media de vuelos por mes y tarjeta
# -----------------------------------------------------------------------------

print_statement(
    "14.5",
    "Comparar la media de vuelos por mes y tipo de tarjeta con pointplot."
)

if {"month", "loyalty_card", "flights_booked"}.issubset(df.columns):
    monthly_card = df.groupby(["month", "loyalty_card"], as_index=False)["flights_booked"].mean()

    plt.figure()
    sns.pointplot(data=monthly_card, x="month", y="flights_booked", hue="loyalty_card")
    plt.title("Media de vuelos reservados por mes y tarjeta")
    plt.xlabel("Mes")
    plt.ylabel("Media de vuelos reservados")
    save_plot("pointplot_month_card_flights.png")

    print("\nINTERPRETACIÓN 14.5:")
    print("El pointplot permite comparar tendencias medias por segmento. Es una buena lupa para detectar comportamientos distintos entre tipos de tarjeta.")

# -----------------------------------------------------------------------------
# 14.6 Heatmap de correlación Pearson
# -----------------------------------------------------------------------------

print_statement(
    "14.6",
    "Visualizar la matriz de correlación Pearson con heatmap."
)

if len(correlation_columns) >= 2:
    plt.figure(figsize=(10, 7))
    sns.heatmap(pearson_corr, annot=True, cmap="coolwarm", center=0, fmt=".2f")
    plt.title("Matriz de correlación Pearson")
    save_plot("heatmap_correlation_pearson.png")

    print("\nINTERPRETACIÓN 14.6:")
    print("El heatmap resume relaciones numéricas en una matriz visual. Los colores ayudan a detectar rápidamente correlaciones fuertes, débiles o negativas.")


# =============================================================================
# FASE 4. ANÁLISIS CON GROUPBY, APPLY E INSIGHTS
# =============================================================================

print_separator("FASE 4: ANÁLISIS AGRUPADO E INSIGHTS")

# -----------------------------------------------------------------------------
# 4.1 Análisis por educación
# -----------------------------------------------------------------------------

print_statement(
    "4.1",
    "Usar groupby para comparar comportamiento de vuelo y valor del cliente por educación."
)

if {"education", "loyalty_number", "flights_booked", "distance", "points_accumulated", "salary", "clv"}.issubset(df.columns):
    education_analysis = (
        df.groupby("education")
        .agg(
            registros=("loyalty_number", "count"),
            clientes_unicos=("loyalty_number", "nunique"),
            media_vuelos=("flights_booked", "mean"),
            mediana_vuelos=("flights_booked", "median"),
            moda_vuelos=("flights_booked", mode_or_nan),
            desviacion_vuelos=("flights_booked", "std"),
            varianza_vuelos=("flights_booked", "var"),
            rango_vuelos=("flights_booked", calculate_range),
            iqr_vuelos=("flights_booked", calculate_iqr),
            media_distancia=("distance", "mean"),
            media_puntos=("points_accumulated", "mean"),
            media_salary=("salary", "mean"),
            media_clv=("clv", "mean"),
        )
        .reset_index()
        .sort_values("media_vuelos", ascending=False)
        .round(2)
    )

    print("Análisis por educación:")
    print(education_analysis)
    save_table(education_analysis, "education_flights_analysis.csv")

    print("\nRESUMEN EJERCICIO 11:")
    print("El groupby por educación permite comparar vuelos, distancia, puntos, salario y CLV. No miramos solo medias: añadimos mediana, moda, desviación, varianza e IQR.")

# -----------------------------------------------------------------------------
# 4.2 Análisis por tarjeta de fidelidad
# -----------------------------------------------------------------------------

print_statement(
    "4.2",
    "Usar groupby para analizar clientes por tipo de tarjeta de fidelidad."
)

if {"loyalty_card", "loyalty_number", "flights_booked", "distance", "points_accumulated", "clv"}.issubset(df.columns):
    card_analysis = (
        df.groupby("loyalty_card")
        .agg(
            registros=("loyalty_number", "count"),
            clientes_unicos=("loyalty_number", "nunique"),
            media_vuelos=("flights_booked", "mean"),
            media_distancia=("distance", "mean"),
            media_puntos=("points_accumulated", "mean"),
            media_clv=("clv", "mean"),
        )
        .reset_index()
        .sort_values("media_clv", ascending=False)
        .round(2)
    )

    print("\nAnálisis por tarjeta de fidelidad:")
    print(card_analysis)
    save_table(card_analysis, "loyalty_card_analysis.csv")

    print("\nRESUMEN EJERCICIO 12:")
    print("El análisis por tarjeta ayuda a ver si los niveles de fidelidad se relacionan con mayor valor de cliente, más vuelos o mayor acumulación de puntos.")

# -----------------------------------------------------------------------------
# 4.3 Análisis temporal por mes
# -----------------------------------------------------------------------------

print_statement(
    "4.3",
    "Agrupar por mes para detectar estacionalidad."
)

if {"month", "flights_booked", "distance", "points_accumulated", "loyalty_number"}.issubset(df.columns):
    monthly_analysis = (
        df.groupby("month")
        .agg(
            registros=("loyalty_number", "count"),
            clientes_unicos=("loyalty_number", "nunique"),
            total_vuelos=("flights_booked", "sum"),
            media_vuelos=("flights_booked", "mean"),
            total_distancia=("distance", "sum"),
            total_puntos=("points_accumulated", "sum"),
        )
        .reset_index()
        .sort_values("month")
        .round(2)
    )

    print("\nAnálisis temporal por mes:")
    print(monthly_analysis)
    save_table(monthly_analysis, "monthly_analysis.csv")

    print("\nRESUMEN EJERCICIO 13:")
    print("Agrupar por mes permite detectar estacionalidad. En aerolíneas, esto puede orientar promociones, recursos operativos y campañas para meses de baja actividad.")

# -----------------------------------------------------------------------------
# 4.4 Insights automatizados
# -----------------------------------------------------------------------------

print_separator("INSIGHTS PRINCIPALES")

insights = []

if {"month", "flights_booked"}.issubset(df.columns):
    monthly_flights = df.groupby("month", as_index=False)["flights_booked"].sum()
    best_month = monthly_flights.sort_values("flights_booked", ascending=False).iloc[0]
    insights.append(
        f"El mes con más vuelos reservados es el mes {int(best_month['month'])}, con {int(best_month['flights_booked'])} vuelos."
    )

if {"province", "loyalty_number"}.issubset(loyalty_history_clean.columns):
    province_customers = (
        loyalty_history_clean.groupby("province", as_index=False)["loyalty_number"]
        .nunique()
        .rename(columns={"loyalty_number": "clientes_unicos"})
        .sort_values("clientes_unicos", ascending=False)
    )
    most_common_province = province_customers.iloc[0]
    insights.append(
        f"La provincia con más clientes únicos es {most_common_province['province']}, con {int(most_common_province['clientes_unicos'])} clientes."
    )

if {"education", "salary"}.issubset(loyalty_history_clean.columns):
    salary_by_education = (
        loyalty_history_clean.groupby("education", as_index=False)["salary"]
        .mean()
        .sort_values("salary", ascending=False)
    )
    highest_salary_education = salary_by_education.iloc[0]
    insights.append(
        f"El nivel educativo con mayor salario promedio es {highest_salary_education['education']}, con una media de {highest_salary_education['salary']:.2f}."
    )

if {"distance", "points_accumulated"}.issubset(df.columns):
    pearson_distance_points = df["distance"].corr(df["points_accumulated"], method="pearson")
    insights.append(
        f"La correlación Pearson entre distance y points_accumulated es {pearson_distance_points:.2f}, una relación positiva coherente con un programa de puntos por distancia."
    )

insights.append(
    "No se recomienda eliminar outliers de forma automática: primero hay que comprobar si son errores reales o clientes de alto valor."
)

insights_dataframe = pd.DataFrame({"insight": insights})
save_table(insights_dataframe, "insights_principales.csv")

for insight in insights:
    print("-", insight)

print("\nRESUMEN FINAL:")
print("El análisis carga y une los datos con pd.read_csv, organiza salidas con pathlib, limpia nulos y duplicados, identifica tipos de variables, calcula estadística descriptiva, conserva Pearson/Spearman/Kendall y genera gráficos descargables.")
print("\nFIN DEL ANÁLISIS")
