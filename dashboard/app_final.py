# ==========================================
# 1. IMPORTS
# ==========================================
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import geopandas as gpd
import pickle
import json
from pathlib import Path

# ==========================================
# 2. CONFIGURACIÓN DE STREAMLIT
# ==========================================
st.set_page_config(
    page_title="Dashboard Académico",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 3. MANEJO DE RUTAS Y CARGA DE ARCHIVOS
# ==========================================
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

@st.cache_data
def cargar_datos():
    ruta_csv = DATA_DIR / "students_clean.csv"
    if ruta_csv.exists():
        return pd.read_csv(ruta_csv)
    return None

def cargar_modelo():
    ruta_modelo = DATA_DIR / "mejor_modelo_regresion.pkl"
    if ruta_modelo.exists():
        with open(ruta_modelo, 'rb') as f:
            return pickle.load(f)
    return None

@st.cache_data
def cargar_geojson():
    ruta_geo = DATA_DIR / "panama_distritos_inec.geojson"
    if ruta_geo.exists():
        return gpd.read_file(ruta_geo)
    return None

# ==========================================
# 4. FUNCIONES AUXILIARES
# ==========================================
def mostrar_error_archivo(nombre_archivo):
    st.error(f"⚠️ Archivo no encontrado: {nombre_archivo}. Verifica que esté dentro de la carpeta 'data/'.")

# Inicializar carga
df_completo = cargar_datos()
modelo_dict = cargar_modelo()
gdf_panama = cargar_geojson()

# ==========================================
# 5. SIDEBAR Y FILTROS
# ==========================================
st.sidebar.title("Filtros del Dashboard")

if df_completo is not None:
    # Filtro 1: Estado académico
    estados_disponibles = ["Todos"] + list(df_completo['target'].unique())
    estado_seleccionado = st.sidebar.selectbox("Estado Académico", estados_disponibles)

    # Filtro 2: Género
    # Asumiendo que 1 es Masculino y 0 es Femenino (ajusta según tu diccionario de datos si es al revés)
    generos_mapping = {"Todos": "Todos", "Masculino": 1, "Femenino": 0}
    genero_seleccionado = st.sidebar.selectbox("Género", list(generos_mapping.keys()))

    # Aplicar filtros
    df_filtrado = df_completo.copy()
    if estado_seleccionado != "Todos":
        df_filtrado = df_filtrado[df_filtrado['target'] == estado_seleccionado]
    if genero_seleccionado != "Todos":
        df_filtrado = df_filtrado[df_filtrado['gender'] == generos_mapping[genero_seleccionado]]

    if df_filtrado.empty:
        st.sidebar.error("Los filtros seleccionados no arrojaron resultados.")
else:
    df_filtrado = None

# ==========================================
# 6. ENCABEZADO
# ==========================================
st.title("Análisis de Deserción y Éxito Académico")
st.markdown("""
Este dashboard analiza los factores académicos, socioeconómicos e individuales asociados con el abandono y éxito universitario. 
Utiliza datos históricos y modelos predictivos para facilitar la toma de decisiones.
""")
st.divider()

if df_filtrado is not None and not df_filtrado.empty:
    # ==========================================
    # 7. KPIs
    # ==========================================
    st.subheader("Indicadores Generales (Calculados dinámicamente)")
    
    total_estudiantes = len(df_filtrado)
    dropout_pct = (len(df_filtrado[df_filtrado['target'] == 'Dropout']) / total_estudiantes) * 100
    graduate_pct = (len(df_filtrado[df_filtrado['target'] == 'Graduate']) / total_estudiantes) * 100
    enrolled_pct = (len(df_filtrado[df_filtrado['target'] == 'Enrolled']) / total_estudiantes) * 100

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total de Estudiantes", f"{total_estudiantes:,}")
    col2.metric("Tasa de Abandono (Dropout)", f"{dropout_pct:.2f}%")
    col3.metric("Tasa de Graduados", f"{graduate_pct:.2f}%")
    col4.metric("Tasa de Matriculados", f"{enrolled_pct:.2f}%")
    st.divider()

    # ==========================================
    # 8. GRÁFICAS DE ANÁLISIS
    # ==========================================
    st.subheader("Análisis Exploratorio")
    colA, colB = st.columns(2)

    with colA:
        # Gráfica 1: Distribución del estado académico
        dist_target = df_filtrado['target'].value_counts().reset_index()
        dist_target.columns = ['Estado', 'Cantidad']
        fig1 = px.bar(dist_target, x='Estado', y='Cantidad', color='Estado', title='Distribución del Estado Académico')
        st.plotly_chart(fig1, use_container_width=True)

        # Gráfica 3: Deudores vs estado académico
        # 0 = Sin deuda, 1 = Con deuda
        deuda_df = df_filtrado.groupby(['debtor', 'target']).size().reset_index(name='Cantidad')
        deuda_df['Deuda'] = deuda_df['debtor'].map({0: 'Sin deuda', 1: 'Con deuda'})
        fig3 = px.bar(deuda_df, x='Deuda', y='Cantidad', color='target', barmode='group', title='Deudas y Estado Académico')
        st.plotly_chart(fig3, use_container_width=True)

    with colB:
        # Gráfica 2: Becarios vs estado académico
        # 0 = No becario, 1 = Becario
        beca_df = df_filtrado.groupby(['scholarship_holder', 'target']).size().reset_index(name='Cantidad')
        beca_df['Beca'] = beca_df['scholarship_holder'].map({0: 'No becario', 1: 'Becario'})
        fig2 = px.bar(beca_df, x='Beca', y='Cantidad', color='target', barmode='group', title='Becas y Estado Académico')
        st.plotly_chart(fig2, use_container_width=True)

        # Gráfica 4: Edad de ingreso según estado académico
        fig4 = px.box(df_filtrado, x='target', y='age_at_enrollment', color='target', title='Edad de Ingreso según Estado Académico')
        st.plotly_chart(fig4, use_container_width=True)

    st.divider()

    # ==========================================
    # 9. CORRELACIÓN
    # ==========================================
    st.subheader("Correlación entre Rendimiento e Indicadores Macroeconómicos")
    cols_corr = [
        'curricular_units_1st_sem_grade', 
        'curricular_units_2nd_sem_grade', 
        'unemployment_rate', 
        'inflation_rate', 
        'gdp'
    ]
    
    # Etiquetas limpias para la gráfica
    labels_limpios = ['Nota 1er Semestre', 'Nota 2do Semestre', 'Desempleo', 'Inflación', 'PIB']
    
    # Verificar que las columnas existen antes de graficar
    if all(col in df_filtrado.columns for col in cols_corr):
        df_corr = df_filtrado[cols_corr].corr()
        fig_corr = px.imshow(
            df_corr, 
            x=labels_limpios, 
            y=labels_limpios, 
            text_auto='.2f', 
            color_continuous_scale='RdBu_r',
            aspect='auto'
        )
        st.plotly_chart(fig_corr, use_container_width=True)
    else:
        st.warning("No se encontraron todas las columnas necesarias para el análisis de correlación en el dataset.")
    
    st.divider()

elif df_completo is None:
    mostrar_error_archivo("students_clean.csv")

# ==========================================
# 10. RESULTADOS DE MODELOS
# ==========================================
st.subheader("Evaluación de Modelos Entrenados")
st.markdown("Los modelos fueron entrenados previamente. A continuación se muestran las métricas de evaluación obtenidas:")

col_clas, col_reg = st.columns(2)
with col_clas:
    st.markdown("**Clasificación**")
    st.markdown("""
    * **Random Forest:** Accuracy Train: 0.9711 | Accuracy Test: 0.7300 *(Sugiere sobreajuste)*
    * **SVM:** Accuracy Train: 0.7738 | Accuracy Test: 0.7493 *(Mejor capacidad de generalización)*
    """)
with col_reg:
    st.markdown("**Regresión**")
    st.markdown("""
    * **Random Forest Regressor:** R² Train: 0.9321 | R² Test: 0.6836
    * **SVR:** R² Train: 0.7329 | R² Test: 0.7184 *(Seleccionado para predicciones)*
    """)
st.divider()

# ==========================================
# 11. PREDICCIÓN INTERACTIVA
# ==========================================
st.subheader("Predicción de Calificación (SVR)")
if modelo_dict is not None and df_completo is not None:
    st.markdown("Utiliza el modelo Support Vector Regressor (SVR) para estimar la nota del segundo semestre.")

    # Rangos reales tomados directamente del dataset de entrenamiento.
    # Esto evita que el usuario ingrese valores fuera de la zona de confianza
    # estadística del modelo (extrapolación), que es lo que provocaba
    # predicciones poco intuitivas o casi constantes en valores extremos.
    rango_approved = (int(df_completo['curricular_units_1st_sem_approved'].min()),
                       int(df_completo['curricular_units_1st_sem_approved'].max()))
    rango_grade = (float(df_completo['curricular_units_1st_sem_grade'].min()),
                   float(df_completo['curricular_units_1st_sem_grade'].max()))
    rango_evaluaciones = (int(df_completo['curricular_units_1st_sem_evaluations'].min()),
                          int(df_completo['curricular_units_1st_sem_evaluations'].max()))
    rango_desempleo = (float(df_completo['unemployment_rate'].min()),
                        float(df_completo['unemployment_rate'].max()))
    rango_inflacion = (float(df_completo['inflation_rate'].min()),
                        float(df_completo['inflation_rate'].max()))
    rango_gdp = (float(df_completo['gdp'].min()),
                 float(df_completo['gdp'].max()))

    with st.form("form_prediccion"):
        col_form1, col_form2 = st.columns(2)

        with col_form1:
            mat_aprobadas = st.number_input(
                "Materias aprobadas en el primer semestre",
                min_value=rango_approved[0], max_value=rango_approved[1],
                value=int(df_completo['curricular_units_1st_sem_approved'].median())
            )
            nota_sem1 = st.slider(
                "Nota promedio del primer semestre",
                min_value=rango_grade[0], max_value=rango_grade[1],
                value=float(df_completo['curricular_units_1st_sem_grade'].median())
            )
            evaluaciones = st.number_input(
                "Evaluaciones del primer semestre",
                min_value=rango_evaluaciones[0], max_value=rango_evaluaciones[1],
                value=int(df_completo['curricular_units_1st_sem_evaluations'].median())
            )

        with col_form2:
            desempleo = st.slider(
                "Tasa de desempleo (%)",
                min_value=rango_desempleo[0], max_value=rango_desempleo[1],
                value=float(df_completo['unemployment_rate'].median())
            )
            inflacion = st.slider(
                "Inflación",
                min_value=rango_inflacion[0], max_value=rango_inflacion[1],
                value=float(df_completo['inflation_rate'].median())
            )
            gdp = st.slider(
                "PIB",
                min_value=rango_gdp[0], max_value=rango_gdp[1],
                value=float(df_completo['gdp'].median())
            )

        st.caption(
            f"Los controles están limitados al rango observado en el dataset de entrenamiento "
            f"(ej. desempleo entre {rango_desempleo[0]:.1f}% y {rango_desempleo[1]:.1f}%), "
            f"para evitar que el modelo extrapole fuera de su zona de confianza estadística."
        )

        submit_button = st.form_submit_button(label="Predecir nota del segundo semestre")

    if submit_button:
        try:
            modelo = modelo_dict.get('modelo')
            requiere_escalado = modelo_dict.get('requiere_escalado', False)
            escalador = modelo_dict.get('escalador')
            variables_requeridas = modelo_dict.get('variables_requeridas')

            # DataFrame de una sola fila, respetando el orden de variables_requeridas
            entrada_dict = {
                'curricular_units_1st_sem_approved': mat_aprobadas,
                'curricular_units_1st_sem_grade': nota_sem1,
                'curricular_units_1st_sem_evaluations': evaluaciones,
                'unemployment_rate': desempleo,
                'inflation_rate': inflacion,
                'gdp': gdp
            }
            X_nuevo = pd.DataFrame([entrada_dict])
            if variables_requeridas:
                X_nuevo = X_nuevo[variables_requeridas]

            if requiere_escalado and escalador is not None:
                X_nuevo = escalador.transform(X_nuevo)

            prediccion_cruda = modelo.predict(X_nuevo)[0]

            # Restringir predicción al rango académico válido (0 a 20)
            prediccion_final = max(0, min(20, prediccion_cruda))

            st.success(f"**Nota estimada del segundo semestre: {prediccion_final:.2f}**")
            st.caption(
                "Nota: estimación estadística basada en un modelo SVR entrenado sobre datos "
                "históricos. Los valores cercanos a la mediana del dataset ofrecen predicciones "
                "más confiables que los valores en los extremos del rango permitido."
            )

        except Exception as e:
            st.error(f"Error al realizar la predicción. Revisa la estructura del pickle. Detalle: {e}")
elif modelo_dict is None:
    mostrar_error_archivo("mejor_modelo_regresion.pkl")
else:
    mostrar_error_archivo("students_clean.csv")

st.divider()

# ==========================================
# 12. MAPA DE PANAMÁ & 13. GRÁFICA RESUMEN
# ==========================================
st.subheader("Análisis Geográfico de Analfabetismo")

if gdf_panama is not None:
    # Asegurar proyección estándar para mapas en Plotly
    gdf_panama = gdf_panama.to_crs(epsg=4326)

    # Nombre de la columna del distrito: se prioriza la versión YA CORREGIDA
    # por el Ingeniero de Datos. 'shapeName' se deja al final a propósito porque
    # es la columna cruda de geoBoundaries y puede traer problemas de codificación
    # (tildes rotas) si el merge no la limpió.
    columnas_distrito_preferidas = [
        'distrito',
        'shapeName_corregido',
        'distrito_limpio_geo',
        'distrito_merge',
        'distrito_limpio_inec',
        'shapeName'
    ]
    col_distrito = next((c for c in columnas_distrito_preferidas if c in gdf_panama.columns), gdf_panama.columns[0])

    col_analfabetismo = next((col for col in gdf_panama.columns if 'analfabetismo' in col.lower()), None)

    if col_analfabetismo is None:
        st.warning("El archivo GeoJSON se cargó, pero no se detectó automáticamente la columna de analfabetismo. Mostrando estructura base.")
        col_analfabetismo = gdf_panama.columns[-1]  # Fallback a la última columna

    col_mapa, col_graf = st.columns([3, 2])

    with col_mapa:
        # 12. Mapa Interactivo
        # Se usa choropleth_map (MapLibre) en vez de choropleth_mapbox (Mapbox GL JS).
        # Mapbox ahora exige un access token incluso para estilos gratuitos como
        # "carto-positron", por lo que el mapa base y su interactividad (pan/zoom)
        # no cargaban correctamente. MapLibre es open source y no requiere token.
        geojson_data = json.loads(gdf_panama.geometry.to_json())

        fig_mapa = px.choropleth_map(
            gdf_panama,
            geojson=geojson_data,
            locations=gdf_panama.index,
            color=col_analfabetismo,
            hover_name=col_distrito,
            color_continuous_scale="Viridis",
            map_style="carto-positron",
            zoom=6,
            center={"lat": 8.5379, "lon": -80.1821},
            title="Porcentaje de Analfabetismo por Distrito",
            opacity=0.7
        )
        fig_mapa.update_layout(margin={"r": 0, "t": 40, "l": 0, "b": 0})
        st.plotly_chart(fig_mapa, use_container_width=True)

    with col_graf:
        # 13. Gráfica Resumen del Mapa
        df_geo_resumen = pd.DataFrame(gdf_panama.drop(columns='geometry'))
        top_10 = df_geo_resumen.nlargest(10, col_analfabetismo).sort_values(col_analfabetismo, ascending=True)

        fig_top = px.bar(
            top_10,
            x=col_analfabetismo,
            y=col_distrito,
            orientation='h',
            title="10 Distritos con Mayor Analfabetismo"
        )
        st.plotly_chart(fig_top, use_container_width=True)
else:
    st.info("🗺️ **Sección en construcción:** Esperando la versión corregida del archivo geográfico.")
    mostrar_error_archivo("panama_distritos_inec.geojson")