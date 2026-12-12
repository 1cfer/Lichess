from pathlib import Path
import json
import streamlit as st
import chess.svg
from inferencia import cargar_modelo, preparar_entrada, predecir, FEATURES, DEFAULT_MOVES

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Lichess | Predicción de partidas", page_icon="♞", layout="wide")
st.markdown("""<style>
.block-container{max-width:1100px;padding-top:2rem}
.banner{background:linear-gradient(110deg,#142c3f,#116567);padding:30px 34px;border-radius:16px;color:white;margin-bottom:24px}
.banner h1{color:white;font-size:2.05rem;margin:0 0 10px}.banner p{font-size:1rem;margin:0;color:#e2eeee}
.stButton>button,.stFormSubmitButton>button{border-radius:9px}
[data-testid=stMetric]{background:#eef5f5;border:1px solid #d7e4e5;border-radius:12px;padding:16px}
[data-testid=stMetric] *{color:#173a49}
</style><div class="banner"><h1>Ajedrez: una mirada después de la apertura</h1>
<p>Predicción del resultado al terminar cinco jugadas por lado.<br>Trabajo final de análisis de datos · Fernando Castro</p></div>""",unsafe_allow_html=True)

@st.cache_resource
def modelo():
    return cargar_modelo()

@st.cache_data
def resultados():
    return json.loads((ROOT/"resultados.json").read_text(encoding="utf-8"))

model = modelo()
results = resultados()
predict, evaluate, method = st.tabs(["Probar una partida","Resultados del modelo","Cómo se hizo"])
with predict:
    st.subheader("Introduce una partida nueva")
    st.write("El modelo recibe los ratings, el control de tiempo y el tablero después de la quinta jugada de negras.")
    with st.form("partida"):
        left,right=st.columns(2)
        with left:
            wr=st.number_input("Rating de blancas",min_value=1,max_value=4000,value=1842,step=1)
            minutes=st.number_input("Tiempo inicial por jugador (minutos)",min_value=0.,max_value=180.,value=10.,step=1.)
        with right:
            br=st.number_input("Rating de negras",min_value=1,max_value=4000,value=1673,step=1)
            increment=st.number_input("Incremento por jugada (segundos)",min_value=0.,max_value=180.,value=5.,step=1.)
        rated=st.checkbox("Partida con puntuación (rated)",value=True)
        moves=st.text_area("Primeras 10 medias jugadas en notación SAN",value=DEFAULT_MOVES,height=85,
                           help="Use letras inglesas: N caballo, B alfil, R torre, Q dama, K rey. También se aceptan números de jugada.")
        submit=st.form_submit_button("Predecir resultado",type="primary")
    if submit:
        try:
            row,board=preparar_entrada(wr,br,minutes,increment,rated,moves)
            pred,scores=predecir(model,row)
            st.session_state["prediccion"]=(pred[0],scores[0].tolist(),row[0].tolist(),board.fen())
        except ValueError as exc:
            st.session_state.pop("prediccion",None)
            st.error(str(exc))
    if "prediccion" in st.session_state:
        prediction,scores,row,fen=st.session_state["prediccion"]
        st.success(f"Resultado estimado: {prediction}")
        plot,explain=st.columns([1,1.2])
        with plot:
            st.image(chess.svg.board(chess.Board(fen),size=320),width=320)
        with explain:
            st.markdown("**Puntuaciones del modelo**")
            for cls,score in zip(model["clases"],scores):
                st.write(f"{cls}: {score:.1%}")
                st.progress(float(score))
            st.caption("Estas puntuaciones no son probabilidades calibradas. El entrenamiento incluyó remuestreo de tablas.")
            st.write("La clase con mayor puntuación es la predicción. Es una estimación académica; no determina cómo terminará la partida ni recomienda jugadas.")
        with st.expander("Ver las diez entradas usadas"):
            st.table([{"Variable":name,"Valor":value} for name,value in zip(FEATURES,row)])
        st.warning("El modelo reconoce pocas tablas: detectó 16 de 255 en prueba. Interpreta ese resultado con especial cautela.")
with evaluate:
    st.subheader("Evaluación en partidas reservadas")
    a,b,c=st.columns(3)
    a.metric("F1 macro en prueba","0,440")
    b.metric("Exactitud en prueba","60,4 %")
    c.metric("Partidas de prueba","5.544")
    st.caption("Resultados locales guardados del experimento reproducible del Colab. La prueba no se usó para elegir el modelo.")
    st.dataframe([{"Modelo":r["name"],"F1 macro validación":round(r["avg"],3),
                   "F1 macro prueba":round(r["test_f1"],3),"Exactitud prueba":round(r["accuracy"],3)}
                  for r in results["scores"]],hide_index=True,use_container_width=True)
    st.markdown("**Matriz de confusión de la MLP**")
    st.caption("Filas: resultado real. Columnas: predicción.")
    st.table([{"Real / Predicción":name,**dict(zip(model["clases"],row))}
              for name,row in zip(model["clases"],results["cm"])])
    st.write("MLP obtuvo el mayor F1 macro medio en validación (0,444). Tukey no encontró una diferencia significativa frente a votación (p ajustado ≈ 1,000).")
    st.info("La exactitud global oculta el desempeño bajo en tablas: sensibilidad de 6,3 %. Se necesita mejorar esa clase antes de usar el modelo fuera del ejercicio.")
with method:
    st.subheader("Del dataset a esta predicción")
    st.write("Se usó el dataset Chess Game Dataset (Lichess) de Kaggle: 20.058 registros originales. Tras retirar 945 IDs duplicados y 634 partidas sin jugadas posteriores al corte quedaron 18.479 partidas.")
    st.write("Se dividió en 70 % para entrenamiento y 30 % para prueba con estratificación y semilla 42. Se compararon cinco modelos clásicos y tres ensambles con validación cruzada anidada de cinco y tres pliegues.")
    st.write("El escalamiento y el remuestreo se ajustan únicamente en cada bloque de entrenamiento. ID, nombres de jugadores, fecha, número total de jugadas y resultado final no se usan como predictores.")
    st.write("Las diez entradas resumen ratings, reloj, material, ocupación de las cuatro casillas centrales, modalidad rated y enroques. Solo se leen las primeras diez medias jugadas.")
    st.write("La página usa la MLP y el escalador guardados. No entrena al abrir ni al predecir. La versión JSON se verificó frente al predict_proba original de scikit-learn.")
    st.caption("ANOVA y Tukey se incluyen por la rúbrica; los pliegues están relacionados y sus p-valores deben leerse como comparación exploratoria. La evaluación es aleatoria, no una validación temporal ni entre jugadores nuevos.")
    st.markdown("[Fuente del dataset](https://www.kaggle.com/datasets/datasnaek/chess) · [Código en GitHub](https://github.com/1cfer/Lichess)")
st.caption("Proyecto académico. Las primeras jugadas y ratings de ejemplo son entradas hipotéticas, sin resultado real conocido.")
