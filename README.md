# Predicción del resultado de partidas de Lichess

Fernando Castro. Trabajo final de análisis de datos.

Aplicación Streamlit con la MLP seleccionada mediante F1 macro. Introduzca ratings, reloj y las diez primeras medias jugadas SAN. No entrena ni carga datos personales.

## Ejecutar

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

El modelo JSON contiene los parámetros del escalador y de la red entrenados en scikit-learn 1.9.1. La inferencia NumPy reproduce sus puntuaciones, sin deserializar objetos pickle ni depender de esa versión en la nube.

F1 macro de prueba: 0.440. Exactitud: 0.604. Detección de tablas: 16/255. Las puntuaciones no están calibradas.

Fuente: https://www.kaggle.com/datasets/datasnaek/chess

## Entrega

Aplicación: https://lichesstest.streamlit.app/

Colab: https://colab.research.google.com/github/1cfer/Lichess/blob/main/Trabajo_Final_Lichess.ipynb

El ZIP del dataset original se entrega aparte; el cuaderno pide subirlo. El informe contiene los cinco numerales y capturas del despliegue.
