"""Reproducir el trabajo final. La búsqueda anidada entrena los ocho modelos.
Uso: python entrenar.py --dataset datos/Lichess_Kaggle.zip
Ejecutar dentro de la carpeta de entrega. Las salidas se guardan en la carpeta actual.
"""
import argparse, os
os.environ["OMP_NUM_THREADS"]="1"
os.environ["OPENBLAS_NUM_THREADS"]="1"
parser=argparse.ArgumentParser()
parser.add_argument("--dataset",default="datos/Lichess_Kaggle.zip")
DATASET=parser.parse_args().dataset


import csv
import json
import warnings
from pathlib import Path
from collections import Counter

import numpy as np
from scipy.stats import f_oneway, tukey_hsd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, VotingClassifier
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("once", category=ConvergenceWarning)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import ParameterGrid, StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from collections import Counter
from pathlib import Path
from zipfile import ZipFile
import csv
import io
import json
import re

import chess
import numpy as np
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

path = Path(DATASET)
if path.suffix.lower() == ".zip":
    with ZipFile(path) as archive:
        name = next(n for n in archive.namelist() if Path(n).name == "games.csv")
        with archive.open(name) as source:
            raw = list(csv.DictReader(io.TextIOWrapper(source, encoding="utf-8-sig")))
else:
    with path.open(encoding="utf-8-sig", newline="") as source:
        raw = list(csv.DictReader(source))

labels = ("white", "black", "draw")
basic = ["white_rating", "black_rating", "diferencia_rating", "rated",
         "tiempo_base_min", "incremento_seg"]
board_columns = ["ventaja_en_piezas", "centro_blancas", "centro_negras",
                 "enroque_blancas", "enroque_negras"]
predictors = basic + board_columns
required = ["id", "created_at", "winner", "rated", "increment_code",
            "white_rating", "black_rating", "moves"]
print(f"Archivo original: {len(raw):,} filas y {len(raw[0])} columnas.")
print("Predictores candidatos:", ", ".join(predictors))

def board_features(moves):
    board = chess.Board()
    castled = set()
    for san in moves[:10]:
        move = board.parse_san(san)
        if board.is_castling(move):
            castled.add(board.turn)
        board.push(move)
    if board.is_game_over():
        raise ValueError("Partida terminada en el tablero")
    weights = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
               chess.ROOK: 5, chess.QUEEN: 9}
    score = {
        color: sum(value * len(board.pieces(piece, color)) for piece, value in weights.items())
        for color in (chess.WHITE, chess.BLACK)
    }
    center = [board.piece_at(sq) for sq in (chess.D4, chess.E4, chess.D5, chess.E5)]
    return [
        score[chess.WHITE] - score[chess.BLACK],
        sum(p is not None and p.color == chess.WHITE for p in center),
        sum(p is not None and p.color == chess.BLACK for p in center),
        "sí" if chess.WHITE in castled else "no",
        "sí" if chess.BLACK in castled else "no",
    ]

missing = {col: sum(not (row.get(col) or "").strip() for row in raw) for col in required}
audit = Counter({name: 0 for name in ("nulos", "duplicadas", "sin_jugada_posterior",
                                      "errores_dominio", "prefijo_ilegal")})
seen = set()
clean = []
for row in raw:
    if any(not (row.get(col) or "").strip() for col in required):
        audit["nulos"] += 1
        continue
    if row["id"] in seen:
        audit["duplicadas"] += 1
        continue
    seen.add(row["id"])
    moves = row["moves"].split()
    if len(moves) <= 10:
        audit["sin_jugada_posterior"] += 1
        continue
    try:
        wr, br = int(row["white_rating"]), int(row["black_rating"])
        base, inc = map(int, row["increment_code"].split("+"))
        if (wr < 1 or br < 1 or min(base, inc) < 0 or base + inc == 0
                or row["winner"] not in labels or row["rated"].lower() not in ("true", "false")):
            raise ValueError("Valor fuera del dominio")
        timestamp = int(float(row["created_at"]))
        if timestamp <= 0:
            raise ValueError("Fecha fuera del dominio")
    except (ValueError, OverflowError):
        audit["errores_dominio"] += 1
        continue
    try:
        pos = board_features(moves)
    except ValueError:
        audit["prefijo_ilegal"] += 1
        continue
    values = [wr, br, wr-br, row["rated"].lower(), base, inc] + pos
    clean.append(dict(zip(predictors, values), id=row["id"], timestamp=timestamp, winner=row["winner"]))

assert sum(audit.values()) + len(clean) == len(raw)
print("Faltantes por campo requerido:", missing)
print("Control de filas:", dict(audit))
print(f"Partidas utilizables: {len(clean):,}.")

seed = 42
labels = ('white','black','draw')
cols = ['white_rating','black_rating','tiempo_base_min','incremento_seg','ventaja_en_piezas',
        'centro_blancas','centro_negras','rated','enroque_blancas','enroque_negras']
def value(v):
    if v in ('true','sí','false','no'):
        return int(v in ('true','sí'))
    return float(v)
X = np.array([[value(r[c]) for c in cols] for r in clean])
y = np.array([labels.index(r['winner']) for r in clean])
assert len({r['id'] for r in clean}) == len(y)
train, test = train_test_split(np.arange(len(y)), test_size=.30, stratify=y, random_state=seed)
assert not set(train).intersection(test)
folds = [(train[a],train[b]) for a,b in StratifiedKFold(5, shuffle=True, random_state=seed).split(X[train], y[train])]


print(f"Entrenamiento: {len(train):,} | Prueba reservada: {len(test):,}")
print("Resultados por clase (Blancas, Negras, Tablas)")
print("Entrenamiento:",np.bincount(y[train]))
print("Prueba:       ",np.bincount(y[test]))

import pandas as pd
from IPython.display import display

_df_entrenamiento = pd.DataFrame(X[train], columns=cols)
display(_df_entrenamiento.describe().round(3))
print("Nulos por campo requerido:", missing)
print("Auditoría:", dict(audit))
print("Correlaciones por clase (blancas, negras, tablas):")
for i, nombre in enumerate(cols):
    print(nombre, [round(float(np.corrcoef(X[train,i], (y[train] == c).astype(int))[0,1]),3) for c in range(3)])
mi = mutual_info_classif(X[train], y[train], discrete_features=[False,False,True,True,True,True,True,True,True,True], random_state=42)
print("Información mutua:", dict(zip(cols, np.round(mi,4))))
_q1, _q3 = _df_entrenamiento.quantile(.25), _df_entrenamiento.quantile(.75)
_iqr = _q3 - _q1
print("Alertas IQR (se conservan valores válidos):", (((_df_entrenamiento < _q1-1.5*_iqr) | (_df_entrenamiento > _q3+1.5*_iqr)) & (_iqr > 0)).sum().to_dict())
print("Se conservan diez entradas; diferencia_rating sería una combinación exacta de los dos ratings.")

# Verificar la equivalencia de la codificación binaria con OneHotEncoder.
_cat = ["rated", "enroque_blancas", "enroque_negras"]
_encoder = OneHotEncoder(categories=[["false","true"],["no","sí"],["no","sí"]], drop="if_binary", sparse_output=False)
_cat_train = pd.DataFrame([{c:clean[i][c] for c in _cat} for i in train])
_binarias = _encoder.fit_transform(_cat_train)
assert np.array_equal(_binarias, X[train,7:])
print("Codificación OneHotEncoder verificada:", _encoder.get_feature_names_out(_cat).tolist())


from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer
from imblearn import FunctionSampler
from imblearn.pipeline import Pipeline

def remuestrear_tablas(x, y_bloque, ratio):
    rng = np.random.default_rng(seed)
    draw_ids = np.flatnonzero(y_bloque == 2)
    target = round(ratio * max(Counter(y_bloque).values()))
    extra = max(0, target - len(draw_ids))
    if extra and not len(draw_ids):
        raise ValueError("El bloque de entrenamiento no contiene tablas.")
    idx = rng.permutation(np.r_[np.arange(len(y_bloque)), rng.choice(draw_ids, extra, replace=True)])
    return x[idx], y_bloque[idx]

def prepare(a, b, ratio):
    pipeline = Pipeline([
        ("escalado", ColumnTransformer([("numericas", make_pipeline(FunctionTransformer(np.ascontiguousarray), StandardScaler()), list(range(7)))], remainder="passthrough")),
        ("balanceo", FunctionSampler(func=remuestrear_tablas, kw_args={"ratio":ratio}, validate=False)),
    ])
    x, yt = pipeline.fit_resample(X[a], y[a])
    v = pipeline.named_steps["escalado"].transform(X[b])
    scaler = pipeline.named_steps["escalado"].named_transformers_["numericas"].named_steps["standardscaler"]
    return x, yt, v, y[b], scaler

for ratio in (.5, 1.0):
    _, yy, _, _, _ = prepare(train, train[:1], ratio)
    print(f"Tablas al {ratio:.0%} de la clase mayor: {np.bincount(yy)}")


models = [
 ('Logística',LogisticRegression(max_iter=400,random_state=seed),{'C':[.1,1,10]}),
 ('KNN',KNeighborsClassifier(),{'n_neighbors':[15,31,61]}),
 ('Árbol',DecisionTreeClassifier(random_state=seed),{'max_depth':[3,5,8],'min_samples_leaf':[40]}),
 ('Naive Bayes',GaussianNB(),{'var_smoothing':[1e-9,.001,.1]}),
 ('MLP',MLPClassifier(random_state=seed,max_iter=90,hidden_layer_sizes=(16,)),{'alpha':[.001,.01,.1]}),
 ('Votación',VotingClassifier([('log',LogisticRegression(max_iter=400)),('tree',DecisionTreeClassifier(max_depth=5,min_samples_leaf=40,random_state=seed)),('bayes',GaussianNB())],voting='soft'),{'weights':[(1,1,1),(2,1,1),(1,2,1)]}),
 ('Random Forest',RandomForestClassifier(n_estimators=80,random_state=seed,n_jobs=1),{'max_depth':[5,9,13],'min_samples_leaf':[15]}),
 ('Boosting',HistGradientBoostingClassifier(max_iter=90,random_state=seed,min_samples_leaf=35),{'max_leaf_nodes':[7,15,31]}),
]

for name, _, grid in models:
    print(name, grid)

def tune(base, grid, partitions):
    trials=[]
    for ratio, prepared in partitions.items():
        for params in ParameterGrid(grid):
            scores=[]
            for x, yt, v, yv, _ in prepared:
                fitted=clone(base).set_params(**params).fit(x,yt)
                scores.append(f1_score(yv,fitted.predict(v),average="macro",zero_division=0))
            trials.append((float(np.mean(scores)),ratio,params))
    return max(trials,key=lambda item:item[0])

def prepare_cv(ids, count):
    inner=StratifiedKFold(count,shuffle=True,random_state=seed)
    pairs=[(ids[a],ids[b]) for a,b in inner.split(X[ids],y[ids])]
    return {ratio:[prepare(a,b,ratio) for a,b in pairs] for ratio in (.5,1.0)}

inner_by_fold=[prepare_cv(a,3) for a,_ in folds]
final_grid=prepare_cv(train,3)
scores=[]
print("Modelo              F1 macro CV   Tablas (%)   Mejor ajuste")
for name,base,grid in models:
    cv=[]
    for (a,b),inner in zip(folds,inner_by_fold):
        _,ratio,params=tune(base,grid,inner)
        xa,ya,xb,yb,_=prepare(a,b,ratio)
        pred=clone(base).set_params(**params).fit(xa,ya).predict(xb)
        cv.append(f1_score(yb,pred,average="macro",zero_division=0))
    _,ratio,params=tune(base,grid,final_grid)
    scores.append(dict(name=name,folds=cv,avg=float(np.mean(cv)),ratio=ratio,params=params))
    print(f"{name:20} {np.mean(cv):.3f}          {ratio:>4.0%}         {params}")
scores.sort(key=lambda s:-s["avg"])

groups=[s["folds"] for s in scores]
anova=f_oneway(*groups)
tukey=tukey_hsd(*groups)
best=scores[0]
print(f"ANOVA: F = {anova.statistic:.3f} | p = {anova.pvalue:.5g}")
print(f"Tukey ({best['name']} vs {scores[1]['name']}): p ajustado = {tukey.pvalue[0,1]:.3f}")
print(f"Modelo elegido: {best['name']} | F1 macro CV = {best['avg']:.3f}")

lookup={name:base for name,base,_ in models}
print("Modelo              F1 macro   Exactitud")
for row in scores:
    tx,ty,vx,vy,scaler=prepare(train,test,row["ratio"])
    model=clone(lookup[row["name"]]).set_params(**row["params"]).fit(tx,ty)
    pred=model.predict(vx)
    row["test_f1"]=f1_score(vy,pred,average="macro",zero_division=0)
    row["accuracy"]=accuracy_score(vy,pred)
    print(f"{row['name']:20} {row['test_f1']:.3f}       {row['accuracy']:.3f}")
    if row["name"]==best["name"]:
        selected_model=model
        selected_scaler=scaler
        selected_pred=pred
cm=confusion_matrix(y[test],selected_pred,labels=[0,1,2])

print(classification_report(y[test],selected_pred,labels=[0,1,2],
      target_names=["Blancas","Negras","Tablas"], digits=3, zero_division=0))
print("Matriz de confusión (filas reales, columnas predichas)")
print(cm)

import joblib
import sklearn
bundle={"modelo":selected_model,"escalador":selected_scaler,"columnas":cols,
        "clases": ["Blancas","Negras","Tablas"],"corte_medias_jugadas":10,
        "sklearn":sklearn.__version__}
joblib.dump(bundle,"modelo_lichess.joblib")
loaded=joblib.load("modelo_lichess.joblib")
sample=X[test[:1]]
prepared=np.column_stack([loaded["escalador"].transform(sample[:,:7]),sample[:,7:]])
pred=int(loaded["modelo"].predict(prepared)[0])
assert pred == int(selected_pred[0])
print("Modelo y escalador guardados juntos.")
print("Comprobación tras recargar:",loaded["clases"][pred])

import joblib
loaded = joblib.load("modelo_lichess.joblib")
_nuevos = [
    {"nombre":"Ejemplo A", "white_rating":1842, "black_rating":1673, "tiempo_base_min":10, "incremento_seg":5, "rated":1},
    {"nombre":"Ejemplo B", "white_rating":1291, "black_rating":1937, "tiempo_base_min":15, "incremento_seg":10, "rated":0},
]
_jugadas = "e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Be7".split()
_pos = board_features(_jugadas)
_filas = []
for ejemplo in _nuevos:
    fila = [ejemplo[c] for c in cols[:4]] + _pos[:3] + [ejemplo["rated"], int(_pos[3] == "sí"), int(_pos[4] == "sí")]
    if np.any(np.all(X == np.asarray(fila), axis=1)):
        raise ValueError("El ejemplo ya aparece en los datos utilizados.")
    _filas.append(fila)
_entradas = np.asarray(_filas, dtype=float)
_transformadas = np.column_stack([loaded["escalador"].transform(_entradas[:,:7]), _entradas[:,7:]])
_predicciones = loaded["modelo"].predict(_transformadas)
_puntuaciones = loaded["modelo"].predict_proba(_transformadas)
for ejemplo, pred, puntajes in zip(_nuevos, _predicciones, _puntuaciones):
    print(ejemplo["nombre"], "->", loaded["clases"][int(pred)])
    print(dict(zip(loaded["clases"], np.round(puntajes,4))))
print("Son entradas hipotéticas no utilizadas. No se conoce el resultado real ni se mide exactitud con ellas.")


# Exportar los parámetros necesarios para la aplicación Streamlit.
import json
import numpy as np

loaded = joblib.load("modelo_lichess.joblib")
modelo_portable = {k:loaded[k] for k in ["columnas","clases","corte_medias_jugadas","sklearn"]}
modelo_portable.update(
    media=loaded["escalador"].mean_.tolist(),
    escala=loaded["escalador"].scale_.tolist(),
    pesos=[w.tolist() for w in loaded["modelo"].coefs_],
    sesgos=[b.tolist() for b in loaded["modelo"].intercepts_],
    activacion=loaded["modelo"].activation,
    activacion_salida=loaded["modelo"].out_activation_,
)
Path("modelo.json").write_text(json.dumps(modelo_portable,ensure_ascii=False,indent=2),encoding="utf-8")
resultados_exportados = {
    "scores": scores,
    "split": [len(train),len(test)],
    "train_counts":np.bincount(y[train]).tolist(),
    "test_counts":np.bincount(y[test]).tolist(),
    "anova_f":float(anova.statistic),"anova_p":float(anova.pvalue),
    "tukey_best":tukey.pvalue[0].tolist(),
    "tukey_significant":int(np.sum(np.triu(tukey.pvalue < .05,1))),
    "cm":cm.tolist(),
    "detail":{"draw":{"recall":float(cm[2,2]/cm[2].sum())}},
}
Path("resultados.json").write_text(json.dumps(resultados_exportados,ensure_ascii=False,indent=2),encoding="utf-8")
print("Archivos para Streamlit: modelo.json y resultados.json.")
print("Se usan junto a app.py, inferencia.py y requirements.txt del repositorio.")
