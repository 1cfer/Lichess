"""Entradas al final de cinco jugadas por lado e inferencia sin entrenamiento."""
import json
import re
from pathlib import Path
import numpy as np
import chess

FEATURES = ["white_rating", "black_rating", "tiempo_base_min", "incremento_seg",
            "ventaja_en_piezas", "centro_blancas", "centro_negras", "rated",
            "enroque_blancas", "enroque_negras"]
DEFAULT_MOVES = "e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Be7"

def cargar_modelo(path=None):
    path = Path(path) if path else Path(__file__).with_name("modelo.json")
    model = json.loads(path.read_text(encoding="utf-8"))
    if model["columnas"] != FEATURES or model["activacion"] != "relu":
        raise ValueError("El modelo no corresponde a las entradas de esta aplicación.")
    return model

def preparar_entrada(rating_blancas, rating_negras, minutos, incremento, rated, jugadas):
    values = [float(rating_blancas), float(rating_negras), float(minutos), float(incremento)]
    if not np.isfinite(values).all():
        raise ValueError("Las entradas numéricas deben ser finitas.")
    if not (1 <= values[0] <= 4000 and 1 <= values[1] <= 4000):
        raise ValueError("Los ratings deben estar entre 1 y 4000.")
    if min(values[2:]) < 0 or max(values[2:]) > 180 or sum(values[2:]) == 0:
        raise ValueError("Use un reloj entre 0 y 180 por componente y tiempo disponible positivo.")
    tokens = re.sub(r"\b\d+\.(?:\.\.)?", " ", jugadas).split()
    if len(tokens) != 10:
        raise ValueError("Escriba exactamente 10 medias jugadas SAN: cinco de blancas y cinco de negras.")
    board = chess.Board()
    castled = set()
    for i, san in enumerate(tokens, 1):
        try:
            move = board.parse_san(san)
        except ValueError as exc:
            raise ValueError(f"La media jugada {i} ({san}) no es legal en esta posición.") from exc
        if board.is_castling(move):
            castled.add(board.turn)
        board.push(move)
    if board.is_game_over():
        raise ValueError("La partida ya terminó; el ejercicio requiere una posición aún en juego.")
    weights = {chess.PAWN:1, chess.KNIGHT:3, chess.BISHOP:3, chess.ROOK:5, chess.QUEEN:9}
    material = {c:sum(v*len(board.pieces(p,c)) for p,v in weights.items()) for c in (True,False)}
    center = [board.piece_at(sq) for sq in (chess.D4,chess.E4,chess.D5,chess.E5)]
    row = values + [material[True]-material[False],
                    sum(p is not None and p.color for p in center),
                    sum(p is not None and not p.color for p in center),
                    int(bool(rated)),int(True in castled),int(False in castled)]
    return np.asarray([row],dtype=float), board

def predecir(model, matrix):
    x = np.asarray(matrix,dtype=float).copy()
    if x.ndim != 2 or x.shape[1] != len(FEATURES) or not np.isfinite(x).all():
        raise ValueError("La matriz debe contener diez columnas numéricas finitas.")
    x[:,:7] = (x[:,:7]-np.asarray(model["media"])) / np.asarray(model["escala"])
    for i,(w,b) in enumerate(zip(model["pesos"],model["sesgos"])):
        x = x @ np.asarray(w) + np.asarray(b)
        if i < len(model["pesos"])-1:
            x = np.maximum(x,0)
    x -= x.max(axis=1,keepdims=True)
    exp = np.exp(x)
    scores = exp / exp.sum(axis=1,keepdims=True)
    classes = np.asarray(model["clases"])
    return classes[scores.argmax(axis=1)], scores
