"""
GESTOS SEM TREINO - reconhece para onde a mão aponta e acende a seta

Como funciona, em 4 passos (a cada imagem da webcam):
  1. OpenCV pega a imagem da webcam.
  2. MediaPipe (IA pronta do Google) acha 21 pontos na mão.
  3. Uma REGRA olha o dedo indicador:
        - se o indicador está esticado e os outros dedos dobrados,
          a direção do indicador diz: cima, esquerda ou direita;
        - qualquer outra coisa (ou sem mão) = "nenhum".
  4. A tela mostra a câmera e as setas. A seta do gesto ACENDE.

Teclas: Q = sair
"""

# ------------------------------------------------------------------
# Bibliotecas ("caixas de ferramentas")
# ------------------------------------------------------------------
import math
import os
import sys
import time
from pathlib import Path

os.environ["GLOG_minloglevel"] = "2"          # esconde mensagens técnicas
# O MediaPipe carrega o TensorFlow sozinho se ele estiver instalado, e isso
# deixa o programa lento para abrir. Aqui não precisamos dele, então bloqueamos.
sys.modules["tensorflow"] = None

import cv2                     # OpenCV: webcam e desenhos
import mediapipe as mp         # MediaPipe: acha a mão
import numpy as np             # NumPy: contas com números
from mediapipe.tasks.python import BaseOptions, vision

# ------------------------------------------------------------------
# Configurações (pode mudar)
# ------------------------------------------------------------------
CAMERA = 0            # número da webcam. Se abrir a errada, troque para 1.
CONFIRMACOES = 5      # o gesto precisa aparecer em 5 imagens seguidas (evita piscar)

# Cores no formato do OpenCV: (Azul, Verde, Vermelho)
CORES = {"cima": (0, 200, 0), "esquerda": (255, 140, 0),
         "direita": (0, 140, 255), "nenhum": (180, 180, 180)}
APAGADO = (60, 60, 60)

PASTA = Path(__file__).resolve().parent
ARQUIVO_MAO = PASTA / "modelos" / "hand_landmarker.task"   # a IA pronta do Google

# Os 21 pontos da mão (números do MediaPipe):
#   0 = punho | polegar 1-4 | indicador 5-8 | médio 9-12 | anelar 13-16 | mindinho 17-20
PUNHO = 0
INDICADOR_BASE, INDICADOR_MEIO, INDICADOR_PONTA = 5, 6, 8
OUTROS_DEDOS = [(10, 12), (14, 16), (18, 20)]   # (meio do dedo, ponta) de médio, anelar, mindinho


# ------------------------------------------------------------------
# A REGRA: decide o gesto olhando os pontos
# ------------------------------------------------------------------
def distancia(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def decidir_gesto(pontos):
    """Recebe os 21 pontos (x, y) e devolve 'cima', 'esquerda', 'direita' ou 'nenhum'."""
    punho = pontos[PUNHO]

    # 1) O indicador está esticado? A ponta tem que estar mais longe do punho que o meio dele.
    indicador_esticado = (distancia(pontos[INDICADOR_PONTA], punho) >
                          distancia(pontos[INDICADOR_MEIO], punho) * 1.15)

    # 2) Os outros dedos estão dobrados? A ponta fica mais PERTO do punho que o meio do dedo.
    outros_dobrados = all(distancia(pontos[ponta], punho) < distancia(pontos[meio], punho)
                          for meio, ponta in OUTROS_DEDOS)

    if not (indicador_esticado and outros_dobrados):
        return "nenhum"

    # 3) Para onde o indicador aponta? Seta da base até a ponta do dedo.
    dx = pontos[INDICADOR_PONTA][0] - pontos[INDICADOR_BASE][0]   # + = direita, - = esquerda
    dy = pontos[INDICADOR_PONTA][1] - pontos[INDICADOR_BASE][1]   # + = baixo,  - = cima
    angulo = math.degrees(math.atan2(-dy, dx))   # 0 = direita, 90 = cima, 180 = esquerda

    if 50 <= angulo <= 130:
        return "cima"
    if angulo >= 140 or angulo <= -140:
        return "esquerda"
    if -40 <= angulo <= 40:
        return "direita"
    return "nenhum"          # apontando para baixo ou na diagonal


# ------------------------------------------------------------------
# Detector de mão (MediaPipe)
# ------------------------------------------------------------------
def criar_detector():
    opcoes = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_buffer=ARQUIVO_MAO.read_bytes()),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
    )
    return vision.HandLandmarker.create_from_options(opcoes)


def achar_mao(detector, imagem, tempo_ms):
    """Devolve os 21 pontos (x, y) em pixels, ou None se não tiver mão."""
    rgb = cv2.cvtColor(imagem, cv2.COLOR_BGR2RGB)
    foto = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    resultado = detector.detect_for_video(foto, tempo_ms)
    if not resultado.hand_landmarks:
        return None
    altura, largura = imagem.shape[:2]
    return [(p.x * largura, p.y * altura) for p in resultado.hand_landmarks[0]]


# ------------------------------------------------------------------
# Desenhos
# ------------------------------------------------------------------
LIGACOES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
            (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
            (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def escrever(imagem, texto, posicao, cor=(255, 255, 255), tamanho=0.8):
    cv2.putText(imagem, texto, posicao, cv2.FONT_HERSHEY_SIMPLEX, tamanho, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(imagem, texto, posicao, cv2.FONT_HERSHEY_SIMPLEX, tamanho, cor, 2, cv2.LINE_AA)


def desenhar_mao(imagem, pontos, cor):
    xy = [(int(x), int(y)) for x, y in pontos]
    for a, b in LIGACOES:
        cv2.line(imagem, xy[a], xy[b], cor, 2, cv2.LINE_AA)
    for ponto in xy:
        cv2.circle(imagem, ponto, 4, (255, 255, 255), -1, cv2.LINE_AA)


def desenhar_setas(gesto):
    """Cria o painel preto com as 3 setas e o quadrado. O gesto atual acende."""
    painel = np.zeros((480, 480, 3), dtype=np.uint8)
    cx, cy = 240, 250

    def cor(nome):
        return CORES[nome] if gesto == nome else APAGADO

    seta_cima = [(cx, cy - 210), (cx + 70, cy - 130), (cx + 30, cy - 130),
                 (cx + 30, cy - 70), (cx - 30, cy - 70), (cx - 30, cy - 130),
                 (cx - 70, cy - 130)]
    seta_esquerda = [(cx - 210, cy), (cx - 130, cy - 70), (cx - 130, cy - 30),
                     (cx - 70, cy - 30), (cx - 70, cy + 30), (cx - 130, cy + 30),
                     (cx - 130, cy + 70)]
    seta_direita = [(2 * cx - x, y) for x, y in seta_esquerda]   # espelho da esquerda

    cv2.fillPoly(painel, [np.array(seta_cima)], cor("cima"))
    cv2.fillPoly(painel, [np.array(seta_esquerda)], cor("esquerda"))
    cv2.fillPoly(painel, [np.array(seta_direita)], cor("direita"))
    cv2.rectangle(painel, (cx - 45, cy - 45), (cx + 45, cy + 45), cor("nenhum"), -1)

    escrever(painel, f"GESTO: {gesto.upper()}", (20, 440), CORES[gesto], 1.0)
    return painel


# ------------------------------------------------------------------
# Programa principal
# ------------------------------------------------------------------
def main():
    camera = cv2.VideoCapture(CAMERA, cv2.CAP_DSHOW)
    if not camera.isOpened():
        raise SystemExit(f"Nao consegui abrir a webcam {CAMERA}. Troque CAMERA no codigo.")
    detector = criar_detector()
    inicio = time.monotonic()
    ultimo_ms = -1
    ultimo, repeticoes, mostrado = "nenhum", 0, "nenhum"

    while True:
        ok, imagem = camera.read()
        if not ok:
            break
        imagem = cv2.flip(cv2.resize(imagem, (640, 480)), 1)   # espelho: sua esquerda = esquerda da tela

        tempo_ms = max(int((time.monotonic() - inicio) * 1000), ultimo_ms + 1)
        ultimo_ms = tempo_ms
        pontos = achar_mao(detector, imagem, tempo_ms)

        gesto = decidir_gesto(pontos) if pontos else "nenhum"
        if pontos:
            desenhar_mao(imagem, pontos, CORES[gesto])

        # Só troca o que aparece na tela depois de CONFIRMACOES imagens iguais
        if gesto == ultimo:
            repeticoes += 1
        else:
            ultimo, repeticoes = gesto, 1
        if repeticoes >= CONFIRMACOES:
            mostrado = gesto

        tela = np.hstack([imagem, desenhar_setas(mostrado)])   # câmera | setas
        cv2.imshow("Gestos sem treino  (Q = sair)", tela)
        if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
            break

    camera.release()
    detector.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
