# Reconhecimento de gestos da mão com IA

Programa em Python que olha a mão pela webcam e acende uma seta na tela para onde o dedo indicador aponta: **cima**, **esquerda**, **direita** ou **nenhum** (quadrado do meio).

- **IA:** o [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) (redes neurais já treinadas pelo Google) encontra 21 pontos na mão em cada imagem.
- **Regra:** o código verifica se o indicador está esticado e os outros dedos dobrados, e usa o ângulo do indicador para decidir o gesto.
- **Interface:** OpenCV mostra a câmera e o painel com as setas lado a lado.

## Como rodar (5 passos)

1. Instale o **Python 3.11** em [python.org](https://www.python.org/downloads/). No instalador do Windows, marque **Add Python to PATH**.
2. Baixe este repositório: botão **Code › Download ZIP** (e descompacte) ou `git clone <link-deste-repositório>`.
3. Abra um terminal na pasta do projeto e instale as bibliotecas:
   ```
   python -m pip install -r requirements.txt
   ```
4. Rode o programa (no Windows, também dá para dar dois cliques em `Abrir gestos.bat`):
   ```
   python gestos.py
   ```
5. Mostre a mão para a webcam e aponte com o indicador (outros dedos fechados). A seta correspondente acende. Tecla **Q** fecha.

Se a câmera não abrir ou abrir a câmera errada, troque `CAMERA = 0` por `1` no início do `gestos.py`.

## Estrutura

| Arquivo | O que é |
| --- | --- |
| `gestos.py` | Todo o programa: webcam, detector de mão, regra do gesto e tela das setas |
| `modelos/hand_landmarker.task` | Modelo treinado do MediaPipe (Google), usado pelo detector |
| `requirements.txt` | Bibliotecas necessárias (MediaPipe, OpenCV, NumPy) |
| `Abrir gestos.bat` | Atalho para rodar no Windows com dois cliques |

## Como funciona

1. **OpenCV** lê a imagem da webcam e espelha (sua esquerda = esquerda da tela).
2. **MediaPipe** devolve 21 pontos da mão (0 = punho, 5 a 8 = indicador, ...).
3. **Regra** (`decidir_gesto`): indicador esticado + outros dobrados → ângulo da base (5) até a ponta (8) do indicador:
   50° a 130° = cima, 140° a 180° (ou -180° a -140°) = esquerda, -40° a 40° = direita, o resto = nenhum.
4. **Filtro:** o gesto só acende depois de aparecer em 5 imagens seguidas, para não piscar.

Testado no Windows com Python 3.11.9, mediapipe 1.3.0 e opencv-python 5.1.
