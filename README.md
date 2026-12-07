# Detector de EPI

Nosso TCC: um programa que olha a câmera e avisa quando alguém está sem **capacete** ou sem **colete**. Quem está sem EPI fica com a caixa vermelha, e o programa toca um bipe e salva uma foto em `ocorrencias/`.

Usamos um YOLO26s treinado num dataset brasileiro de EPI e re-treinado com fotos que nós mesmos tiramos (boné, colete verde-limão e capacete branco).

## Como usar

Instale uma vez (Python 3.10 a 3.12):

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Depois é só rodar:

```bash
python detectar_epi.py
```

Na janela: `q` sai, `p` pausa e `s` salva um print.

Algumas opções úteis:

```bash
python detectar_epi.py --fonte 1           # outra webcam
python detectar_epi.py --fonte video.mp4   # um vídeo (ou foto) no lugar da webcam
python detectar_epi.py --som-teste         # alerta baixinho, para a apresentação
python detectar_epi.py --sem-som           # sem bipe
python detectar_epi.py --gpu               # placa NVIDIA (instale o requirements-gpu.txt)
```

## O que tem aqui

| | |
|---|---|
| `detectar_epi.py` | o detector |
| `coleta.py` | grava e revisa fotos novas para o treino |
| `treinar.py` | re-treina o modelo (na GPU) |
| `modelos/` | o modelo de EPI e os detectores de pessoa |
| `dados/` | fotos de treino e o material do TCC ([detalhes](dados/README.md)) |

## Licença

Código e modelos da Ultralytics sob AGPL-3.0. Dataset base [epi-d4clr](https://universe.roboflow.com/anderson-vlsev/epi-d4clr) sob CC BY 4.0.
