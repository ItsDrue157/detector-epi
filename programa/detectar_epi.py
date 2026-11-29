"""
Detector de EPI (capacete e colete) em tempo real com YOLO.

Exemplos de uso:
    python detectar_epi.py                          # webcam padrão (0), na CPU
    python detectar_epi.py --gpu                    # placa NVIDIA RTX série 40 ou 50
    python detectar_epi.py --fonte 1                # segunda webcam
    python detectar_epi.py --fonte video.mp4        # arquivo de vídeo
    python detectar_epi.py --fonte foto.jpg         # imagem
    python detectar_epi.py --fonte rtsp://usuario:senha@ip:554/stream   # câmera IP
    python detectar_epi.py --exigir capacete        # cobra só capacete
    python detectar_epi.py --salvar saida.mp4       # grava o vídeo anotado
    python detectar_epi.py --sem-som                # sem bipe nos alertas

Ajustes finos (confiança, intervalo de alertas, resolução da câmera...) ficam
nas constantes da seção "Configuração", logo abaixo dos imports.

Teclas na janela:
    q ou ESC  -> sair
    p         -> pausar / continuar
    s         -> salvar um print da tela em programa/ocorrencias/
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

# --------------------------------------------------------------------------- #
# Caminhos (absolutos: os scripts funcionam de qualquer pasta)
# --------------------------------------------------------------------------- #
PROGRAMA = Path(__file__).resolve().parent
DADOS = PROGRAMA.parent / "dados"
MODELO_EPI = PROGRAMA / "modelos" / "yolo26s_epi.pt"
MODELO_EPI_BACKUP = PROGRAMA / "modelos" / "yolo26s_epi_backup.pt"
YOLO26N = PROGRAMA / "modelos" / "yolo26n.pt"
YOLO26S = PROGRAMA / "modelos" / "yolo26s.pt"
PASTA_OCORRENCIAS = PROGRAMA / "ocorrencias"
DATASETS = DADOS / "datasets"
TREINOS = DADOS / "treinos"
COLETA = DADOS / "coleta"
YAML_TREINO = DATASETS / "dados_treino.yaml"

# --------------------------------------------------------------------------- #
# Configuração
# --------------------------------------------------------------------------- #
CONF = 0.40                 # confiança mínima geral (0-1)
CONF_CAPACETE = None        # confiança mínima só do capacete (ex.: 0.7 se boné virar capacete)
CONF_COLETE = None          # confiança mínima só do colete (ex.: 0.6 se camisa colorida virar colete)
IOU = 0.50                  # IoU do NMS
LARGURA, ALTURA = 1280, 720  # resolução pedida à webcam
INTERVALO_ALERTA = 5.0      # segundos mínimos entre dois alertas salvos
FRAMES_CONFIRMACAO = 8      # nº de frames seguidos com infração antes de alertar

# Perfis de hardware. cpu: imagem 480 (mAP50 igual ao 640), pessoa (nano) a cada 3 frames.
# gpu (RTX série 40 ou 50): imagem 640, pessoa ("s") em todo frame.
PERFIS = {
    "cpu": {"dispositivo": "cpu", "nome": "CPU", "imgsz": 480, "modelo_pessoa": YOLO26N, "pessoa_a_cada": 3},
    "gpu": {"dispositivo": "0", "imgsz": 640, "modelo_pessoa": YOLO26S, "pessoa_a_cada": 1},
}

# --------------------------------------------------------------------------- #
# Cores (BGR)
# --------------------------------------------------------------------------- #
VERDE = (60, 200, 60)
VERMELHO = (40, 40, 230)
AMARELO = (0, 200, 255)
AZUL = (230, 160, 40)
CINZA = (160, 160, 160)
BRANCO = (255, 255, 255)
PRETO = (0, 0, 0)

EXT_IMAGEM = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


# --------------------------------------------------------------------------- #
# Mapeamento das classes do modelo para categorias
# --------------------------------------------------------------------------- #
# As classes são reconhecidas pelo nome ("helmet", "NO-Hardhat", "Safety Vest"...),
# não pelo ID, então o script funciona com outros modelos de EPI.
PALAVRAS_CAPACETE = ("helmet", "hardhat", "hard_hat", "capacete")
PALAVRAS_COLETE = ("vest", "jacket", "colete")
PALAVRAS_PESSOA = ("person", "worker", "pessoa", "trabalhador")

# Prefixos de "sem EPI" (NO-Hardhat, sem_capacete...) e nomes em que o prefixo vem
# colado, sem separador, que o regex não pegaria.
PREFIXOS_NEGATIVOS = ("no", "sem", "without", "not", "missing")
NOMES_NEGATIVOS_COLADOS = ("nohelmet", "nohardhat", "novest")
_REGEX_NEGATIVO = re.compile("^(" + "|".join(PREFIXOS_NEGATIVOS) + ")_")


def _eh_negativo(nome_normalizado: str) -> bool:
    """True se o nome (já em minúsculas, separado por "_") indica ausência do EPI."""
    return (
        bool(_REGEX_NEGATIVO.match(nome_normalizado))
        or nome_normalizado.endswith("_off")
        or nome_normalizado in NOMES_NEGATIVOS_COLADOS
    )


def categoria_da_classe(nome: str) -> str | None:
    """Converte o nome de uma classe em: capacete, sem_capacete, colete,
    sem_colete, pessoa ou None (classe ignorada)."""
    n = re.sub(r"[^a-z]+", "_", nome.lower()).strip("_")

    # "person" primeiro: tem de vencer qualquer palavra de EPI no mesmo nome.
    if any(p in n for p in PALAVRAS_PESSOA):
        return "pessoa"
    if any(p in n for p in PALAVRAS_CAPACETE):
        return "sem_capacete" if _eh_negativo(n) else "capacete"
    if any(p in n for p in PALAVRAS_COLETE):
        return "sem_colete" if _eh_negativo(n) else "colete"
    return None


def ids_da_categoria(names: dict, cat: str) -> list[int]:
    """IDs das classes do modelo que caem na categoria (ex.: "capacete")."""
    return [i for i, n in names.items() if categoria_da_classe(n) == cat]


# --------------------------------------------------------------------------- #
# Estruturas
# --------------------------------------------------------------------------- #
@dataclass
class Deteccao:
    caixa: np.ndarray  # x1, y1, x2, y2
    conf: float
    categoria: str
    nome: str

    @property
    def centro(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.caixa
        return (x1 + x2) / 2, (y1 + y2) / 2


@dataclass
class StatusPessoa:
    caixa: np.ndarray
    capacete: bool = False
    colete: bool = False

    def faltando(self, exigir: set[str]) -> list[str]:
        falta = []
        if "capacete" in exigir and not self.capacete:
            falta.append("capacete")
        if "colete" in exigir and not self.colete:
            falta.append("colete")
        return falta


# --------------------------------------------------------------------------- #
# Lógica de associação EPI -> pessoa
# --------------------------------------------------------------------------- #
# Regiões em frações da altura da pessoa, a partir do topo da caixa. A cabeça passa
# um pouco do topo porque o capacete costuma sobressair da caixa da pessoa.
MARGEM_LATERAL = 0.15            # fração da largura, para os dois lados
FAIXA_CABECA = (-0.15, 0.40)
FAIXA_TRONCO = (0.10, 0.85)


def _dentro(ponto, regiao) -> bool:
    x, y = ponto
    x1, y1, x2, y2 = regiao
    return x1 <= x <= x2 and y1 <= y <= y2


def _regioes_da_pessoa(caixa) -> tuple[tuple, tuple]:
    """Devolve (cabeça, tronco) como caixas x1, y1, x2, y2 em volta da pessoa."""
    x1, y1, x2, y2 = caixa
    w, h = x2 - x1, y2 - y1
    mx = MARGEM_LATERAL * w
    cabeca = (x1 - mx, y1 + FAIXA_CABECA[0] * h, x2 + mx, y1 + FAIXA_CABECA[1] * h)
    tronco = (x1 - mx, y1 + FAIXA_TRONCO[0] * h, x2 + mx, y1 + FAIXA_TRONCO[1] * h)
    return cabeca, tronco


def _usa_epi(conf_com: float, conf_sem: float) -> bool:
    """Se o modelo achou "com" e "sem" para a mesma pessoa, vence o mais confiante."""
    return conf_com > 0 and conf_com >= conf_sem


def avaliar_pessoas(deteccoes: list[Deteccao]) -> tuple[list[StatusPessoa], list[Deteccao]]:
    """Para cada pessoa detectada, verifica se há capacete na região da cabeça
    e colete na região do tronco. Retorna os status e as detecções de
    "sem EPI" que não ficaram dentro de nenhuma pessoa (órfãs)."""
    pessoas = [d for d in deteccoes if d.categoria == "pessoa"]
    epis = [d for d in deteccoes if d.categoria != "pessoa"]

    status = []
    usados: set[int] = set()  # uma detecção pode cair em mais de uma pessoa
    for p in pessoas:
        cabeca, tronco = _regioes_da_pessoa(p.caixa)
        melhor = dict.fromkeys(("capacete", "sem_capacete", "colete", "sem_colete"), 0.0)
        for i, e in enumerate(epis):
            regiao = cabeca if e.categoria in ("capacete", "sem_capacete") else tronco
            if _dentro(e.centro, regiao):
                melhor[e.categoria] = max(melhor[e.categoria], e.conf)
                usados.add(i)

        status.append(StatusPessoa(
            caixa=p.caixa,
            capacete=_usa_epi(melhor["capacete"], melhor["sem_capacete"]),
            colete=_usa_epi(melhor["colete"], melhor["sem_colete"]),
        ))

    orfas = [
        e for i, e in enumerate(epis)
        if i not in usados and e.categoria in ("sem_capacete", "sem_colete")
    ]
    return status, orfas


# --------------------------------------------------------------------------- #
# Desenho
# --------------------------------------------------------------------------- #
def texto_com_fundo(img, texto, org, cor_fundo, escala=0.55, cor_texto=BRANCO, esp=1):
    fonte = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), base = cv2.getTextSize(texto, fonte, escala, esp)
    x, y = int(org[0]), int(org[1])
    y = max(y, th + base + 2)
    cv2.rectangle(img, (x, y - th - base - 4), (x + tw + 6, y + 2), cor_fundo, -1)
    cv2.putText(img, texto, (x + 3, y - base), fonte, escala, cor_texto, esp, cv2.LINE_AA)
    return th + base + 6


COR_DO_ITEM = {"capacete": AZUL, "colete": AMARELO}  # o resto usa CINZA
ROTULO_FALTA = {"sem_capacete": "SEM CAPACETE", "sem_colete": "SEM COLETE"}

# Medidas dos rótulos da pessoa, em pixels (mexer aqui muda os pixels desenhados)
ALTURA_ROTULO = 22         # espaço reservado por linha de rótulo
TOPO_MINIMO_ROTULO = 36    # abaixo disso os rótulos não cabem acima da caixa
FOLGA_ROTULO = 2           # distância entre os rótulos e a caixa
DESLOCAMENTO_TEXTO = 18    # baseline do texto dentro de cada linha

ALTURA_FAIXA_PAINEL = 34   # faixa escurecida no topo, onde fica o texto do painel


def _rotulos_da_pessoa(falta: list[str], exigir: set[str]) -> list[tuple[str, tuple]]:
    """Texto e cor de cada linha de rótulo, na ordem capacete, colete."""
    linhas = []
    for epi in ("capacete", "colete"):
        if epi not in exigir:
            continue
        if epi in falta:
            linhas.append((f"SEM {epi.upper()}", VERMELHO))
        else:
            linhas.append((f"{epi.upper()} OK", VERDE))
    return linhas


def _desenhar_item(frame, d: Deteccao):
    cor = COR_DO_ITEM.get(d.categoria, CINZA)
    x1, y1, x2, y2 = d.caixa.astype(int)
    cv2.rectangle(frame, (x1, y1), (x2, y2), cor, 1)
    texto_com_fundo(frame, f"{d.nome} {d.conf:.2f}", (x1, y1), cor, escala=0.4)


def _desenhar_pessoa(frame, s: StatusPessoa, exigir):
    falta = s.faltando(exigir)
    x1, y1, x2, y2 = s.caixa.astype(int)
    cv2.rectangle(frame, (x1, y1), (x2, y2), VERMELHO if falta else VERDE, 2)
    linhas = _rotulos_da_pessoa(falta, exigir)
    # rótulos acima da caixa (para não cobrir o rosto/capacete); dentro se não couber
    topo = y1 - ALTURA_ROTULO * len(linhas) - FOLGA_ROTULO
    y = topo if topo > TOPO_MINIMO_ROTULO else y1
    for texto, cor in linhas:
        y += texto_com_fundo(frame, texto, (x1, y + DESLOCAMENTO_TEXTO), cor, escala=0.5)


def _desenhar_orfa(frame, d: Deteccao):
    x1, y1, x2, y2 = d.caixa.astype(int)
    cv2.rectangle(frame, (x1, y1), (x2, y2), VERMELHO, 2)
    rotulo = ROTULO_FALTA[d.categoria]
    texto_com_fundo(frame, f"{rotulo} {d.conf:.2f}", (x1, y1), VERMELHO, escala=0.5)


def desenhar(frame, status, orfas, outras, exigir):
    # ordem importa: o que vem depois cobre o que veio antes
    for d in outras:
        _desenhar_item(frame, d)
    for s in status:
        _desenhar_pessoa(frame, s, exigir)
    for d in orfas:
        _desenhar_orfa(frame, d)


def desenhar_painel(frame, fps, n_pessoas, n_infratores, exigir, alerta_ativo, pausado):
    h, w = frame.shape[:2]
    faixa = frame[:ALTURA_FAIXA_PAINEL]  # escurece só a faixa do topo, sem copiar o frame inteiro
    cv2.addWeighted(faixa, 0.45, np.zeros_like(faixa), 0.55, 0, faixa)
    info = (f"FPS: {fps:4.1f}   Pessoas: {n_pessoas}   Sem EPI: {n_infratores}   "
            f"Exigindo: {' + '.join(sorted(exigir))}")
    cv2.putText(frame, info, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, BRANCO, 1, cv2.LINE_AA)
    if pausado:
        texto_com_fundo(frame, "PAUSADO", (w - 110, 26), AMARELO, escala=0.6, cor_texto=PRETO)
    if alerta_ativo:
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), VERMELHO, 6)
        texto_com_fundo(frame, "ALERTA: EPI AUSENTE", (10, h - 15), VERMELHO, escala=0.8, esp=2)


# --------------------------------------------------------------------------- #
# Alertas e registro
# --------------------------------------------------------------------------- #
def bipe():
    def _tocar():
        try:
            if os.name == "nt":
                import winsound
                winsound.Beep(1200, 350)
            else:
                sys.stdout.write("\a")
                sys.stdout.flush()
        except Exception:
            pass
    threading.Thread(target=_tocar, daemon=True).start()


CABECALHO_CSV = ["data_hora", "pessoas", "sem_capacete", "sem_colete", "imagem"]


class RegistroOcorrencias:
    """Salva o print de cada ocorrência e anota uma linha em registro.csv.

    Alertas automáticos respeitam o intervalo mínimo; o print manual (forcar) não.
    """

    def __init__(self, pasta: Path, intervalo_s: float, som: bool):
        self.pasta = pasta
        self.intervalo = intervalo_s
        self.som = som
        self.ultimo = 0.0
        self.pasta.mkdir(parents=True, exist_ok=True)
        self.csv = self.pasta / "registro.csv"
        if not self.csv.exists():
            self._anotar_csv(CABECALHO_CSV, modo="w")

    def _anotar_csv(self, linha: list, modo: str = "a"):
        with open(self.csv, modo, newline="", encoding="utf-8") as f:
            csv.writer(f, delimiter=";").writerow(linha)

    def registrar(self, frame, n_pessoas, sem_cap, sem_col, forcar=False) -> bool:
        agora = time.time()
        if not forcar and agora - self.ultimo < self.intervalo:
            return False
        self.ultimo = agora
        carimbo = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")[:-3]
        arq = self.pasta / f"ocorrencia_{carimbo}.jpg"
        cv2.imwrite(str(arq), frame)
        self._anotar_csv([datetime.now().isoformat(timespec="seconds"), n_pessoas, sem_cap, sem_col, arq.name])
        if self.som and not forcar:
            bipe()
        print(f"[ALERTA] {carimbo}  sem capacete: {sem_cap}  sem colete: {sem_col}  -> {arq}")
        return True


# --------------------------------------------------------------------------- #
# Detector
# --------------------------------------------------------------------------- #
def _caixas(resultado) -> list[tuple[np.ndarray, np.float32, int]]:
    """(caixa, confiança, classe) de cada detecção do resultado do YOLO.

    A confiança fica como np.float32 cru: o limiar por categoria é comparado nesse tipo."""
    if resultado.boxes is None:
        return []
    caixas = resultado.boxes.xyxy.cpu().numpy()
    confs = resultado.boxes.conf.cpu().numpy()
    classes = resultado.boxes.cls.cpu().numpy().astype(int)
    return [(c, cf, int(cl)) for c, cf, cl in zip(caixas, confs, classes)]


class DetectorEPI:
    def __init__(self, caminho_modelo, perfil: dict, conf_categoria: dict | None = None,
                 conf: float = CONF, iou: float = IOU):
        from ultralytics import YOLO  # import aqui para o --help funcionar sem ultralytics

        # guarda a classe do import tardio (o --help roda sem ultralytics); o modelo auxiliar é carregado depois
        self._YOLO = YOLO
        self.modelo = YOLO(str(caminho_modelo))
        self.conf, self.iou = conf, iou
        self.imgsz, self.dispositivo = perfil["imgsz"], perfil["dispositivo"]
        # confiança mínima própria por categoria (ex.: capacete mais rígido para não aceitar boné)
        self.conf_categoria = {k: v for k, v in (conf_categoria or {}).items() if v is not None}
        self.nomes = self.modelo.names
        self.mapa = {i: categoria_da_classe(n) for i, n in self.nomes.items()}
        self.tem_pessoa = "pessoa" in self.mapa.values()
        # Só as classes reconhecidas (capacete, colete, pessoa e "sem EPI") entram na inferência.
        # As demais (ex.: Balaclava, C_eletrica, Operacional) nem são detectadas nem desenhadas.
        usadas = [i for i, c in self.mapa.items() if c]
        self.classes_usadas = usadas if len(usadas) < len(self.mapa) else None

        # o detector de pessoa roda a cada N frames; nos outros reaproveita as últimas caixas
        self.pessoa_a_cada = max(1, perfil["pessoa_a_cada"])
        self._n_frame, self._pessoas = 0, []
        self.modelo_pessoa, self.classes_pessoa = None, []

        self._listar_classes()
        self._carregar_modelo_pessoa(perfil["modelo_pessoa"])
        self._avisar_classes()

    def _listar_classes(self):
        print("\nClasses usadas:")
        for i, n in self.nomes.items():
            if self.mapa[i]:
                print(f"  {i:>2}: {n:<18} -> {self.mapa[i]}")

    def _carregar_modelo_pessoa(self, caminho):
        """Se o modelo de EPI não detecta pessoas, usa um segundo modelo (ex.: COCO) só para isso."""
        if self.tem_pessoa or not caminho or not Path(caminho).exists():
            return
        modelo = self._YOLO(str(caminho))
        self.classes_pessoa = ids_da_categoria(modelo.names, "pessoa")
        if self.classes_pessoa:
            self.modelo_pessoa = modelo
            self.tem_pessoa = True
            print(f"\nPessoas detectadas pelo modelo auxiliar '{_rel(caminho)}'.")

    def _avisar_classes(self):
        if not self.tem_pessoa:
            print("\n[AVISO] Nenhum modelo detecta 'pessoa'. Serão contadas apenas as"
                  " detecções explícitas de 'sem capacete'/'sem colete'.")
            if not any(c in ("sem_capacete", "sem_colete") for c in self.mapa.values()):
                print("[AVISO] Este modelo também não tem classes 'sem capacete'/'sem colete':"
                      " nenhuma infração será detectada. Confira modelos/yolo26n.pt e yolo26s.pt.")
        print()

    def _prever(self, modelo, frame, classes):
        return modelo.predict(frame, conf=self.conf, iou=self.iou, imgsz=self.imgsz,
                              device=self.dispositivo, classes=classes, verbose=False)[0]

    def _detectar_epis(self, frame) -> tuple[list[Deteccao], list[Deteccao]]:
        """Devolve (úteis, outras): úteis são as classes reconhecidas; outras, o resto."""
        uteis, outras = [], []
        for caixa, conf, classe in _caixas(self._prever(self.modelo, frame, self.classes_usadas)):
            cat = self.mapa.get(classe)
            if conf < self.conf_categoria.get(cat, 0.0):
                continue
            d = Deteccao(caixa=caixa, conf=float(conf), categoria=cat or "outra", nome=str(self.nomes[classe]))
            (uteis if cat else outras).append(d)
        return uteis, outras

    def _detectar_pessoas(self, frame) -> list[Deteccao]:
        if self._n_frame % self.pessoa_a_cada == 0:
            resultado = self._prever(self.modelo_pessoa, frame, self.classes_pessoa)
            self._pessoas = [Deteccao(caixa=caixa, conf=float(conf), categoria="pessoa", nome="person")
                             for caixa, conf, _ in _caixas(resultado)]
        self._n_frame += 1
        return self._pessoas

    def detectar(self, frame) -> tuple[list[Deteccao], list[Deteccao]]:
        uteis, outras = self._detectar_epis(frame)
        if self.modelo_pessoa is not None:
            uteis += self._detectar_pessoas(frame)
        return uteis, outras


class Contagem(NamedTuple):
    pessoas: int
    infratores: int
    sem_capacete: int
    sem_colete: int


def processar_frame(detector, frame, exigir) -> Contagem:
    uteis, outras = detector.detectar(frame)
    status, orfas = avaliar_pessoas(uteis)
    itens_positivos = [d for d in uteis if d.categoria in ("capacete", "colete")]
    desenhar(frame, status, orfas, itens_positivos + outras, exigir)

    faltas = [s.faltando(exigir) for s in status]
    # órfãs só contam se o EPI é exigido ("sem_capacete" -> "capacete")
    orfas = [o.categoria for o in orfas if o.categoria.removeprefix("sem_") in exigir]
    sem_cap = sum("capacete" in f for f in faltas) + orfas.count("sem_capacete")
    sem_col = sum("colete" in f for f in faltas) + orfas.count("sem_colete")
    n_infr = sum(bool(f) for f in faltas) + len(orfas)
    return Contagem(len(status), n_infr, sem_cap, sem_col)


# --------------------------------------------------------------------------- #
# Fontes de vídeo
# --------------------------------------------------------------------------- #
def abrir_captura(fonte: str, largura: int = LARGURA, altura: int = ALTURA):
    """Abre webcam (fonte numérica, DirectShow no Windows) ou arquivo/URL; só a webcam recebe a resolução."""
    if fonte.isdigit():
        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        cap = cv2.VideoCapture(int(fonte), backend)
        if not cap.isOpened() and backend != cv2.CAP_ANY:
            cap = cv2.VideoCapture(int(fonte))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, largura)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, altura)
    else:
        cap = cv2.VideoCapture(fonte)
    return cap


class CapturaAoVivo:
    """Lê a câmera numa thread e guarda só o frame mais recente.

    Sem isso, quando o processamento é mais lento que a câmera (CPU), os frames
    se acumulam no buffer e a imagem na tela fica atrasada em relação à realidade.
    """

    def __init__(self, cap):
        self.cap = cap
        self.ok, self.frame = False, None
        self.trava = threading.Lock()
        self.novo = threading.Event()
        self.rodando = True
        self.thread = threading.Thread(target=self._ler, daemon=True)
        self.thread.start()

    def _ler(self):
        while self.rodando:
            ok, frame = self.cap.read()
            with self.trava:
                self.ok, self.frame = ok, frame
            self.novo.set()
            if not ok:
                break

    def read(self):
        """Espera até 5 s por um frame novo e devolve (ok, frame) do mais recente."""
        self.novo.wait(timeout=5)
        self.novo.clear()
        with self.trava:
            return self.ok, self.frame

    def release(self):
        self.rodando = False
        self.thread.join(timeout=1)
        self.cap.release()


# --------------------------------------------------------------------------- #
# Execução (imagem e vídeo)
# --------------------------------------------------------------------------- #
JANELA = "Deteccao de EPI"
TECLAS_SAIR = (ord("q"), 27)  # q ou ESC
TECLA_PAUSA = ord("p")
TECLA_PRINT = ord("s")


class MedidorFPS:
    """FPS real do laço (leitura + detecção + janela), suavizado por média móvel."""

    def __init__(self):
        self.fps = 0.0
        self._anterior = None

    def atualizar(self, agora: float) -> float:
        if self._anterior is not None:
            dt = max(agora - self._anterior, 1e-6)
            self.fps = (1 / dt) if self.fps == 0 else 0.9 * self.fps + 0.1 * (1 / dt)
        self._anterior = agora
        return self.fps

    def reiniciar(self):
        """Esquece o último instante: o tempo parado (pausa) não entra no FPS."""
        self._anterior = None


def _eh_ao_vivo(fonte: str) -> bool:
    """Webcam e câmera IP (frame mais recente) em oposição a arquivo de vídeo (todos os frames)."""
    return fonte.isdigit() or fonte.lower().startswith(("rtsp://", "http://", "https://"))


def _criar_gravador(cap, caminho: str | None) -> cv2.VideoWriter | None:
    """Cria o gravador de vídeo com a taxa e o tamanho da fonte; None se não for para salvar."""
    if not caminho:
        return None
    fps_fonte = cap.get(cv2.CAP_PROP_FPS) or 0
    fps_fonte = fps_fonte if 1 < fps_fonte < 121 else 20
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    return cv2.VideoWriter(caminho, cv2.VideoWriter_fourcc(*"mp4v"), fps_fonte, (w, h))


def rodar_imagem(detector, caminho, args, exigir):
    frame = cv2.imread(caminho)
    if frame is None:
        sys.exit(f"Não consegui abrir a imagem: {caminho}")
    t0 = time.time()
    c = processar_frame(detector, frame, exigir)
    desenhar_painel(frame, 1 / max(time.time() - t0, 1e-6), c.pessoas, c.infratores, exigir,
                    c.infratores > 0, False)
    saida = args.salvar or str(Path(caminho).with_name(Path(caminho).stem + "_epi.jpg"))
    cv2.imwrite(saida, frame)
    print(f"Pessoas: {c.pessoas} | sem capacete: {c.sem_capacete} | sem colete: {c.sem_colete}"
          f" | resultado salvo em {saida}")
    cv2.namedWindow(JANELA, cv2.WINDOW_NORMAL)
    cv2.imshow(JANELA, frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def rodar_video(detector, args, exigir):
    cap = abrir_captura(args.fonte)
    if not cap.isOpened():
        sys.exit(f"Não consegui abrir a fonte '{args.fonte}'. Se for webcam, tente --fonte 1 "
                 "ou feche outros programas que estejam usando a câmera.")

    # o gravador lê as propriedades da captura, então nasce antes do CapturaAoVivo
    gravador = _criar_gravador(cap, args.salvar)
    if _eh_ao_vivo(args.fonte):
        cap = CapturaAoVivo(cap)
    registro = RegistroOcorrencias(PASTA_OCORRENCIAS, INTERVALO_ALERTA, som=not args.sem_som)
    cv2.namedWindow(JANELA, cv2.WINDOW_NORMAL)

    medidor, pausado, frames_infracao, ultimo_frame = MedidorFPS(), False, 0, None
    print("Rodando... (q/ESC sai, p pausa, s salva print)")

    while True:
        if not pausado:
            ok, frame = cap.read()
            if not ok:
                if args.fonte.isdigit():
                    print("Falha ao ler a webcam.")
                break
            c = processar_frame(detector, frame, exigir)
            fps = medidor.atualizar(time.time())

            # Só alerta se a infração persistir alguns frames (evita falso alarme por 1 frame ruim)
            frames_infracao = frames_infracao + 1 if c.infratores > 0 else 0
            alerta = frames_infracao >= FRAMES_CONFIRMACAO
            desenhar_painel(frame, fps, c.pessoas, c.infratores, exigir, alerta, False)
            if alerta:
                registro.registrar(frame, c.pessoas, c.sem_capacete, c.sem_colete)
            if gravador is not None:
                gravador.write(frame)
            ultimo_frame = frame
        elif ultimo_frame is not None:
            frame = ultimo_frame.copy()
            desenhar_painel(frame, medidor.fps, 0, 0, exigir, False, True)

        cv2.imshow(JANELA, frame)
        tecla = cv2.waitKey(1) & 0xFF
        if tecla in TECLAS_SAIR:
            break
        if tecla == TECLA_PAUSA:
            pausado = not pausado
            medidor.reiniciar()
        if tecla == TECLA_PRINT and ultimo_frame is not None:
            registro.registrar(ultimo_frame, 0, 0, 0, forcar=True)
        if cv2.getWindowProperty(JANELA, cv2.WND_PROP_VISIBLE) < 1:
            break

    cap.release()
    if gravador is not None:
        gravador.release()
        print(f"Vídeo salvo em {args.salvar}")
    cv2.destroyAllWindows()


# --------------------------------------------------------------------------- #
# Dispositivo e linha de comando
# --------------------------------------------------------------------------- #
def _rel(caminho) -> str:
    """Caminho para exibir: relativo a programa/ quando estiver dentro dela."""
    p = Path(caminho)
    return p.relative_to(PROGRAMA).as_posix() if p.is_relative_to(PROGRAMA) else str(p)


CAPACIDADE_MINIMA_TESTADA = (8, 9)  # RTX série 40 (Ada)


def _perfil_gpu_ou_none() -> dict | None:
    """Perfil "gpu" da placa NVIDIA encontrada, ou None se o CUDA não estiver disponível."""
    import torch  # só aqui: quem roda na CPU não paga o custo do import
    if not torch.cuda.is_available():
        return None
    nome = torch.cuda.get_device_name(0)
    if torch.cuda.get_device_capability(0) < CAPACIDADE_MINIMA_TESTADA:
        print(f"[AVISO] {nome} é anterior à RTX série 40, que é o mínimo testado.")
    return dict(PERFIS["gpu"], nome=f"{nome} (NVIDIA/CUDA)")


def _com_modelo_pessoa_disponivel(perfil: dict) -> dict:
    """Troca o modelo de pessoas do perfil pelo da GPU quando o dele não existe."""
    reserva = PERFIS["gpu"]["modelo_pessoa"]
    if not Path(perfil["modelo_pessoa"]).exists() and reserva.exists():
        print(f"[AVISO] '{_rel(perfil['modelo_pessoa'])}' não encontrado, usando '{_rel(reserva)}' "
              "para pessoas (mais lento).")
        perfil["modelo_pessoa"] = reserva
    return perfil


def escolher_dispositivo(gpu: bool, aviso_sem_gpu: str, cor=str) -> dict:
    """Perfil "gpu" se pedido e houver NVIDIA (CUDA; feito para RTX série 40 ou 50), senão "cpu".
    Sem GPU, imprime aviso_sem_gpu (pintado por cor) seguido do comando que instala a versão GPU.
    O perfil traz "dispositivo", "nome" (para exibir), "imgsz", "modelo_pessoa" e "pessoa_a_cada"."""
    perfil = _perfil_gpu_ou_none() if gpu else None
    if gpu and perfil is None:
        print(cor(aviso_sem_gpu + "pip install -r requirements-gpu.txt"))
    return _com_modelo_pessoa_disponivel(perfil or dict(PERFIS["cpu"]))


def _ler_argumentos(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Detecção de EPI (capacete e colete) com YOLO")
    ap.add_argument("--fonte", default="0",
                    help="0/1/2 = webcam, caminho de vídeo ou foto, ou URL da câmera IP (rtsp://...)")
    ap.add_argument("--gpu", action="store_true", help="usa a placa NVIDIA (RTX série 40 ou 50). Padrão: CPU")
    ap.add_argument("--exigir", nargs="+", default=["capacete", "colete"],
                    choices=["capacete", "colete"], help="quais EPIs são obrigatórios")
    ap.add_argument("--salvar", default=None, help="salva o vídeo/foto com as marcações neste caminho")
    ap.add_argument("--sem-som", action="store_true", help="desliga o bipe dos alertas")
    return ap.parse_args(argv)


def main():
    args = _ler_argumentos()

    if not MODELO_EPI.exists():
        sys.exit(f"Modelo '{_rel(MODELO_EPI)}' não encontrado. Treine primeiro com:  python treinar.py")

    perfil = escolher_dispositivo(args.gpu, "[AVISO] --gpu pedido, mas nenhuma placa NVIDIA (CUDA) foi encontrada. "
                                            "Rodando na CPU.\n        Confira se instalou com:  ")
    print(f"Rodando na {'GPU' if perfil['dispositivo'] != 'cpu' else 'CPU'} · imagem {perfil['imgsz']} · "
          f"pessoas: {_rel(perfil['modelo_pessoa'])} a cada {perfil['pessoa_a_cada']} frame(s)")
    detector = DetectorEPI(MODELO_EPI, perfil, {"capacete": CONF_CAPACETE, "colete": CONF_COLETE})

    exigir = set(args.exigir)
    if Path(args.fonte).suffix.lower() in EXT_IMAGEM:
        rodar_imagem(detector, args.fonte, args, exigir)
    else:
        rodar_video(detector, args, exigir)


if __name__ == "__main__":
    main()
