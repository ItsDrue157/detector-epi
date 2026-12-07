"""
Detector de EPI (capacete e colete) em tempo real com YOLO, para Windows.

Uso:  python codigo/detectar_epi.py [--fonte 0|1|video.mp4|foto.jpg|rtsp://...] [--gpu]
                             [--exigir capacete colete] [--salvar saida.mp4] [--sem-som | --som-teste]
                             [--sem-openvino]
Mais exemplos no README.md desta pasta. Ajustes finos (confiança, intervalo de
alertas, resolução da câmera...) ficam na seção "Configuração", logo abaixo.

Teclas na janela:  q ou ESC sai  ·  p pausa/continua  ·  s salva um print em ocorrencias/
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import io
import math
import random
import re
import shutil
import struct
import sys
import threading
import time
import wave
import winsound
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

# ---- Caminhos (absolutos: os scripts funcionam de qualquer pasta) -------------- #
RAIZ = Path(__file__).resolve().parent.parent
DADOS = RAIZ / "dados"
MODELO_EPI = RAIZ / "modelos" / "yolo26s_epi.pt"
MODELO_EPI_BACKUP = RAIZ / "modelos" / "yolo26s_epi_backup.pt"
YOLO26N = RAIZ / "modelos" / "yolo26n.pt"
YOLO26S = RAIZ / "modelos" / "yolo26s.pt"
PASTA_OCORRENCIAS = RAIZ / "ocorrencias"
DATASETS = DADOS / "datasets"
TREINOS = DADOS / "treinos"
COLETA = DADOS / "coleta"
YAML_TREINO = DATASETS / "dados_treino.yaml"

# ---- Configuração ---------------------------------------------------------------- #
CONF = 0.40                 # confiança mínima geral (0-1)
CONF_CAPACETE = None        # confiança mínima só do capacete (ex.: 0.7 se boné virar capacete)
CONF_COLETE = None          # confiança mínima só do colete (ex.: 0.6 se camisa colorida virar colete)
IOU = 0.50                  # IoU do NMS
LARGURA, ALTURA = 1280, 720  # resolução pedida à webcam
INTERVALO_ALERTA = 5.0      # segundos mínimos entre dois alertas salvos
VOLUME_TESTE = 0.2          # volume do --som-teste (0-1)
FRAMES_CONFIRMACAO = 8      # nº de frames seguidos com infração antes de alertar

# Perfis de hardware. cpu: imagem 480 (mAP50 igual ao 640), EPI a cada 2 frames e pessoa
# (nano) a cada 3. gpu (RTX série 40 ou 50): imagem 640, EPI e pessoa ("s") em todo frame.
PERFIS = {
    "cpu": {"dispositivo": "cpu", "nome": "CPU", "imgsz": 480, "modelo_pessoa": YOLO26N, "pessoa_a_cada": 3,
            "epi_a_cada": 2},
    "gpu": {"dispositivo": "0", "imgsz": 640, "modelo_pessoa": YOLO26S, "pessoa_a_cada": 1, "epi_a_cada": 1},
}

# Cores (BGR, a ordem do OpenCV)
VERDE = (60, 200, 60)
VERMELHO = (40, 40, 230)
AMARELO = (0, 200, 255)
AZUL = (230, 160, 40)
CINZA = (160, 160, 160)
BRANCO = (255, 255, 255)
PRETO = (0, 0, 0)

EXT_IMAGEM = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# ---- Mapeamento das classes do modelo para categorias ---------------------------- #
# As classes são reconhecidas pelo nome ("helmet", "NO-Hardhat", "Safety Vest"...),
# não pelo ID, então o script funciona com outros modelos de EPI.
PALAVRAS_CAPACETE = ("helmet", "hardhat", "hard_hat", "capacete")
PALAVRAS_COLETE = ("vest", "jacket", "colete")
PALAVRAS_PESSOA = ("person", "worker", "pessoa", "trabalhador")
# "Sem EPI": prefixo (no_, sem_, without_...), sufixo _off ou prefixo colado (nohelmet).
_NEGATIVO = re.compile(r"^(no|sem|without|not|missing)_|_off$|^(nohelmet|nohardhat|novest)$")


def categoria_da_classe(nome: str) -> str | None:
    """Converte o nome de uma classe em: capacete, sem_capacete, colete,
    sem_colete, pessoa ou None (classe ignorada)."""
    n = re.sub(r"[^a-z]+", "_", nome.lower()).strip("_")
    # "person" primeiro: tem de vencer qualquer palavra de EPI no mesmo nome.
    if any(p in n for p in PALAVRAS_PESSOA):
        return "pessoa"
    for epi, palavras in (("capacete", PALAVRAS_CAPACETE), ("colete", PALAVRAS_COLETE)):
        if any(p in n for p in palavras):
            return f"sem_{epi}" if _NEGATIVO.search(n) else epi
    return None


def ids_da_categoria(names: dict, cat: str) -> list[int]:
    """IDs das classes do modelo que caem na categoria (ex.: "capacete")."""
    return [i for i, n in names.items() if categoria_da_classe(n) == cat]


# ---- Estruturas ------------------------------------------------------------------ #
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
        """EPIs exigidos que esta pessoa não está usando, na ordem capacete, colete."""
        return [epi for epi in ("capacete", "colete") if epi in exigir and not getattr(self, epi)]


# ---- Associação EPI -> pessoa ---------------------------------------------------- #
# Regiões em frações da altura da pessoa, a partir do topo da caixa. A cabeça passa
# um pouco do topo porque o capacete costuma sobressair da caixa da pessoa.
MARGEM_LATERAL = 0.15            # fração da largura, para os dois lados
FAIXA_CABECA = (-0.15, 0.40)
FAIXA_TRONCO = (0.10, 0.85)


def _dentro(ponto, regiao) -> bool:
    x, y = ponto
    x1, y1, x2, y2 = regiao
    return x1 <= x <= x2 and y1 <= y <= y2


def avaliar_pessoas(deteccoes: list[Deteccao]) -> tuple[list[StatusPessoa], list[Deteccao]]:
    """Para cada pessoa detectada, verifica se há capacete na região da cabeça
    e colete na região do tronco. Retorna os status e as detecções de
    "sem EPI" que não ficaram dentro de nenhuma pessoa (órfãs)."""
    pessoas = [d for d in deteccoes if d.categoria == "pessoa"]
    epis = [d for d in deteccoes if d.categoria != "pessoa"]

    status = []
    usados: set[int] = set()  # uma detecção pode cair em mais de uma pessoa
    for p in pessoas:
        x1, y1, x2, y2 = p.caixa
        w, h = x2 - x1, y2 - y1
        mx = MARGEM_LATERAL * w
        regiao = {"capacete": (x1 - mx, y1 + FAIXA_CABECA[0] * h, x2 + mx, y1 + FAIXA_CABECA[1] * h),
                  "colete": (x1 - mx, y1 + FAIXA_TRONCO[0] * h, x2 + mx, y1 + FAIXA_TRONCO[1] * h)}
        # maior confiança de cada categoria dentro da região certa (cabeça ou tronco)
        melhor = dict.fromkeys(("capacete", "sem_capacete", "colete", "sem_colete"), 0.0)
        for i, e in enumerate(epis):
            if _dentro(e.centro, regiao[e.categoria.removeprefix("sem_")]):
                melhor[e.categoria] = max(melhor[e.categoria], e.conf)
                usados.add(i)
        # Se o modelo achou "com" e "sem" para o mesmo EPI, vence o mais confiante (empate: "com").
        usa = {epi: melhor[epi] > 0 and melhor[epi] >= melhor["sem_" + epi] for epi in ("capacete", "colete")}
        status.append(StatusPessoa(caixa=p.caixa, **usa))

    orfas = [e for i, e in enumerate(epis) if i not in usados and e.categoria.startswith("sem_")]
    return status, orfas


# ---- Desenho --------------------------------------------------------------------- #
def texto_com_fundo(img, texto, org, cor_fundo, escala=0.55, cor_texto=BRANCO, esp=1):
    fonte = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), base = cv2.getTextSize(texto, fonte, escala, esp)
    x, y = int(org[0]), int(org[1])
    y = max(y, th + base + 2)
    cv2.rectangle(img, (x, y - th - base - 4), (x + tw + 6, y + 2), cor_fundo, -1)
    cv2.putText(img, texto, (x + 3, y - base), fonte, escala, cor_texto, esp, cv2.LINE_AA)
    return th + base + 6


COR_DO_ITEM = {"capacete": AZUL, "colete": AMARELO}  # as demais classes ficam em CINZA


def desenhar(frame, status, orfas, outras, exigir):
    # A ordem importa: o que vem depois cobre o que veio antes.
    for d in outras:  # itens soltos (capacete, colete e classes não mapeadas)
        cor = COR_DO_ITEM.get(d.categoria, CINZA)
        x1, y1, x2, y2 = d.caixa.astype(int)
        cv2.rectangle(frame, (x1, y1), (x2, y2), cor, 1)
        texto_com_fundo(frame, f"{d.nome} {d.conf:.2f}", (x1, y1), cor, escala=0.4)

    for s in status:  # pessoas: verde se está com tudo que é exigido, vermelho se falta algo
        falta = s.faltando(exigir)
        x1, y1, x2, y2 = s.caixa.astype(int)
        cv2.rectangle(frame, (x1, y1), (x2, y2), VERMELHO if falta else VERDE, 2)
        linhas = [(f"SEM {epi.upper()}", VERMELHO) if epi in falta else (f"{epi.upper()} OK", VERDE)
                  for epi in ("capacete", "colete") if epi in exigir]
        # Rótulos acima da caixa (para não cobrir o rosto/capacete), 22 px por linha;
        # se não sobrarem 36 px acima, vão para dentro da caixa.
        topo = y1 - 22 * len(linhas) - 2
        y = topo if topo > 36 else y1
        for texto, cor in linhas:
            y += texto_com_fundo(frame, texto, (x1, y + 18), cor, escala=0.5)

    for d in orfas:  # "sem EPI" que não caiu em nenhuma pessoa
        x1, y1, x2, y2 = d.caixa.astype(int)
        cv2.rectangle(frame, (x1, y1), (x2, y2), VERMELHO, 2)
        rotulo = f"SEM {d.categoria.removeprefix('sem_').upper()}"
        texto_com_fundo(frame, f"{rotulo} {d.conf:.2f}", (x1, y1), VERMELHO, escala=0.5)


def desenhar_painel(frame, fps, n_pessoas, n_infratores, exigir, alerta_ativo, pausado):
    h, w = frame.shape[:2]
    faixa = frame[:34]  # escurece só a faixa do topo, sem copiar o frame inteiro
    cv2.addWeighted(faixa, 0.45, np.zeros_like(faixa), 0.55, 0, faixa)
    info = (f"FPS: {fps:4.1f}   Pessoas: {n_pessoas}   Sem EPI: {n_infratores}   "
            f"Exigindo: {' + '.join(sorted(exigir))}")
    cv2.putText(frame, info, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, BRANCO, 1, cv2.LINE_AA)
    if pausado:
        texto_com_fundo(frame, "PAUSADO", (w - 110, 26), AMARELO, escala=0.6, cor_texto=PRETO)
    if alerta_ativo:
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), VERMELHO, 6)
        texto_com_fundo(frame, "ALERTA: EPI AUSENTE", (10, h - 15), VERMELHO, escala=0.8, esp=2)


# ---- Alertas e registro ---------------------------------------------------------- #
@lru_cache(maxsize=None)
def som_toc(volume: float) -> bytes:
    """WAV de um 'toc' suave (estilo switch brown): tom grave + ruído abafado, 60 ms."""
    taxa, n = 44100, 2646
    sorteio = random.Random(7)                       # fixo: o som é sempre o mesmo
    alfa = 1 - math.exp(-2 * math.pi * 2500 / taxa)  # passa-baixa de 1 polo no ruído
    filtrado, amostras = 0.0, []
    for i in range(n):
        t = i / taxa
        filtrado += alfa * (sorteio.uniform(-1, 1) - filtrado)
        tom = math.sin(2 * math.pi * 300 * t) * math.exp(-t / 0.012)
        ruido = filtrado * 4 * math.exp(-t / 0.005)
        ataque = min(1.0, i / (taxa * 0.0008))       # 0,8 ms de entrada, evita estalo
        amostras.append(ataque * (0.55 * tom + 0.45 * ruido))
    pico = max(abs(a) for a in amostras) or 1.0
    dados = b"".join(struct.pack("<h", round(a / pico * volume * 32767)) for a in amostras)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(taxa)
        w.writeframes(dados)
    return buf.getvalue()


def _tocar(volume: float):
    """Volume cheio: bipe de sempre. Abaixo disso: o toc suave, tocado da memória."""
    try:
        if volume >= 1.0:
            winsound.Beep(1200, 350)
        else:  # SND_MEMORY não combina com SND_ASYNC; já estamos numa thread
            # SND_NODEFAULT: sem som padrão do Windows se falhar
            winsound.PlaySound(som_toc(volume), winsound.SND_MEMORY | winsound.SND_NODEFAULT)
    except RuntimeError:  # PC sem dispositivo de som: segue sem som
        pass


def bipe(volume: float = 1.0):
    """Toca o alerta numa thread, para o vídeo não travar enquanto ele soa."""
    threading.Thread(target=_tocar, args=(volume,), daemon=True).start()


class RegistroOcorrencias:
    """Salva o print de cada ocorrência e anota uma linha em registro.csv.
    Alertas automáticos respeitam o intervalo mínimo; o print manual (forcar) não."""

    def __init__(self, pasta: Path, intervalo_s: float, volume: float):
        self.pasta, self.intervalo, self.volume = pasta, intervalo_s, volume
        self.ultimo = 0.0
        self.pasta.mkdir(parents=True, exist_ok=True)
        self.csv = self.pasta / "registro.csv"
        if not self.csv.exists():
            self._anotar(["data_hora", "pessoas", "sem_capacete", "sem_colete", "imagem"], modo="w")

    def _anotar(self, linha: list, modo: str = "a"):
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
        self._anotar([datetime.now().isoformat(timespec="seconds"), n_pessoas, sem_cap, sem_col, arq.name])
        if self.volume > 0 and not forcar:
            bipe(self.volume)
        print(f"[ALERTA] {carimbo}  sem capacete: {sem_cap}  sem colete: {sem_col}  -> {arq}")
        return True


# ---- Detector -------------------------------------------------------------------- #
class DetectorEPI:
    def __init__(self, caminho_modelo, perfil: dict, conf_categoria: dict | None = None,
                 conf: float = CONF, iou: float = IOU):
        from ultralytics import YOLO  # import aqui para o --help funcionar sem ultralytics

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

        print("\nClasses usadas:")
        for i, n in self.nomes.items():
            if self.mapa[i]:
                print(f"  {i:>2}: {n:<18} -> {self.mapa[i]}")

        # O modelo de EPI roda a cada N frames; nos outros reaproveita as últimas caixas.
        self.epi_a_cada = max(1, perfil.get("epi_a_cada", 1))
        self._epis = ([], [])

        # Se o modelo de EPI não detecta pessoas, usa um segundo modelo (ex.: COCO) só para isso.
        # Ele também roda a cada N frames; nos outros reaproveita as últimas caixas.
        self.modelo_pessoa, self.classes_pessoa = None, []
        self.pessoa_a_cada = max(1, perfil["pessoa_a_cada"])
        self._n_frame, self._pessoas = 0, []
        caminho = perfil["modelo_pessoa"]
        if not self.tem_pessoa and caminho and Path(caminho).exists():
            m = YOLO(str(caminho))
            self.classes_pessoa = ids_da_categoria(m.names, "pessoa")
            if self.classes_pessoa:
                self.modelo_pessoa, self.tem_pessoa = m, True
                print(f"\nPessoas detectadas pelo modelo auxiliar '{_rel(caminho)}'.")

        if not self.tem_pessoa:
            print("\n[AVISO] Nenhum modelo detecta 'pessoa'. Serão contadas apenas as"
                  " detecções explícitas de 'sem capacete'/'sem colete'.")
            if not any(c in ("sem_capacete", "sem_colete") for c in self.mapa.values()):
                print("[AVISO] Este modelo também não tem classes 'sem capacete'/'sem colete':"
                      " nenhuma infração será detectada. Confira modelos/yolo26n.pt e yolo26s.pt.")
        print()

    def _prever(self, modelo, frame, classes) -> list:
        """(caixa, confiança, classe) de cada detecção. A confiança fica em np.float32:
        o limiar por categoria é comparado nesse tipo."""
        caixas = modelo.predict(frame, conf=self.conf, iou=self.iou, imgsz=self.imgsz,
                                device=self.dispositivo, classes=classes, verbose=False)[0].boxes
        if caixas is None:
            return []
        return list(zip(caixas.xyxy.cpu().numpy(), caixas.conf.cpu().numpy(),
                        caixas.cls.cpu().numpy().astype(int)))

    def detectar(self, frame) -> tuple[list[Deteccao], list[Deteccao]]:
        """Devolve (úteis, outras): úteis são EPIs, "sem EPI" e pessoas; outras, as classes não mapeadas."""
        if self._n_frame % self.epi_a_cada == 0:
            uteis, outras = [], []
            for caixa, conf, classe in self._prever(self.modelo, frame, self.classes_usadas):
                cat = self.mapa.get(classe)
                if conf < self.conf_categoria.get(cat, 0.0):
                    continue
                d = Deteccao(caixa=caixa, conf=float(conf), categoria=cat or "outra", nome=str(self.nomes[classe]))
                (uteis if cat else outras).append(d)
            self._epis = (uteis, outras)
        uteis, outras = list(self._epis[0]), list(self._epis[1])  # cópias: as pessoas entram só neste frame

        if self.modelo_pessoa is not None:
            if self._n_frame % self.pessoa_a_cada == 0:
                self._pessoas = [Deteccao(caixa=c, conf=float(cf), categoria="pessoa", nome="person")
                                 for c, cf, _ in self._prever(self.modelo_pessoa, frame, self.classes_pessoa)]
            uteis += self._pessoas
        self._n_frame += 1
        return uteis, outras


class Contagem(NamedTuple):
    pessoas: int
    infratores: int
    sem_capacete: int
    sem_colete: int


def processar_frame(detector, frame, exigir) -> Contagem:
    """Detecta, desenha as marcações no próprio frame e conta as infrações."""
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


# ---- Fontes de vídeo ------------------------------------------------------------- #
def abrir_captura(fonte: str, largura: int = LARGURA, altura: int = ALTURA):
    """Webcam (fonte numérica) pelo DirectShow, com a resolução pedida; arquivo ou URL direto."""
    if not fonte.isdigit():
        return cv2.VideoCapture(fonte)
    cap = cv2.VideoCapture(int(fonte), cv2.CAP_DSHOW)
    if not cap.isOpened():  # algumas webcams só abrem pelo backend padrão
        cap = cv2.VideoCapture(int(fonte))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, largura)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, altura)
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


# ---- Execução (imagem e vídeo) --------------------------------------------------- #
JANELA = "Deteccao de EPI"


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

    # O gravador lê as propriedades da captura, então nasce antes do CapturaAoVivo.
    gravador = None
    if args.salvar:
        fps_fonte = cap.get(cv2.CAP_PROP_FPS) or 0
        fps_fonte = fps_fonte if 1 < fps_fonte < 121 else 20  # câmeras às vezes informam 0 ou lixo
        tamanho = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        gravador = cv2.VideoWriter(args.salvar, cv2.VideoWriter_fourcc(*"mp4v"), fps_fonte, tamanho)

    # Webcam e câmera IP: sempre o frame mais recente. Arquivo de vídeo: todos os frames, em ordem.
    if args.fonte.isdigit() or args.fonte.lower().startswith(("rtsp://", "http://", "https://")):
        cap = CapturaAoVivo(cap)

    registro = RegistroOcorrencias(PASTA_OCORRENCIAS, INTERVALO_ALERTA,
                                  volume_do_alerta(args))
    cv2.namedWindow(JANELA, cv2.WINDOW_NORMAL)

    fps, t_anterior, pausado, frames_infracao, ultimo_frame = 0.0, None, False, 0, None
    print("Rodando... (q/ESC sai, p pausa, s salva print)")

    while True:
        if not pausado:
            ok, frame = cap.read()
            if not ok:
                if args.fonte.isdigit():
                    print("Falha ao ler a webcam.")
                break
            c = processar_frame(detector, frame, exigir)
            # FPS real do laço (leitura + detecção + janela), suavizado por média móvel
            agora = time.time()
            if t_anterior is not None:
                dt = max(agora - t_anterior, 1e-6)
                fps = (1 / dt) if fps == 0 else 0.9 * fps + 0.1 * (1 / dt)
            t_anterior = agora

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
            desenhar_painel(frame, fps, 0, 0, exigir, False, True)

        cv2.imshow(JANELA, frame)
        tecla = cv2.waitKey(1) & 0xFF
        if tecla in (ord("q"), 27):  # 27 = ESC
            break
        if tecla == ord("p"):
            pausado = not pausado
            t_anterior = None  # o tempo pausado não entra no FPS
        if tecla == ord("s") and ultimo_frame is not None:
            registro.registrar(ultimo_frame, 0, 0, 0, forcar=True)
        if cv2.getWindowProperty(JANELA, cv2.WND_PROP_VISIBLE) < 1:  # fechou no X
            break

    cap.release()
    if gravador is not None:
        gravador.release()
        print(f"Vídeo salvo em {args.salvar}")
    cv2.destroyAllWindows()


# ---- Dispositivo e linha de comando ---------------------------------------------- #
def _rel(caminho) -> str:
    """Caminho para exibir: relativo à raiz do projeto quando estiver dentro dela."""
    p = Path(caminho)
    return p.relative_to(RAIZ).as_posix() if p.is_relative_to(RAIZ) else str(p)


def escolher_dispositivo(gpu: bool, aviso_sem_gpu: str, cor=str) -> dict:
    """Perfil "gpu" se pedido e houver NVIDIA (CUDA; feito para RTX série 40 ou 50), senão "cpu".
    Sem GPU, imprime aviso_sem_gpu (pintado por cor) seguido do comando que instala a versão GPU.
    O perfil traz "dispositivo", "nome" (para exibir), "imgsz", "modelo_pessoa", "pessoa_a_cada" e "epi_a_cada"."""
    perfil = dict(PERFIS["cpu"])
    if gpu:
        import torch  # só aqui: quem roda na CPU não paga o custo do import
        if torch.cuda.is_available():
            nome = torch.cuda.get_device_name(0)
            if torch.cuda.get_device_capability(0) < (8, 9):  # 8.9 = RTX série 40 (Ada)
                print(f"[AVISO] {nome} é anterior à RTX série 40, que é o mínimo testado.")
            perfil = dict(PERFIS["gpu"], nome=f"{nome} (NVIDIA/CUDA)")
        else:
            print(cor(aviso_sem_gpu + "pip install -r requirements-gpu.txt"))
    # sem o modelo de pessoas do perfil, usa o da GPU
    reserva = PERFIS["gpu"]["modelo_pessoa"]
    if not Path(perfil["modelo_pessoa"]).exists() and reserva.exists():
        print(f"[AVISO] '{_rel(perfil['modelo_pessoa'])}' não encontrado, usando '{_rel(reserva)}' "
              "para pessoas (mais lento).")
        perfil["modelo_pessoa"] = reserva
    return perfil


def _exportar_openvino(caminho_pt: Path, imgsz: int):
    from ultralytics import YOLO
    YOLO(str(caminho_pt)).export(format="openvino", imgsz=imgsz, dynamic=True)  # dinâmico: aceita 16:9 sem virar quadrado


def modelo_openvino(caminho_pt: Path, imgsz: int) -> Path | None:
    """Pasta OpenVINO do modelo, exportada na 1ª vez ou quando o .pt fica mais novo (re-treino).
    None se o .pt não existe ou se a exportação falhar."""
    caminho_pt = Path(caminho_pt)
    if not caminho_pt.exists():
        return None
    pasta = caminho_pt.with_name(f"{caminho_pt.stem}_openvino_model")
    xml = pasta / f"{caminho_pt.stem}.xml"
    if not xml.exists() or xml.stat().st_mtime < caminho_pt.stat().st_mtime:
        print(f"Exportando '{_rel(caminho_pt)}' para OpenVINO (só na primeira vez, alguns segundos)...")
        shutil.rmtree(pasta, ignore_errors=True)
        try:
            _exportar_openvino(caminho_pt, imgsz)
        except Exception as e:  # qualquer falha da exportação: segue no PyTorch
            print(f"[AVISO] Exportação para OpenVINO falhou ({e}). Usando PyTorch.")
            return None
    return pasta


def preparar_openvino(perfil: dict, modelo_epi: Path) -> Path:
    """Na CPU, troca os .pt pelas exportações OpenVINO (~40% mais rápido, mesmo mAP no teste).
    Devolve o modelo de EPI a usar e ajusta perfil["modelo_pessoa"]. Sem o pacote, segue no PyTorch."""
    if importlib.util.find_spec("openvino") is None:
        print("[AVISO] OpenVINO não instalado: rodando com PyTorch (mais lento). Instale com:  pip install openvino")
        return modelo_epi
    perfil["modelo_pessoa"] = modelo_openvino(perfil["modelo_pessoa"], perfil["imgsz"]) or perfil["modelo_pessoa"]
    return modelo_openvino(modelo_epi, perfil["imgsz"]) or modelo_epi


def _ler_argumentos(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Detecção de EPI (capacete e colete) com YOLO")
    ap.add_argument("--fonte", default="0",
                    help="0/1/2 = webcam, caminho de vídeo ou foto, ou URL da câmera IP (rtsp://...)")
    ap.add_argument("--gpu", action="store_true", help="usa a placa NVIDIA (RTX série 40 ou 50). Padrão: CPU")
    ap.add_argument("--exigir", nargs="+", default=["capacete", "colete"],
                    choices=["capacete", "colete"], help="quais EPIs são obrigatórios")
    ap.add_argument("--salvar", default=None, help="salva o vídeo/foto com as marcações neste caminho")
    som = ap.add_mutually_exclusive_group()
    som.add_argument("--sem-som", action="store_true", help="desliga o bipe dos alertas")
    som.add_argument("--som-teste", action="store_true", help="bipe baixinho (toc a 20%%) para apresentações")
    ap.add_argument("--sem-openvino", action="store_true", help="na CPU, usa o PyTorch em vez do OpenVINO (comparar FPS)")
    return ap.parse_args(argv)


def volume_do_alerta(args: argparse.Namespace) -> float:
    """Volume do bipe: 0 com --sem-som, VOLUME_TESTE com --som-teste, senão 1."""
    if args.sem_som:
        return 0.0
    return VOLUME_TESTE if args.som_teste else 1.0


def main():
    args = _ler_argumentos()
    if not MODELO_EPI.exists():
        sys.exit(f"Modelo '{_rel(MODELO_EPI)}' não encontrado. Treine primeiro com:  python codigo/treinar.py")

    perfil = escolher_dispositivo(args.gpu, "[AVISO] --gpu pedido, mas nenhuma placa NVIDIA (CUDA) foi encontrada. "
                                            "Rodando na CPU.\n        Confira se instalou com:  ")
    modelo_epi = MODELO_EPI
    if perfil["dispositivo"] == "cpu" and not args.sem_openvino:
        modelo_epi = preparar_openvino(perfil, MODELO_EPI)
    motor = "OpenVINO" if Path(modelo_epi).is_dir() else "PyTorch"
    print(f"Rodando na {'GPU' if perfil['dispositivo'] != 'cpu' else 'CPU'} ({motor}) · imagem {perfil['imgsz']} · "
          f"EPI a cada {perfil['epi_a_cada']} frame(s) · "
          f"pessoas: {_rel(perfil['modelo_pessoa'])} a cada {perfil['pessoa_a_cada']} frame(s)")
    detector = DetectorEPI(modelo_epi, perfil, {"capacete": CONF_CAPACETE, "colete": CONF_COLETE})

    exigir = set(args.exigir)
    if Path(args.fonte).suffix.lower() in EXT_IMAGEM:
        rodar_imagem(detector, args.fonte, args, exigir)
    else:
        rodar_video(detector, args, exigir)


if __name__ == "__main__":
    main()
