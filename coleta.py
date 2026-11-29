"""
Coleta de EPI (colete padrão ou capacete) para re-treinar o modelo.

    python coleta.py gravar [colete|capacete] [camera]   # 1. grava vídeos curtos por cenário
    python coleta.py revisar [colete|capacete]           # 2. o modelo sugere a caixa e você confere

O EPI padrão é o colete (verde-limão com faixas refletivas). A câmera padrão é a 0
(outra câmera: python coleta.py gravar capacete 1).

Só o EPI escolhido é rotulado (nenhum outro). Nenhuma foto entra no dataset sem você ver. Treino e validação são separados POR
VÍDEO (o 1º vídeo com fotos de cada cenário vai para o treino; os seguintes, para
a validação até ela ter ~25%), então a validação nunca tem fotos quase iguais às de treino.

Depois:
    python treinar.py --dados dados_treino.yaml --modelo-base modelos/epi.pt --epocas 50
"""

import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from detectar_epi import AMARELO, CINZA, VERDE, VERMELHO, abrir_captura, categoria_da_classe, texto_com_fundo

MODELO = "modelos/epi.pt"

EPIS = {
    "colete": {
        "videos": Path("coleta_colete/videos"),     # vídeos gravados (fora do git)
        "vistas": Path("coleta_colete/vistas.txt"),  # fotos já revisadas (aceitas ou descartadas)
        "dados": Path("dados_colete"),              # dataset final, formato YOLO
        "cenarios": [  # (nome, dica). O nome vira o começo do nome de cada vídeo.
            ("frente", "de frente, parado e andando"),
            ("costas", "de costas (o X refletivo)"),
            ("lado", "de lado, os dois lados"),
            ("aberto", "colete aberto, de frente"),
            ("bracos", "bracos levantados ou cruzados"),
            ("pouca_luz", "luz fraca ou contra a janela"),
            ("sem_colete", "SEM colete (exemplo negativo)"),
        ],
        "negativo": "sem_colete",  # nunca recebe caixa
    },
    "capacete": {
        "videos": Path("coleta_capacete/videos"),
        "vistas": Path("coleta_capacete/vistas.txt"),
        "dados": Path("dados_capacete"),
        "cenarios": [
            ("frente", "de frente, parado e andando"),
            ("costas", "de costas (o mais importante)"),
            ("lado", "de lado, os dois lados"),
            ("cabeca_baixa", "olhando para baixo e para cima"),
            ("pouca_luz", "luz fraca ou contra a janela"),
            ("sem_capacete", "SEM capacete: cabelo ou bone (negativo)"),
        ],
        "negativo": "sem_capacete",
    },
}

INTERVALO = 0.5        # segundos entre uma foto e outra do vídeo
LIMIAR_REPETIDA = 6.0  # diferença média numa miniatura 32x32 abaixo disso = foto repetida
CONF_COLETE = 0.02     # o modelo original acha o colete padrão com só 0.03-0.10
DETECTOR_PESSOA = "modelos/yolo26s.pt"  # acha a pessoa para o recorte ampliado
CONF_PESSOA = 0.30
# O modelo confunde o colete de costas com estes uniformes (amarelo com refletivo).
CONFUNDIDAS = ("C_eletrica", "Operacional")
CONF_CONFUNDIDAS = 0.25


def cenario(video):
    return video.split("__")[0]


def ler_argumentos(argv):
    """(etapa, epi, fonte) a partir dos argumentos (sem o nome do script).
    O EPI e a câmera podem vir em qualquer ordem depois da etapa."""
    etapa = argv[0] if argv else ""
    epi, fonte = "colete", "0"
    for arg in argv[1:]:
        if arg in EPIS:
            epi = arg
        elif arg.isdigit() or any(c in arg for c in "/\\.:"):  # número da câmera, arquivo ou URL
            fonte = arg
        else:
            sys.exit(f"EPI desconhecido: '{arg}'. Use: {' ou '.join(EPIS)}.\n\n{__doc__}")
    return etapa, epi, fonte


def split_do_video(video, dados):
    """Treino ou validação para um vídeo inteiro (nunca foto a foto).
    Vídeo já começado continua onde está. Senão: se o cenário ainda não tem fotos
    de treino, vai para o treino; depois, vai para a validação enquanto ela tiver
    menos de ~25% das fotos do cenário."""
    for split in ("train", "val"):
        if any((dados / "images" / split).glob(f"{video}__*.jpg")):
            return split
    n = {s: len(list((dados / "images" / s).glob(f"{cenario(video)}__*.jpg"))) for s in ("train", "val")}
    return "val" if n["train"] and n["val"] * 3 < n["train"] else "train"


def linha_yolo(caixa, cl, w, h):
    x1, y1, x2, y2 = caixa
    return f"{cl} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"


def juntar_caixas(caixas):
    """Junta caixas que se sobrepõem ou ficam lado a lado na mesma altura
    (colete aberto: o modelo acha cada metade separada). [x1, y1, x2, y2]."""
    caixas = [list(c) for c in caixas]
    i = 0
    while i < len(caixas):
        for j in range(i + 1, len(caixas)):
            a, b = caixas[i], caixas[j]
            sobre_v = min(a[3], b[3]) - max(a[1], b[1])
            folga_h = max(a[0], b[0]) - min(a[2], b[2])
            if sobre_v >= 0.5 * min(a[3] - a[1], b[3] - b[1]) and folga_h <= 0.25 * (a[2] - a[0] + b[2] - b[0]) / 2:
                caixas[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                del caixas[j]
                break
        else:
            i += 1
    return caixas


def escrever_yaml_treino(nomes):
    """dados_treino.yaml: dataset original + fotos de boné + fotos do colete padrão."""
    extras = [p for p in ("dados_bone", "dados_colete") if Path(p, "images").is_dir()]
    linhas = ["# dataset de treino: original + fotos coletadas", "train:", "  - teste/train/images"]
    linhas += [f"  - {p}/images/train" for p in extras]
    linhas += ["val:", "  - teste/valid/images"]
    linhas += [f"  - {p}/images/val" for p in extras]
    linhas += [f"nc: {len(nomes)}", f"names: {[nomes[i] for i in sorted(nomes)]}"]
    Path("dados_treino.yaml").write_text("\n".join(linhas) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
# 1. gravar
# --------------------------------------------------------------------------- #
def gravar(epi, fonte):
    cfg = EPIS[epi]
    videos, cenarios = cfg["videos"], cfg["cenarios"]
    videos.mkdir(parents=True, exist_ok=True)
    cap = abrir_captura(fonte)
    if not cap.isOpened():
        sys.exit(f"Não consegui abrir a fonte '{fonte}'.")
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if 5 <= fps <= 60 else 20
    escolhido, gravador, inicio = 0, None, 0.0
    print(f"\n1-{len(cenarios)} escolhe o cenário | espaço começa/para | q sai")
    print("Grave 20 a 40 s por vídeo, com a pessoa se mexendo. Faça 2 ou mais vídeos por cenário.\n")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if gravador:
            gravador.write(frame)
        tela = frame.copy()
        y = 30
        for i, (nome, dica) in enumerate(cenarios):
            n = len(list(videos.glob(f"{nome}__*.mp4")))
            cor = VERDE if n >= 2 else AMARELO if n else CINZA
            marca = ">" if i == escolhido else " "
            y += texto_com_fundo(tela, f"{marca}{i + 1} {nome:<11} {n} video(s)  {dica}", (10, y), cor, escala=0.5)
        if gravador:
            texto_com_fundo(tela, f"GRAVANDO {cenarios[escolhido][0]}  {time.time() - inicio:.0f}s  (espaco para)",
                            (10, tela.shape[0] - 15), VERMELHO, escala=0.6)
        cv2.imshow(f"Gravar {epi}", tela)

        tecla = cv2.waitKey(1) & 0xFF
        if tecla in (ord("q"), 27):
            break
        if not gravador and ord("1") <= tecla < ord("1") + len(cenarios):
            escolhido = tecla - ord("1")
        if tecla == ord(" "):
            if gravador:
                gravador.release()
                gravador = None
                print(f"  vídeo salvo ({time.time() - inicio:.0f} s)")
            else:
                arquivo = videos / f"{cenarios[escolhido][0]}__{datetime.now():%Y%m%d_%H%M%S}.mp4"
                h, w = frame.shape[:2]
                gravador = cv2.VideoWriter(str(arquivo), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                inicio = time.time()
    if gravador:
        gravador.release()
    cap.release()
    cv2.destroyAllWindows()
    print(f"Próximo passo:  python coleta.py revisar {epi}")


# --------------------------------------------------------------------------- #
# 2. revisar
# --------------------------------------------------------------------------- #
def fotos_do_video(caminho):
    """Uma foto a cada INTERVALO segundos, pulando as quase iguais à anterior. Gera (número, foto)."""
    cap = cv2.VideoCapture(str(caminho))
    passo = max(1, round((cap.get(cv2.CAP_PROP_FPS) or 30) * INTERVALO))
    n, ultima = -1, None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        n += 1
        if n % passo:
            continue
        mini = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (32, 32)).astype(np.float32)
        if ultima is not None and np.abs(mini - ultima).mean() < LIMIAR_REPETIDA:
            continue
        ultima = mini
        yield n, frame
    cap.release()


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def recorte(pessoa, epi, w, h):
    """(x1, y1, x2, y2) da região da pessoa onde procurar o EPI, presa dentro da foto.
    colete: a pessoa toda; capacete: só o terço de cima (cabeça), com folga acima."""
    x1, y1, x2, y2 = pessoa
    mx = (x2 - x1) * 0.15
    if epi == "capacete":
        topo, base = y1 - (y2 - y1) * 0.10, y1 + (y2 - y1) / 3
    else:
        my = (y2 - y1) * 0.05  # folga para não cortar o colete
        topo, base = y1 - my, y2 + my
    return int(max(0, x1 - mx)), int(max(0, topo)), int(min(w, x2 + mx)), int(min(h, base))


def linhas_rotulo(caixas, cls, w, h, epi, negativo):
    """Texto do rótulo YOLO: capacete primeiro, depois colete. Em foto negativa
    (sem o EPI do modo), as caixas desse EPI são ignoradas."""
    linhas = []
    for nome in ("capacete", "colete"):
        if negativo and nome == epi:
            continue
        linhas += [linha_yolo(c, cls[nome], w, h) for c in caixas[nome]]
    return "\n".join(linhas)


def pode_aceitar(caixas, epi, negativo):
    """Aceitar exige o EPI do modo marcado, a não ser que a foto seja negativa."""
    return negativo or bool(caixas[epi])


def achar_coletes(modelo, imagem, cls_colete, cls_confundidas, dx=0, dy=0):
    """[(x1, y1, x2, y2, conf)] dos coletes numa imagem; dx/dy levam o recorte de volta à foto."""
    r = modelo.predict(imagem, conf=CONF_COLETE, verbose=False)[0]
    return [(x1 + dx, y1 + dy, x2 + dx, y2 + dy, cf)
            for (x1, y1, x2, y2), cl, cf in zip(r.boxes.xyxy.tolist(), r.boxes.cls.int().tolist(), r.boxes.conf.tolist())
            if cl in cls_colete or (cl in cls_confundidas and cf >= CONF_CONFUNDIDAS)]


def sugerir(modelo, detector_pessoa, frame, cls_colete, cls_confundidas):
    """Caixas de colete sugeridas: [(x1, y1, x2, y2)].
    Roda o modelo na foto inteira e também num recorte ampliado de cada pessoa: de longe
    ou de lado, o colete fica pequeno demais e o modelo só o acha no recorte."""
    h, w = frame.shape[:2]
    candidatas = achar_coletes(modelo, frame, cls_colete, cls_confundidas)
    pessoas = detector_pessoa.predict(frame, conf=CONF_PESSOA, classes=[0], verbose=False)[0]
    for x1, y1, x2, y2 in pessoas.boxes.xyxy.tolist():
        mx, my = (x2 - x1) * 0.15, (y2 - y1) * 0.05  # folga para não cortar o colete
        a, b, c, d = int(max(0, x1 - mx)), int(max(0, y1 - my)), int(min(w, x2 + mx)), int(min(h, y2 + my))
        candidatas += achar_coletes(modelo, frame[b:d, a:c], cls_colete, cls_confundidas, a, b)
    # a mesma caixa achada na foto e no recorte: fica a mais confiante
    escolhidas = []
    for c in sorted(candidatas, key=lambda c: -c[4]):
        if all(iou(c, e) < 0.3 for e in escolhidas):
            escolhidas.append(c)
    return juntar_caixas([c[:4] for c in escolhidas])


def revisar():
    cfg = EPIS["colete"]
    VIDEOS, VISTAS, DADOS, NEGATIVO = cfg["videos"], cfg["vistas"], cfg["dados"], cfg["negativo"]
    videos = sorted(VIDEOS.glob("*.mp4")) if VIDEOS.is_dir() else []
    if not videos:
        sys.exit("Nenhum vídeo gravado. Rode antes:  python coleta.py gravar")
    vistas = set(VISTAS.read_text(encoding="utf-8").split()) if VISTAS.exists() else set()

    from ultralytics import YOLO
    modelo = YOLO(MODELO)
    cls_colete = [i for i, n in modelo.names.items() if categoria_da_classe(n) == "colete"]
    cls_confundidas = [i for i, n in modelo.names.items() if n in CONFUNDIDAS]
    detector_pessoa = YOLO(DETECTOR_PESSOA)
    for split in ("train", "val"):
        (DADOS / "images" / split).mkdir(parents=True, exist_ok=True)
        (DADOS / "labels" / split).mkdir(parents=True, exist_ok=True)

    janela = "Revisar colete padrao"
    ajuda = "ENTER=aceitar  r=redesenhar  d=descartar  q=sair"
    print(f"\n{ajuda}")
    print("Caixa boa = justa no colete, do ombro até a barra, sem pegar braço nem fundo.\n")
    aceitas = descartadas = 0
    sair = False
    for video in videos:
        if sair:
            break
        negativo = cenario(video.stem) == NEGATIVO
        split = split_do_video(video.stem, DADOS)
        anterior = []  # caixas da última foto aceita deste vídeo
        for n, frame in fotos_do_video(video):
            nome = f"{video.stem}__{n:06d}"  # começa pelo cenário: sem_colete__... = exemplo negativo
            if nome in vistas:
                continue
            h, w = frame.shape[:2]
            escala = min(1.0, 1280 / w, 720 / h)
            coletes, da_anterior = [], False
            if not negativo:
                coletes = sugerir(modelo, detector_pessoa, frame, cls_colete, cls_confundidas)
                if not coletes and anterior:  # nada achado: sugere a caixa da foto anterior
                    coletes, da_anterior = anterior, True
            while True:
                tela = cv2.resize(frame, None, fx=escala, fy=escala)
                for x1, y1, x2, y2 in coletes:
                    cv2.rectangle(tela, (int(x1 * escala), int(y1 * escala)), (int(x2 * escala), int(y2 * escala)),
                                  AMARELO if da_anterior else VERDE, 3)
                topo = f"{video.stem} [{split}]" + ("  SEM COLETE: aceite sem caixa" if negativo else "")
                if da_anterior:
                    topo += "  AMARELA = caixa da foto anterior: confira"
                elif not coletes and not negativo:
                    topo += "  colete nao achado: aperte r (desenhar) ou d (descartar)"
                texto_com_fundo(tela, topo, (10, 28), AMARELO, escala=0.6)
                texto_com_fundo(tela, ajuda, (10, tela.shape[0] - 12), AMARELO, escala=0.5)
                cv2.imshow(janela, tela)
                tecla = cv2.waitKey(0) & 0xFF
                if tecla == ord("r") and not negativo:
                    caixas = cv2.selectROIs(janela, cv2.resize(frame, None, fx=escala, fy=escala), showCrosshair=False)
                    if len(caixas):  # ESC sem desenhar nada mantém a sugestão
                        coletes = [(x / escala, y / escala, (x + bw) / escala, (y + bh) / escala)
                                   for x, y, bw, bh in caixas]
                        da_anterior = False
                elif tecla in (13, 10, ord(" ")) and (coletes or negativo):  # aceitar (sem caixa: só no sem_colete)
                    cv2.imwrite(str(DADOS / "images" / split / f"{nome}.jpg"), frame)
                    (DADOS / "labels" / split / f"{nome}.txt").write_text(
                        "\n".join(linha_yolo(c, cls_colete[0], w, h) for c in coletes), encoding="utf-8")
                    anterior = coletes
                    aceitas += 1
                    break
                elif tecla == ord("d"):
                    descartadas += 1
                    break
                elif tecla in (ord("q"), 27):
                    sair = True
                    break
            if sair:
                break
            vistas.add(nome)
            with VISTAS.open("a", encoding="utf-8") as f:
                f.write(nome + "\n")

    cv2.destroyAllWindows()
    escrever_yaml_treino(modelo.names)
    total = {s: len(list((DADOS / "images" / s).glob("*.jpg"))) for s in ("train", "val")}
    print(f"\nNesta sessão: {aceitas} aceitas, {descartadas} descartadas.")
    print(f"dados_colete/: {total['train']} fotos de treino, {total['val']} de validação. dados_treino.yaml atualizado.")
    if not sair:
        print("Todos os vídeos revisados. Treine com:")
        print("  python treinar.py --dados dados_treino.yaml --modelo-base modelos/epi.pt --epocas 50")


if __name__ == "__main__":
    etapa, epi, fonte = ler_argumentos(sys.argv[1:])
    if etapa == "gravar":
        gravar(epi, fonte)
    elif etapa == "revisar":
        revisar()
    else:
        sys.exit(__doc__)
