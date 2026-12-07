"""
Coleta de EPI (colete padrão ou capacete) para re-treinar o modelo.

    python codigo/coleta.py gravar [colete|capacete] [camera]   # 1. grava vídeos curtos por cenário
    python codigo/coleta.py revisar [colete|capacete]           # 2. o modelo sugere a caixa e você confere

O EPI padrão é o colete (verde-limão com faixas refletivas). A câmera padrão é a 0
(outra câmera: python codigo/coleta.py gravar capacete 1).

Os vídeos ficam em dados/coleta/<epi>/videos e as fotos aceitas em dados/datasets/<epi>/.
Cada foto salva leva as caixas do capacete e do colete. Nenhuma foto entra no dataset
sem você ver. Treino e validação são separados POR VÍDEO (o 1º vídeo com fotos de cada
cenário vai para o treino; os seguintes, para a validação até ela ter ~25%), então a
validação nunca tem fotos quase iguais às de treino.

Depois (usa dados/datasets/dados_treino.yaml e modelos/yolo26s_epi.pt por padrão):
    python codigo/treinar.py --epocas 50
"""

import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from detectar_epi import (AMARELO, AZUL, CINZA, COLETA, DATASETS, MODELO_EPI, VERDE, VERMELHO, YAML_TREINO,
                          YOLO26S, abrir_captura, ids_da_categoria, texto_com_fundo)

EPIS = {
    "colete": {
        "videos": COLETA / "colete" / "videos",       # vídeos gravados (fora do git)
        "vistas": COLETA / "colete" / "vistas.txt",   # fotos já revisadas (aceitas ou descartadas)
        "dados": DATASETS / "colete",                 # dataset final, formato YOLO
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
        "videos": COLETA / "capacete" / "videos",
        "vistas": COLETA / "capacete" / "vistas.txt",
        "dados": DATASETS / "capacete",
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
CONF_CAPACETE = 0.02   # o modelo atual quase não acha o capacete de costas
DETECTOR_PESSOA = YOLO26S  # acha a pessoa para o recorte ampliado
CONF_PESSOA = 0.30
CONF_OPCIONAL = 0.25   # o EPI opcional não é conferido na revisão: só sugere caixa confiante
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


def escrever_yaml_treino(nomes, destino=YAML_TREINO):
    """dados_treino.yaml: dataset original + fotos de boné, do colete padrão e do capacete.
    Os caminhos são relativos à pasta do yaml. Só entra pasta com foto: o git não guarda
    pasta vazia e o YOLO recusa o treino se um caminho não existir."""
    base = Path(destino).resolve().parent

    def com_fotos(split):
        return [f"  - {p}/images/{split}" for p in ("bone", "colete", "capacete")
                if any((base / p / "images" / split).glob("*.jpg"))]
    linhas = ["# dataset de treino: original + fotos coletadas", "train:", "  - original/train/images"]
    linhas += com_fotos("train")
    linhas += ["val:", "  - original/valid/images"]
    linhas += com_fotos("val")
    linhas += [f"nc: {len(nomes)}", f"names: {[nomes[i] for i in sorted(nomes)]}"]
    Path(destino).write_text("\n".join(linhas) + "\n", encoding="utf-8")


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
    print(f"Próximo passo:  python codigo/coleta.py revisar {epi}")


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


def filtrar(r, cls_alvo, conf, cls_confundidas=(), dx=0, dy=0):
    """[(x1, y1, x2, y2, conf)] das caixas da classe alvo num resultado do modelo; dx/dy levam o recorte de volta à foto.
    Só entram caixas com conf >= conf; as classes confundidas, só com conf >= CONF_CONFUNDIDAS."""
    return [(x1 + dx, y1 + dy, x2 + dx, y2 + dy, cf)
            for (x1, y1, x2, y2), cl, cf in zip(r.boxes.xyxy.tolist(), r.boxes.cls.int().tolist(), r.boxes.conf.tolist())
            if (cl in cls_alvo and cf >= conf) or (cl in cls_confundidas and cf >= max(conf, CONF_CONFUNDIDAS))]


def sugerir(modelo, detector_pessoa, frame, ids, cls_confundidas, confs=None):
    """Caixas sugeridas por categoria: {"capacete": [(x1, y1, x2, y2)], "colete": [...]}.
    Roda o modelo na foto inteira (uma vez) e também num recorte ampliado de cada pessoa: de longe
    ou de lado, o EPI fica pequeno demais e o modelo só o acha no recorte.
    confs: confiança mínima de cada categoria (padrão: CONF_CAPACETE e CONF_COLETE)."""
    confs = confs or {"capacete": CONF_CAPACETE, "colete": CONF_COLETE}
    h, w = frame.shape[:2]
    pessoas = detector_pessoa.predict(frame, conf=CONF_PESSOA, classes=[0], verbose=False)[0].boxes.xyxy.tolist()
    inteira = modelo.predict(frame, conf=min(confs.values()), verbose=False)[0]
    resultado = {}
    for cat, conf in confs.items():
        confundidas = cls_confundidas if cat == "colete" else ()  # as confundidas são só de colete
        candidatas = filtrar(inteira, ids[cat], conf, confundidas)
        for pessoa in pessoas:
            a, b, c, d = recorte(pessoa, cat, w, h)
            r = modelo.predict(frame[b:d, a:c], conf=conf, verbose=False)[0]
            candidatas += filtrar(r, ids[cat], conf, confundidas, a, b)
        # a mesma caixa achada na foto e no recorte: fica a mais confiante
        escolhidas = []
        for c in sorted(candidatas, key=lambda c: -c[4]):
            if all(iou(c, e) < 0.3 for e in escolhidas):
                escolhidas.append(c)
        caixas = [c[:4] for c in escolhidas]
        resultado[cat] = juntar_caixas(caixas) if cat == "colete" else caixas
    return resultado


def revisar(epi):
    cfg = EPIS[epi]
    VIDEOS, VISTAS, DADOS, NEGATIVO = cfg["videos"], cfg["vistas"], cfg["dados"], cfg["negativo"]
    videos = sorted(VIDEOS.glob("*.mp4")) if VIDEOS.is_dir() else []
    if not videos:
        sys.exit(f"Nenhum vídeo gravado. Rode antes:  python codigo/coleta.py gravar {epi}")
    vistas = set(VISTAS.read_text(encoding="utf-8").split()) if VISTAS.exists() else set()

    from ultralytics import YOLO
    modelo = YOLO(str(MODELO_EPI))
    ids = {cat: ids_da_categoria(modelo.names, cat) for cat in ("capacete", "colete")}
    for cat, lista in ids.items():
        if not lista:
            sys.exit(f"O modelo {MODELO_EPI.name} não tem classe de {cat}. Use um modelo treinado com capacete e colete.")
    cls = {cat: lista[0] for cat, lista in ids.items()}  # classe gravada no rótulo de cada categoria
    cls_confundidas = [i for i, n in modelo.names.items() if n in CONFUNDIDAS]
    detector_pessoa = YOLO(str(DETECTOR_PESSOA))
    for split in ("train", "val"):
        (DADOS / "images" / split).mkdir(parents=True, exist_ok=True)
        (DADOS / "labels" / split).mkdir(parents=True, exist_ok=True)

    janela = f"Revisar {epi}"
    outro = "colete" if epi == "capacete" else "capacete"  # o EPI opcional deste modo
    ajuda = f"ENTER=aceitar  r=redesenhar  x=apagar {outro}  d=descartar  q=sair"
    cores = {"capacete": AZUL, "colete": VERDE}
    confs = {epi: CONF_CAPACETE if epi == "capacete" else CONF_COLETE, outro: CONF_OPCIONAL}
    print(f"\n{ajuda}")
    print("Caixa boa = justa no EPI (colete: do ombro até a barra; capacete: só o capacete, sem o rosto).")
    print("Capacete em azul, colete em verde. O EPI do modo é obrigatório; o outro é opcional.\n")
    aceitas = descartadas = 0
    sair = False
    for video in videos:
        if sair:
            break
        negativo = cenario(video.stem) == NEGATIVO
        split = split_do_video(video.stem, DADOS)
        anterior = []  # caixas do EPI do modo na última foto aceita deste vídeo
        for n, frame in fotos_do_video(video):
            nome = f"{video.stem}__{n:06d}"  # começa pelo cenário: sem_...__ = exemplo negativo
            if nome in vistas:
                continue
            h, w = frame.shape[:2]
            escala = min(1.0, 1280 / w, 720 / h)
            caixas = sugerir(modelo, detector_pessoa, frame, ids, cls_confundidas, confs)
            da_anterior = False
            if negativo:
                caixas[epi] = []  # no negativo o EPI do modo nunca recebe caixa
            elif not caixas[epi] and anterior:  # nada achado: sugere a caixa da foto anterior
                caixas[epi], da_anterior = anterior, True
            aviso = ""
            while True:
                tela = cv2.resize(frame, None, fx=escala, fy=escala)
                for cat in ("capacete", "colete"):
                    cor = AMARELO if da_anterior and cat == epi else cores[cat]
                    for x1, y1, x2, y2 in caixas[cat]:
                        cv2.rectangle(tela, (int(x1 * escala), int(y1 * escala)), (int(x2 * escala), int(y2 * escala)), cor, 3)
                topo = f"{video.stem} [{split}]"
                if negativo:
                    topo += f"  SEM {epi.upper()}: aceite sem caixa de {epi} ({epi} fora da imagem)"
                if aviso:
                    topo += "  " + aviso
                    aviso = ""
                if da_anterior:
                    topo += "  AMARELA = caixa da foto anterior: confira"
                elif not pode_aceitar(caixas, epi, negativo):
                    topo += f"  {epi} nao achado: aperte r (desenhar) ou d (descartar)"
                texto_com_fundo(tela, topo, (10, 28), AMARELO, escala=0.6)
                texto_com_fundo(tela, ajuda, (10, tela.shape[0] - 12), AMARELO, escala=0.5)
                cv2.imshow(janela, tela)
                tecla = cv2.waitKey(0) & 0xFF
                if tecla == ord("r"):
                    pergunta = tela.copy()
                    cv2.rectangle(pergunta, (0, 0), (pergunta.shape[1], 44), (0, 0, 0), -1)
                    texto_com_fundo(pergunta, "redesenhar: c=capacete  v=colete  ESC=voltar", (10, 28), AMARELO, escala=0.6)
                    cv2.imshow(janela, pergunta)
                    escolha = cv2.waitKey(0) & 0xFF
                    cat = {ord("c"): "capacete", ord("v"): "colete"}.get(escolha)
                    if negativo and cat == epi:  # no negativo o EPI do modo não aceita caixa
                        aviso = f"SEM {epi.upper()}: nao desenhe {epi}"
                    if cat is None or (negativo and cat == epi):
                        continue
                    desenhadas = cv2.selectROIs(janela, cv2.resize(frame, None, fx=escala, fy=escala), showCrosshair=False)
                    if len(desenhadas):  # ESC sem desenhar nada mantém a sugestão
                        caixas[cat] = [(x / escala, y / escala, (x + bw) / escala, (y + bh) / escala)
                                       for x, y, bw, bh in desenhadas]
                        if cat == epi:
                            da_anterior = False
                elif tecla == ord("x"):  # apaga as caixas do EPI opcional (sugestão errada)
                    caixas[outro] = []
                elif tecla in (13, 10, ord(" ")) and pode_aceitar(caixas, epi, negativo):
                    cv2.imwrite(str(DADOS / "images" / split / f"{nome}.jpg"), frame)
                    (DADOS / "labels" / split / f"{nome}.txt").write_text(
                        linhas_rotulo(caixas, cls, w, h, epi, negativo), encoding="utf-8")
                    anterior = caixas[epi]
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
    print(f"dados/datasets/{DADOS.name}/: {total['train']} fotos de treino, {total['val']} de validação. "
          "dados/datasets/dados_treino.yaml atualizado.")
    if not sair:
        print("Todos os vídeos revisados. Treine com:")
        print("  python codigo/treinar.py --epocas 50")


if __name__ == "__main__":
    etapa, epi, fonte = ler_argumentos(sys.argv[1:])
    if etapa == "gravar":
        gravar(epi, fonte)
    elif etapa == "revisar":
        revisar(epi)
    else:
        sys.exit(__doc__)
