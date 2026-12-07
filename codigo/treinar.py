"""
Treina o modelo YOLO de detecção de EPI, com painel de progresso e métricas (Windows).

Por padrão re-treina o modelo atual (modelos/yolo26s_epi.pt) com o dataset
dados/datasets/dados_treino.yaml (original + fotos de boné, colete e capacete do coleta.py).

Exemplos:
    python codigo/treinar.py --epocas 50                      # re-treino padrão
    python codigo/treinar.py --modelo-base yolo26s.pt         # do zero, a partir do yolo26s (modelos/)
    python codigo/treinar.py --dados meu_dataset/data.yaml    # seu próprio dataset (ex.: exportado do Roboflow)
    python codigo/treinar.py --retomar                        # continua um treino interrompido
    python codigo/treinar.py --log-completo                   # mostra também o log original do YOLO

No fim o melhor modelo vai para modelos/yolo26s_epi.pt (o que estava lá vira
modelos/yolo26s_epi_backup.pt), aparecem as métricas comparadas com o modelo base e
os erros nas fotos de cada coleta, e um relatório é salvo em dados/treinos/<nome>/relatorio.md.
"""

import argparse
import os
import re
import shutil
import sys
import time
from pathlib import Path

# Silencia o log padrão do YOLO (precisa vir antes de importar o ultralytics).
if "--log-completo" not in sys.argv:
    os.environ.setdefault("YOLO_VERBOSE", "False")

from detectar_epi import (EXT_IMAGEM, DATASETS, MODELO_EPI, MODELO_EPI_BACKUP, RAIZ, TREINOS,  # noqa: E402
                          YAML_TREINO, categoria_da_classe, escolher_dispositivo, ids_da_categoria)

# ---- Visual do terminal ---------------------------------------------------------- #
os.system("")  # liga as cores ANSI no console do Windows
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(errors="replace")  # caractere que o console não mostra vira "?" em vez de erro
    except Exception:
        pass

# Sem cor quando a saída vai para arquivo/pipe ou quando o usuário define NO_COLOR.
_COR = sys.stdout.isatty() and "NO_COLOR" not in os.environ


def _c(codigo):
    """Função que pinta um texto com o código ANSI dado (ou só converte para str, sem cor)."""
    return (lambda t: f"\033[{codigo}m{t}\033[0m") if _COR else (lambda t: str(t))


negrito, fraco = _c("1"), _c("2")
verde, amarelo, vermelho, ciano, magenta = _c("32"), _c("33"), _c("31"), _c("36"), _c("35")
LARG = 76  # largura das caixas e linhas do painel


def _cor_da_nota(v):
    """Verde a partir de 0.85, amarelo a partir de 0.6, vermelho abaixo."""
    return verde if v >= 0.85 else amarelo if v >= 0.6 else vermelho


def titulo(texto):
    print()
    print(ciano("╭" + "─" * (LARG - 2) + "╮"))
    print(ciano("│") + negrito(f" {texto}".ljust(LARG - 2)) + ciano("│"))
    print(ciano("╰" + "─" * (LARG - 2) + "╯"))


def linha_info(rotulo, valor):
    print(f"  {fraco(rotulo.ljust(16))} {valor}")


def barra(valor, largura=20):
    """Barra de 0 a 1 colorida pela nota (ex.: ████████░░)."""
    valor = max(0.0, min(1.0, float(valor)))
    cheio = int(round(valor * largura))
    return _cor_da_nota(valor)("█" * cheio) + fraco("░" * (largura - cheio))


def cor_valor(v):
    return _cor_da_nota(v)(f"{v:.3f}")


def delta(novo, antigo):
    """Diferença novo - antigo: verde se melhorou, vermelho se piorou, apagada se ~igual."""
    if antigo is None:
        return fraco("   -  ")
    d = novo - antigo
    t = f"{d:+.3f}"
    if abs(d) < 0.005:
        return fraco(t)
    return verde(t) if d > 0 else vermelho(t)


def duracao(seg):
    h, r = divmod(int(seg), 3600)
    m, s = divmod(r, 60)
    return f"{h}h{m:02d}m" if h else f"{m:02d}:{s:02d}"


def _sem_cor(texto):
    return re.sub(r"\033\[[0-9;]*m", "", texto)


# ---- Progresso do treino (callbacks do YOLO) ------------------------------------- #
class Painel:
    """Barra de progresso por época e uma linha de resumo ao fim de cada uma.

    O YOLO chama estes métodos nos eventos do treino (ver registrar)."""

    def __init__(self, silencioso):
        self.silencioso = silencioso  # se False, o log original do YOLO também aparece
        self.t0 = self.t_epoca = time.time()
        self.lote = 0
        self.melhor = None         # melhor fitness até agora
        self.sem_melhorar = 0      # épocas seguidas sem superar o melhor
        self.mediu_epoca = False

    def registrar(self, modelo):
        for evento, fn in (("on_train_start", self.inicio), ("on_train_epoch_start", self.epoca_inicio),
                           ("on_train_batch_end", self.lote_fim), ("on_train_epoch_end", self.validando),
                           ("on_fit_epoch_end", self.epoca_fim)):
            modelo.add_callback(evento, self._seguro(fn))

    @staticmethod
    def _seguro(fn):
        def f(trainer):
            try:
                fn(trainer)
            except Exception as e:  # o painel nunca pode derrubar o treino
                print(fraco(f"\n  (painel: {e})"))
        return f

    def inicio(self, tr):
        self.t0 = time.time()
        n_treino = len(tr.train_loader.dataset)
        n_val = len(tr.test_loader.dataset) if getattr(tr, "test_loader", None) else 0
        titulo("Treinando")
        linha_info("Imagens", f"{negrito(n_treino)} treino · {negrito(n_val)} validação")
        linha_info("Lotes", f"{len(tr.train_loader)} por época · lote de {tr.batch_size}")
        linha_info("Épocas", f"até {tr.epochs} (para antes se passar {tr.args.patience} sem melhorar)")
        print()
        print(fraco("  época      loss   precisão  recall   mAP50  mAP50-95   tempo   faltam"))
        print(fraco("  " + "─" * (LARG - 4)))

    def epoca_inicio(self, tr):
        self.t_epoca = time.time()
        self.lote = 0

    def _loss(self, tr):
        """Soma das perdas da época (caixa + classe + ...)."""
        tl = getattr(tr, "tloss", None)
        if tl is None:
            return float("nan")
        valores = tl.values() if isinstance(tl, dict) else tl  # dict nas versões novas do YOLO
        return float(sum(float(v.sum()) if hasattr(v, "sum") else float(v) for v in valores))

    def lote_fim(self, tr):
        self.lote += 1
        if not self.silencioso:
            return
        frac = self.lote / max(len(tr.train_loader), 1)
        n = int(frac * 24)
        # "\r" reescreve a mesma linha: a barra anda sem encher o terminal
        print(f"\r  {tr.epoch + 1:>3}/{tr.epochs:<4} {ciano('━' * n)}{fraco('─' * (24 - n))} "
              f"{frac:4.0%}  loss {self._loss(tr):.3f}  {duracao(time.time() - self.t_epoca)}   ",
              end="", flush=True)

    def validando(self, tr):
        if self.silencioso:
            print(f"\r  {tr.epoch + 1:>3}/{tr.epochs:<4} {fraco('validando...'):<60}", end="", flush=True)

    def epoca_fim(self, tr):
        if self.mediu_epoca and self.lote == 0:
            return  # validação final do best.pt dispara o evento de novo, sem treinar: ignora
        feitas = tr.epoch + 1
        m = tr.metrics or {}
        p, r = m.get("metrics/precision(B)", 0.0), m.get("metrics/recall(B)", 0.0)
        m50, m5095 = m.get("metrics/mAP50(B)", 0.0), m.get("metrics/mAP50-95(B)", 0.0)
        fit = tr.fitness if tr.fitness is not None else m5095  # o YOLO escolhe o best.pt por isto

        novo_melhor = self.melhor is None or fit > self.melhor
        if novo_melhor:
            self.melhor, self.sem_melhorar = fit, 0
        else:
            self.sem_melhorar += 1

        agora = time.time()
        t_ep = agora - self.t_epoca
        faltam = (agora - self.t0) / feitas * (tr.epochs - feitas)  # média por época x épocas restantes
        self.mediu_epoca = True
        self.lote = 0
        marca = verde(" ★ melhor") if novo_melhor else fraco(f"  ({self.sem_melhorar} sem melhorar)")
        print(f"\r  {feitas:>3}/{tr.epochs:<4} {self._loss(tr):7.3f}   {cor_valor(p)}   {cor_valor(r)}   "
              f"{cor_valor(m50)}   {cor_valor(m5095)}   {duracao(t_ep):>6}  {duracao(faltam):>6}{marca}")


# ---- Métricas finais ------------------------------------------------------------- #
def validar(caminho, dados, imgsz, dispositivo, pasta):
    """Valida um modelo no dataset. Devolve (nomes das classes, métricas gerais, métricas por classe)."""
    from ultralytics import YOLO
    modelo = YOLO(str(caminho))
    m = modelo.val(data=dados, imgsz=imgsz, device=dispositivo, verbose=False, plots=False,
                   project=str(pasta.resolve()), name="val", exist_ok=True)
    por_classe = {r["Class"]: r for r in m.summary()}
    geral = {"P": m.box.mp, "R": m.box.mr, "mAP50": m.box.map50, "mAP50-95": m.box.map}
    return modelo.names, geral, por_classe


def contar_erros(caminho, pasta_imgs, item, modo, dispositivo, filtro=None, conf=0.40):
    """Fotos de uma coleta em que o modelo erra o item (capacete, colete). Devolve (erros, total).
    Na coleta "errado", erro = foto em que o item ainda é visto; na "certo", = item não encontrado.
    filtro(nome_do_arquivo) escolhe quais fotos entram (ex.: só as sem colete)."""
    from ultralytics import YOLO
    imgs = sorted(p for p in Path(pasta_imgs).iterdir() if p.suffix.lower() in EXT_IMAGEM
                  and (filtro is None or filtro(p.name)))
    if not imgs:
        return None
    modelo = YOLO(str(caminho))
    classes = ids_da_categoria(modelo.names, item)
    if not classes:
        return None
    com_item = 0
    for p in imgs:  # uma por vez: uma lista inteira viraria um único lote gigante na memória
        r = modelo.predict(str(p), conf=conf, classes=classes, device=dispositivo, verbose=False)[0]
        com_item += int(r.boxes is not None and len(r.boxes) > 0)
    return (com_item if modo == "errado" else len(imgs) - com_item), len(imgs)


def tabela_classes(nomes, por_classe, antes):
    """Imprime a tabela por classe e devolve as mesmas linhas em Markdown, para o relatório."""
    print(fraco("  classe          objetos  precisão  recall   mAP50   mAP50-95   vs. antes"))
    print(fraco("  " + "─" * (LARG - 4)))
    linhas_md = []
    for _, nome in sorted(nomes.items()):
        r = por_classe.get(nome)
        if r is None:
            continue
        usada = categoria_da_classe(nome) is not None  # classe que o detectar_epi.py usa
        ant = antes.get(nome, {}).get("mAP50-95") if antes else None
        rotulo = negrito(f"{nome:<14}") if usada else fraco(f"{nome:<14}")
        valores = (f"{r['Instances']:>7}   {cor_valor(r['Box-P'])}   {cor_valor(r['Box-R'])}   "
                   f"{cor_valor(r['mAP50'])}   {cor_valor(r['mAP50-95'])}    {delta(r['mAP50-95'], ant)}")
        print(f"  {rotulo}  {valores if usada else fraco(_sem_cor(valores))}")
        d = f"{r['mAP50-95'] - ant:+.3f}" if ant is not None else "-"
        linhas_md.append(f"| {nome}{' (usada)' if usada else ''} | {r['Instances']} | {r['Box-P']:.3f} | "
                         f"{r['Box-R']:.3f} | {r['mAP50']:.3f} | {r['mAP50-95']:.3f} | {d} |")
    return linhas_md


METRICAS = (("P", "Precisão"), ("R", "Recall"), ("mAP50", "mAP50"), ("mAP50-95", "mAP50-95"))


def relatorio_md(caminho, args, disp_nome, duracao_total, geral, geral_antes, linhas_md, confusoes):
    def lin(chave, nome):
        a = f"{geral_antes[chave]:.3f}" if geral_antes else "-"
        d = f"{geral[chave] - geral_antes[chave]:+.3f}" if geral_antes else "-"
        return f"| {nome} | {a} | {geral[chave]:.3f} | {d} |"

    texto = [
        "# Relatório de treino", "",
        f"- Data: {time.strftime('%d/%m/%Y %H:%M')}",
        f"- Dataset: `{args.dados}`",
        f"- Modelo base: `{args.modelo_base}`",
        f"- Épocas pedidas: {args.epocas} · imgsz {args.imgsz} · lote {getattr(args, 'lote_real', args.batch)}",
        f"- Dispositivo: {disp_nome}",
        f"- Duração: {duracao_total}", "",
        "## Métricas gerais (validação)", "",
        "| Métrica | Antes | Depois | Diferença |", "|---|---|---|---|",
        *(lin(chave, nome) for chave, nome in METRICAS), "",
        "## Por classe", "",
        "| Classe | Objetos | Precisão | Recall | mAP50 | mAP50-95 | Δ mAP50-95 |", "|---|---|---|---|---|---|---|",
        *linhas_md,
    ]
    for c in confusoes:
        texto += ["", f"## {c['titulo']} (fotos de validação)", ""]
        if c.get("antes"):
            e, n = c["antes"]
            texto.append(f"- Antes: {e} de {n} fotos {c['erro']} ({e / n:.0%})")
        e, n = c["depois"]
        texto.append(f"- Depois: {e} de {n} fotos {c['erro']} ({e / n:.0%})")
    texto += [
        "", "## Gráficos", "", "Na pasta do treino:", "",
        "- `results.png`: curvas de loss e métricas por época",
        "- `confusion_matrix.png`: o que o modelo confunde com o quê",
        "- `BoxPR_curve.png`: precisão x recall por classe",
        "- `val_batch0_pred.jpg`: exemplos de detecção na validação", "",
        "## O que cada métrica significa", "",
        "- **Precisão**: das caixas que o modelo desenhou, quantas estavam certas (poucos alarmes falsos).",
        "- **Recall**: dos EPIs que existiam nas fotos, quantos o modelo achou (poucos EPIs perdidos).",
        "- **mAP50**: qualidade geral da detecção, aceitando caixas com 50% de sobreposição.",
        "- **mAP50-95**: igual, mas exige caixas mais justas. É a métrica mais rígida.", "",
    ]
    caminho.write_text("\n".join(texto), encoding="utf-8")


# ---- Principal ------------------------------------------------------------------- #
def _ler_argumentos():
    ap = argparse.ArgumentParser(description="Treino do modelo de EPI com YOLO")
    ap.add_argument("--modelo-base", default=str(MODELO_EPI),
                    help="pesos iniciais (padrão: modelos/yolo26s_epi.pt, o modelo atual). "
                         "Nome solto (ex.: yolo26s.pt) é procurado em modelos/")
    ap.add_argument("--dados", default=str(YAML_TREINO),
                    help="YAML do dataset (padrão: dados/datasets/dados_treino.yaml)")
    ap.add_argument("--epocas", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=float, default=0.8,
                    help="abaixo de 1 = fração da VRAM (0.8 = o YOLO escolhe o lote que usa ~80%% da placa); "
                         "1 ou mais = lote fixo (ex.: 8)")
    ap.add_argument("--paciencia", type=int, default=25, help="para antes se não melhorar por N épocas")
    ap.add_argument("--dispositivo", default=None, help="'cpu' ou '0' (NVIDIA). Padrão: automático")
    # RTX 5060: 0 workers = pico de 3,6 GB de RAM, 2 = 8,8 GB; com 0 fica só ~7% mais lento.
    ap.add_argument("--workers", type=int, default=0,
                    help="processos extras que preparam as fotos. 0 (padrão) = menos RAM (~3,6 GB); "
                         "cada worker soma ~1 GB no treino e ~2 GB na validação")
    ap.add_argument("--nome", default="epi", help="nome da pasta do treino em dados/treinos/")
    ap.add_argument("--retomar", action="store_true", help="retoma o último treino com este --nome")
    ap.add_argument("--log-completo", action="store_true", help="mostra também o log original do YOLO")
    return ap.parse_args()


# Coletas testadas no fim: (pasta em datasets/, item, modo, título, como o erro é descrito, filtro).
# "sem_colete__*" são os exemplos negativos (pessoa sem colete) da coleta de colete.
COLETAS = (
    ("bone", "capacete", "errado", "Boné confundido com capacete", "marcadas como capacete", None),
    ("colete", "colete", "certo", "Colete padrão não encontrado", "sem colete detectado",
     lambda nome: not nome.startswith("sem_colete__")),
    ("colete", "colete", "errado", "Colete visto em quem está sem", "marcadas com colete",
     lambda nome: nome.startswith("sem_colete__")),
)


def main():
    args = _ler_argumentos()
    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit("Instale as dependências primeiro:  pip install -r requirements.txt")

    # ----- dispositivo e modelo base --------------------------------------- #
    if args.dispositivo:
        dispositivo = disp_nome = args.dispositivo
    else:
        perfil = escolher_dispositivo(True, "\n[AVISO] Nenhuma GPU NVIDIA encontrada, treinando na CPU. "
                                            "Vai funcionar, mas é lento.\n"
                                            "        Para um teste rápido use --epocas 20. Para usar a GPU "
                                            "(RTX série 40 ou 50),\n        instale com:  ", cor=amarelo)
        dispositivo, disp_nome = perfil["dispositivo"], perfil["nome"]
    pasta_treino = TREINOS / args.nome
    base = Path(args.modelo_base)
    if not base.exists() and (RAIZ / "modelos" / base.name).exists():  # "yolo26s.pt" -> modelos/yolo26s.pt
        base = RAIZ / "modelos" / base.name

    titulo("Detector de EPI · Treino do modelo")
    linha_info("Dataset", args.dados)
    linha_info("Modelo base", args.modelo_base if not args.retomar else f"retomando {pasta_treino}")
    linha_info("Dispositivo", disp_nome)
    linha_info("Imagem", f"{args.imgsz}px · " + (f"lote automático (~{args.batch:.0%} da VRAM)" if args.batch < 1
                                                  else f"lote {int(args.batch)}"))
    linha_info("Saída", f"{pasta_treino}/  →  modelos/{MODELO_EPI.name}")

    # ----- treino ----------------------------------------------------------- #
    painel = Painel(silencioso=not args.log_completo)
    t_inicio = time.time()
    try:
        if args.retomar:  # continua do last.pt, com os mesmos argumentos do treino original
            ultimo = pasta_treino / "weights" / "last.pt"
            if not ultimo.exists():
                sys.exit(f"Não achei {ultimo} para retomar.")
            modelo = YOLO(str(ultimo))
            painel.registrar(modelo)
            modelo.train(resume=True)
        else:
            modelo = YOLO(str(base))
            painel.registrar(modelo)
            modelo.train(data=args.dados, epochs=args.epocas, imgsz=args.imgsz,
                         batch=args.batch if args.batch < 1 else int(args.batch),  # fração da VRAM ou lote fixo
                         patience=args.paciencia, device=dispositivo, workers=args.workers,
                         cache=False,  # não guarda o dataset na RAM
                         project=str(TREINOS), name=args.nome, exist_ok=True, plots=True)
    except KeyboardInterrupt:
        print(amarelo("\n\nTreino interrompido. Para continuar de onde parou:"))
        print(f"  python codigo/treinar.py --nome {args.nome} --retomar")
        sys.exit(1)
    duracao_total = duracao(time.time() - t_inicio)
    trainer = getattr(modelo, "trainer", None)
    if trainer:  # lote escolhido de fato (no automático, pela fração da VRAM)
        args.lote_real = trainer.batch_size
    melhor = Path(trainer.best) if trainer else pasta_treino / "weights" / "best.pt"
    if not melhor.exists():
        sys.exit(f"Treino terminou mas não encontrei o best.pt. Veja a pasta {TREINOS}.")

    # ----- avaliação: modelo base (antes) x modelo novo (depois) ------------ #
    titulo("Avaliando")
    print(fraco("  validando o modelo novo..."))
    nomes, geral, por_classe = validar(melhor, args.dados, args.imgsz, dispositivo, pasta_treino / "_avaliacao")

    # só compara com o base se ele tiver as mesmas classes (senão a comparação não faz sentido)
    geral_antes, antes = None, None
    if base.exists() and not args.retomar:
        try:
            if dict(YOLO(str(base)).names) == dict(nomes):
                print(fraco(f"  validando o modelo base ({base.name}) para comparar..."))
                _, geral_antes, antes = validar(base, args.dados, args.imgsz, dispositivo,
                                                pasta_treino / "_avaliacao_base")
        except Exception as e:
            print(fraco(f"  (não deu para validar o modelo base: {e})"))

    # fotos coletadas: em quantas o modelo ainda erra
    confusoes = []
    for pasta, item, modo, titulo_c, erro, filtro in COLETAS:
        pasta_val = DATASETS / pasta / "images" / "val"
        if not pasta_val.is_dir():
            continue
        print(fraco(f"  testando fotos de datasets/{pasta}..."))
        depois = contar_erros(melhor, pasta_val, item, modo, dispositivo, filtro)
        if not depois:
            continue
        c = {"titulo": titulo_c, "erro": erro, "depois": depois}
        if geral_antes is not None:
            c["antes"] = contar_erros(base, pasta_val, item, modo, dispositivo, filtro)
        confusoes.append(c)

    # ----- copia o modelo para modelos/yolo26s_epi.pt ---------------------- #
    MODELO_EPI.parent.mkdir(exist_ok=True)
    anterior = None
    if MODELO_EPI.exists():  # guarda o modelo anterior para poder voltar (substitui o backup antigo)
        anterior = MODELO_EPI_BACKUP
        shutil.copy(MODELO_EPI, anterior)
    shutil.copy(melhor, MODELO_EPI)

    # ----- resultado -------------------------------------------------------- #
    titulo(f"Resultado · treino concluído em {duracao_total}")
    print(negrito("  Resumo geral") + fraco("  (validação)") + "\n")
    for chave, rotulo in METRICAS:
        ant = geral_antes[chave] if geral_antes else None
        extra = f"   antes {ant:.3f}  {delta(geral[chave], ant)}" if ant is not None else ""
        print(f"  {rotulo:<10} {barra(geral[chave])}  {cor_valor(geral[chave])}{extra}")

    print("\n" + negrito("  Por classe") + fraco("  (em negrito: classes usadas pelo detector)") + "\n")
    linhas_md = tabela_classes(nomes, por_classe, antes)

    for c in confusoes:
        print("\n" + negrito(f"  {c['titulo']}") + fraco("  (fotos coletadas da validação)") + "\n")
        e, n = c["depois"]
        if c.get("antes"):
            ea, na = c["antes"]
            print(f"  antes   {barra(1 - ea / na)}  {ea} de {na} fotos {c['erro']}")
        print(f"  depois  {barra(1 - e / n)}  {negrito(e)} de {n} fotos {c['erro']}")

    rel = pasta_treino / "relatorio.md"
    relatorio_md(rel, args, disp_nome, duracao_total, geral, geral_antes, linhas_md, confusoes)

    print("\n" + fraco("  " + "─" * (LARG - 4)))
    linha_info("Modelo novo", verde(str(MODELO_EPI.resolve())))
    if anterior:
        linha_info("Backup", f"{anterior}  (modelo anterior)")
    linha_info("Relatório", str(rel.resolve()))
    linha_info("Gráficos", str(pasta_treino.resolve()))
    print("\n" + fraco("  Precisão = poucos alarmes falsos · Recall = poucos EPIs perdidos · mAP = qualidade geral"))
    print(f"\n  Agora rode:  {negrito('python codigo/detectar_epi.py')}\n")


if __name__ == "__main__":
    main()
