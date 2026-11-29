# Coleta do capacete no `coleta.py` — Plano de implementação

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `python coleta.py gravar capacete` / `revisar capacete` grava e rotula o capacete branco (e o colete, quando aparece) para re-treinar o `epi.pt`.

**Architecture:** um dicionário `EPIS` no topo do `coleta.py` guarda o que muda por EPI (pastas, cenários, negativo, recorte). As funções que hoje usam as globais `VIDEOS`/`DADOS`/`CENARIOS` passam a receber o EPI. A revisão sugere e salva sempre as duas classes (capacete e colete). As partes puras (argumentos, split, recorte, rótulo, aceitar, yaml) ganham testes com pytest. A tela é conferida à mão.

**Tech Stack:** Python, OpenCV, Ultralytics YOLO, pytest (novo, só para desenvolvimento).

**Spec:** `docs/superpowers/specs/2026-11-28-coleta-capacete-design.md`

## Global Constraints
- Sem argumento de EPI = `colete`. `python coleta.py gravar 1` continua sendo colete com a câmera 1 (um número é sempre a câmera).
- Cenários do capacete, nesta ordem: `frente`, `costas`, `lado`, `cabeca_baixa`, `pouca_luz`, `sem_capacete`. O negativo é `sem_capacete`.
- Pastas do capacete: vídeos em `coleta_capacete/videos`, revisadas em `coleta_capacete/vistas.txt`, dados em `dados_capacete/`.
- Na tela, a caixa do capacete é `AZUL` e a do colete é `VERDE`. A caixa amarela (repetida da foto anterior) continua `AMARELO`.
- Para aceitar, a foto precisa ter caixa do EPI do modo, menos no cenário negativo. No negativo, o EPI do modo nunca recebe caixa. A caixa do outro EPI é sempre opcional.
- `juntar_caixas` vale só para o colete.
- Não mexer no `detectar_epi.py` nem no `treinar.py`.
- Textos do código e das mensagens em pt-BR, no estilo atual do arquivo.

## Review Focus
- Rodar `python coleta.py revisar colete` sobre os vídeos já revisados: nada pode ser pedido de novo (o `coleta_colete/vistas.txt` continua valendo). Teste: `test_pastas_do_colete_nao_mudaram`.
- `gravar 1` / `gravar capacete 1` / `gravar 1 capacete`: a câmera e o EPI são reconhecidos em qualquer ordem. Teste: `test_ler_argumentos_*`.
- Uma pessoa encostada na borda de cima da foto: o recorte da cabeça não pode sair da imagem (coordenadas negativas). Teste: `test_recorte_cabeca_nao_sai_da_foto`.
- No `sem_capacete` de colete vestido: a foto salva tem só a linha do colete, nenhuma do capacete. Teste: `test_rotulo_negativo_descarta_epi_do_modo`.
- Rótulo vazio quando não tem caixa nenhuma (negativo sem colete): o arquivo `.txt` existe e está vazio. Teste: `test_rotulo_vazio`.

---

### Task 1: Configuração por EPI, argumentos e pastas

**Files:**
- Modify: `coleta.py` (topo: constantes, `cenario`, `split_do_video`, `gravar`, `__main__`)
- Create: `tests/test_coleta.py`
- Create: `requirements-dev.txt` (uma linha: `pytest`)

**Interfaces:**
- Produces:
  - `EPIS: dict[str, dict]`. Chaves `"colete"` e `"capacete"`, cada uma com `videos: Path`, `vistas: Path`, `dados: Path`, `cenarios: list[tuple[str, str]]` e `negativo: str`. Os valores do colete são exatamente os de hoje (`coleta_colete/videos`, `coleta_colete/vistas.txt`, `dados_colete`, os 7 cenários, `sem_colete`).
  - `ler_argumentos(argv: list[str]) -> tuple[str, str, str]` devolve `(etapa, epi, fonte)`. `argv` não inclui o nome do script. Padrões: `epi="colete"`, `fonte="0"`. Um EPI desconhecido sai com `sys.exit` e a mensagem de uso.
  - `split_do_video(video: str, dados: Path) -> str` tem a mesma regra de hoje, só que recebendo a pasta de dados.
  - `gravar(epi: str, fonte: str)` usa `EPIS[epi]` para os cenários e as pastas. O título da janela fica `f"Gravar {epi}"`.

- [ ] **Step 1: Instalar o pytest e escrever os testes que vão falhar**

`venv\Scripts\pip install -r requirements-dev.txt`

```python
# tests/test_coleta.py
import sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import coleta

def test_ler_argumentos_padrao():
    assert coleta.ler_argumentos(["gravar"]) == ("gravar", "colete", "0")

def test_ler_argumentos_camera_sem_epi():
    assert coleta.ler_argumentos(["gravar", "1"]) == ("gravar", "colete", "1")

def test_ler_argumentos_epi_e_camera_em_qualquer_ordem():
    assert coleta.ler_argumentos(["gravar", "capacete", "1"]) == ("gravar", "capacete", "1")
    assert coleta.ler_argumentos(["gravar", "1", "capacete"]) == ("gravar", "capacete", "1")

def test_ler_argumentos_revisar_capacete():
    assert coleta.ler_argumentos(["revisar", "capacete"]) == ("revisar", "capacete", "0")

def test_ler_argumentos_epi_invalido():
    with pytest.raises(SystemExit):
        coleta.ler_argumentos(["gravar", "luva"])

def test_pastas_do_colete_nao_mudaram():
    c = coleta.EPIS["colete"]
    assert c["videos"] == Path("coleta_colete/videos")
    assert c["vistas"] == Path("coleta_colete/vistas.txt")
    assert c["dados"] == Path("dados_colete")
    assert c["negativo"] == "sem_colete"
    assert [n for n, _ in c["cenarios"]] == ["frente", "costas", "lado", "aberto", "bracos", "pouca_luz", "sem_colete"]

def test_cenarios_do_capacete():
    c = coleta.EPIS["capacete"]
    assert [n for n, _ in c["cenarios"]] == ["frente", "costas", "lado", "cabeca_baixa", "pouca_luz", "sem_capacete"]
    assert c["negativo"] == "sem_capacete"
    assert c["dados"] == Path("dados_capacete")

def test_split_do_video(tmp_path):
    for s in ("train", "val"):
        (tmp_path / "images" / s).mkdir(parents=True)
    assert coleta.split_do_video("frente__A", tmp_path) == "train"
    for i in range(4):
        (tmp_path / "images" / "train" / f"frente__A__{i:06d}.jpg").touch()
    assert coleta.split_do_video("frente__A", tmp_path) == "train"   # vídeo já começado
    assert coleta.split_do_video("frente__B", tmp_path) == "val"     # val < 25%
```

- [ ] **Step 2: Rodar e ver falhar**

Run: `venv\Scripts\python -m pytest tests/test_coleta.py -v`
Expected: FAIL (`AttributeError: module 'coleta' has no attribute 'ler_argumentos'` / `EPIS`)

- [ ] **Step 3: Implementar `EPIS`, `ler_argumentos`, `split_do_video(video, dados)` e `gravar(epi, fonte)`**

Tirar as globais `VIDEOS`, `VISTAS`, `DADOS`, `CENARIOS` e `NEGATIVO`. As dicas dos cenários do capacete são: `"de frente, parado e andando"`, `"de costas (o mais importante)"`, `"de lado, os dois lados"`, `"olhando para baixo e para cima"`, `"luz fraca ou contra a janela"` e `"SEM capacete: cabelo ou bone (negativo)"`. Atualizar a docstring do módulo com os novos comandos. Por enquanto, o `revisar` só troca as globais por `EPIS["colete"]`, para continuar funcionando. O `__main__` chama `ler_argumentos(sys.argv[1:])`, e uma etapa vazia ou desconhecida sai com `__doc__`.

- [ ] **Step 4: Rodar e ver passar**

Run: `venv\Scripts\python -m pytest tests/test_coleta.py -v`
Expected: 8 passed

- [ ] **Step 5: Commit**

```bash
git add coleta.py tests/test_coleta.py requirements-dev.txt
git commit -m "refactor: coleta.py com configuração por EPI (colete e capacete)"
```

---

### Task 2: Recorte, rótulo com duas classes e regra de aceitar

**Files:**
- Modify: `coleta.py` (seção 2. revisar, funções puras)
- Modify: `tests/test_coleta.py`

**Interfaces:**
- Consumes: `EPIS` (Task 1).
- Produces:
  - `recorte(pessoa: tuple[float, float, float, float], epi: str, w: int, h: int) -> tuple[int, int, int, int]` devolve `(x1, y1, x2, y2)` dentro da foto. `colete`: igual a hoje (folga de 15% na largura e 5% na altura). `capacete`: folga de 15% na largura; vai de `y1 - 10% da altura` até `y1 + altura/3`.
  - `linhas_rotulo(caixas: dict[str, list], cls: dict[str, int], w: int, h: int, epi: str, negativo: bool) -> str` gera uma linha YOLO (`linha_yolo`) por caixa, primeiro o capacete e depois o colete, separadas por `\n`. Com `negativo=True`, as caixas de `epi` são ignoradas.
  - `pode_aceitar(caixas: dict[str, list], epi: str, negativo: bool) -> bool` é `True` se `negativo` ou se `caixas[epi]` não estiver vazia.
  - `caixas` sempre tem as duas chaves: `{"capacete": [...], "colete": [...]}`, cada caixa no formato `(x1, y1, x2, y2)`.

- [ ] **Step 1: Escrever os testes que vão falhar**

```python
def test_recorte_colete_igual_ao_de_hoje():
    assert coleta.recorte((100, 100, 200, 300), "colete", 640, 480) == (85, 90, 215, 310)

def test_recorte_cabeca_terco_de_cima():
    assert coleta.recorte((100, 100, 200, 400), "capacete", 640, 480) == (85, 70, 215, 200)

def test_recorte_cabeca_nao_sai_da_foto():
    x1, y1, x2, y2 = coleta.recorte((0, 0, 100, 300), "capacete", 640, 480)
    assert (x1, y1) == (0, 0) and x2 <= 640 and y2 <= 480

CLS = {"capacete": 2, "colete": 4}

def test_rotulo_duas_classes():
    caixas = {"capacete": [(0, 0, 100, 50)], "colete": [(0, 100, 200, 300)]}
    linhas = coleta.linhas_rotulo(caixas, CLS, 200, 400, "capacete", False).split("\n")
    assert linhas == ["2 0.250000 0.062500 0.500000 0.125000", "4 0.500000 0.500000 1.000000 0.500000"]

def test_rotulo_negativo_descarta_epi_do_modo():
    caixas = {"capacete": [(0, 0, 100, 50)], "colete": [(0, 100, 200, 300)]}
    assert coleta.linhas_rotulo(caixas, CLS, 200, 400, "capacete", True) == "4 0.500000 0.500000 1.000000 0.500000"

def test_rotulo_vazio():
    assert coleta.linhas_rotulo({"capacete": [], "colete": []}, CLS, 200, 400, "capacete", True) == ""

def test_pode_aceitar():
    so_colete = {"capacete": [], "colete": [(0, 0, 1, 1)]}
    assert not coleta.pode_aceitar(so_colete, "capacete", False)
    assert coleta.pode_aceitar(so_colete, "colete", False)
    assert coleta.pode_aceitar(so_colete, "capacete", True)
```

- [ ] **Step 2: Rodar e ver falhar**

Run: `venv\Scripts\python -m pytest tests/test_coleta.py -v`
Expected: FAIL (`no attribute 'recorte'`)

- [ ] **Step 3: Implementar `recorte`, `linhas_rotulo` e `pode_aceitar`**

`recorte` usa `int()` nas coordenadas e as prende com `max(0, …)` / `min(w|h, …)`, como o código atual em `sugerir`.

- [ ] **Step 4: Rodar e ver passar**

Run: `venv\Scripts\python -m pytest tests/test_coleta.py -v`
Expected: 15 passed

- [ ] **Step 5: Commit**

```bash
git add coleta.py tests/test_coleta.py
git commit -m "feat: recorte da cabeça e rótulo com capacete e colete"
```

---

### Task 3: Sugestão das duas classes e tela de revisão

**Files:**
- Modify: `coleta.py` (`achar_coletes` → `achar`, `sugerir`, `revisar`)

**Interfaces:**
- Consumes: `EPIS`, `split_do_video(video, dados)` (Task 1); `recorte`, `linhas_rotulo`, `pode_aceitar` (Task 2).
- Produces:
  - `achar(modelo, imagem, cls_alvo: list[int], conf: float, cls_confundidas: list[int] = (), dx=0, dy=0) -> list[tuple]` devolve `(x1, y1, x2, y2, conf)`. As confundidas só entram com `conf >= CONF_CONFUNDIDAS`.
  - `sugerir(modelo, detector_pessoa, frame, ids: dict[str, list[int]], cls_confundidas: list[int]) -> dict[str, list]` devolve as duas chaves. Para cada categoria, roda na foto inteira e em `recorte(pessoa, categoria, w, h)` de cada pessoa. Depois tira as repetidas por IoU < 0.3 e, só no colete, chama `juntar_caixas`.
  - `revisar(epi: str)`.

Constantes novas: `CONF_CAPACETE = 0.02`. O comentário diz que o modelo atual quase não acha o capacete de costas.

- [ ] **Step 1: Implementar `achar` e `sugerir` como descrito acima**

`ids` vem de `categoria_da_classe`: `{"capacete": [...], "colete": [...]}`. `cls` para `linhas_rotulo` = o primeiro id de cada categoria.

- [ ] **Step 2: Implementar `revisar(epi)`**

Usa `EPIS[epi]` para as pastas, o negativo e a janela (`f"Revisar {epi}"`). As caixas vêm em `caixas: dict[str, list]`.
- Sugestão: `sugerir(...)`. No negativo, `caixas[epi] = []`. Se `caixas[epi]` vier vazia e houver anterior, `caixas[epi] = anterior` e a caixa fica amarela (só a do EPI do modo).
- Desenho: capacete `AZUL`, colete `VERDE`, amarela para a repetida.
- `r`: mostra no topo `"redesenhar: c=capacete  v=colete  ESC=voltar"` e espera a tecla. `c`/`v` abre o `selectROIs`, e o que for desenhado troca só aquela categoria (ESC sem desenhar mantém). No negativo, `r` não aceita a categoria do modo.
- `ENTER`: só se `pode_aceitar`. Salva a foto e `linhas_rotulo(...)`. `anterior = caixas[epi]`.
- Mensagem do topo quando falta caixa: `f"{epi} nao achado: aperte r (desenhar) ou d (descartar)"`. No negativo: `f"SEM {epi.upper()}: aceite sem caixa de {epi}"`.
- Final da sessão: o resumo cita `EPIS[epi]["dados"]` e o comando de treino de hoje.
- `__main__`: `revisar(epi)` e `gravar(epi, fonte)`.

- [ ] **Step 3: Testes automáticos continuam passando**

Run: `venv\Scripts\python -m pytest tests/test_coleta.py -v`
Expected: 15 passed

- [ ] **Step 4: Conferir à mão (usuário, com a câmera)**

Run: `python coleta.py gravar capacete` → a tela lista os 6 cenários do capacete. Gravar um vídeo `costas` curto de capacete e colete.
Run: `python coleta.py revisar capacete` → capacete em azul e colete em verde. `r` → `c` redesenha só o capacete. `ENTER` salva em `dados_capacete/images/train`, e o `.txt` tem uma linha `2 …` e uma `4 …`.
Run: `python coleta.py revisar colete` → "Todos os vídeos revisados" sem mostrar nenhuma foto (as vistas do colete continuam valendo).

- [ ] **Step 5: Commit**

```bash
git add coleta.py
git commit -m "feat: revisão sugere e salva capacete e colete juntos"
```

---

### Task 4: yaml de treino, .gitignore e guia

**Files:**
- Modify: `coleta.py` (`escrever_yaml_treino`)
- Modify: `tests/test_coleta.py`
- Modify: `.gitignore` (linha `coleta_capacete/` logo abaixo de `coleta_colete/`)
- Modify: `COMO_USAR.md` (seção 4: um passo "coletar o capacete" depois do passo do colete, com os comandos, os 6 cenários, as cores azul/verde e o `r` → `c`/`v`; tirar o "Só o colete é rotulado")

**Interfaces:**
- Produces: `escrever_yaml_treino(nomes: dict[int, str], destino: Path = Path("dados_treino.yaml"))` inclui `dados_bone`, `dados_colete` e `dados_capacete`, nessa ordem, quando `<pasta>/images` existe.

- [ ] **Step 1: Escrever o teste que vai falhar**

```python
def test_yaml_inclui_capacete(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for p in ("dados_bone", "dados_capacete"):
        (tmp_path / p / "images").mkdir(parents=True)
    coleta.escrever_yaml_treino({0: "Capacete", 1: "colete"}, tmp_path / "y.yaml")
    texto = (tmp_path / "y.yaml").read_text(encoding="utf-8")
    assert "  - dados_capacete/images/train" in texto and "  - dados_capacete/images/val" in texto
    assert "dados_colete" not in texto
    assert texto.index("dados_bone") < texto.index("dados_capacete")
```

- [ ] **Step 2: Rodar e ver falhar**

Run: `venv\Scripts\python -m pytest tests/test_coleta.py::test_yaml_inclui_capacete -v`
Expected: FAIL (`TypeError` pelo `destino`, ou `dados_capacete` faltando)

- [ ] **Step 3: Implementar e atualizar `.gitignore` e `COMO_USAR.md`**

- [ ] **Step 4: Rodar tudo**

Run: `venv\Scripts\python -m pytest tests/test_coleta.py -v`
Expected: 16 passed

- [ ] **Step 5: Commit**

```bash
git add coleta.py tests/test_coleta.py .gitignore COMO_USAR.md
git commit -m "docs: coleta do capacete no guia e dados_capacete no treino"
```
