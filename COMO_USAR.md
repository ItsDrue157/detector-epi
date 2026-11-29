# Como usar o Detector de EPI

Guia prático, passo a passo. Para detalhes técnicos, veja o `README.md`.

---

## 1. Instalar (uma vez só)

Abra o terminal na pasta do projeto e crie o ambiente:

```bash
python -m venv venv
venv\Scripts\activate
```

Depois instale conforme o computador:

| Computador | Comando de instalação |
|---|---|
| **Só CPU** (PC da apresentação) | `pip install -r requirements.txt` |
| **Placa NVIDIA RTX série 40 ou 50** (4060, 5060...) | `pip install -r requirements-gpu.txt` |

> Toda vez que abrir um terminal novo, ative o ambiente com `venv\Scripts\activate` antes de rodar os comandos.

Para conferir se a placa NVIDIA foi reconhecida: `python -c "import torch; print(torch.cuda.is_available())"` tem que mostrar `True`.

---

## 2. Rodar o detector

| Computador | Comando |
|---|---|
| **Só CPU** (padrão) | `python detectar_epi.py` |
| **Placa NVIDIA** | `python detectar_epi.py --gpu` |

| | CPU | GPU |
|---|---|---|
| Tamanho da imagem no modelo | 480 | 640 |
| Detector de pessoa | `yolo26n.pt` (leve), a cada 3 frames | `yolo26s.pt`, em todo frame |
| FPS medido | ~26 (Intel 12ª geração) | ~40 (RTX 5060) |

No conjunto de teste, a precisão na CPU (mAP50 0,833) é praticamente a mesma da GPU (0,834).

**Teclas na janela:**

| Tecla | Ação |
|---|---|
| `q` ou `ESC` | sair |
| `p` | pausar / continuar |
| `s` | salvar um print em `ocorrencias/` |

**O que o detector verifica:**

| EPI | Onde procura |
|---|---|
| Capacete | na cabeça da pessoa |
| Colete | no tronco da pessoa |

**Cores:** caixa **verde** = pessoa com todo o EPI. Caixa **vermelha** = falta capacete ou colete.

Quando alguém fica sem EPI por alguns segundos, o programa toca um bipe, salva uma foto e anota em `ocorrencias/registro.csv`.

---

## 3. Opções

| Argumento | O que faz | Exemplo |
|---|---|---|
| `--fonte` | de onde vem a imagem: webcam, vídeo, foto ou câmera IP | `--fonte 1`, `--fonte video.mp4`, `--fonte foto.jpg`, `--fonte "rtsp://usuario:senha@192.168.0.10:554/stream"` |
| `--gpu` | roda na placa NVIDIA | `--gpu` |
| `--exigir` | quais EPIs cobrar | `--exigir capacete` |
| `--salvar` | grava o vídeo/foto com as marcações | `--salvar resultado.mp4` |
| `--sem-som` | desliga o bipe | `--sem-som` |

Exemplo:

```bash
python detectar_epi.py --fonte video.mp4 --salvar resultado.mp4 --sem-som
```

**Ajustes finos** (confiança mínima, confiança só do capacete ou do colete, tempo entre alertas, resolução da webcam) ficam no topo do `detectar_epi.py`, na seção **Configuração**. Edite o valor lá e rode de novo.

---

## 4. Re-treinar o modelo (ex.: boné, colete, capacete)

Faça o treino **no PC com a RTX**. Na CPU ele leva horas.

**Modelos na pasta `modelos/`:**

| Arquivo | O que é |
|---|---|
| `epi.pt` | modelo atual (usado pelo detector) |
| `epi_backup.pt` | o modelo anterior. A cada treino, o `epi.pt` antigo vira o novo backup |
| `yolo26n.pt`, `yolo26s.pt` | detectores de pessoa (não apagar) |

**Passo 1: coletar fotos do colete padrão**

O `coleta.py` tem dois comandos e roda na CPU. Sem dizer o EPI, ele coleta o colete:

```bash
python coleta.py gravar      # 1. grava vídeos curtos por cenário
python coleta.py revisar     # 2. confere foto por foto e salva no dados_colete/
```

**1. Gravar.** Teclas `1` a `7` escolhem o cenário, `espaço` começa e para, `q` sai. Para outra câmera: `python coleta.py gravar 1`.
- Grave vídeos de 20 a 40 s, com a pessoa se mexendo. Vários vídeos curtos valem mais que um longo.
- Grave **pelo menos 2 vídeos por cenário** (o cenário fica verde na tela). O 1º vídeo com fotos aceitas vai para o treino e os seguintes vão para a validação (até ela ter ~25% das fotos do cenário); com um vídeo só, o cenário fica só no treino. A tela de revisão mostra `[train]` ou `[val]`.
- Cenários: `frente`, `costas`, `lado`, `aberto`, `bracos`, `pouca_luz` e `sem_colete`.
- `sem_colete` é a mesma pessoa **sem colete**, com objetos verde-limão no fundo se tiver. Ensina o modelo a não ver colete onde não tem.
- Se der, troque de pessoa, de roupa por baixo e de lugar entre os vídeos.

**2. Revisar.** Passa pelos vídeos novos, uma foto a cada meio segundo (pulando as repetidas, de pessoa parada). O `modelos/epi.pt` desenha as caixas sugeridas (colete em verde, capacete em azul):
- `ENTER` aceita e salva, `r` e depois `v` redesenha o colete (arraste uma caixa por colete, `ENTER` a cada uma, `ESC` termina), `d` descarta, `q` sai.
- **Caixa boa = justa no colete**, do ombro até a barra, sem pegar braço nem fundo.
- **Costas:** quando o modelo diz `C_eletrica` ou `Operacional` (uniformes parecidos), a caixa vira colete. **Aberto:** as duas metades viram uma caixa só (se vier só uma metade, aperte `r`).
- **De lado:** além da foto inteira, o modelo olha um recorte ampliado de cada pessoa, e é assim que ele acha o colete pequeno.
- **Caixa amarela** = o modelo não achou nada e repetiu a caixa da foto anterior do mesmo vídeo. Se estiver certa, `ENTER`; senão, `r`.
- Sem caixa num cenário com colete, o `ENTER` não salva: desenhe com `r` ou descarte com `d`.
- Toda foto salva leva as caixas do capacete e do colete que estiverem na tela (o outro EPI é opcional; no `sem_colete` o colete nunca recebe caixa). `x` apaga as caixas do EPI opcional.
- No cenário `sem_colete` não aparece caixa de colete: é só aceitar (ou descartar).
- Pode parar quando quiser: na próxima vez ele continua de onde parou.
- A foto aceita vai direto para o `dados_colete/`, e o `dados_treino.yaml` é atualizado no fim.

**Ciclo que dá menos trabalho:** grave tudo, revise uns 100 a 150 fotos e treine. O treino troca o `modelos/epi.pt` pelo novo, e as próximas fotos já vêm com caixas bem melhores, quase só apertando `ENTER`.

> ⚠️ **Só o colete padrão.** Nos outros cenários, deixe outros objetos verde-limão fora da imagem.

Os vídeos ficam em `coleta_colete/`, fora do git (são grandes). O `dados_colete/` gerado entra no git.

**Passo 1b: coletar fotos do capacete**

Mesmo fluxo do colete, com o EPI no comando:

```bash
python coleta.py gravar capacete      # 1. grava vídeos curtos por cenário
python coleta.py revisar capacete     # 2. confere foto por foto e salva no dados_capacete/
```

Outra câmera: `python coleta.py gravar capacete 1`.
- Cenários: `frente`, `costas`, `lado`, `cabeca_baixa`, `pouca_luz` e `sem_capacete`. **`costas` é o mais importante**, porque é onde o modelo atual mais erra.
- `sem_capacete` é a pessoa com cabelo ou boné, **sem capacete**. Ensina o modelo a não ver capacete onde não tem. **O capacete tem que estar fora da imagem** (nem na mão, nem em cima da cama ou da mesa): nesse cenário qualquer capacete vira fundo, e o modelo aprenderia "capacete = fundo".
- Na revisão, a caixa do capacete é **azul** e a do colete é **verde**. Amarela = repetida da foto anterior. O EPI do modo aparece mesmo com baixa confiança; o outro só aparece se o modelo estiver confiante (`r` desenha na mão). Toda foto salva leva as duas caixas (menos a do EPI do modo no cenário negativo, `sem_capacete`, que nunca recebe caixa).
- Caixa boa = justa no capacete, sem pegar o rosto.
- `ENTER` aceita, `r` e depois `c` (capacete) ou `v` (colete) redesenha só aquela caixa, `x` apaga as caixas do outro EPI (o opcional), `d` descarta, `q` sai.
- Sem caixa de capacete, o `ENTER` não salva (só no `sem_capacete`): desenhe com `r` e `c`, ou descarte com `d`.
- Os vídeos ficam em `coleta_capacete/`, fora do git. O `dados_capacete/` gerado entra no git.

**Passo 2: treinar, partindo do modelo atual**

```bash
python treinar.py --dados dados_treino.yaml --modelo-base modelos/epi.pt --epocas 50
```

- O `dados_treino.yaml` é atualizado pelo `python coleta.py revisar` e junta o dataset original, as fotos de boné, as de colete e as de capacete. Assim o modelo aprende colete e capacete sem esquecer o boné.
- Leva uns 20 a 40 minutos na RTX.
- No final aparece, para cada coleta, em quantas fotos o modelo ainda erra, antes e depois do treino: boné virando capacete, colete padrão não encontrado e colete visto em quem está sem (fotos `sem_colete`).
- O novo modelo vira o `modelos/epi.pt` e o anterior vira o `modelos/epi_backup.pt`.

**Passo 3: testar e levar para o PC da apresentação**

```bash
python detectar_epi.py --gpu --sem-som
```

Se ficou bom, copie o `modelos/epi.pt` para o PC da apresentação (ou faça `git pull` lá).

### Voltar ao modelo anterior

```bash
copy modelos\epi_backup.pt modelos\epi.pt
```

---

## 5. Problemas comuns

| Problema | Solução |
|---|---|
| Webcam não abre | Tente `--fonte 1` ou `--fonte 2`. Feche outros programas que usam a câmera |
| Câmera IP não abre | Teste a URL no VLC primeiro (Mídia → Abrir fluxo de rede). Coloque a URL entre aspas |
| `--gpu` diz que não achou placa NVIDIA | Instale com `pip install -r requirements-gpu.txt` num venv novo e atualize o driver da NVIDIA |
| Muito lento na CPU | Feche navegador e outros programas pesados. Use o notebook na tomada (na bateria a CPU fica mais lenta) |
| Aparece `'modelos/yolo26n.pt' não encontrado` | Atualize o projeto (`git pull`). Sem ele o programa usa o `yolo26s.pt`, que é mais lento |
| Muitos alarmes falsos | Aumente `CONF` (ex.: `0.5`) ou `FRAMES_CONFIRMACAO` (ex.: `15`) no topo do `detectar_epi.py` |
| Erro de memória da placa no treino (`CUDA out of memory`) | Adicione `--batch 0.6` (ou um lote fixo, como `--batch 8`) ao comando do treino |
| Treino enche a RAM e trava o PC | O padrão já é `--workers 0` (~3,6 GB de pico). Feche o navegador; se ainda faltar, use `--batch 8` |
| Quer o treino um pouco mais rápido e tem RAM sobrando | `--workers 1` (~6,4 GB) ou `--workers 2` (~8,8 GB) |
| Treino diz que não acha `train/images` | Confira se a pasta `teste/` tem `train/images` e `valid/images` |
