# Programa: guia de uso

Detecta em tempo real, pela webcam (ou vídeo, foto, câmera IP), se cada pessoa está com **capacete** e **colete**. Quem estiver sem EPI fica com a caixa vermelha, e o programa toca um bipe e salva uma foto mais uma linha em `programa/ocorrencias/registro.csv`.

Os comandos abaixo são rodados da raiz do projeto, mas funcionam de qualquer pasta (os caminhos são resolvidos a partir do próprio arquivo).

| Arquivo | O que é |
|---|---|
| `detectar_epi.py` | detecção em tempo real |
| `coleta.py` | grava e revisa fotos novas para o treino |
| `treinar.py` | re-treina o modelo (na GPU NVIDIA) |
| `modelos/yolo26s_epi.pt` | modelo de EPI atual (até 29/11/2026 se chamava `modelos/epi.pt`) |
| `modelos/yolo26n.pt`, `yolo26s.pt` | detectores de pessoa (não apagar) |
| `tests/` | testes do `coleta.py` e do `detectar_epi.py` (rodar com `python -m pytest programa/tests`) |

## 1. Instalar (uma vez só)

Use Python 3.10 a 3.12.

```bash
python -m venv venv
venv\Scripts\activate
pip install -r programa/requirements.txt        # só CPU
pip install -r programa/requirements-gpu.txt    # ou: placa NVIDIA RTX série 40/50
```

- Toda vez que abrir um terminal novo, ative o ambiente com `venv\Scripts\activate`.
- O `requirements-gpu.txt` instala o PyTorch do índice CUDA 12.8 (obrigatório nas RTX 50, funciona nas RTX 40). Para conferir: `python -c "import torch; print(torch.cuda.is_available())"` tem que mostrar `True`.
- O `requirements.txt` instala o PyTorch **só de CPU**, de propósito: no modo CPU o programa ocupa ~585 MB de RAM, contra ~880 MB com o PyTorch CUDA, na mesma velocidade. Por isso o PC da apresentação usa o `requirements.txt`.

## 2. Rodar o detector

```bash
python programa/detectar_epi.py                         # webcam, CPU
python programa/detectar_epi.py --gpu                   # webcam, GPU NVIDIA
python programa/detectar_epi.py --fonte 1               # outra webcam
python programa/detectar_epi.py --fonte video.mp4 --salvar resultado.mp4
python programa/detectar_epi.py --fonte foto.jpg        # gera foto_epi.jpg
python programa/detectar_epi.py --fonte "rtsp://usuario:senha@192.168.0.10:554/stream"
python programa/detectar_epi.py --exigir capacete       # cobra só o capacete
python programa/detectar_epi.py --sem-som               # sem bipe
python programa/detectar_epi.py --som-teste             # toc baixinho, para apresentações
python programa/detectar_epi.py --sem-openvino          # CPU com PyTorch (para comparar FPS)
```

| Tecla | Ação |
|---|---|
| `q` / `ESC` | sair |
| `p` | pausar / continuar |
| `s` | salvar um print em `programa/ocorrencias/` |

### CPU ou GPU

| | CPU (padrão) | GPU (`--gpu`) |
|---|---|---|
| Uso | apresentação, PC sem placa NVIDIA | PC com RTX 40/50, e treino |
| Imagem no modelo | 480 | 640 |
| Detector de pessoa | `yolo26n`, a cada 3 frames | `yolo26s`, todo frame |
| Motor | OpenVINO (exportado sozinho na 1ª execução) | PyTorch |
| Tempo dos modelos por frame | ~25 ms (~40 FPS, i5-12400F); ~40 ms com `--sem-openvino` | ~25 ms (~40 FPS, RTX 5060) |
| mAP50 no teste (60 fotos, modelo de 28/11) | 0,810 | 0,798 |

Por que o modo CPU é assim (tudo medido):

- **OpenVINO dinâmico:** modelo de EPI 21,6 ms contra 33,9 ms do PyTorch, e pessoa 10,0 contra 18,0 ms, com o mesmo mAP (0,810 / 0,519) e os mesmos acertos de capacete e colete no teste. A pasta `modelos/*_openvino_model/` é gerada de novo quando o `.pt` muda (re-treino). Sem o pacote `openvino`, o programa avisa e usa o PyTorch.
- **Imagem 480:** 1,45× mais rápido que 640, sem perda no mAP50 (no teste: 0,810 em 480 contra 0,798 em 640).
- **Pessoa com o `yolo26n` a cada 3 frames:** 18 ms contra 48 ms do `yolo26s`, e achou 28 das 30 pessoas que o `yolo26s` achou. O alerta já espera 8 frames, então pular frames não atrapalha.
- **Captura em thread:** guarda só o frame mais recente, para a imagem não ficar atrasada quando a CPU é mais lenta que a câmera.
- Descartado: ONNX Runtime na CPU ficou **mais lento** que o PyTorch (72 ms contra 48 ms). OpenVINO estático (imagem quadrada) ganhou pouco (31,5 ms) e INT8 (11,5 ms) não compensa o risco, já que o FP32 passa de 30 FPS.

Se a placa não for RTX 40/50, o `--gpu` avisa e roda mesmo assim. Sem placa NVIDIA, cai para a CPU.

### Como a verificação funciona

O modelo de EPI (`yolo26s_epi.pt`, um YOLO26s) não tem classe de pessoa, então o programa usa dois modelos:

| Classe | Vem de | Onde é procurada |
|---|---|---|
| `Capacete` | `yolo26s_epi.pt` | região da cabeça (topo da caixa da pessoa) |
| `colete` | `yolo26s_epi.pt` | região do tronco |
| `person` | `yolo26n.pt` / `yolo26s.pt` (COCO) | caixa de cada pessoa |

1. Os dois modelos rodam; para cada pessoa, o programa procura capacete na cabeça e colete no tronco.
2. Caixa **verde** = tem tudo o que é exigido. **Vermelha** = falta algo.
3. O alerta (bipe, foto e CSV) só dispara se a falta aparecer em `FRAMES_CONFIRMACAO` frames seguidos (padrão 8), para um frame ruim não dar alarme falso. Entre alertas há `INTERVALO_ALERTA` segundos (padrão 5).

O dataset também tem `Balaclava`, `C_eletrica` e `Operacional`; elas são filtradas e não aparecem. As classes são reconhecidas **pelo nome** (helmet, hardhat, capacete, vest, colete, person…), então outro modelo de EPI funciona trocando o `MODELO_EPI`.

**Ajustes finos** ficam no topo do `detectar_epi.py`, na seção **Configuração**: `CONF`, `CONF_CAPACETE`, `CONF_COLETE`, `IOU`, `LARGURA`/`ALTURA` da webcam, `INTERVALO_ALERTA`, `FRAMES_CONFIRMACAO` e `MODELO_EPI`.

## 3. Coletar fotos novas

O `coleta.py` roda na CPU e tem dois passos. Sem dizer o EPI, ele coleta o **colete**; com `capacete`, coleta o capacete.

```bash
python programa/coleta.py gravar              # grava vídeos curtos por cenário
python programa/coleta.py revisar             # confere foto por foto
python programa/coleta.py gravar capacete 1   # capacete, na câmera 1
python programa/coleta.py revisar capacete
```

**Gravar.** Teclas `1` a `7` escolhem o cenário, `espaço` começa e para, `q` sai.

- Vídeos de 20 a 40 s, com a pessoa se mexendo. Vários curtos valem mais que um longo.
- **Pelo menos 2 vídeos por cenário** (o cenário fica verde na tela). O split é **por vídeo**: o 1º vídeo de cada cenário vai para o treino e os seguintes para a validação (até ~25% das fotos). Com um vídeo só, o cenário fica só no treino. Separar foto a foto colocaria fotos quase iguais dos dois lados e inflaria a métrica.
- Cenários do colete: `frente`, `costas`, `lado`, `aberto`, `bracos`, `pouca_luz`, `sem_colete`.
- Cenários do capacete: `frente`, `costas` (o mais importante: é onde o modelo mais errava), `lado`, `cabeca_baixa`, `pouca_luz`, `sem_capacete`.
- Os cenários `sem_...` são exemplos negativos: a mesma pessoa **sem** o EPI. No `sem_capacete`, o capacete tem que estar **fora da imagem** (nem na mão, nem na mesa), senão o modelo aprende "capacete = fundo".
- Só o colete padrão (verde-limão com refletivo) e o capacete branco. Deixe outros objetos verde-limão fora da imagem.
- Troque de pessoa, roupa e lugar entre os vídeos, se der.

**Revisar.** Passa pelos vídeos novos, uma foto a cada meio segundo (pulando as repetidas). O `yolo26s_epi.pt` só **sugere** as caixas (colete em verde, capacete em azul) e nenhuma foto entra sem você aprovar. Isso porque o modelo original achava o colete padrão com só 0,03 a 0,10 de confiança e confundia as costas dele com `C_eletrica`.

| Tecla | Ação |
|---|---|
| `ENTER` | aceita e salva |
| `r` + `v` / `r` + `c` | redesenha o colete / o capacete (arraste uma caixa por item, `ENTER` a cada uma, `ESC` termina) |
| `x` | apaga as caixas do outro EPI (o opcional) |
| `d` | descarta |
| `q` | sai (na próxima vez continua de onde parou) |

- **Caixa boa = justa no EPI**: colete do ombro à barra, sem braço nem fundo; capacete sem pegar o rosto.
- **Costas:** quando o modelo diz `C_eletrica` ou `Operacional`, a caixa vira colete. **Aberto:** as duas metades viram uma caixa só (se vier só uma, `r`).
- **Caixa amarela** = o modelo não achou nada e repetiu a da foto anterior. Se estiver certa, `ENTER`; senão, `r`.
- Sem caixa do EPI do modo, o `ENTER` não salva (menos no cenário `sem_...`, que nunca recebe essa caixa).
- A foto aceita vai para `dados/datasets/colete/` ou `dados/datasets/capacete/`, e o `dados/datasets/dados_treino.yaml` é atualizado no fim.

**Ciclo que dá menos trabalho:** grave tudo, revise umas 100 a 150 fotos e treine. Com o modelo novo, as próximas fotos já vêm quase certas, só apertando `ENTER`.

Os vídeos brutos ficam em `dados/coleta/`, fora do git. As fotos revisadas em `dados/datasets/` entram no git.

## 4. Treinar

Treine **no PC com a RTX** (na CPU leva horas). O `treinar.py` acha a GPU sozinho.

```bash
python programa/treinar.py --epocas 50
```

- Por padrão usa `dados/datasets/dados_treino.yaml` (dataset original + boné + colete + capacete, para o modelo aprender o novo sem esquecer o antigo) e parte do `programa/modelos/yolo26s_epi.pt`.
- Leva uns 20 a 40 minutos na RTX 5060.
- O melhor modelo vira o `yolo26s_epi.pt` e o anterior vira o `yolo26s_epi_backup.pt` (só um backup, fora do git).
- No fim aparecem as métricas por classe comparadas com o modelo base e, para cada coleta, em quantas fotos o modelo ainda erra antes e depois (boné virando capacete, colete padrão não achado, colete em quem está sem). Tudo vai para `dados/treinos/<nome>/relatorio.md`.

| Opção | Para quê |
|---|---|
| `--dados caminho/data.yaml` | outro dataset no formato YOLO (ex.: exportado do Roboflow) |
| `--modelo-base caminho.pt` | outro modelo de partida |
| `--epocas 50` | número de épocas |
| `--batch 0.6` | usa menos VRAM (o padrão 0.8 escolhe o lote que ocupa ~80%). Inteiro, como `--batch 8`, fixa o lote |
| `--workers 1` | um pouco mais rápido se sobrar RAM. O padrão 0 tem pico de ~3,6 GB; 1 vai a ~6,4 GB e 2 a ~8,8 GB |
| `--retomar` | continua um treino interrompido |
| `--nome`, `--imgsz`, `--paciencia`, `--dispositivo`, `--log-completo` | nome da pasta de saída, tamanho da imagem, épocas sem melhora até parar, GPU/CPU, log completo do YOLO |

Depois teste com `python programa/detectar_epi.py --gpu --sem-som` e, se ficou bom, leve o `yolo26s_epi.pt` para o PC da apresentação (ou `git pull` lá).

### Voltar ao modelo anterior

```bash
copy programa\modelos\yolo26s_epi_backup.pt programa\modelos\yolo26s_epi.pt
```

Ou pelo histórico do git: `git log -- programa/modelos/yolo26s_epi.pt` e `git checkout <commit> -- programa/modelos/yolo26s_epi.pt`. Para versões de antes de 29/11/2026 o arquivo se chamava `modelos/epi.pt`: `git show <commit>:modelos/epi.pt > programa/modelos/yolo26s_epi.pt`.

### Regras do treino no git

O treino roda **só na máquina com a RTX**. As outras coletam e revisam.

| Quem | Faz | Sobe para o git |
|---|---|---|
| Quem coleta | `coleta.py gravar` e `revisar` | `dados/datasets/` (fotos e `dados_treino.yaml`) |
| Máquina da RTX | `git pull`, depois `treinar.py` | `programa/modelos/yolo26s_epi.pt` e o relatório copiado para `dados/tcc/` |

- **Antes de treinar, `git pull`**, para usar todas as fotos revisadas.
- **Um treino por vez.** Avise o grupo, para ninguém subir outro modelo no meio.
- **Depois de treinar, suba logo o modelo**, para todos revisarem com ele:
  ```bash
  git add programa/modelos/yolo26s_epi.pt && git commit -m "modelo re-treinado" && git push
  ```
- O `.gitignore` já barra o que não vai para o git: `dados/treinos/`, `dados/coleta/`, `runs/`, o backup do modelo, `.onnx` e `programa/ocorrencias/`.

## 5. Testes

```bash
pip install pytest
python -m pytest programa/tests
```

## 6. Problemas comuns

| Problema | Solução |
|---|---|
| Webcam não abre | Tente `--fonte 1` ou `--fonte 2`. Feche outros programas que usam a câmera |
| Câmera IP não abre | Teste a URL no VLC (Mídia → Abrir fluxo de rede). Coloque a URL entre aspas |
| `--gpu` não acha a placa NVIDIA | Instale o `requirements-gpu.txt` num venv novo e atualize o driver da NVIDIA |
| Muito lento na CPU | Feche navegador e programas pesados. Notebook na tomada (na bateria a CPU fica mais lenta) |
| `yolo26n.pt` não encontrado | `git pull`. Sem ele o programa usa o `yolo26s.pt`, que é mais lento |
| Muitos alarmes falsos | Aumente `CONF` (ex.: `0.5`) ou `FRAMES_CONFIRMACAO` (ex.: `15`) no topo do `detectar_epi.py` |
| `CUDA out of memory` no treino | Adicione `--batch 0.6` ou `--batch 8` |
| Treino enche a RAM e trava o PC | O padrão já é `--workers 0`. Feche o navegador; se ainda faltar, `--batch 8` |
| Treino não acha `train/images` | Confira se `dados/datasets/original/` tem `train/images` e `valid/images` |

## Licença

O código e os modelos da Ultralytics usam AGPL-3.0. O dataset base é [anderson-vlsev/epi-d4clr](https://universe.roboflow.com/anderson-vlsev/epi-d4clr) (Roboflow, CC BY 4.0). Para uso comercial em software fechado, confira a licença da Ultralytics.
