# Material para o TCC

Resultados e evidências dos experimentos do Detector de EPI, prontos para usar no texto, nas figuras e na apresentação.

## `retreino_bone/`: re-treino para não confundir boné com capacete

Treino feito em 26/11/2026, numa NVIDIA RTX 5060. Levou 17 minutos e parou na época 39 de 50 por *early stopping* (o melhor resultado foi o da época 14).

| Arquivo / pasta | O que é | Uso sugerido no TCC |
|---|---|---|
| `index.html` | Relatório visual completo (abra no navegador) | Apresentação, visão geral |
| `relatorio.md` | Relatório gerado pelo `treinar.py`, com as tabelas de métricas | Copiar tabelas para o texto |
| `comparacoes/` | Mesmas imagens com o modelo antigo (ANTES) e o novo (DEPOIS), lado a lado | Figuras de resultado qualitativo |
| `graficos/results.png` | Loss e métricas por época | Figura da curva de treino |
| `graficos/confusion_matrix*.png` | Matriz de confusão (absoluta e normalizada) | Análise de erros por classe |
| `graficos/BoxPR_curve.png` | Curva precisão x recall por classe | Discussão de desempenho |
| `graficos/BoxF1_curve.png`, `BoxP_curve.png`, `BoxR_curve.png` | F1, precisão e recall por limiar de confiança | Justificar o limiar de confiança |
| `graficos/labels.jpg` | Distribuição das anotações no dataset | Descrição do dataset |
| `graficos/train_batch*.jpg` | Exemplos de lotes de treino com *data augmentation* | Metodologia |
| `graficos/val_batch*_labels.jpg` / `_pred.jpg` | Validação: anotação real x predição do modelo | Resultado qualitativo |
| `dados/results.csv` | Métricas de cada época (números brutos) | Refazer gráficos, tabelas |
| `dados/args.yaml` | Todos os hiperparâmetros usados no treino | Seção de metodologia (reprodutibilidade) |
| `img/` | Versões menores dos gráficos, usadas pelo `index.html` | - |

### Principais resultados

| Métrica | Antes | Depois |
|---|---|---|
| Fotos de boné marcadas como capacete (47 de validação) | 14 (30%) | **0 (0%)** |
| Precisão do capacete | 0.830 | 0.939 |
| Recall do capacete | 1.000 | 0.982 |
| mAP50 do capacete | 0.979 | 0.967 |
| mAP50 do colete | 0.978 | 0.966 |
| mAP50 geral (5 classes) | 0.927 | 0.934 |

### Metodologia, em resumo

1. Modelo base: YOLO26s já treinado no dataset epi-d4clr (`programa/modelos/yolo26s_epi_backup.pt`).
2. Coleta de 239 fotos de pessoas de boné com o `coletar_bones.py` (script antigo, depois substituído pelo `programa/coleta.py`). O boné **não** recebe rótulo de capacete, então funciona como exemplo negativo.
3. Divisão: 192 fotos para treino e 47 para validação.
4. Treino com o dataset original (1272 imagens de treino) mais as fotos de boné: 1464 imagens. Validação com 276 + 47 = 323 imagens.
5. Avaliação dos dois modelos no mesmo conjunto de validação.

### Limitações observadas

- As fotos de boné vêm de poucas pessoas e poucos modelos de boné.
- O mAP50-95 do colete caiu de 0.875 para 0.826 (caixas menos justas).
- O detector associa o capacete à pessoa pela região da cabeça. Quando a pessoa é detectada cortada, o capacete pode ficar fora dessa região (ver `comparacoes/capacete_2.jpg`).

## `retreino_colete/`: re-treino para achar o colete padrão

Treino feito em 28/11/2026, numa NVIDIA RTX 5060. Levou 18 minutos e parou na época 49 de 50 (o melhor resultado foi o da época 24). Lote escolhido automaticamente para usar ~80% da VRAM.

| Arquivo / pasta | O que é | Uso sugerido no TCC |
|---|---|---|
| `index.html` | Relatório visual completo (abra no navegador) | Apresentação, visão geral |
| `relatorio.md` | Relatório gerado pelo `treinar.py` | Copiar tabelas para o texto |
| `comparacoes/` | Uma foto de validação por cenário, com o modelo antigo (ANTES) e o novo (DEPOIS) lado a lado, no detector de verdade | Figuras de resultado qualitativo |
| `img/coleta.jpg` | Uma foto de treino de cada cenário com a caixa revisada | Descrição do dataset coletado |
| `graficos/` | Mesmos gráficos do experimento do boné (loss, matriz de confusão, curvas PR/F1, lotes) | Metodologia e análise de erros |
| `dados/metricas_detalhadas.json` | Precisão, recall, mAP50 e mAP50-95 por classe, antes e depois, na validação completa e só no dataset original, mais os números por cenário | Refazer tabelas e gráficos |
| `dados/por_cenario.csv` | Fotos com colete encontrado e confiança, antes e depois, por cenário | Tabela por cenário |
| `dados/results.csv`, `dados/args.yaml` | Métricas por época e hiperparâmetros | Reprodutibilidade |
| `dados/fotos_comparacao.txt` | Quais fotos foram usadas em `comparacoes/` | Rastreabilidade |

### Principais resultados

| Métrica | Antes | Depois |
|---|---|---|
| Colete padrão não encontrado (133 fotos de validação, confiança 0.40) | 131 (98%) | **0 (0%)** |
| Colete visto em quem está sem (46 fotos) | 0 | **0** |
| Recall do colete (validação completa) | 0.394 | **0.991** |
| mAP50-95 do colete (validação completa) | 0.442 | **0.757** |
| mAP50-95 do colete (só dataset original) | 0.826 | 0.858 |
| mAP50-95 do capacete (só dataset original) | 0.687 | 0.676 |
| Boné confundido com capacete (47 fotos) | 0 | 0 |

### Metodologia, em resumo

1. Modelo base: o modelo do experimento do boné (`programa/modelos/yolo26s_epi_backup.pt` depois deste treino).
2. Coleta com o `programa/coleta.py`: vídeos por cenário (frente, costas, lado, aberto, braços, pouca luz e sem colete), uma foto a cada 0,5 s, pulando repetidas. Cada foto foi revisada à mão (aceitar, redesenhar ou descartar), com o modelo sugerindo a caixa.
3. 420 fotos: 241 para treino e 179 para validação, separadas **por vídeo** (nunca foto a foto).
4. Treino com dataset original (1272) + boné (192) + colete padrão (241).
5. Avaliação dos dois modelos nas mesmas imagens: validação completa, só dataset original e por cenário.

### Limitações observadas

- Todas as fotos do colete padrão são da mesma pessoa, no mesmo cômodo.
- `lado` e `pouca_luz` têm só 5 e 8 fotos de validação.
- Classes que o detector não usa pioraram: Operacional (mAP50 0.808 → 0.596 no dataset original) e precisão da Balaclava (0.972 → 0.874).

## `retreino_capacete/`: re-treino para achar o capacete branco

Treino feito em 28/11/2026, numa NVIDIA RTX 5060. Levou 33 minutos e rodou as 50 épocas (o melhor resultado foi o da época 28). Lote automático (~80% da VRAM) e 0 workers, com pico de RAM de ~3,6 GB.

| Arquivo / pasta | O que é | Uso sugerido no TCC |
|---|---|---|
| `index.html` | Relatório visual completo (abra no navegador) | Apresentação, visão geral |
| `relatorio.md` | Relatório gerado pelo `treinar.py` | Copiar tabelas para o texto |
| `comparacoes/` | Uma foto por cenário com o modelo antigo (ANTES) e o novo (DEPOIS) lado a lado, no detector de verdade, exigindo só o capacete | Figuras de resultado qualitativo |
| `img/coleta.jpg` | Uma foto de cada cenário com a caixa revisada | Descrição do dataset coletado |
| `graficos/` | Loss, matriz de confusão, curvas PR/F1, lotes | Metodologia e análise de erros |
| `dados/metricas_detalhadas.json` | Precisão, recall, mAP50 e mAP50-95 por classe, antes e depois, na validação completa e só no dataset original, mais os números por cenário | Refazer tabelas e gráficos |
| `dados/por_cenario.csv` | Por cenário: fotos com capacete achado, acertos do detector e confiança, antes e depois | Tabela por cenário |
| `dados/results.csv`, `dados/args.yaml` | Métricas por época e hiperparâmetros | Reprodutibilidade |
| `dados/fotos_comparacao.txt` | Quais fotos foram usadas em `comparacoes/` | Rastreabilidade |

### Principais resultados

| Métrica | Antes | Depois |
|---|---|---|
| Detector marcando "SEM CAPACETE" em quem usa o capacete branco (152 fotos coletadas)* | 86 (57%) | 0 (0%) |
| Pior cenário do modelo antigo: pouca luz (22 fotos)* | 2 certas | 22 certas |
| De costas (36 fotos)* | 15 certas | 36 certas |
| Capacete visto em quem está sem (27 fotos)* | 0 | 0 |
| mAP50-95 do capacete (validação, dataset original) | 0.676 | 0.693 |
| mAP50-95 do colete (validação completa) | 0.757 | 0.741 |
| mAP50-95 do colete (só dataset original) | 0.858 | 0.867 |
| Boné confundido com capacete (47 fotos) | 0 | 0 |
| Colete padrão não encontrado (133 fotos) | 0 | 0 |

\* Essas fotos foram usadas no treino. O "antes" é justo (o modelo antigo nunca as viu), mas o "depois" é otimista. Ver as limitações.

### Metodologia, em resumo

1. Modelo base: o modelo do experimento do colete (`programa/modelos/yolo26s_epi_backup.pt` depois deste treino).
2. Coleta com o modo capacete do `programa/coleta.py` (`gravar capacete` / `revisar capacete`): frente, costas, lado, cabeça baixa, pouca luz e sem capacete. Cada foto foi revisada à mão e leva as caixas do capacete e do colete. O modelo sugere a caixa olhando também um recorte ampliado da cabeça.
3. São 179 fotos, todas no treino (um vídeo por cenário, então nada foi para a validação).
4. Treino com dataset original (1272) + boné (192) + colete padrão (241) + capacete branco (179).
5. Avaliação dos dois modelos nas mesmas imagens: validação completa, só dataset original e, por cenário, nas fotos coletadas.

### Limitações observadas

- **Não há validação do capacete branco.** O "depois" por cenário foi medido nas fotos de treino. Para uma medida honesta, falta gravar mais um vídeo por cenário e comparar os dois modelos nele.
- Todas as fotos são da mesma pessoa, no mesmo cômodo, com um único capacete.
- O colete caiu um pouco na validação completa (mAP50-95 0.757 → 0.741), mas subiu no dataset original.

## Dataset e créditos

- Dataset base: [anderson-vlsev/epi-d4clr](https://universe.roboflow.com/anderson-vlsev/epi-d4clr), versão 12, Roboflow, licença CC BY 4.0.
- Detector de pessoas: YOLO26s com pesos COCO da Ultralytics.
- Framework: Ultralytics YOLO 8.4.
