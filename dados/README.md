# Dados

Tudo o que o programa usa ou gera fora do código: fotos de treino, vídeos brutos, saídas de treino e o material do TCC.

## `datasets/`: fotos rotuladas (no git)

Formato YOLO: cada foto tem um `.txt` com as caixas, de mesmo nome.

| Pasta | O que é | Treino | Validação | Teste |
|---|---|---|---|---|
| `original/` | dataset brasileiro de EPI [anderson-vlsev/epi-d4clr](https://universe.roboflow.com/anderson-vlsev/epi-d4clr) v12 (Roboflow, CC BY 4.0), 5 classes | 1272 | 276 | 60 |
| `bone/` | pessoas de boné, sem caixa de capacete (exemplo negativo) | 192 | 47 | - |
| `colete/` | colete padrão (verde-limão com refletivo), 7 cenários, incluindo `sem_colete` | 241 | 179 | - |
| `capacete/` | capacete branco, 6 cenários, incluindo `sem_capacete` | 179 | 0 | - |

Total: 2386 fotos, cada uma com seu arquivo de rótulos. O `capacete/` ainda não tem validação (só um vídeo por cenário foi gravado).

`dados_treino.yaml` junta as quatro pastas para o treino. Ele é gerado pelo `python programa/coleta.py revisar` e é o padrão do `programa/treinar.py`.

## `coleta/`: vídeos brutos (fora do git)

Vídeos gravados com `python programa/coleta.py gravar`, antes da revisão. São grandes e ficam só na máquina que gravou. As fotos aprovadas na revisão vão para `datasets/`.

## `treinos/`: saídas do YOLO (fora do git)

Uma pasta por treino (`treinos/<nome>/`), com pesos, gráficos e o `relatorio.md`. Os relatórios que importam são copiados para `tcc/`.

## `tcc/`: material do TCC (no git)

| Item | O que é |
|---|---|
| `TCC_Entrega_Final.pdf` | texto final do TCC |
| `resumo_do_tcc.md` | resumo do TCC |
| `retreino_bone/`, `retreino_colete/`, `retreino_capacete/` | relatório (`index.html`, `relatorio.md`), gráficos, comparações antes/depois e números brutos de cada re-treino |
| `README.md` | o que tem em cada pasta, metodologia e limitações de cada re-treino |

### Resultados dos 3 re-treinos

Todos numa RTX 5060, cada um partindo do modelo anterior.

| Re-treino | Problema | Antes | Depois |
|---|---|---|---|
| Boné (26/11) | boné visto como capacete (47 fotos de validação) | 14 (30%) | **0** |
| Colete (28/11) | colete padrão não encontrado (133 fotos de validação) | 131 (98%) | **0** |
| Capacete (28/11) | "SEM CAPACETE" em quem usa o capacete branco (152 fotos)* | 86 (57%) | **0** |

- Nenhum re-treino fez o modelo ver EPI em quem está sem (fotos `sem_colete` e `sem_capacete`: 0 antes e depois).
- O desempenho no dataset original se manteve: nos re-treinos do colete e do capacete, o mAP50-95 do colete foi de 0,826 para 0,867 e o do capacete de 0,687 para 0,693.
- Limitações: as coletas são de uma pessoa, um cômodo, um colete e um capacete.

\* Medido nas fotos de treino, porque o capacete ainda não tem validação. O "antes" é justo; o "depois" é otimista.

Detalhes, metodologia e limitações completas: [`tcc/README.md`](tcc/README.md).
