# Relatório de treino

- Data: 28/11/2026 22:54
- Dataset: `dados_treino.yaml`
- Modelo base: `modelos/epi.pt`
- Épocas pedidas: 50 · imgsz 640 · lote 17
- Dispositivo: NVIDIA GeForce RTX 5060 (NVIDIA/CUDA)
- Duração: 32:47

## Métricas gerais (validação)

| Métrica | Antes | Depois | Diferença |
|---|---|---|---|
| Precisão | 0.864 | 0.891 | +0.027 |
| Recall | 0.862 | 0.861 | -0.001 |
| mAP50 | 0.896 | 0.889 | -0.007 |
| mAP50-95 | 0.631 | 0.631 | +0.000 |

## Por classe

| Classe | Objetos | Precisão | Recall | mAP50 | mAP50-95 | Δ mAP50-95 |
|---|---|---|---|---|---|---|
| Balaclava | 122 | 0.969 | 0.951 | 0.970 | 0.609 | +0.001 |
| C_eletrica | 120 | 0.741 | 0.975 | 0.948 | 0.745 | +0.006 |
| Capacete (usada) | 222 | 0.944 | 1.000 | 0.987 | 0.693 | +0.017 |
| Operacional | 64 | 0.832 | 0.386 | 0.553 | 0.366 | -0.007 |
| colete (usada) | 214 | 0.969 | 0.995 | 0.989 | 0.741 | -0.016 |

## Boné confundido com capacete (fotos de validação)

- Antes: 0 de 47 fotos marcadas como capacete (0%)
- Depois: 0 de 47 fotos marcadas como capacete (0%)

## Colete padrão não encontrado (fotos de validação)

- Antes: 0 de 133 fotos sem colete detectado (0%)
- Depois: 0 de 133 fotos sem colete detectado (0%)

## Colete visto em quem está sem (fotos de validação)

- Antes: 0 de 46 fotos marcadas com colete (0%)
- Depois: 0 de 46 fotos marcadas com colete (0%)

## Gráficos

Na pasta do treino:

- `results.png`: curvas de loss e métricas por época
- `confusion_matrix.png`: o que o modelo confunde com o quê
- `BoxPR_curve.png`: precisão x recall por classe
- `val_batch0_pred.jpg`: exemplos de detecção na validação

## O que cada métrica significa

- **Precisão**: das caixas que o modelo desenhou, quantas estavam certas (poucos alarmes falsos).
- **Recall**: dos EPIs que existiam nas fotos, quantos o modelo achou (poucos EPIs perdidos).
- **mAP50**: qualidade geral da detecção, aceitando caixas com 50% de sobreposição.
- **mAP50-95**: igual, mas exige caixas mais justas. É a métrica mais rígida.
