# Relatório de treino

- Data: 28/11/2026 19:18
- Dataset: `dados_treino.yaml`
- Modelo base: `modelos/epi.pt`
- Épocas pedidas: 50 · imgsz 640 · lote 17
- Dispositivo: NVIDIA GeForce RTX 5060 (NVIDIA/CUDA)
- Duração: 18:01

## Métricas gerais (validação)

| Métrica | Antes | Depois | Diferença |
|---|---|---|---|
| Precisão | 0.872 | 0.864 | -0.008 |
| Recall | 0.745 | 0.862 | +0.117 |
| mAP50 | 0.839 | 0.896 | +0.057 |
| mAP50-95 | 0.574 | 0.631 | +0.057 |

## Por classe

| Classe | Objetos | Precisão | Recall | mAP50 | mAP50-95 | Δ mAP50-95 |
|---|---|---|---|---|---|---|
| Balaclava | 122 | 0.874 | 0.911 | 0.956 | 0.608 | -0.003 |
| C_eletrica | 120 | 0.677 | 0.980 | 0.954 | 0.739 | +0.001 |
| Capacete (usada) | 222 | 0.941 | 1.000 | 0.987 | 0.675 | -0.012 |
| Operacional | 64 | 0.846 | 0.430 | 0.596 | 0.373 | -0.020 |
| colete (usada) | 214 | 0.980 | 0.991 | 0.987 | 0.757 | +0.316 |

## Boné confundido com capacete (fotos de validação)

- Antes: 0 de 47 fotos marcadas como capacete (0%)
- Depois: 0 de 47 fotos marcadas como capacete (0%)

## Colete padrão não encontrado (fotos de validação)

- Antes: 131 de 133 fotos sem colete detectado (98%)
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
