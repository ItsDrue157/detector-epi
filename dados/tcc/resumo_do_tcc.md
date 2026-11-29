# Resumo do TCC: A Inteligência Artificial Voltada à Detecção de Imagens

## 1. Identificação do Trabalho
* **Título:** A Inteligência Artificial Voltada à Detecção de Imagens
* **Autores:** Edlly Silva Cottas, Felipe Siscaro Mendes, Lucca Fernandes Santos, Vinicius da Costa Moretti e William Silva de Jesus Santos
* **Orientador:** Prof. Flavio Maggessi Viola
* **Instituição:** Universidade Veiga de Almeida (UVA) — Bacharelado em Ciência da Computação (Rio de Janeiro, 2026)
* **Palavras-chave:** Inteligência Artificial; Visão Computacional; Detecção de Objetos; YOLO; Equipamento de Proteção Individual.

---

## 2. Contextualização, Objetivos e Justificativa

### Objetivo Geral
Investigar a aplicação da Inteligência Artificial na detecção de objetos em imagens — com foco na família de modelos **YOLO (*You Only Look Once*)** e na biblioteca **Ultralytics** — e desenvolver um protótipo funcional de detecção de Equipamentos de Proteção Individual (EPI) em tempo real.

### Justificativa
A segurança do trabalho é um desafio crítico no Brasil. Segundo estudo do Ministério do Trabalho e Emprego (2026), em 2025 o país atingiu o maior patamar da série iniciada em 2016, com **806.011 acidentes de trabalho** e **3.644 óbitos** (além de mais de 106 milhões de dias perdidos em dez anos). Embora a **NR-6** exija o fornecimento e a fiscalização do uso de EPIs, inspeções puramente humanas não conseguem monitorar continuamente todos os trabalhadores. A visão computacional surge como ferramenta de apoio automatizado aproveitando câmeras já existentes.

### Metodologia
Pesquisa de natureza aplicada com abordagem qualitativa e quantitativa, dividida em quatro etapas:
1. Revisão bibliográfica de fundamentos teóricos e artigos científicos (IEEE Xplore, ScienceDirect, arXiv, MDPI, SBC OpenLib).
2. Análise comparativa de quatro cenários de aplicação do YOLO.
3. Desenvolvimento do protótipo funcional (**VigiaEPI**).
4. Definição do protocolo de testes e avaliação experimental.

---

## 3. Referencial Teórico e Revisão Bibliográfica

### Fundamentos de IA e Visão Computacional
O trabalho percorre a evolução da IA (abordagem de agente racional), Aprendizado de Máquina (supervisionado, função de perda, SGD, *overfitting*/*underfitting*), Redes Neurais Artificiais (*backpropagation*, funções ReLU/SiLU, otimizadores AdamW e MuSGD) e **Redes Neurais Convolucionais (CNNs)**, destacando o uso de **aprendizagem por transferência (*transfer learning*)** a partir de modelos pré-treinados no conjunto **COCO**.

### Evolução da Detecção de Objetos e Família YOLO
* **Métodos clássicos:** Características manuais como Viola-Jones (Haar + AdaBoost) e HOG + SVM.
* **Detectores de dois estágios:** Família R-CNN até a Faster R-CNN (precisos, mas mais lentos).
* **Detectores de estágio único e Transformers:** YOLO, SSD e DETR.
* **Evolução do YOLO (2016–2026):** Do YOLOv1 (regressão em grade única $S \times S$) até arquiteturas modernas com *backbone* CSP, *neck* FPN+PAN e *head* desacoplada *anchor-free*.
* **Destaque — YOLO26 (2026):** Versão escolhida para o protótipo, projetada para dispositivos de borda (*edge*). Principais inovações:
  * Execução nativamente fim a fim (*end-to-end*), **sem NMS** (*Non-Maximum Suppression*).
  * Remoção da *Distribution Focal Loss* (DFL), facilitando exportação e quantização.
  * Uso de **ProgLoss** e **STAL** para melhorar a detecção de objetos pequenos.
  * Otimizador híbrido **MuSGD** e inferência em CPU até 43% mais rápida que a geração anterior.

### Métricas de Avaliação
O desempenho de detectores é medido por:
* **IoU (*Intersection over Union*):** Sobreposição entre a caixa prevista e a real.
* **Precisão, Recall e F1-Score:** Equilíbrio entre falsos positivos e falsos negativos.
* **mAP (*mean Average Precision*):** Principalmente $\text{mAP}@0,5$ e $\text{mAP}@0,5:0,95$.
* **Eficiência:** Latência (ms), taxa de quadros (**FPS**), número de parâmetros e FLOPs.

### Aplicações do YOLO Revisadas
Foram analisados estudos em quatro domínios:
1. **Monitoramento inteligente de trânsito:** Detecção e contagem de veículos (ex.: YOLOv2 adaptado, base UA-DETRAC, rastreadores SORT e ByteTrack).
2. **Detecção de EPI:** Identificação de trabalhadores com/sem capacete e colete (Faster R-CNN, GDUT-HWD, YOLOv3, YOLO vs. SSD).
3. **Classificação de maturação de frutas:** Contagem e classificação agrícola (MangoYOLO, YOLO-Tomato com caixas circulares).
4. **Detecção de vagas de estacionamento:** Monitoramento de ocupação (bases PKLot e CNRPark-EXT, YOLOv8).

**Conclusão da revisão:** Todos os domínios enfrentam desafios semelhantes (oclusão, iluminação, objetos pequenos e representatividade de dados) e demonstram que a saída do detector precisa de uma **camada de regras de negócio** para gerar informação útil.

---

## 4. Proposta de Implementação: VigiaEPI

O **VigiaEPI** é um protótipo funcional desenvolvido em Python (com Ultralytics, PyTorch, OpenCV e NumPy) para detectar, em tempo real, o uso de **capacete de segurança** e **colete de alta visibilidade** em imagens, vídeos, webcams ou câmeras IP (RTSP).

### Estrutura do Projeto (Programas Principais)
* `treinar.py`: Executa o treinamento via *transfer learning* e salva o melhor peso em `modelos/epi.pt`.
* `detectar_epi.py`: Executa a inferência em tempo real, aplica as regras de conformidade, exibe alertas visuais/sonoros e registra ocorrências.
* `coletar_bones.py`: Utilitário para capturar e auto-rotular imagens de pessoas usando boné, ensinando o modelo a não confundir bonés com capacetes.
* `baixar_modelo.py`: Alternativa para baixar um modelo pré-treinado de terceiros.

### Arquitetura em Duas Etapas
1. **Etapa Offline (Treinamento):** Utiliza o modelo base **YOLO26s** ($640 \times 640$ pixels, 100 épocas, *batch* 16, *patience* 25, otimizador AdamW e *data augmentation* padrão com Mosaic) treinado sobre um **conjunto de dados brasileiro de EPI** do Roboflow Universe (licença CC BY 4.0, com as classes `Balaclava`, `C_eletrica`, `Capacete`, `Operacional` e `colete`), podendo também utilizar o conjunto `Construction-PPE` da Ultralytics.
2. **Etapa Online (Inferência):** Como o conjunto brasileiro não possui classe de pessoa, o sistema executa **dois modelos por quadro**: o modelo de EPI (`epi.pt`) e um modelo auxiliar YOLO26s pré-treinado no COCO (`yolo26s.pt`) restrito à classe `person`.

### Lógica de Conformidade e Alertas
* **Mapeamento dinâmico por nome:** As classes do modelo são lidas em tempo de execução e convertidas em categorias internas (`pessoa`, `capacete`, `sem_capacete`, `colete`, `sem_colete`) por palavras-chave em português e inglês, garantindo independência do dataset.
* **Associação geométrica EPI–pessoa:** Para cada pessoa detectada (largura $w$ e altura $h$), define-se uma margem lateral de $15\%$ de $w$:
  * **Região da cabeça:** de $-15\%$ a $+40\%$ de $h$ a partir do topo da caixa.
  * **Região do tronco:** de $10\%$ a $85\%$ de $h$.
  * Um equipamento só é validado se seu centro estiver dentro da região correspondente (evitando validar um capacete segurado na mão).
* **Confirmação temporal e registro:** Uma infração só dispara alerta após persistir por **8 quadros consecutivos** (configurável). Confirmada a violação, o sistema exibe borda vermelha, emite bipe sonoro, salva a foto do quadro na pasta `ocorrencias/` e grava data, hora e contagens em `registro.csv`, respeitando um intervalo mínimo de **5 segundos** entre registros.

### Portabilidade, Ética e LGPD
* **Hardware:** Suporta GPU NVIDIA (CUDA), GPU AMD no Linux (ROCm), GPU AMD/Intel no Windows 11 24H2+ (via conversão automática para **ONNX** + Windows ML) e execução apenas em CPU (com opção de exportação para OpenVINO).
* **Privacidade (LGPD):** Finalidade estritamente preventiva (não punitiva), sem reconhecimento facial, sem gravação contínua por padrão e com registro anônimo apenas de contagens e fotos de violações confirmadas.
* **Licenciamento:** Uso acadêmico sob licença AGPL-3.0 da Ultralytics e CC BY 4.0 do dataset brasileiro.

---

## 5. Testes e Protocolo de Avaliação

O Capítulo 4 estabelece um protocolo estruturado em quatro frentes com critérios claros de aceitação:

| Frente de Avaliação | Método | Critério de Aceitação / Meta |
| :--- | :--- | :--- |
| **Regras de conformidade** | Testes unitários automatizados (`unittest`) com 10 cenários sintéticos | $100\%$ dos casos aprovados |
| **Desempenho do detector** | Validação em subconjunto de teste inédito + conjunto de robustez (bonés, camisetas vivas) | $\text{mAP}@0,5 > 85\%$ (capacete e colete) e $\text{Precisão} > 90\%$ (capacete); queda de falsos positivos após ajuste |
| **Sistema em tempo real** | Avaliação no nível de eventos em vídeos anotados (taxa de alertas corretos, alarmes falsos/hora, tempo até o alerta) | Alertas consistentes para violações reais com baixo índice de alarmes falsos |
| **Desempenho computacional** | Medição de FPS e latência em GPU NVIDIA, GPU AMD (Windows ML) e CPU ($640$ e $480$ px) | $\ge 15\text{ FPS}$ em GPU de uso geral (RNF01) |

---

## 6. Considerações Finais

### Conclusões
O trabalho demonstra que a família YOLO — especialmente o YOLO26 sem NMS — oferece um equilíbrio eficaz entre velocidade e precisão para aplicações reais. O **VigiaEPI** cumpre o objetivo proposto ao unir detecção moderna, independência de modelo via mapeamento por nome, portabilidade via ONNX e adaptação prática contra falsos positivos (como bonés).

### Limitações Conhecidas
* Ausência de EPI é inferida pela falta de detecção (um capacete não detectado gera alarme falso).
* Confirmação temporal é contabilizada para a cena global, e não por indivíduo (falta rastreamento).
* Regiões de cabeça e tronco assumem postura ereta; pessoas agachadas, deitadas ou sobrepostas podem gerar erros de associação.
* Execução de dois modelos por quadro aumenta a latência em hardware modesto.
* Imagens salvas ainda não possuem desfoque automático de rostos e a exclusão de registros antigos é manual.

### Trabalhos Futuros
* Executar e publicar os resultados do protocolo de avaliação em vídeos reais de canteiros de obras.
* Integrar rastreamento individual com **ByteTrack** para contagem de confirmação temporal por trabalhador.
* Treinar um **modelo único** contendo pessoas, EPIs, classes explícitas de ausência e exemplos negativos (bonés, camisetas coloridas).
* Implementar desfoque automático de rostos, retenção limitada (ex.: 30 dias), zonas de risco poligonais, painel web multi-câmera e suporte a novos EPIs (luvas, botas e óculos).