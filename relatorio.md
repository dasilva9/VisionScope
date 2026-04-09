# RELATÓRIO TÉCNICO – Atividade Integradora
## VisionScope: Plataforma de Visão Computacional com IA

---

## 🔹 a) Explique o pipeline

O pipeline do VisionScope é uma cadeia sequencial de transformações que leva a imagem bruta até a interpretação inteligente, passando por sete etapas bem definidas:

**Etapa 1 – Aquisição:** A entrada pode ser uma imagem de arquivo (`cv2.imread`) ou um stream de vídeo via `cv2.VideoCapture(0)`. Internamente, a imagem é representada como um array NumPy tridimensional de formato `(altura, largura, 3)` no espaço de cor BGR padrão do OpenCV.

**Etapa 2 – Processamento:** A imagem colorida é convertida para escala de cinza (de 3 canais para 1), reduzindo a dimensionalidade sem perder informação de intensidade. Um filtro de Desfoque Gaussiano (`GaussianBlur` com kernel 7×7) remove ruídos de alta frequência. Em seguida, o detector de bordas de Canny calcula gradientes de intensidade para localizar contornos dos objetos na cena.

**Etapa 3 – Análise de cor / HSV:** A imagem é convertida para o espaço de cor HSV, que separa a tonalidade (H), a pureza da cor (S) e o brilho (V). No VisionScope, o canal H é rotacionado 60° e o canal S amplificado em 1,6× para evidenciar diferenças cromáticas. Os três canais são exibidos individualmente com mapas de cor distintos para facilitar a inspeção visual.

**Etapa 4 – Histograma:** O histograma de intensidade conta quantos pixels existem em cada nível de brilho (0 a 255) na imagem em escala de cinza. Ele é exibido em tempo real e interpretado automaticamente: médias abaixo de 80 indicam subexposição; acima de 185, superexposição.

**Etapa 5 – Binarização:** Usando o método de Otsu, o sistema calcula automaticamente o limiar ideal que separa pixels de objeto dos pixels de fundo. O resultado é uma imagem binária (preto e branco) que pode ser usada para segmentar regiões de interesse.

**Etapa 6 – IA com YOLOv8:** O frame é passado para a rede neural YOLOv8n, que em uma única inferência detecta múltiplos objetos, retornando suas caixas delimitadoras, classes e scores de confiança. O modo tracking mantém IDs consistentes para rastrear objetos entre frames consecutivos.

**Etapa 7 – Resultado final:** Todas as informações são sobrepostas no frame anotado e exibidas no dashboard: contagem de objetos, FPS, limiar de Otsu, lista de classes detectadas e alerta visual quando o número de objetos supera o limiar configurado.

---

## 🔹 b) Qual a função do histograma?

O histograma mapeia a **distribuição de intensidades** da imagem, ou seja, revela quantos pixels existem em cada tom de cinza de 0 (preto absoluto) a 255 (branco absoluto).

No contexto do pipeline, ele cumpre três papéis fundamentais:

- **Diagnóstico de iluminação:** Uma curva deslocada para a esquerda indica imagem subexposta (escura demais); para a direita, superexposta (clara demais). Uma curva distribuída de forma equilibrada sinaliza boa captação da cena.

- **Base para a binarização inteligente (Otsu):** O algoritmo de Otsu analisa o histograma em busca do ponto de corte que minimiza a variância dentro dos dois grupos (fundo e objeto). Quanto mais bimodal for o histograma, mais precisa tende a ser a segmentação resultante.

- **Suporte para equalização:** Histogramas achatados ou muito concentrados podem ser redistribuídos via `cv2.equalizeHist()`, melhorando o contraste e facilitando etapas posteriores de detecção.

Em resumo, o histograma transforma a percepção visual em dados quantitativos objetivos, permitindo decisões automáticas e reproduzíveis no pipeline.

---

## 🔹 c) Por que usar HSV?

O modelo RGB representa cor como combinação de três canais (vermelho, verde, azul) fortemente correlacionados, misturando informação de cor e luminosidade de forma inseparável. Isso torna operações simples — como "detectar objetos vermelhos independentemente da iluminação" — matematicamente complexas.

O espaço **HSV** resolve isso ao decompor a cor em três eixos perceptualmente independentes:

| Canal | Significado | Escala (OpenCV) |
|-------|-------------|-----------------|
| H (Hue) | Ângulo de tonalidade no círculo de cores | 0 – 179 |
| S (Saturation) | Pureza/intensidade da cor | 0 – 255 |
| V (Value) | Luminosidade | 0 – 255 |

**Por que isso importa na prática?**

- Segmentar um objeto por cor vira uma simples operação de faixa em H+S, sem depender de V (que varia com iluminação e sombras).
- Alterar só a tonalidade ou amplificar só a saturação é direto e não distorce o brilho.
- Algoritmos de rastreamento baseados em cor tornam-se muito mais robustos a variações de luz ambiente.

No VisionScope, a rotação do canal H e o aumento de S demonstram visualmente essa independência: a cena "muda de cor" sem alterar a percepção de profundidade e textura.

---

## 🔹 d) Diferença entre visão humana e computacional

A visão humana é um sistema biológico integrado ao cérebro que extrai **significado semântico** de uma cena em milissegundos, com décadas de aprendizado contextual implícito. A visão computacional opera matematicamente sobre matrizes de números, buscando **padrões estatísticos** aprendidos de grandes conjuntos de dados rotulados.

| Aspecto | Visão Humana | Visão Computacional |
|---|---|---|
| Representação interna | Percepção subjetiva e holística | Array numérico de pixels (0–255) |
| Espaço de cor | Tricromático (cones L, M, S) | BGR/RGB com 3 canais discretos |
| Compreensão | Semântica e contextual | Padrões estatísticos aprendidos |
| Robustez | Alta invariância a pose, luz e escala | Sensível sem augmentation/normalização |
| Velocidade de análise | ~10–12 fixações/segundo | Dezenas a centenas de FPS |
| Aprendizado | Contínuo com poucos exemplos | Requer milhares/milhões de amostras |
| Pontos fracos | Ilusões ópticas, fadiga, viés cognitivo | Adversarial examples, distribuição desconhecida |

O ser humano reconhece uma pessoa pelo jeito de andar mesmo de longe; a visão computacional extrai bordas, frequências e texturas e os associa a categorias por otimização. Redes como YOLO superam humanos em consistência e velocidade para tarefas bem definidas, mas ainda são frágeis diante de cenários fora da distribuição de treinamento.

---

## 🔹 e) Qual técnica de IA foi usada?

Foi utilizada a **YOLOv8 (You Only Look Once – versão 8)**, uma rede neural convolucional (CNN) de última geração para **detecção de objetos em tempo real**, desenvolvida pela Ultralytics.

**Arquitetura resumida:**

1. A imagem de entrada é redimensionada para 640×640 pixels.
2. Um **backbone CNN** (baseado em CSPDarknet/C2f) extrai mapas de características em múltiplas escalas.
3. O **neck FPN (Feature Pyramid Network)** combina features de diferentes resoluções, capturando objetos grandes e pequenos.
4. A **cabeça de detecção** prediz, para cada célula de uma grade, caixas delimitadoras (x, y, w, h), scores de objetividade e probabilidades de classe.
5. O pós-processamento com **Non-Maximum Suppression (NMS)** elimina detecções duplicadas.

**Por que YOLO e não CNN de classificação pura?**

- CNN de classificação → responde "**o que** existe na imagem" (uma única classe global).
- YOLO → responde "**o que** e **onde**" (múltiplos objetos com localização precisa), ideal para cenas complexas com vários objetos simultâneos.

**Modelo utilizado:** `yolov8n.pt` (versão nano) — otimizado para velocidade em CPU/GPU de baixo consumo, mantendo boa precisão para demonstrações e protótipos. Para produção, versões maiores (s, m, l, x) oferecem acurácia significativamente superior.

---

*Relatório produzido como entregável da Atividade Integradora – Visão Computacional com IA.*
