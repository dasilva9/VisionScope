# VisionScope 🔬

### Plataforma de Visão Computacional com IA — Atividade Integradora

Sistema interativo de análise de imagens que integra processamento digital de imagem com detecção de objetos por deep learning, cobrindo as 7 etapas do pipeline de visão computacional em uma interface gráfica profissional.

---

## ✨ Funcionalidades

| Módulo | O que faz |
|--------|-----------|
| **Aquisição** | Abre imagens do disco ou captura da webcam em tempo real |
| **Filtros** | Escala de cinza · Desfoque Gaussiano · Bordas (Canny) |
| **Análise de Cor** | Conversão HSV, rotação de matiz, amplificação de saturação, exibição individual de canais H/S/V |
| **Histograma** | Histograma interativo em tempo real com diagnóstico automático de iluminação |
| **Binarização** | Segmentação automática com limiar de Otsu |
| **IA – YOLOv8** | Detecção de 80 classes COCO com tracking de objetos entre frames |
| **Dashboard** | FPS, contagem por frame, total acumulado, lista de classes, alerta por volume |
| **Filtro de Classes** | Seletor de quais classes devem ser detectadas (popup com todos os 80 rótulos COCO) |

---

## 🖥️ Interface

- Tema escuro com destaque em verde neon (Consolas font)
- Duas abas: **Câmera / Detecção** e **Pipeline de Processamento**
- Thumbnails em tempo real de cada etapa do pipeline
- Slider de confiança mínima ajustável
- Checkbox para ativar Tracking e Filtro de Classes

---

## 🛠️ Tecnologias

- **Python 3.10+**
- **OpenCV** – processamento e captura de imagem
- **Ultralytics YOLOv8** – detecção e tracking de objetos
- **Tkinter + ttk** – interface gráfica
- **Matplotlib** – histograma integrado na UI
- **NumPy** – manipulação de arrays
- **Pillow** – conversão de imagem para Tkinter

---

## 📦 Instalação

```bash
# 1. Clone o repositório
git clone https://github.com/seu-usuario/VisionScope.git
cd VisionScope

# 2. Crie e ative um ambiente virtual
python -m venv venv

# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate

# 3. Instale as dependências
pip install -r requirements.txt

# 4. Execute
python visionscope.py
```

> O arquivo `yolov8n.pt` é baixado automaticamente pelo Ultralytics na primeira execução, caso não esteja presente.

---

## 🗂️ Estrutura do Projeto

```
VisionScope/
├── visionscope.py      # Aplicação principal
├── requirements.txt    # Dependências
├── relatorio.md        # Relatório técnico da atividade
└── README.md           # Este arquivo
```

---

## 🔗 Pipeline – Etapas Implementadas

```
Entrada (webcam / arquivo)
       │
       ▼
[Etapa 1] Aquisição → array NumPy BGR
       │
       ▼
[Etapa 2] Cinza → Desfoque Gaussiano → Bordas Canny
       │
       ▼
[Etapa 3] Conversão HSV → Rotação H + Amplificação S → Canais individuais
       │
       ▼
[Etapa 4] Histograma de intensidade + diagnóstico de iluminação
       │
       ▼
[Etapa 5] Binarização Otsu → imagem binária segmentada
       │
       ▼
[Etapa 6] YOLOv8n → caixas + classes + scores de confiança
       │
       ▼
[Etapa 7] Frame anotado + dashboard de métricas
```

---

## ⚙️ Desafios Implementados

- ✅ **Interface gráfica** – Tkinter com tema escuro, abas e dashboard
- ✅ **Vídeo em tempo real** – captura e processamento via `cv2.VideoCapture`
- ✅ **Tracking de objetos** – `model.track(persist=True)` com IDs persistentes
- ✅ **Filtro de classes** – janela de seleção com todos os 80 rótulos COCO

---

## 📋 Licença

Projeto desenvolvido para fins acadêmicos — Atividade Integradora de Visão Computacional.
