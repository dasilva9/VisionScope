import cv2
import numpy as np
import threading
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
from ultralytics import YOLO
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

TEMA = {
    "fundo":        "#0C0F0A",   # fundo principal quase preto
    "painel":       "#141A10",   # painéis laterais
    "cartao":       "#1C2416",   # cards e campos
    "borda":        "#2E4020",   # bordas sutis
    "destaque":     "#6EE769",   # verde neon principal
    "destaque2":    "#A3E635",   # verde limão alternativo
    "sucesso":      "#4ADE80",   # confirmação
    "aviso":        "#FACC15",   # alerta amarelo
    "perigo":       "#F87171",   # vermelho erro
    "texto":        "#E8F5E2",   # texto claro
    "subtexto":     "#7A9970",   # texto secundário
    "inativo":      "#1A2215",   # áreas inativas
}

ARQUIVO_MODELO      = "yolov8n.pt"
CONF_PADRAO         = 0.50
LIMIAR_ALERTA       = 4
VIDEO_W, VIDEO_H    = 640, 480

CLASSES_COCO = [
    "person","bicycle","car","motorcycle","airplane","bus","train","truck","boat",
    "traffic light","fire hydrant","stop sign","parking meter","bench","bird","cat",
    "dog","horse","sheep","cow","elephant","bear","zebra","giraffe","backpack",
    "umbrella","handbag","tie","suitcase","frisbee","skis","snowboard","sports ball",
    "kite","baseball bat","baseball glove","skateboard","surfboard","tennis racket",
    "bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple",
    "sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake","chair",
    "couch","potted plant","bed","dining table","toilet","tv","laptop","mouse",
    "remote","keyboard","cell phone","microwave","oven","toaster","sink",
    "refrigerator","book","clock","vase","scissors","teddy bear","hair drier",
    "toothbrush",
]


def criar_frame(pai, bg=None, cor_borda=None, espessura=1, **kw):
    bg = bg or TEMA["cartao"]
    if cor_borda:
        return tk.Frame(pai, bg=bg,
                        highlightbackground=cor_borda,
                        highlightthickness=espessura, **kw)
    return tk.Frame(pai, bg=bg, **kw)


def criar_label(pai, texto, tamanho=9, negrito=False, cor=None, bg=None, **kw):
    fonte = ("Consolas", tamanho, "bold" if negrito else "normal")
    return tk.Label(pai, text=texto, font=fonte,
                    fg=cor or TEMA["texto"], bg=bg or TEMA["cartao"], **kw)


def criar_botao(pai, texto, cor_fundo, cor_texto, acao):
    btn = tk.Button(pai, text=texto, command=acao,
                    bg=cor_fundo, fg=cor_texto,
                    font=("Consolas", 9, "bold"),
                    relief="flat", padx=10, pady=5,
                    cursor="hand2", bd=0,
                    activebackground=cor_fundo,
                    activeforeground=cor_texto)
    btn.bind("<Enter>", lambda e: btn.config(relief="ridge"))
    btn.bind("<Leave>", lambda e: btn.config(relief="flat"))
    return btn


def divisor(pai, cor=None, padx=8, pady=5):
    tk.Frame(pai, bg=cor or TEMA["borda"], height=1).pack(
        fill="x", padx=padx, pady=pady)


def aplicar_estilo_notebook(nb: ttk.Notebook):
    estilo = ttk.Style()
    estilo.theme_use("clam")
    estilo.configure("VS.TNotebook",
                     background=TEMA["fundo"], borderwidth=0)
    estilo.configure("VS.TNotebook.Tab",
                     background=TEMA["painel"],
                     foreground=TEMA["subtexto"],
                     font=("Consolas", 9, "bold"),
                     padding=[12, 6])
    estilo.map("VS.TNotebook.Tab",
               background=[("selected", TEMA["cartao"])],
               foreground=[("selected", TEMA["destaque"])])
    nb.configure(style="VS.TNotebook")


class ProcessadorImagem:
    """
    Encapsula todo o pipeline de pré-processamento de imagem:
    Etapa 1 (aquisição) → Etapa 5 (binarização).
    Retorna um dicionário com as imagens de cada etapa.
    """

    @staticmethod
    def executar(frame: np.ndarray) -> dict:
        resultado = {}

   
        resultado["original"] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

  
        cinza  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        desfoc = cv2.GaussianBlur(cinza, (7, 7), 0)
        bordas = cv2.Canny(desfoc, 80, 180)

        resultado["cinza"]  = cv2.cvtColor(cinza,  cv2.COLOR_GRAY2RGB)
        resultado["desfoc"] = cv2.cvtColor(desfoc, cv2.COLOR_GRAY2RGB)
        resultado["bordas"] = cv2.cvtColor(bordas, cv2.COLOR_GRAY2RGB)

    
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(np.float32)
        h_canal, s_canal, v_canal = cv2.split(hsv)

        h_rot = (h_canal + 60) % 180          # rotaciona matiz 60°
        s_amp = np.clip(s_canal * 1.6, 0, 255) # amplifica saturação

        hsv_mod = cv2.merge([h_rot, s_amp, v_canal]).astype(np.uint8)
        resultado["hsv"] = cv2.cvtColor(
            cv2.cvtColor(hsv_mod, cv2.COLOR_HSV2BGR), cv2.COLOR_BGR2RGB)

    
        h8 = (h_canal / 180 * 255).astype(np.uint8)
        resultado["canal_h"] = cv2.cvtColor(
            cv2.applyColorMap(h8, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
        resultado["canal_s"] = cv2.cvtColor(
            cv2.applyColorMap(s_canal.astype(np.uint8), cv2.COLORMAP_COOL), cv2.COLOR_BGR2RGB)
        resultado["canal_v"] = cv2.cvtColor(
            cv2.applyColorMap(v_canal.astype(np.uint8), cv2.COLORMAP_HOT), cv2.COLOR_BGR2RGB)

      
        resultado["hist_pixels"] = cinza.ravel()

        limiar_val, binaria = cv2.threshold(
            desfoc, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        resultado["binaria"]    = cv2.cvtColor(binaria, cv2.COLOR_GRAY2RGB)
        resultado["limiar_val"] = limiar_val

        return resultado

    @staticmethod
    def miniaura(img_rgb: np.ndarray, w=300, h=220) -> ImageTk.PhotoImage:
        return ImageTk.PhotoImage(Image.fromarray(cv2.resize(img_rgb, (w, h))))


class SeletorClasses(tk.Toplevel):
    """Popup scrollable com checkboxes para filtrar classes COCO."""

    def __init__(self, pai, selecionadas: set, ao_confirmar):
        super().__init__(pai)
        self.title("VisionScope – Seleção de Classes")
        self.configure(bg=TEMA["fundo"])
        self.geometry("300x480")
        self.resizable(False, True)
        self._callback = ao_confirmar

        criar_label(self, "Filtrar Classes COCO",
                    tamanho=11, negrito=True,
                    cor=TEMA["destaque"], bg=TEMA["fundo"]).pack(pady=(12, 2))
        criar_label(self, "Marque as classes que deseja detectar.",
                    tamanho=8, cor=TEMA["subtexto"], bg=TEMA["fundo"]).pack(pady=(0, 8))

        outer = tk.Frame(self, bg=TEMA["fundo"])
        outer.pack(fill="both", expand=True, padx=10)

        canv   = tk.Canvas(outer, bg=TEMA["fundo"], highlightthickness=0)
        barra  = ttk.Scrollbar(outer, orient="vertical", command=canv.yview)
        inner  = tk.Frame(canv, bg=TEMA["fundo"])
        inner.bind("<Configure>",
                   lambda e: canv.configure(scrollregion=canv.bbox("all")))
        canv.create_window((0, 0), window=inner, anchor="nw")
        canv.configure(yscrollcommand=barra.set)
        canv.pack(side="left", fill="both", expand=True)
        barra.pack(side="right", fill="y")

        self._vars: dict[str, tk.BooleanVar] = {}
        for cls in sorted(CLASSES_COCO):
            var = tk.BooleanVar(value=(cls in selecionadas))
            self._vars[cls] = var
            tk.Checkbutton(inner, text=f"  {cls}", variable=var,
                           bg=TEMA["fundo"], fg=TEMA["texto"],
                           selectcolor=TEMA["cartao"],
                           font=("Consolas", 9),
                           activebackground=TEMA["fundo"],
                           activeforeground=TEMA["destaque"]).pack(anchor="w", pady=1)

        rodape = tk.Frame(self, bg=TEMA["fundo"])
        rodape.pack(pady=10)
        criar_botao(rodape, "✔  Confirmar",
                    TEMA["sucesso"], TEMA["fundo"], self._confirmar).pack(side="left", padx=5)
        criar_botao(rodape, "Cancelar",
                    TEMA["cartao"], TEMA["texto"], self.destroy).pack(side="left", padx=5)

    def _confirmar(self):
        self._callback({c for c, v in self._vars.items() if v.get()})
        self.destroy()


class VisionScope:

    def __init__(self, janela: tk.Tk):
        self.janela = janela
        self.janela.title("VisionScope – Plataforma de Visão Computacional")
        self.janela.configure(bg=TEMA["fundo"])
        self.janela.resizable(True, True)

        # ── Estado interno ─────────────────────────────────────
        self._rodando         = False
        self._captura         = None
        self._modelo          = None
        self._qtd_frames      = 0
        self._total_detec     = 0
        self._inicio          = 0.0
        self._modo_track      = tk.BooleanVar(value=False)
        self._filtro_ligado   = tk.BooleanVar(value=False)
        self._classes_filtro  : set[str] = {"person", "car", "cat", "dog"}
        self._imgs_pip        : dict = {}   # garante que PhotoImage não seja coletado

        self._inicializar_modelo()
        self._montar_interface()

    def _inicializar_modelo(self):
        try:
            self._modelo = YOLO(ARQUIVO_MODELO)
        except Exception as err:
            messagebox.showerror("VisionScope – Erro ao carregar modelo", str(err))

    def _montar_interface(self):

        topo = tk.Frame(self.janela, bg=TEMA["fundo"])
        topo.pack(fill="x", padx=14, pady=(10, 0))

        tk.Label(topo, text="VisionScope",
                 bg=TEMA["fundo"], fg=TEMA["destaque"],
                 font=("Consolas", 20, "bold")).pack(side="left")
        tk.Label(topo, text="  Plataforma de Visão Computacional com IA",
                 bg=TEMA["fundo"], fg=TEMA["subtexto"],
                 font=("Consolas", 8)).pack(side="left", pady=(8, 0))

        tk.Frame(self.janela, bg=TEMA["borda"], height=1).pack(
            fill="x", padx=14, pady=(8, 0))

  
        self.nb = ttk.Notebook(self.janela)
        aplicar_estilo_notebook(self.nb)
        self.nb.pack(fill="both", expand=True, padx=14, pady=8)

        aba_cam = tk.Frame(self.nb, bg=TEMA["fundo"])
        self.nb.add(aba_cam, text="  Câmera / Detecção  ")
        self._montar_aba_camera(aba_cam)

        aba_pip = tk.Frame(self.nb, bg=TEMA["fundo"])
        self.nb.add(aba_pip, text="  Pipeline de Processamento  ")
        self._montar_aba_pipeline(aba_pip)

        # Rodapé
        tk.Frame(self.janela, bg=TEMA["borda"], height=1).pack(fill="x", padx=14)
        tk.Label(self.janela,
                 text="VisionScope  ·  YOLOv8n  ·  OpenCV  ·  Python  ·  Atividade Integradora",
                 bg=TEMA["fundo"], fg=TEMA["subtexto"],
                 font=("Consolas", 7)).pack(pady=5)


    def _montar_aba_camera(self, pai):
        area = tk.Frame(pai, bg=TEMA["fundo"])
        area.pack(fill="both", expand=True, padx=8, pady=8)

        video_frame = criar_frame(area, bg=TEMA["cartao"],
                                  cor_borda=TEMA["borda"], espessura=1)
        video_frame.grid(row=0, column=0, padx=(0, 8), sticky="nsew")

        self.canvas_cam = tk.Canvas(video_frame,
                                    width=VIDEO_W, height=VIDEO_H,
                                    bg=TEMA["inativo"], highlightthickness=0)
        self.canvas_cam.pack(padx=2, pady=2)
        self._desenhar_tela_inicial()

    
        lateral = tk.Frame(area, bg=TEMA["painel"], width=240,
                           highlightbackground=TEMA["borda"],
                           highlightthickness=1)
        lateral.grid(row=0, column=1, sticky="nsew")
        lateral.grid_propagate(False)
        area.grid_columnconfigure(0, weight=1)

        tk.Label(lateral, text="[ STATUS ]",
                 bg=TEMA["painel"], fg=TEMA["destaque"],
                 font=("Consolas", 11, "bold")).pack(pady=(12, 2))
        divisor(lateral)

     
        def metrica(titulo, atributo, cor_valor=None):
            card = criar_frame(lateral, bg=TEMA["cartao"],
                               cor_borda=TEMA["borda"], espessura=1)
            card.pack(fill="x", padx=8, pady=3)
            tk.Label(card, text=titulo,
                     bg=TEMA["cartao"], fg=TEMA["subtexto"],
                     font=("Consolas", 7)).pack(anchor="w", padx=6, pady=(5, 0))
            lbl = tk.Label(card, text="—",
                           bg=TEMA["cartao"],
                           fg=cor_valor or TEMA["destaque"],
                           font=("Consolas", 18, "bold"))
            lbl.pack(anchor="w", padx=6, pady=(0, 5))
            setattr(self, atributo, lbl)

        metrica("FPS em tempo real",       "lbl_fps")
        metrica("Objetos no frame",        "lbl_frame_obj")
        metrica("Total de detecções",      "lbl_total_det")
        metrica("Limiar de Otsu",          "lbl_otsu", TEMA["destaque2"])

        divisor(lateral)

        self.lbl_estado = tk.Label(lateral, text="◉ Aguardando entrada",
                                   bg=TEMA["painel"], fg=TEMA["subtexto"],
                                   font=("Consolas", 9, "bold"))
        self.lbl_estado.pack(pady=5)

        divisor(lateral)

        tk.Label(lateral, text="Objetos detectados:",
                 bg=TEMA["painel"], fg=TEMA["subtexto"],
                 font=("Consolas", 7)).pack(anchor="w", padx=10, pady=(4, 2))

        self.caixa_classes = tk.Text(lateral,
                                     bg=TEMA["fundo"], fg=TEMA["sucesso"],
                                     font=("Consolas", 9), height=8,
                                     state="disabled", relief="flat",
                                     bd=0, padx=5)
        self.caixa_classes.pack(padx=8, fill="x", pady=(0, 4))

        divisor(lateral)

        # Slider de confiança
        tk.Label(lateral, text="Conf. mínima (YOLO):",
                 bg=TEMA["painel"], fg=TEMA["subtexto"],
                 font=("Consolas", 7)).pack(anchor="w", padx=10, pady=(4, 0))

        self.slider_conf = tk.Scale(lateral,
                                    from_=0.10, to=0.95, resolution=0.05,
                                    orient="horizontal",
                                    bg=TEMA["painel"], fg=TEMA["texto"],
                                    highlightthickness=0,
                                    troughcolor=TEMA["inativo"],
                                    activebackground=TEMA["destaque"],
                                    length=210, font=("Consolas", 8))
        self.slider_conf.set(CONF_PADRAO)
        self.slider_conf.pack(padx=8, pady=(0, 8))

  
        controles = tk.Frame(pai, bg=TEMA["fundo"])
        controles.pack(fill="x", padx=8, pady=(0, 6))

        btn_row = tk.Frame(controles, bg=TEMA["fundo"])
        btn_row.pack(side="left")

        criar_botao(btn_row, "▶  Webcam",
                    TEMA["sucesso"], TEMA["fundo"],
                    self.ligar_webcam).pack(side="left", padx=3)
        criar_botao(btn_row, "📂  Imagem",
                    TEMA["cartao"], TEMA["texto"],
                    self.abrir_imagem).pack(side="left", padx=3)
        criar_botao(btn_row, "⏹  Parar",
                    TEMA["perigo"], TEMA["texto"],
                    self.parar).pack(side="left", padx=3)
        criar_botao(btn_row, "⚙  Classes",
                    TEMA["cartao"], TEMA["texto"],
                    self.abrir_seletor_classes).pack(side="left", padx=3)

        opc_row = tk.Frame(controles, bg=TEMA["fundo"])
        opc_row.pack(side="left", padx=14)

        for texto, var in [("Tracking", self._modo_track),
                            ("Filtrar classes", self._filtro_ligado)]:
            tk.Checkbutton(opc_row, text=texto, variable=var,
                           bg=TEMA["fundo"], fg=TEMA["texto"],
                           selectcolor=TEMA["cartao"],
                           font=("Consolas", 9),
                           activebackground=TEMA["fundo"],
                           activeforeground=TEMA["destaque"]).pack(side="left", padx=6)

   
    _ETAPAS = [
        ("original",  "Etapa 1 – Original",               "◈ Aquisição de Imagem"),
        ("cinza",     "Etapa 2 – Escala de Cinza",         "◈ Processamento de Imagem"),
        ("desfoc",    "Etapa 2 – Desfoque Gaussiano",      "◈ Processamento de Imagem"),
        ("bordas",    "Etapa 2 – Bordas (Canny)",          "◈ Processamento de Imagem"),
        ("hsv",       "Etapa 3 – HSV Modificado",          "◈ Análise de Cor (HSV)"),
        ("canal_h",   "Etapa 3 – Canal Matiz (H)",         "◈ Análise de Cor (HSV)"),
        ("canal_s",   "Etapa 3 – Canal Saturação (S)",     "◈ Análise de Cor (HSV)"),
        ("canal_v",   "Etapa 3 – Canal Valor (V)",         "◈ Análise de Cor (HSV)"),
        ("binaria",   "Etapa 5 – Binarização (Otsu)",      "◈ Binarização / Segmentação"),
    ]

    def _montar_aba_pipeline(self, pai):
        tk.Label(pai,
                 text="Etapas aplicadas frame a frame — atualizadas em tempo real.",
                 bg=TEMA["fundo"], fg=TEMA["subtexto"],
                 font=("Consolas", 8)).pack(anchor="w", padx=12, pady=(8, 4))

        outer = tk.Frame(pai, bg=TEMA["fundo"])
        outer.pack(fill="both", expand=True, padx=8, pady=(0, 4))

        canv_scroll = tk.Canvas(outer, bg=TEMA["fundo"], highlightthickness=0)
        barra_v     = ttk.Scrollbar(outer, orient="vertical",
                                    command=canv_scroll.yview)
        self._pip_container = tk.Frame(canv_scroll, bg=TEMA["fundo"])
        self._pip_container.bind(
            "<Configure>",
            lambda e: canv_scroll.configure(
                scrollregion=canv_scroll.bbox("all")))

        canv_scroll.create_window((0, 0), window=self._pip_container, anchor="nw")
        canv_scroll.configure(yscrollcommand=barra_v.set)
        canv_scroll.pack(side="left", fill="both", expand=True)
        barra_v.pack(side="right", fill="y")

        self._labels_pip : dict[str, tk.Label] = {}

        grupos_vistos  = []
        frames_grupos  = {}

        for chave, titulo, grupo in self._ETAPAS:
            if grupo not in grupos_vistos:
                grupos_vistos.append(grupo)

                cabec = tk.Frame(self._pip_container, bg=TEMA["fundo"])
                cabec.pack(fill="x", padx=6, pady=(10, 4))
                tk.Label(cabec, text=grupo,
                         bg=TEMA["fundo"], fg=TEMA["destaque"],
                         font=("Consolas", 10, "bold")).pack(side="left")
                tk.Frame(cabec, bg=TEMA["borda"], height=1).pack(
                    side="left", fill="x", expand=True, padx=(6, 0), pady=5)

                area_cards = tk.Frame(self._pip_container, bg=TEMA["fundo"])
                area_cards.pack(fill="x", padx=6)
                frames_grupos[grupo] = (area_cards, 0)

            area, col = frames_grupos[grupo]
            card = criar_frame(area, bg=TEMA["cartao"],
                               cor_borda=TEMA["borda"], espessura=1)
            card.grid(row=0, column=col, padx=5, pady=3, sticky="n")

            tk.Label(card, text=titulo,
                     bg=TEMA["cartao"], fg=TEMA["subtexto"],
                     font=("Consolas", 7, "bold")).pack(pady=(6, 3))

            lbl_img = tk.Label(card, bg=TEMA["cartao"])
            lbl_img.pack(padx=5, pady=(0, 6))
            self._labels_pip[chave] = lbl_img

            frames_grupos[grupo] = (area, col + 1)

        cabec_hist = tk.Frame(self._pip_container, bg=TEMA["fundo"])
        cabec_hist.pack(fill="x", padx=6, pady=(10, 4))
        tk.Label(cabec_hist, text="◈ Histograma de Intensidade (Etapa 4)",
                 bg=TEMA["fundo"], fg=TEMA["destaque"],
                 font=("Consolas", 10, "bold")).pack(side="left")
        tk.Frame(cabec_hist, bg=TEMA["borda"], height=1).pack(
            side="left", fill="x", expand=True, padx=(6, 0), pady=5)

        card_hist = criar_frame(self._pip_container,
                                bg=TEMA["cartao"],
                                cor_borda=TEMA["borda"], espessura=1)
        card_hist.pack(fill="x", padx=12, pady=(0, 6))

        self.figura, self.eixo = plt.subplots(
            figsize=(9, 2.2), facecolor=TEMA["cartao"])
        self.figura.subplots_adjust(left=0.06, right=0.98, top=0.84, bottom=0.22)
        self.canvas_hist = FigureCanvasTkAgg(self.figura, master=card_hist)
        self.canvas_hist.get_tk_widget().pack(padx=8, pady=(8, 4), fill="x")

        self.lbl_info_hist = tk.Label(card_hist,
                                      text="Limiar Otsu: —  |  Iluminação: —",
                                      bg=TEMA["cartao"], fg=TEMA["destaque2"],
                                      font=("Consolas", 9))
        self.lbl_info_hist.pack(pady=(0, 8))

        tk.Label(pai,
                 text="Os painéis são atualizados a cada frame processado.",
                 bg=TEMA["fundo"], fg=TEMA["subtexto"],
                 font=("Consolas", 7)).pack(pady=(0, 4))

    def _desenhar_tela_inicial(self):
        c = self.canvas_cam
        c.delete("all")
        c.create_rectangle(0, 0, VIDEO_W, VIDEO_H,
                            fill=TEMA["inativo"], outline="")

        for x in range(0, VIDEO_W + 1, 64):
            c.create_line(x, 0, x, VIDEO_H, fill=TEMA["cartao"], width=1)
        for y in range(0, VIDEO_H + 1, 48):
            c.create_line(0, y, VIDEO_W, y, fill=TEMA["cartao"], width=1)
        c.create_rectangle(2, 2, VIDEO_W - 2, VIDEO_H - 2,
                            outline=TEMA["borda"], width=1)

        c.create_text(VIDEO_W // 2, VIDEO_H // 2 - 30,
                      text="VisionScope",
                      font=("Consolas", 26, "bold"),
                      fill=TEMA["destaque"])
        c.create_text(VIDEO_W // 2, VIDEO_H // 2 + 10,
                      text="▶ Webcam    /    📂 Imagem",
                      font=("Consolas", 11),
                      fill=TEMA["subtexto"])
        c.create_text(VIDEO_W // 2, VIDEO_H - 18,
                      text="YOLOv8n · OpenCV · Python",
                      font=("Consolas", 8),
                      fill=TEMA["borda"])

    def ligar_webcam(self):
        if self._rodando:
            return
        self._captura = cv2.VideoCapture(0)
        if not self._captura.isOpened():
            messagebox.showerror("VisionScope",
                                 "Não foi possível acessar a webcam.")
            return
        self._rodando      = True
        self._qtd_frames   = 0
        self._total_detec  = 0
        self._inicio       = time.time()
        threading.Thread(target=self._loop_captura, daemon=True).start()

    def abrir_imagem(self):
        caminho = filedialog.askopenfilename(
            filetypes=[("Imagens", "*.jpg *.jpeg *.png *.bmp *.webp")])
        if not caminho:
            return
        frame = cv2.imread(caminho)
        if frame is None:
            messagebox.showerror("VisionScope",
                                 "Não foi possível carregar a imagem.")
            return
        self._processar_e_exibir(frame, fps=None)

    def parar(self):
        self._rodando = False
        if self._captura:
            self._captura.release()
            self._captura = None
        self.janela.after(0, self.lbl_estado.config,
                          {"text": "◉ Parado", "fg": TEMA["subtexto"]})

    def abrir_seletor_classes(self):
        SeletorClasses(self.janela, self._classes_filtro,
                       lambda s: setattr(self, "_classes_filtro", s))

    def _loop_captura(self):
        while self._rodando and self._captura and self._captura.isOpened():
            ok, frame = self._captura.read()
            if not ok:
                break
            self._qtd_frames += 1
            elapsed = time.time() - self._inicio
            fps = self._qtd_frames / elapsed if elapsed > 0 else 0
            self._processar_e_exibir(frame, fps=fps)
        self._rodando = False

    def _processar_e_exibir(self, frame: np.ndarray, fps: float | None):
        conf = float(self.slider_conf.get())

    
        dados_pip = ProcessadorImagem.executar(frame)
        limiar    = dados_pip.get("limiar_val", 0)

       
        if self._modo_track.get():
            resultados = self._modelo.track(frame, persist=True, conf=conf)
        else:
            resultados = self._modelo(frame, conf=conf, verbose=False)

        anotado = resultados[0].plot()

  
        ids_cls  = resultados[0].boxes.cls.cpu().numpy().astype(int) \
                   if len(resultados[0].boxes) else []
        nomes    = [self._modelo.names[c] for c in ids_cls]

      
        if self._filtro_ligado.get() and self._classes_filtro:
            idx_ok = [i for i, n in enumerate(nomes) if n in self._classes_filtro]
            if len(idx_ok) < len(nomes):
                anotado = frame.copy()
                for i in idx_ok:
                    caixa = resultados[0].boxes.xyxy[i].cpu().numpy().astype(int)
                    x1, y1, x2, y2 = caixa
                    cv2.rectangle(anotado, (x1, y1), (x2, y2),
                                  (100, 230, 100), 2)
                    cv2.putText(anotado, nomes[i], (x1, y1 - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                                (100, 230, 100), 2)
            nomes = [n for n in nomes if n in self._classes_filtro]

   
        if self._modo_track.get() and resultados[0].boxes.id is not None:
            track_ids = resultados[0].boxes.id.cpu().numpy()
            for i, tid in enumerate(track_ids):
                if i >= len(resultados[0].boxes.xyxy):
                    continue
                caixa = resultados[0].boxes.xyxy[i].cpu().numpy().astype(int)
                cv2.putText(anotado, f"#ID{int(tid)}",
                            (caixa[0], caixa[1] - 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                            (200, 255, 150), 2)

        qtd = len(nomes)
        self._total_detec += qtd

  
        if qtd > LIMIAR_ALERTA:
            cv2.rectangle(anotado, (0, 0),
                          (anotado.shape[1], 38), (30, 10, 10), -1)
            cv2.putText(anotado,
                        f"ALERTA: {qtd} objetos detectados",
                        (10, 26), cv2.FONT_HERSHEY_SIMPLEX,
                        0.72, (200, 80, 80), 2)

        info_y = 65 if qtd > LIMIAR_ALERTA else 22
        cv2.putText(anotado, f"Obj: {qtd}",
                    (10, info_y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (180, 255, 160), 2)
        if fps:
            cv2.putText(anotado, f"FPS: {fps:.1f}",
                        (10, info_y + 24), cv2.FONT_HERSHEY_SIMPLEX,
                        0.52, (140, 200, 140), 2)
        cv2.putText(anotado, f"Otsu: {limiar:.0f}",
                    (10, info_y + 46), cv2.FONT_HERSHEY_SIMPLEX,
                    0.46, (110, 170, 110), 2)

  
        img_rgb = cv2.cvtColor(anotado, cv2.COLOR_BGR2RGB)
        h_, w_  = img_rgb.shape[:2]
        escala  = min(VIDEO_W / w_, VIDEO_H / h_, 1.0)
        img_rgb = cv2.resize(img_rgb,
                             (int(w_ * escala), int(h_ * escala)))
        img_tk  = ImageTk.PhotoImage(Image.fromarray(img_rgb))

     
        self.janela.after(
            0, self._atualizar_interface,
            img_tk, qtd, fps,
            list(set(nomes)), limiar, dados_pip)


    def _atualizar_interface(self, img_tk, qtd, fps,
                              classes_unicas, limiar, dados_pip):
     
        self.canvas_cam.delete("all")
        self.canvas_cam.imgtk = img_tk
        self.canvas_cam.create_image(0, 0, anchor="nw", image=img_tk)

        self.lbl_fps.config(text=f"{fps:.1f}" if fps else "—")
        self.lbl_frame_obj.config(
            text=str(qtd),
            fg=TEMA["perigo"] if qtd > LIMIAR_ALERTA else TEMA["destaque"])
        self.lbl_total_det.config(text=str(self._total_detec))
        self.lbl_otsu.config(text=f"{limiar:.0f}")

        if qtd > LIMIAR_ALERTA:
            self.lbl_estado.config(text="⚠ ALERTA!", fg=TEMA["perigo"])
        elif qtd > 0:
            self.lbl_estado.config(text="◉ Detectando", fg=TEMA["sucesso"])
        else:
            self.lbl_estado.config(text="◉ Aguardando", fg=TEMA["subtexto"])

        self.caixa_classes.config(state="normal")
        self.caixa_classes.delete("1.0", "end")
        for cls in sorted(classes_unicas):
            self.caixa_classes.insert("end", f"  » {cls}\n")
        self.caixa_classes.config(state="disabled")


        self._atualizar_pipeline(dados_pip, limiar)

    def _atualizar_pipeline(self, dados: dict, limiar: float):

        for chave, lbl in self._labels_pip.items():
            if chave in dados:
                tk_img = ProcessadorImagem.miniaura(dados[chave])
                self._imgs_pip[chave] = tk_img
                lbl.config(image=tk_img)


        pixels = dados.get("hist_pixels")
        if pixels is not None:
            self.eixo.clear()
            self.eixo.set_facecolor(TEMA["cartao"])
            self.figura.patch.set_facecolor(TEMA["cartao"])
            self.eixo.hist(pixels, bins=256, range=(0, 256),
                           color=TEMA["destaque"], alpha=0.85, linewidth=0)
            self.eixo.set_xlim(0, 255)
            self.eixo.tick_params(colors=TEMA["subtexto"], labelsize=7)
            for spine in self.eixo.spines.values():
                spine.set_edgecolor(TEMA["borda"])
            self.eixo.set_xlabel("Intensidade (0 – 255)",
                                 color=TEMA["subtexto"], fontsize=8)
            self.eixo.set_ylabel("Frequência",
                                 color=TEMA["subtexto"], fontsize=8)
            self.eixo.set_title("Histograma de Intensidade – Escala de Cinza",
                                color=TEMA["texto"], fontsize=9)
            self.canvas_hist.draw()

            media = float(np.mean(pixels))
            if media < 80:
                classificacao = "Subexposta (muito escura)"
            elif media > 185:
                classificacao = "Superexposta (muito clara)"
            else:
                classificacao = "Boa dinâmica tonal"

            self.lbl_info_hist.config(
                text=f"Limiar Otsu: {limiar:.0f}  |  Iluminação: {classificacao}")

if __name__ == "__main__":
    janela_principal = tk.Tk()
    app = VisionScope(janela_principal)
    janela_principal.mainloop()
