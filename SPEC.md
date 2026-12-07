# Especificação Técnica & Experimental — Estimação do Olhar em Webcam Comum e Prancha de Comunicação Assistiva Calibrada

> **Tese central do projeto:** Em vez de desenhar uma interface assistiva por tentativa e erro, este projeto **mede primeiro o limite físico e estatístico** de estimação do olhar em webcams RGB comuns (`MPIIFaceGaze`, protocolo *Leave-One-Subject-Out* em 15 sujeitos, CPU via `ONNX Runtime`) e usa o **percentil 95 do erro angular real ($\theta_{p95}$)** para dimensionar matematicamente uma prancha digital de Comunicação Aumentativa e Alternativa (CAA) voltada a pacientes com perda severa de fala e motricidade (ELA / AVC de tronco).

---

## 1. Enquadramento do Problema e Assimetria de Custo

- **Saída do modelo (experimento):** vetor unitário 3D de direção do olhar $\hat{\mathbf{g}} \in \mathbb{R}^3$ (ou par angular $(\theta_{\text{pitch}}, \phi_{\text{yaw}})$ no espaço normalizado da câmera), avaliado por **erro angular em graus (`°`)**:

$$\varepsilon(\hat{\mathbf{g}}, \mathbf{g}) = \arccos\!\left( \frac{\hat{\mathbf{g}} \cdot \mathbf{g}}{\|\hat{\mathbf{g}}\|\,\|\mathbf{g}\|} \right) \cdot \frac{180}{\pi}$$

- **Saída do sistema (aplicação CAA):** seleção discreta entre $K \in \{4, 6, 8\}$ macro-zonas angulares na tela mediante fixação sustentada (*dwell time*).
- **Assimetria de erro:** em pacientes com ELA ou síndrome do encarceramento, **um falso positivo (acionar a zona ou frase errada)** custa muito mais caro do que adicionar `200–300 ms` ao tempo de confirmação, pois desfazer um erro exige múltiplos comandos extras e acelera a fadiga oculomotora. O sistema prioriza **baixa taxa de falso disparo** e **recusa explícita** fora do envelope validado.

---

## 2. Física de Captura e Auditoria de Dados

- **Gargalo óptico documentado:** a `600 mm` em uma webcam 720p (`~1,85 px/mm`), a íris (`~11,7 mm`) ocupa apenas **21–24 pixels**, onde `1°` de rotação ocular equivale a `~0,39 sub-pixel`.
- **Fonte primária de treino e benchmark:** **`MPIIFaceGaze` / `MPIIGaze` (normalizado)** — `15 sujeitos` (`p00`–`p14`), `~37.667` capturas reais em webcams de notebooks sob uso cotidiano (variação natural de iluminação ambiente, brilho de tela, distância, pose cefálica e presença de óculos).
- **Licença e governança:** dataset licenciado pelo Max Planck Institute for Informatics para **pesquisa acadêmica não comercial** (restrição mantida sobre os pesos treinados derivados).

---

## 3. Protocolo de Split Sem Vazamento

- **Unidade de agrupamento estrita:** **Sujeito (`subject_id`)**. Nenhuma imagem, sessão ou dia do sujeito avaliado entra no treino ou na escolha de hiperparâmetros.
- **Dois regimes de avaliação reportados separadamente:**
  1. **Calibration-Free (15-fold LOSO puro):** treino em 13 sujeitos, validação/early-stopping em 1 sujeito disjunto, teste congelado no 15º sujeito inédito (repetido nos 15 folds, reportando `média ± DP`, `mediana` e `p95` entre sujeitos).
  2. **Few-Shot Personal Calibration (5 e 9 pontos):** mantendo os pesos da rede **100% congelados**, ajusta-se apenas um corretor linear regularizado (`Ridge`) em $M \in \{5, 9\}$ pontos de calibração do sujeito-alvo e avalia-se no restante disjunto das sessões daquele sujeito — medindo quanto uma calibração de 15 segundos reduz o viés anatômico individual (*ângulo kappa* ocular).

---

## 4. Escada de Baselines e Ablações (1 Variável por Vez)

| ID | Modelo / Variante | Entrada | Papel metodológico |
| :--- | :--- | :--- | :--- |
| `B0_HeadPose_Only` | Regressão `Ridge` apenas na pose 3D | $(\text{pitch}, \text{yaw}, \text{roll})$ da cabeça | Baseline trivial (mede quanto a cabeça sozinha explica o ponto olhado) |
| `B1_Classic_Iris` | Deslocamento geométrico da íris + HOG/intensidade + `Ridge` / `LightGBM` | Vetor íris–cantos oculares + pose 3D | Baseline clássico obrigatório sem deep learning |
| `M1_CNN_EyesOnly` | Backbone leve (`ResNet-18` enxuta ou `MobileNetV3-Small`) | Par periocular retificado (`60×36`) | Mede capacidade visual sem contexto explícito de pose |
| `M2_CNN_Multimodal` | Backbone visual + fusão explícita do vetor de pose cefálica | Olhos (`60×36`) + pose 3D | Modelo principal (referência publicada `MPIIGaze`) |
| `M2_ONNX_INT8` | `M2` exportado para `ONNX Runtime` CPU (`FP32` vs. `INT8`) | Olhos (`60×36`) + pose 3D | Mede custo real de quantização por subgrupo vs. ganho de latência |

---

## 5. Métricas Honestas, Estratificação e Envelope de Recusa

1. **Métricas primárias no benchmark:**
   - Erro angular médio, mediano e **p95 ($\theta_{p95}$)** em graus (`°`) com IC 95% via *bootstrap* por sujeito.
   - Acurácia de seleção simulada para grades de $K \in \{4, 6, 8, 12\}$ zonas na tela e **Taxa de Transferência de Informação (ITR, bits/min)**.
   - Latência ponta a ponta em CPU (`p50` e `p95` em `ms/frame`: detecção + normalização + inferência ONNX).
2. **Estratificação obrigatória de erro:**
   - Com óculos vs. sem óculos;
   - Baixa luminância facial vs. iluminação adequada;
   - Pose frontal (`|yaw| ≤ 10°`) vs. cabeça rotacionada (`|yaw| > 10°`).
3. **Critérios explícitos de recusa em tempo real (reportando taxa de recusa):**
   - Largura interocular abaixo do piso em pixels (usuário longe demais da câmera);
   - Saturação (`>250`) ou subexposição severa (`<20`) no histograma da ROI periocular;
   - Velocidade cefálica instantânea acima do limiar durante tentativa de seleção.

---

## 6. Prancha Digital de Comunicação Calibrada pelo Experimento (Fase 2)

- **Dimensionamento óptico derivado do benchmark:** a largura mínima de cada zona interativa à distância operacional $d$ será fixada diretamente pelo erro $\theta_{p95}$ medido no teste:

$$W_{\min}(d, \theta_{p95}) = 2 d \tan(\theta_{p95})$$

- **Estabilização temporal sem lag:** filtro **One-Euro** nos ângulos estimados.
- **Radiometria de baixa luminância:** interface escura calibrada para não saturar a autoexposição da webcam nem gerar reflexo especular forte em lentes de óculos.
- **Fluxo de comunicação em 2 saltos (estilo E-Tran):** frases clínicas urgentes em 1 salto + escrita alfabética por grupos em 2 saltos com síntese de voz local (`PT-BR` / `EN`).
