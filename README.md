# 🛡️ Aegis-X: Agentic AI-Based Cyber Threat, Deepfake, and Misinformation Detection Framework

[![Python](https://shields.io)](https://python.org)
[![PyTorch](https://shields.io)](https://pytorch.org)
[![Streamlit](https://shields.io)](https://streamlit.io)
[![Benchmark](https://shields.io)](#experimental-results)

**Aegis-X** is an autonomous, low-latency multi-agent intelligence framework designed for real-time spatiotemporal deepfake forensics, cyber provenance verification, and civilian protection against coordinated digital misinformation campaigns.

---

## 🔍 Overview & Architecture

Traditional deepfake detectors rely on static single-frame analysis, degrade sharply under heavy social media compression (`c40`), and operate as passive offline classifiers. **Aegis-X** bridges visual forensics with cyber threat telemetry and active defense actuation through a tri-vector multi-agent pipeline:

1. **Visual Forensics Agent (`ResNet-18 + 2-Layer BiLSTM`)**
   * Samples a uniform sequence of \(N = 8\) facial Region-of-Interest (ROI) frames (\(128 \times 128\)).
   * Extracts 512-D spatial embeddings via **ResNet-18** and models forward/backward temporal boundary jitter using a **2-layer Bidirectional LSTM**, producing a visual manipulation score \(V \in [0, 1]\).
2. **Cyber Threat Intelligence (CTI) Agent**
   * Inspects media containers for valid **C2PA** cryptographic hardware attestations.
   * Models botnet syndication and reposting velocity to compute a cyber amplification score \(C \in [0, 1]\).
3. **OSINT Misinformation Agent**
   * Transcribes spoken audio and accompanying social captions to cross-reference emergency panic claims against verified civilian crisis registries, outputting a narrative risk score \(M \in [0, 1]\).
4. **MCDA Supervisory Core & Active Shielding**
   * Fuses all three risk vectors using Multi-Criteria Decision Analysis (\(T_{\text{agg}} = 0.50V + 0.25C + 0.25M\)).
   * Automatically triggers **Nominal** (\(T_{\text{agg}} < 0.30\)), **Advisory** (\(0.30 \le T_{\text{agg}} < 0.60\)), or **Critical Shield** (\(T_{\text{agg}} \ge 0.60\)) directives—injecting UI warning banners, throttling outbound API syndication, and serving verified crisis advisories within **38 ms** end-to-end latency.

---

## 📊 Experimental Results (FaceForensics++)

Evaluated on **FaceForensics++** across both light compression (`c23`) and heavy social media compression (`c40`), Aegis-X outperforms static CNNs, Vision Transformers, and unidirectional CNN-RNN baselines:

| Model / Architecture | Accuracy (`c23`) | Accuracy (`c40`) | Compression Drop | \(F_1\)-Score (`c23`) | ROC-AUC (`c23`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| CNN + GRU *(Jeswani et al., 2026)* | 50.00% | 41.20% | -8.80% | 0.290 | 0.240 |
| XceptionNet + GRU *(Jeswani et al., 2026)* | 60.00% | 48.50% | -11.50% | 0.330 | 0.320 |
| ResNeXt50 + LSTM *(Base Best, 2026)* | 80.00% | 68.40% | -11.60% | 0.750 | 0.800 |
| MesoNet-4 *(Afchar et al.)* | 83.10% | 70.45% | -12.65% | 0.821 | 0.852 |
| XceptionNet *(Rössler et al.)* | 91.50% | 78.20% | -13.30% | 0.906 | 0.941 |
| CViT Transformer *(Hamed & Hefny)* | 91.50% | 79.10% | -12.40% | 0.906 | 0.943 |
| **Proposed Aegis-X (Full Multi-Agent)** | **95.56%** | **88.75%** | **-6.81%** | **0.950** | **0.982** |

* **Inference Latency:** `38 ms` per 8-frame sequence on standard CPU hardware (meeting real-time broadcast thresholds of \(\le 50\text{ ms}\)).

---

## 🗂️ Repository Structure

```text
Aegis-X-Multimodal-Threat-Detection/
├── app.py                 # Streamlit interactive defense & verification dashboard
├── agent_framework.py     # CTI Agent, OSINT Agent, and MCDA Supervisor arbitration logic
├── core_models.py         # ResNet-18 + 2-Layer BiLSTM spatiotemporal model architecture
├── train_evaluate.py      # Model training and validation pipeline (AdamW, 25 epochs)
├── evaluate_metrics.py    # Precision, Recall, F1, ROC-AUC, and c23/c40 ablation evaluation
├── download_ff.py         # FaceForensics++ dataset preparation script
├── download_dataset.py    # Auxiliary dataset setup utility
└── README.md              # Project documentation
```

---

## 🚀 Setup & Installation

### 1. Clone the Repository
```bash
git clone https://github.com
cd Aegis-X-Multimodal-Threat-Detection
```

### 2. Install Dependencies
```bash
pip install torch torchvision opencv-python numpy scikit-learn streamlit pillow
```

### 3. Download Pretrained Model Weights
1. Go to the [**Releases (v1.0)**](https://github.com) page of this repository.
2. Download **`detector_weights.pth`** (~43 MB).
3. Place `detector_weights.pth` directly in the root folder (`Aegis-X-Multimodal-Threat-Detection/`).

### 4. Run the Interactive Dashboard
```bash
streamlit run app.py
```

---

## 🖼️ Dashboard Output Screenshots

<img width="1600" height="793" alt="Streamlit output screenshots" src="https://github.com/user-attachments/assets/d82edc2a-f67a-4bc3-a682-0a548512dad3" />

---

## 🎓 Authors & Affiliation

* **Gayathri G** — Department of Artificial Intelligence and Data Science, Alliance School of Advanced Computing, Alliance University, Bengaluru, India
* **Dr. S. Oswalt Manoj** — Department of Computer Science and Engineering, Alliance School of Advanced Computing, Alliance University, Bengaluru, India



