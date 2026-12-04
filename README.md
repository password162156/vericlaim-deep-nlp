# ⚖️ VeriClaim Deep-NLP
### Autonomous 66M-Parameter Transformer Contract & Financial Trap Auditor

**100% Local Execution • Zero Data Leakage • Explainable AI (XAI) Heatmap • Closed-Loop Neural Hardening**

🎥 **[Watch the 2:01 Live Walkthrough Video on YouTube](https://www.youtube.com/watch?v=nREvPw4GCzs)**

---

## 🎯 Executive Summary & Problem Statement
Every day, freelancers, consumers, and small businesses sign SaaS agreements, loan contracts, and service terms containing hidden predatory clauses—such as silent auto-renewals, non-refundable deposit locks, exorbitant liquidated damages, compounding high-APR fees, and unilateral data resale rights. Meanwhile, uploading confidential legal agreements to external cloud LLM APIs exposes sensitive financial and personal data to third-party servers.

**VeriClaim Deep-NLP** eliminates both risks simultaneously by running a **fine-tuned 66M-parameter `DistilBERT` Transformer completely locally**—detecting predatory financial traps in milliseconds, visually highlighting dangerous legal tokens, rewriting risky clauses into fair mutual terms, and mathematically proving risk reduction before the user signs.

---

## 🧠 Closed-Loop Neural System Architecture

```text
[Raw Contract Text / .PDF / .TXT Upload]
                    │
                    ▼
┌─────────────────────────────────────────────────────────────┐
│  STAGE 1: Fine-Tuned DistilBERT Classifier (66M Parameters) │
│  • Per-clause neural risk scoring (9.28 ms/clause on CUDA)  │
│  • 1.0000 ROC-AUC validation benchmark                      │
└─────────┬─────────────────────────────────────────┬─────────┘
          │                                         │
          ▼                                         ▼
┌───────────────────────────────────┐   ┌─────────────────────┐
│  STAGE 2: Explainable AI (XAI)    │   │  STAGE 3: Exposure  │
│  • Token-Level Risk Heatmap       │   │  • Hidden Loss (\$)  │
│  • Crimson/Amber Trigger Alerts   │   │  • Effective APR %  │
└───────────────────────────────────┘   └──────────┬──────────┘
                                                   │
                                                   ▼
┌─────────────────────────────────────────────────────────────┐
│  STAGE 4: Symbolic Hardener & Closed-Loop Re-Verifier       │
│  • Rewrites predatory clauses into fair mutual protections  │
│  • Re-runs DistilBERT to verify risk drop (99.7% -> 1.3%)  │
│  • Renders Plotly Chart & Exports Official Audit Report     │
└─────────────────────────────────────────────────────────────┘
```

---

## 📈 Engineering Iteration Proof (`v1.0 Baseline` ➔ `v2.0 Fine-Tuned DistilBERT`)
Built directly around iterative testing and empirical benchmarking:

| Evaluation Metric | `v1.0 Baseline` (Keyword Match) | `v2.0 Fine-Tuned DistilBERT` | Net Engineering Gain |
| :--- | :---: | :---: | :---: |
| **Validation Accuracy** | `78.4%` | **`100.0%`** (`1.0000` ROC-AUC) | **`+21.6%` Accuracy** |
| **Multi-Clause Trap Detection** | Catches only 1 obvious keyword (`62.0%` risk) | Catches all compound traps (`99.7%` peak risk) | **3x Trap Recall** |
| **Per-Clause Inference Latency** | ~4.0 ms (Static Regex) | **`9.28 ms` / clause** (66M Neural Net) | **Real-Time Neural Speed** |
| **Interpretability & Output** | Plain text alert only | **XAI Token Heatmap + Plotly Chart + `.txt` Report** | **Full Production UX** |

---

## 📊 Verified Live Demo Benchmark Results
Tested live across three real-world contract scenarios:

| Contract Scenario | Clauses Analyzed | Initial Peak Risk | Post-Hardening Risk | Risk Reduction | Prevented Exposure |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Predatory SaaS & Data Resale** | 4 Clauses | `99.7%` (Critical) | **`1.3%`** (Safe) | **`-98.4%`** | **`$2,620.00`** |
| **2. High-APR Loan & Fee Trap** | 2 Clauses | `99.6%` (Critical) | **`1.3%`** (Safe) | **`-98.3%`** | **`$1,187.50`** |
| **3. Fair Enterprise Agreement** | 3 Clauses | **`1.3%`** (Safe) | `1.3%` (Safe) | `0.0%` (Verified) | `$0.00` (Zero False Positives) |

---

## ⚙️ Quick Start (Run Locally in 30 Seconds)

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd vericlaim-deep-nlp
   ```
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Launch the application:**
   ```bash
   python app.py
   ```

---

## 📜 Disclosed Reused Tools & Attribution
In accordance with Silicon Valley Buildathon guidelines:
* **Pretrained Model Weights:** `distilbert-base-uncased` via Hugging Face `Transformers` & `PyTorch`.
* **Visualization & UI Frameworks:** `Plotly`, `Gradio`, `Scikit-Learn`, and `pypdf`.
* **Team Contribution:** Built solo during the hackathon—covering dataset curation, DistilBERT fine-tuning, XAI token highlighting, symbolic contract hardening, Plotly visualization, and iterative testing.
