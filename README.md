# Tech Job Role Prediction ML (Demo)

Predicts suitable tech job roles from a candidate’s skill set using a multiclass Logistic Regression model, served entirely in the browser via ONNX.

---

## Problem

Students and early-career developers often struggle to map their skills to concrete tech roles. This project turns a simple skill checklist into ranked role suggestions (e.g. Backend Developer, Data Scientist, DevOps Engineer) with confidence scores without requiring a backend or API call.

---

## Approach & design decisions


| Decision | Choice                               | Why                                                                                                                         |
| -------- | ------------------------------------ | --------------------------------------------------------------------------------------------------------------------------- |
| Task     | Multiclass classification (10 roles) | Map skill profiles → discrete job roles                                                                                     |
| Model    | **Logistic Regression**              | Outperformed Random Forest and neural baselines on this dataset; simple, interpretable, and tiny to ship                    |
| Data     | Synthetic ~10k skill–role pairs      | Controlled labels for skill–role patterns when real labeled career data was hard to obtain                                  |
| Split    | **80 / 20** train–test               | Standard holdout evaluation                                                                                                 |
| Result   | **86.3%** test accuracy              | Strong enough for a demo recommender                                                                                        |
| Serving  | **ONNX Runtime Web** (client-side)   | Zero server cost, instant inference, works offline after load better fit than a Python API for a lightweight portfolio demo |


**Why not a Python API?** A Flask/FastAPI backend would add hosting, latency, and cold starts for a model that is only a few KB. Exporting to ONNX and running in the browser keeps the stack to a static Next.js app.

**Why Logistic Regression over RF / NNs?** On this feature set (binary skills + light engineering), LR beat the heavier models we tried while staying easy to explain and export. For tabular, low-dimensional skill flags, linear models are often enough.

---



## What’s in this repo

This is the **inference + UI** project. Training scripts and the synthetic dataset are **not available here** — this was an earlier academic/portfolio experiment, and those artifacts weren’t preserved with this codebase. The exported model and metadata are what remain:


| Artifact                               | Description                                                    |
| -------------------------------------- | -------------------------------------------------------------- |
| `public/model/job_role_predictor.onnx` | Trained Logistic Regression (ONNX opset 13)                    |
| `public/model/model_metadata.json`     | Features, roles, engineering rules, accuracy                   |
| `public/model/scaler.joblib`           | Training-time scaler (browser recreates scaling in TypeScript) |
| `app/page.tsx`                         | Feature engineering + ONNX inference + UI                      |




### Project layout

```
├── app/page.tsx                 # UI + feature engineering + inference
├── public/model/
│   ├── job_role_predictor.onnx
│   ├── model_metadata.json
│   └── scaler.joblib
└── public/onnxruntime-web/      # WASM runtime
```

---



## Model details

- **Input:** 20 binary skills (present / absent)
- **Engineered features:** domain aggregates (web, cloud, data, backend), interaction terms, total skills, skill specialization (variance) → **28 features**
- **Output:** Probabilities over **10** roles; UI shows the **top 3**
- **Roles:** Backend Developer, Cloud Engineer, Data Analyst, Data Scientist, DevOps Engineer, Frontend Developer, Full Stack Developer, ML Engineer, Software Engineer, Systems Admin

Skills: Python, Java, JavaScript, SQL, Bash, HTML/CSS, React, NodeJS, Django, Spring, AWS, Docker, Kubernetes, Linux, CI/CD, Pandas, TensorFlow, Tableau, Git, REST API

---



## Inference pipeline

1. Load ONNX model + metadata in the browser (`onnxruntime-web`)
2. Build a binary skill vector from user selections
3. Apply the same feature engineering used at train time
4. Scale features → run the ONNX session
5. Rank roles by probability and display the top 3

No backend, GPU, or API key required.

---



## Run locally

```bash
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000).

```bash
npm run build && npm start   # production
```

**Requirements:** Node.js 18+

---



## Tech stack

- Next.js 16 (App Router) · React 19 · TypeScript  
- ONNX Runtime Web (in-browser inference)  
- Model trained with scikit-learn (Logistic Regression), exported to ONNX

---



## Limitations & next steps

- Synthetic data : patterns are controlled, not real résumé distributions  
- Training code / raw dataset not in this repo (older project; not preserved)  
- Accuracy only is reported here; a fuller write-up would include per-class F1 / confusion matrix  
- Natural extensions: real résumé/skills data, richer evaluation, comparing calibrated probabilities across models

