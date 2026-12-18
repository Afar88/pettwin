# PetTwin — your pet has a twin waiting in a shelter

**PetFinder.my: AI Fur Good hackathon submission**

## The idea

Shelter fundraising has an empathy problem: donation pages are abstract, and people scroll past statistics. But every pet owner already loves one animal deeply — their own. PetTwin turns that existing love into shelter funding: upload a photo of your pet, and a vision model finds the rescue animal who looks most like them. Suddenly it's not "a dog in a shelter" — it's *your dog's twin*, waiting 214 days for a home. That emotional moment is what opens wallets, and it is created entirely by the machine learning. The ML is not a feature bolted onto a donation page; the lookalike match **is** the product mechanism.

## The data science underneath

### Lookalike matching (core mechanism)

- A **MobileNetV3-Large** embedding model (ImageNet-pretrained, classifier head removed) produces 1280-dimensional image embeddings, L2-normalized.
- We validated retrieval quality on the PetFinder adoption dataset (14,652 pets) and Pawpularity dataset (9,912 photos):
  - **Species retrieval: 97.7% precision@1** (random baseline: 50.4%) — a dog photo's nearest neighbors are dogs.
  - **Fine-grained breed retrieval: 87.9% precision@1** vs 72% baseline — lookalike matching works at breed level, not just species level.
  - Composition flags from the Pawpularity dataset (Blur, Face, Subject Focus, etc.) are predictable from the embeddings at **AUC 0.83–0.96**, confirming the embeddings encode real photo-composition signal.
- The full index is compressed with **PCA to 64 dimensions** (validated: retrieval quality statistically unchanged — species 97.5% vs 97.7%, breed 52.4% vs 53.0% on held-out queries), L2-normalized, and shipped as a **2.4 MB float32 binary**. The same PCA projection runs in the browser on the query embedding, so query and index live in the same space.
- Matching is cosine similarity over the whole index client-side — ~10k pets in milliseconds.

### Supporting model: adoption-wait prediction

A gradient-boosted model on shelter metadata predicts how long a pet type typically waits for adoption (39.3% vs 27.3% baseline on 4-class AdoptionSpeed). In the product this powers the honest urgency line on every twin card — "waiting 214 days for a home" — which is the conversion driver for sponsorships.

### Reproducibility

The full validation pipeline — baseline comparisons, retrieval metrics, composition-probe AUCs, adoption-speed model, PCA compression validation, and the ONNX export used by the app — is in the public Kaggle notebook attached to this submission, runnable end-to-end on the hackathon datasets.

## Why a shelter can actually afford this

Operating cost was a design constraint from the start, not an afterthought:

| Cost driver | Typical approach | PetTwin |
|---|---|---|
| Inference | GPU server or vision API, $0.001–0.01 per call | **$0** — the ONNX model runs in the visitor's browser (ONNX Runtime Web, WebAssembly) |
| Vector search | hosted vector DB, $25–70/mo | **$0** — 2.4 MB static binary, brute-force client-side |
| Serving | backend servers | **static hosting, free tier** — no backend at all for core matching |

Estimated cost per 1,000 users: **~$0/month** beyond free-tier static hosting bandwidth. The photos never leave the visitor's device, which is also a privacy property worth having.

## How it raises money

1. **The twin moment** — the lookalike match creates a personal bond with a specific animal.
2. **The shareable twin card** — a side-by-side "88% twins!" card, generated in-browser, designed to be posted. Every share is a viral loop that brings in the next pet owner. (Community-engagement mechanics built into the core flow, not a bolt-on.)
3. **Sponsorship tiers** — Fill a Bowl ($5), Care Package ($15), Vet Check ($40), Twin Angel ($12/mo recurring). Recurring sponsorship is the premium feature: ongoing care for *your pet's twin* until adoption, with updates. (Payment processing is simulated in this demo; the integration point is a shelter payment link.)

## What we built

- **`/`** — landing page: the story, the problem, the cost model
- **`/app.html`** — the product: photo upload → in-browser inference (~1s) → twin match with similarity score → twin card → sponsorship tiers
- Everything client-side: ONNX Runtime Web + WebAssembly, PCA-projected embeddings, brute-force cosine over ~9,800 rescue animals from the PetFinder dataset
- Tech: React + TypeScript + Vite, ONNX Runtime Web, scikit-learn/timm/PyTorch for the offline pipeline

## Honest limitations

- The demo index uses PetFinder adoption-data pets as stand-ins for live shelter inventory; production would sync real shelter listings.
- Payments are simulated — no real money moves in the demo.
- The match score is cosine similarity rescaled for display; calibration can improve.
- Breed-level lookalike quality depends on photo clarity; the app asks for a clear face shot.
