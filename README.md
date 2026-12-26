# ScamShield BD

**Developed by MD Shefatullah Bin Sadik**

Detects **scam**, **promotional** and **normal** messages in Bangla, English and Banglish (romanized Bangla), trained on three public Bangladeshi datasets. It explains every verdict in plain words.

[![Live demo](https://img.shields.io/badge/live_demo-open-1f9e77)](https://sifat2200.github.io/scamshield-bd/)
![Python](https://img.shields.io/badge/python-3.10%2B-257de0)
![Code licence](https://img.shields.io/badge/code-MIT-666666) ![Model licence](https://img.shields.io/badge/model-CC%20BY--NC--SA%204.0-666666)

## [Try it in your browser](https://sifat2200.github.io/scamshield-bd/)

The message is checked inside the browser and is not sent anywhere.

[![ScamShield BD checking messages](docs/media/demo.gif)](https://sifat2200.github.io/scamshield-bd/media/demo.mp4)

[Watch the full 40-second video](https://sifat2200.github.io/scamshield-bd/media/demo.mp4)

| Scam message | Normal message |
|---|---|
| ![A scam verdict with advice and reasons](docs/media/result-scam.png) | ![A normal verdict](docs/media/result-normal.png) |

| Accuracy, shown to visitors | On a phone |
|---|---|
| ![Test results on the page](docs/media/accuracy.png) | <img src="docs/media/mobile.png" alt="The page on a phone" width="260"> |

## Example

```
"আপনার বিকাশ একাউন্ট বন্ধ হয়ে যাবে। এখনই পিন নম্বর দিন"
 -> SCAM, high risk
    - Mentions a mobile wallet (bKash, Nagad, Rocket, Upay)
    - Asks about an OTP, PIN, password or code
    - Creates urgency
    - Threatens that an account will be blocked or closed
    - Words that raised the score most: একাউন্ট, পিন, এখনই
```

## What makes this project different

Most SMS-spam projects train one classifier on one dataset and report accuracy. This one treats the problem as research:

1. **Learning from datasets with different label sets.** The Financial scams dataset only has scam / ham, while BTTC and the IEEE dataset also separate promotions. A **two-stage model** (scam vs rest, then promotion vs normal) uses every row. A flat 3-class model would have to throw the scam/ham-only rows away. The report compares the two on the same test rows with a McNemar test.
2. **Leakage-safe evaluation.** SMS data is full of template copies ("Your OTP is 1234", "Your OTP is 9876"). Near-duplicates are grouped by character n-gram similarity, and a group never crosses train / validation / test. A built-in check fails loudly if it does.
3. **Dataset-shortcut control.** Each dataset hides private data in its own way (BTTC writes `XXXXX`). Normalization maps every link, phone number, e-mail, masked ID and number to the same placeholder. A *source probe* then measures how well the text alone reveals which dataset it came from.
4. **Cross-source transfer.** Train on one dataset, test on the others, plus leave-one-dataset-out. This shows how the model would behave on messages from a new source.
5. **Robustness to evasion.** An attack benchmark covers look-alike letters, invisible characters, leetspeak (`b1ka5h`), spaced letters, Bangla digits, defanged links, **Bangla-to-Banglish transliteration** and all of them combined. It compares three training recipes: no normalization, normalization, and normalization plus adversarial training.
6. **Banglish without Banglish data.** No public scam dataset is written in Banglish. A rule-based transliterator (`টাকা পাঠান` -> `taka pathan`) creates Banglish test sets and training copies.
7. **Honest numbers.**
   - Models are chosen on validation only, and the test set is scored once.
   - Results include a majority-class baseline, bootstrap confidence intervals and a 5-seed stability study.
   - Calibration (ECE and a reliability plot) is reported, and risk bands are fitted on validation.
   - A signal-audit gate compares the score against shuffled labels.
8. **Explainable app.**
   - A web page and JSON API return the label, the probabilities, the risk band, rule-based reasons in plain words, and how much each word pushed the score.
   - The app loads the same model file that the report describes.

## Data preprocessing

13,578 raw messages become 9,390. Exact copies are removed, contradicting labels are dropped, and one template is kept at most 5 times.

![Messages left after each cleaning step](reports/figures/prep_1_cleaning_steps.png)

![Each dataset before and after cleaning](reports/figures/prep_2_before_after.png)

![The five most repeated templates](reports/figures/prep_3_repeated_templates.png)

![Training, validation and test sets](reports/figures/prep_4_splits.png)

**Text cleaning.** The model never sees the raw text. Disguises are undone, and links, numbers and phone numbers become placeholders:

| What arrives | What the model reads |
|---|---|
| `Y0ur bKash acc0unt is bl0cked` | `your bkash account is blocked` |
| `v e r i f y now at hxxp://bkash-help[.]xyz` | `verify now at xurlx` |
| `আপনার একাউন্টে ৫,০০০ টাকা জমা হয়েছে। 01712345678` | `আপনার একাউন্টে xnumx টাকা জমা হয়েছে। xphonex` |
| `Your P​IN is needed` (with an invisible character) | `your pin is needed` |

<details>
<summary>More exploratory figures</summary>

![Labels in each dataset](reports/figures/eda_labels_by_source.png)

![Message length by label](reports/figures/eda_length_by_label.png)

![Scripts in each dataset](reports/figures/eda_script_by_source.png)

![Near-duplicate groups](reports/figures/eda_near_duplicate_groups.png)

![Risk indicators by label](reports/figures/eda_indicators_by_label.png)

</details>

## Get the data

| Folder | Dataset | Classes | Licence | How to get it |
|---|---|---|---|---|
| `data/raw/financial_scams/` | Financial scams detection dataset (Mendeley Data, V2), DOI [10.17632/znsk27yk3h.2](https://doi.org/10.17632/znsk27yk3h.2) | scam, ham (English and Bangla) | CC BY 4.0 | `python scripts/download_data.py` |
| `data/raw/bttc/` | BTTC: Bangla Tri-class Text Corpus (Mendeley Data, V1), DOI [10.17632/5wrm959d6f.1](https://doi.org/10.17632/5wrm959d6f.1) | HAM, PROMO, SPAM (SMS and Telegram) | CC BY 4.0 | `python scripts/download_data.py` |
| `data/raw/bangla_smish/` | Bangla SMS Dataset for Smishing Detection (IEEE DataPort), DOI [10.21227/vxz9-ak04](https://doi.org/10.21227/vxz9-ak04) | Normal, Smish, Promotional | CC BY 4.0 | By hand: needs an IEEE DataPort login. Save `bangla_smish.csv` in the folder |

No IEEE access? `python scripts/download_data.py --banglabarta` fetches BanglaBarta (Mendeley Data, DOI [10.17632/jfkfbw3gzh](https://doi.org/10.17632/jfkfbw3gzh)) into the same folder. It comes from the same authors, has the same three classes and is openly downloadable. Its licence is CC BY-NC-SA 4.0 (non-commercial). Use one of the two, not both.

Then check what the loader sees:

```powershell
python -m scamshield inspect
```

It prints the columns, the label values and any label it cannot map. Text and label columns are detected automatically. You can override them in `configs/config.yaml`.

## Setup (Windows, VS Code)

```powershell
cd scamshield-bd
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
python scripts/download_data.py
python -m pytest            # 18 tests on small made-up data, about 2 minutes (one needs Node.js)
```

In VS Code, choose the `.venv` interpreter. The Run and Debug panel has ready entries: *Run full pipeline*, *Train only*, *Web app* and *Predict a message*.

## Run

```powershell
python -m scamshield all          # every step below, in order
```

| Step | Command | Output |
|---|---|---|
| 1 | `prepare` | `data/processed/dataset.csv`: unified labels, duplicates removed, near-duplicate groups, train/val/test split |
| 2 | `eda` | `reports/figures/eda_*.png` |
| 3 | `audit` | Signal audit gate and dataset-shortcut probe |
| 4 | `train` | Model grid on validation, `models/scamshield.joblib`, a single test evaluation, the 5-seed study (`--no-seeds` skips it) |
| 5 | `crosssource` | Train on one dataset, test on each |
| 6 | `robustness` | Attack benchmark for three training recipes |
| 7 | `report` | `reports/REPORT.md` and `reports/figures/result_*.png`, built only from `reports/run_log.json` |

Then:

```powershell
python -m scamshield predict "Apnar bKash account bondho hoye jabe, ekhoni PIN pathan"
python -m scamshield serve        # open http://127.0.0.1:8000
```

The API exposes `POST /predict {"text": ...}`, `POST /predict_batch {"texts": [...]}`, `GET /health` and `GET /stats` (test results for the web page). Interactive docs are at `/docs`.

## The website

GitHub Pages serves files only, so the live site in [`docs/`](docs/) runs a **compact model inside the browser**: linear classifiers on 60,000 character and 20,000 word features, with the same cleaning, indicators, attacked copies and hand-written rows as the full model. Feature size and classifier were chosen on validation, on clean, Banglish and obfuscated text together.

| Same test rows | Website model | Full model |
|---|---|---|
| Clean text, macro-F1 | 0.9338 | 0.9352 |
| Scam recall / precision | 0.901 / 0.931 | 0.895 / 0.940 |
| Banglish, macro-F1 | 0.9159 | 0.9227 |
| All attacks combined, macro-F1 | 0.9157 | 0.9193 |
| Download / file size | 5.1 MB | about 175 MB |

Its numbers are in [`reports/site_model.json`](reports/site_model.json). The two models can disagree on a single message, especially near the decision line.

```powershell
python -m scamshield site                       # train the website model and write docs/
python scripts/check_site_parity.py             # browser and Python give the same answers (needs Node.js)
python scripts/make_preprocessing_figures.py    # reports/figures/prep_*.png
python scripts/capture_demo.py                  # screenshots and video (needs playwright, imageio-ffmpeg)
```

Optional transformer baseline on the same splits (a GPU helps):

```powershell
pip install -r requirements-transformer.txt
python scripts/train_transformer.py --model xlm-roberta-base --task scam
python scripts/train_transformer.py --model csebuetnlp/banglabert --task scam
```

## Method

```
raw files ──> unify labels ──> normalize ──> drop exact duplicates ──> near-duplicate groups
          ──> stratified group split (70/15/15, by source x scam)
          ──> features: char 2-5-gram TF-IDF + word 1-2-gram TF-IDF + 23 risk-indicator and shape features
          ──> stage 1: scam vs rest (all rows)      ┐  each picked on validation from 12 model
          ──> stage 2: promotion vs normal          ┘  families and a soft-voting ensemble
          ──> P(SCAM)=p1, P(PROMO)=(1-p1)q, P(HAM)=(1-p1)(1-q)
          ──> risk bands from validation precision / recall targets
```

**Labels.** SCAM = scam, smish, spam (BTTC's SPAM covers fraud, phishing, gambling and fake prizes). PROMO = legitimate marketing. HAM = normal and transactional messages. The Financial scams dataset's ham rows get no 3-class label, because they may include promotions.

**Duplicates.** Copies that disagree on scam vs not-scam are removed. Among agreeing copies, the one with a known 3-class label is kept. Copies whose 3-class labels disagree (HAM vs PROMO) keep only their scam label.

**Metrics.** Macro-F1 is the main metric. Scam recall, scam precision, PR-AUC, MCC and ECE are also reported, and accuracy is always shown beside the majority-class rate.

## Project layout

```
configs/config.yaml          every setting: sources, split, grid, bands, attacks
data/handwritten/            hand-written training messages (not real data)
src/scamshield/
  data/loaders.py            reading, column detection, label unification
  data/prepare.py            duplicates, near-duplicate groups, splits, leak check
  text/normalize.py          deobfuscation and placeholder masking
  text/transliterate.py      Bangla -> Banglish
  text/attacks.py            evasion attacks
  features/indicators.py     risk indicators (English, Bangla, Banglish)
  models/build.py            feature + classifier pipelines
  models/hierarchical.py     two-stage model, risk bands, explanations
  evaluation/metrics.py      metrics, bootstrap, McNemar, calibration, bands
  training.py                selection, test evaluation, seed study
  experiments.py             signal audit, source probe, cross-source, robustness
  eda.py, report.py, cli.py
  site.py                    builds the static website
app/                         FastAPI app, web page and browser engine
docs/                        the static website and its media (GitHub Pages)
scripts/                     data download, figures, demo capture, parity check, transformer
notebooks/explore.ipynb      figures, examples and error analysis
tests/                       unit and end-to-end tests (made-up data)
```

## Results

Real run on Financial scams (523), BTTC (10,283) and BanglaBarta (2,772) messages: 9,390 after cleaning. All numbers come from [`reports/REPORT.md`](reports/REPORT.md), generated from the run log.

**Data findings.**
- 1,566 of BanglaBarta's 2,772 rows are exact copies: the classes were balanced by duplication.
- One BTTC balance-deduction template appears 2,211 times, with only the numbers changed.
- Both were capped (exact copies once, at most 5 per template) before splitting.

**Model selection.**
- 19 configurations from 12 families were trained, plus an automatic soft-voting ensemble and a majority-class baseline. The families were logistic regression, linear SVM, SGD, ridge, passive-aggressive, complement and multinomial NB, KNN, random forest, extra trees, histogram gradient boosting and MLP.
- The top 5 were re-scored on validation splits from 5 seeds.
- Chosen: scam stage `ensemble(extra_trees(n_estimators=300)+svm(C=0.25)+ridge(alpha=1.0))`, promotion stage `passive_aggressive(C=0.1)`.

**Shipped model.** The selected models are trained with attacked copies of training rows (adversarial training) and sigmoid calibration. The shipped model also trains on 204 hand-written messages in [`data/handwritten/train_extra.csv`](data/handwritten/train_extra.csv): "sent you money by mistake", prize-fee and parcel-fee scams (still the weakest of the three), plus normal messages on the same topics, including congratulations about jobs and prizes and ordinary fee reminders. They are never used for model selection, validation or testing.

| Test set (scored once) | Shipped model | Logistic regression baseline |
|---|---|---|
| Clean text, macro-F1 | **0.9352** (95% CI 0.9209-0.9483) | 0.9417 |
| Banglish (transliterated test rows), macro-F1 | **0.9227** | 0.7159 |
| All attacks combined, macro-F1 | **0.9193** | 0.7129 |
| Scam recall / precision (clean) | 0.8945 / 0.9403 | |
| PR-AUC / calibration error (ECE) | 0.9794 / 0.021 | |
| Accuracy (majority rate) | 0.9403 (0.6324) | |
| 3-class macro-F1 (clean / Banglish) | 0.906 / 0.878 | flat 3-class: 0.9143 (clean) |

**What the numbers say.**
- On clean text the best models are within noise of each other. Adversarial training costs about 0.006 macro-F1 on clean text. In return it keeps the model working on Banglish and obfuscated scams, where the plain baseline falls to about 0.71.
- The plain baseline's Banglish failure is false alarms: scam precision 0.5657.
- Generalization across datasets is the main weakness. Leave-one-dataset-out macro-F1 is bangla_smish 0.7137, bttc 0.8317, financial_scams 0.5043.
- The two-stage design did not beat a flat 3-class model on these data; the report states this plainly.

## Limits

- The datasets were collected by surveys, volunteers and public channels. They may not reflect the mix of messages a real phone receives.
- Banglish results rest on rule-based transliteration, not on real Banglish scams. The same transliterator makes both the Banglish training copies and the Banglish test set, so the Banglish score is probably higher than it would be on Banglish typed by people. The other attack scores share this limit: training and testing use the same attack functions.
- The Financial scams dataset is small, so its per-source numbers have wide intervals.
- The hand-written rows cover scam types the public datasets lack, but they are not real messages, and none of the test rows measures how well those types are caught.
- The low-risk cut keeps 95% of validation scams above it, so about 1 scam in 20 can be shown as low risk.

## Author

ScamShield BD is developed by **MD Shefatullah Bin Sadik**.

## Cite the data

- Financial scams detection dataset. Mendeley Data, V2 (2025). doi:10.17632/znsk27yk3h.2
- BTTC: A Bangla Tri-class Text Corpus for Spam, Ham, and Promotional Messages. Mendeley Data, V1 (2026). doi:10.17632/5wrm959d6f.1
- G. Tanbhir. Bangla SMS Dataset for Smishing Detection. IEEE DataPort (2024). doi:10.21227/vxz9-ak04
- M. F. Shahriyar, G. Tanbhir. BanglaBarta: A Spam/Smishing SMS Dataset Bangla. Mendeley Data (2025). doi:10.17632/jfkfbw3gzh

## Licence

The code is MIT (see [LICENSE](LICENSE)). The published model is **CC BY-NC-SA 4.0, non-commercial use only**, because it was trained on BanglaBarta. The datasets keep their own licences. Details and credits are in [NOTICE.md](NOTICE.md).
