# RETNET-EUS — Tokenik Gabeko Byte-Level RetNet / GLA / Gated DeltaNet SLM Euskaraz

[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL%203.0-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C.svg)](https://pytorch.org/)
[![Tests](https://img.shields.io/badge/tests-277%20passed-brightgreen.svg)](#egiaztapena-eta-testak)

> **Hizkuntza / Language:** [English (`README.md`)](README.md) · **Euskara**

**Euskararako** hutsetik PyTorch-en eraikitako **byte mailako (tokenik gabeko) Hizkuntza Eredu Txiki (SLM, ~85M parametro)** esperimentala, **Multi-Scale Retention (RetNet)**, **Gated Linear Attention (GLA)** eta **Gated DeltaNet** arkitekturetan oinarritua — BPE tokenizatzailerik eta `nn.Embedding` taularik gabe eredu nagusian —, parekotasun justuko **BPE Transformer baseline** batekin, kanpoko **Hugging Face goi-mugako ebaluatzailearekin** (`HiTZ/Latxa-Qwen3.5-2B`) eta **Bertsolaritzarako** (SFT + RFT/GRPO + O(1) dekodifikazio gidatua) fase osoarekin.

---

## Motibazio Zientifikoa eta Emaitza Neurtuak

1. **Zergatik Euskara + Byte-Level?**
   Euskara hizkuntza eranskaria (aglutinatzailea) da, deklinabide-atzizki aberatsekoa. Gure euskarazko train corpus deduplikatuan tokenizatzaileen emankortasuna neurtzean ikusi dugu euskara **ez dela berez konprimitzen zaila** — arazoa da **eskuragarri dauden tokenizatzaile eleaniztunek zatiketa handia eragiten dutela**:

   | Tokenizatzailea | Hiztegia | Byte / token (Euskara) | Galera in-domain-ekiko |
   |---|---:|---:|---:|
   | **In-domain BPE (gurea, train soilik)** | 32k | **4,92–5,00** | — |
   | In-domain BPE ingeles erreferentzia (wikitext-103) | 32k | 4,79 | — |
   | `bloom-560m` (eleaniztuna, OSCAR euskara ikusia) | 250k | 4,39 | −%11 |
   | `xlm-roberta-base` (eleaniztuna) | 250k | 3,95 | −%20 |
   | `gpt2` (ingeleseko behe-muga erreferentzia) | 50k | 2,46 | −%50 |

   Zuzenean UTF-8 byteekin lan egiteak tokenizatzaileen zatiketa ezabatzen du eraikuntzaz, eta **silaba-kontaketa eta errima fonetikoa** (bertsolaritza) bezalako zereginetarako egitura ortografikoa agerian uzten du.

2. **Lizentzia Irekiko Oinarrizko Corpus Auditoriatua (3,876 GB garbi, %0,05 LID kutsadura, %0,000 filtrazioa):**
   - [`scripts/build_latxa.py`](scripts/build_latxa.py) bidez [`HiTZ/latxa-corpus-v2`](https://huggingface.co/datasets/HiTZ/latxa-corpus-v2)-tik streaming bidez eraikia, lizentzia ireki komertzialen iragazki zorrotzarekin (`CC-BY-SA`, `CC-BY`, `CC0`, `Public Domain` + Eusko Legebiltzarreko `parleus` — `NC`, `ND`, lizentziarik gabekoak, aldizkari ofizialak eta bertso/poesia domeinuak baztertuz).
   - `src/audit.py`-rekin neurtua: **%0,05** LID kutsadura (`1/2.000` paragrafo, batez besteko `p(eu) = 0,912`); MinHash LSH-k (`J >= 0,8`) `euscrawl-v2 ↔ zelaihandi` arteko **947** ia-bikoiztu detektatu zituen `dev`-en (%5,70) eta kendu egin dira: **15.680** `dev` dokumentu garbi (**38,52 MB**) eta **%0,000** dev↔train filtrazioa (`corpus_train.bin` **3,835 GB** / `corpus_dev.bin` **38,52 MB**).
   - `numpy.memmap` bidez irakurria (`uint8`), RAMean inoiz osorik kargatu gabe.

3. **Arkitektura, Datu-Erregimena eta Entrenamendua (~85M eskala):**

   | Parametroa | RetNet `fixed` | RetNet `gated` (GLA) | Gated DeltaNet (`delta`) | Baseline BPE Transformer |
   |---|---:|---:|---:|---:|
   | `hidden_dim` ($D$) | 768 | 768 | 768 | 768 |
   | `num_layers` ($L$) | 12 | 12 | 12 | 12 |
   | `num_heads` ($h$) | 12 | 12 | 12 | 12 |
   | `ffn_dim` (SwiGLU) | 1792 | 1792 | 1792 | 2048 |
   | **Embedding gabeko parametroak** | **84.964.608** | **85.075.344** | **85.186.080** | **84.953.856** |
   | **Parametroak guztira** | **85.173.504** | **85.284.240** | **85.394.976** | **109.529.856** (32k tied) |

   - **Sarrera (`BitLevelProjection`):** `uint8` byte bakoitza 8 bitetan (`fp32`) deskonposatzen du -> `Linear(8, 2D, bias=False)` + SwiGLU (`input_layer="embedding"` adarra A/B ablazio kontrolerako soilik).
   - **Errekurrentzia Lineala (`src/model.py`):** byte mailan kalibratutako $\gamma_h = 1 - 2^{-7-h}$ jaitsiera (buru azkarra ≈ 88 byte), buru bakoitzeko `GroupNorm` (`RMSNorm` fp32), Swish irteera-atea, `QK-Norm`, eta hiru modu aukeragarri: `fixed` (RetNet), `gated` (GLA) eta `delta` (**Gated DeltaNet**, Q/K L2 normalizazioa + $\alpha_t$ ate-jaitsiera + $\beta_t$ delta araua, WY chunkwise zehatza + `fla.ops.gated_delta_rule`). Forma guztiak (**chunkwise**, **errekurrentea** eta **O(1) `step_recurrent`**) matematikoki baliokideak dira (`max_err < 1e-4`).
   - **Zehaztasuna eta Optimizazioa:** `fp32` master pisuak + `autocast(bf16)`, `fp32` egoera errekurrentea `s`, RoPE, `z-loss`, **Muon hibridoa** (`src/optim.py`, `--muon-gates-adamw` aukerarekin `decay_proj`/`beta_proj` ateak AdamW-n entrenatzeko) edo `AdamW`, **WSD** (*Warmup-Stable-Decay*) edo `Cosine`, `--compile` eta Triton `flash-linear-attention` (`--use-fla`) konexio aukerakoa.
   - **H100 aurreko 5M GLA A/B (2 seed × 2.000 pauso `latxa_open`-en `L=512`-n, `seed=0` dev leiho komunetan ebaluatua):** `base` (`1,6784` / `1,6244` / `1,6334` bpb `512`/`2048`/`4096` B-tan) vs. `--qk-norm-pre-rope` (`1,6797` / `1,6243` / `1,6260`) vs. `--muon-gates-adamw` (**`1,6647` / `1,6092` / `1,6098`**, −0,014..−0,024 bpb) vs. biak batera (**`1,6681` / `1,6128` / `1,6128`**, −0,010..−0,021 bpb eta `0,0000` degradazioa `2048 → 4096` B-n, RoPE inbariantzia erlatibo zehatzarekin). `scripts/run_hpc_85m.sh`-k biak gaituta ditu lehenespenez (`QK_NORM_PRE_ROPE=1`, `MUON_GATES_ADAMW=1`; Python CLIek `False` mantentzen dute aurreko 5,3M checkpointekin bateragarritasuna gordetzeko).
   - **Ebaluazio Justua eta Kanpoko Goi-Muga:** `StratifiedDevEvaluator`, `StratifiedBPEDevEvaluator` eta `scripts/eval_hf_bpb.py` tresnek gure byte-level ereduak, 32k BPE baselinea eta kanpoko ereduak (adib. `HiTZ/Latxa-Qwen3.5-2B`) UTF-8 **`bits/byte`** metrika zehatz berdinean konparatzen dituzte `corpus_dev.bin` leiho estratifikatu berdinetan.

4. **Bertsolaritza (3. Fasea — Egiaztatzaile Kalibratua, Puro-vs-Hibrido Suitea eta 5,3M Balidazioa):**
   - Oinarrizko prosa-eredua poesiarekiko guztiz itsu mantentzen da.
   - 3. fasean bertso egituratuen pipelinea eraiki da (`build_bertsos_bdb.py` + `build_bertsos_armiarma.py` → `pack_bertsos.py`: **49.512 estrofa / 28,46 MB**, BDBko fitxen **%91,8** `[GAIA]`-rekin, `[TXANDA]` txanda normalizatuekin, `[LERROAK: N]` luzera esplizituarekin (beti `[NEURRIA]`-rekin koherentea: bertso erdiko txanda-markagatik zatitutako fragmentuak berriz elkartzen dira, gaizki etiketatutako hitz bakarreko bertso-lerroak berreskuratu, lerro galgarriak konpondu eta zuzendu ezin direnak `unknown` gisa etiketatzen dira) eta **`[OINAK]`** plangintza automatikoarekin): goiburu maskaratuko **SFT** (`--oinak-dropout` aukerakoarekin), **RFT / STaR** eta aukerako **GRPO**.
   - **Egiaztatzailearen kalibrazioa eta A/B geruzako kalitate-metrikak (`src/bertso_eval.py`, `scripts/eval_hf_bpb.py`):** neurri parametrikoak (`kopla`, `zortziko`, `hamarreko`, `hamabiko`, `hamalauko`, `hamaseiko` × `handia`/`txikia`/`berdina`), `syllable_range`, **`5+5` etena (zesura)**, 2 mailako errima fonetikoa, **errima lexikoa vs. atzizkiduna (*errima merkea*)**, *potto* literal eta **morfologikoaren** debekua, estrofa barruko *betelana* eta estrofako `[KALITATEA: 1|2|3]` sailkapena `pack_bertsos.py`-n (49.512 estrofatan kalibratua: %20,8 1. maila —9.721 `[GAIA]`-rekin—, %46,4 2. maila, %32,8 3. maila). BDBko `[NEURRIA]` gizaki-etiketen aurka: **%94,1–95,6** bertso-lerroko doitasuna eta **%96,5–100,0** `infer_meter` recall neurri nagusietan (`zortziko_handia` %97,8, `zortziko_txikia` %97,9, `hamarreko_txikia` %98,3), euskarazko prosan **%0,0** positibo faltsurekin. `scripts/eval_hf_bpb.py --score-suite-json`-ek kanpoko ebaluatzaile semantikoa gehitzen du (`fluency_bpb` + `PMI_gaia`, adib. `HiTZ/Latxa-Qwen3.5-2B`-rekin).
   - **O(1) Egoera-Klonazioa, `[OINAK]` Gidatua eta Byte-Mailako Errima Triea:** egoera errekurrentea **~2,4 MB** soilik denez 85M-n (12 geruza × 12 buru × 64×64 fp32 = 2.359.296 byte, luzerarekiko konstantea), `scripts/generate_bertso.py`-k `[OINAK]` goibururik onena hautatzen du `B=K` batch batean, bertso-lerroko $K$ hautagaiak batera sortzen ditu eta lerro bikoitien amaierako hitza silaba-zehatzeko eta pottorik gabeko byte-mailako errima triearekin (`RhymeLexicon`, `train` zatitik soilik eraikia) gidatzen du, jatorrizko LM log-probabilitateekin ordenatuz. *(5,3M prototipoan, zuzenketaren ondorengo SFT `seq_len=1536`, `dev_bpb` 3,10 → **1,39**, 100 prompt held-out txosten bateratuan, `K=8, T=0,85`):*
     - **LM puroa:** %0,0 baliozko (silabak %13,2, errima %3,0, aberatsa %1,0, potto %0,0; 9,9 s)
     - **`[OINAK]` soilik:** **%1,0** baliozko (silabak %32,1, errima **%27,0**, aberatsa **%19,0**, potto %22,0; 10,2 s)
     - **Hibrido O(1) + `[OINAK]` gidatua + Errima Triea:** **%100,0 baliozko** (**%88,0 zorrotza**; silabak **%98,7**, errima **%100,0**, errima aberatsa **%81,0**, potto **%0,0**, `distinct-3` **0,976**, `uniq_rhyme` **0,853**, **8,7 s**).
     *(Prosodia formala dekodifikatzailean betearazten da; koherentzia semantikoa eta gaiekiko fideltasuna 85M H100 entrenamenduarekin eskalatuko dira. RFT/GRPO aukerakoak dira).*

     **Emaitza hauek nola irakurri:**
     - *Entrenamendua:* uneko 49.512 estrofako packean eta `--seq-len 1536` luzeran doitua (`dev_bpb` @ 1536 `1,526 → 1,391` aurreko `512` checkpointarekiko; gidatu gabeko `[OINAK]` errima `%5,0 → %27,0`, aberatsa `%3,0 → %19,0`). Prototipo lokal hau 512 B oinarritik eta `--oinak-dropout 0.2` gabe entrenatu zen (horregatik `LM puroa` baxuagoa da; `scripts/run_hpc_85m.sh`-k `--oinak-dropout 0.2` pasatzen du).
     - *Metrika:* dekodifikatzaile hibridoak puntuazio hauek ematen dituen egiaztatzaile determinista berarekin hautatzen ditu hautagaiak; beraz, %100 / %88 horrek **egiaztatzaile horren araberako bilaketa murriztuaren arrakasta** neurtzen du, ez modu independentean epaitutako prosodia. LM puroak eta `[OINAK]` soilik moduak lagin bakarra sortzen dute; hibridoak lerroko $K$ hautagairen artean aukeratzen du (falta da oraindik $K$ hautagairen arteko onena hautatzen duen LM puroaren baselinea).
     - *Promptak:* 100 promptak dokumentuaren `id`aren arabera daude held-out, baina dekodifikatzailearen ondoz ondoko bertsioak multzo beraren gainean puntuatu dira (`data/eval/suite_5m_*.json`), beraz ez da ukitu gabeko test multzoa, eta 100 `[GAIA]`tik 16 hitzez hitz agertzen dira entrenamenduko estrofetan.

---

## Hasiera Azkarra

### 1. Instalazioa

```bash
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
```

### 2. Egiaztapena eta Testak (277 test offline, sarerik eta corpusik gabe)

```bash
.venv/bin/pytest tests/ -q
```

### 3. Proba Osoa Lokalean (kontsumoko GPU batean, adib. 4 GB VRAM)

`data/corpus/split/` eta `data/bertsos_raw.jsonl` lokalean izanda:

```bash
# 1-2 minutuko integrazio-proba azkarra (pretrain -> SFT -> O(1) dekodifikazio gidatua)
bash scripts/run_local_e2e.sh --quick

# ~5,3M prototipo erreala arratsalde batean (~3h 45m GTX 1650 4 GB batean, SFT soilik)
bash scripts/run_local_e2e.sh --afternoon
```

### 4. HPC Entrenamendu Sekuentzia (~85M)

Erabili [`scripts/run_hpc_85m.sh`](scripts/run_hpc_85m.sh) jaurtitzaile idempotente eta berrekigarria (`bash scripts/run_hpc_85m.sh --stage check`, ondoren `--stage all` edo etapa solteak `smoke|mfu|ab|pretrain|bpe|sft|eval`), edo ikusi komando zehatzak [README.md](README.md#4-hpc-training-protocol-85m-scale) atalean (`latxa_open`-en ~9,7 GB ikusteko kalibratua ≈ corpusa 2,5 aldiz: 37.000 pauso GLA-n / 30.000 pauso BPE-n, Muon + WSD errezeta berarekin; leihoak ausaz eta itzulerarekin lagintzen direnez, "epoka" kopuru nominala da: byteen ≈ e^-2,5 ≈ %8 ez da inoiz ikusten). Bertsoen SFTak `--seq-len 1536` erabiltzen du (512rekin bertso-lerroen %44,7 mozten zen). `step_*.pt` batetik `MAX_STEPS` handiago batekin berrekitean WSD ordokia luzatzen da: egutegia beti uneko parametroetatik dator, eta checkpointarekiko edozein alde WARNING gisa erregistratzen da.

---

## Hurrengo Urratsak (H100 85M ondoren — Balio Artistikorantz)

85M oinarrizko eredua poesiarekiko itsu entrenatzen denez `latxa_open`-en, 3. faseko lerrokatze artistikoa zuzenean probatu ahal izango da oinarrizko checkpoint horren gainean:

1. ***"Atzetik aurrera"* SFT plangintza (`[AZKEN_PUNTUA]`):** 1. bertso-lerroa idatzi aurretik amaierako kolpea planifikatzeko A/B proba (`[GAIA] -> [OINAK] -> [AZKEN_PUNTUA] -> [BERTSOA]`), ereduaren sorkuntza-ordena bertsolariaren pentsamoldearekin (*azken puntutik hasi*) lerrokatzeko.
2. **Txapelketako epaimahaiarekin kalibratutako ebaluazio artistikoa:** *Txapelketa Nagusiko* *ganbara/kartzela* saioetatik 50–100 bikote erreal eraiki (`[GAIA]` bera, epaimahaiaren puntuazio altua vs. baxua) eta euskarazko bikotekako ebaluatzailea (*Gaia*, *Euskara eta joskera*, *Errimaren dotorezia*, *Ideia eta azken puntua*) gizaki-irizpidearekin kalibratu.
3. **SLMaren berezko ulermena eta RLVR/DPO konposatua:** `Best-of-K` (trierik gabeko) baselinea gehitu `eval_bertso_suite.py`-n 85M ereduak berez barneratzen duena dekodifikatzailearen laguntzatik bereizteko, eta A geruzako prosodia (5+5 etena, errima lexikoa, potto morfologikorik gabe) B geruzako `fluency_bpb`/`PMI_gaia` eta bikotekako epaile kalibratuarekin konbinatu.

---

## Erreferentziak eta Oinarrizko Lanak

RETNET-EUS honako ikerketa eta proiektu irekietan oinarritu eta ikasi du:

- **Errekurrentzia Lineala eta Optimizazioa:** RetNet ([arXiv:2307.08621](https://arxiv.org/abs/2307.08621)), Gated Linear Attention (ICML 2024), **Gated DeltaNet** (ICLR 2025, [arXiv:2412.06464](https://arxiv.org/abs/2412.06464) · [`NVlabs/GatedDeltaNet`](https://github.com/NVlabs/GatedDeltaNet) · [`flash-linear-attention`](https://github.com/fla-org/flash-linear-attention)) eta **Muon** ([arXiv:2502.16982](https://arxiv.org/abs/2502.16982)).
- **Tokenik Gabeko Byte-Level Ereduak:** ByT5 ([arXiv:2105.13626](https://arxiv.org/abs/2105.13626)), BLT (ACL 2025, [arXiv:2412.09871](https://arxiv.org/abs/2412.09871)) eta **H-Net++** ([arXiv:2508.05628](https://arxiv.org/abs/2508.05628), datu gutxiko hizkuntza aglutinante batean byte-level eredua).
- **Euskarazko Eredu eta Corpusak:** **Latxa**, `HiTZ/latxa-corpus-v2` eta `HiTZ/Latxa-Qwen3.5-2B` (HiTZ / IXA, EHU, [arXiv:2403.20266](https://arxiv.org/abs/2403.20266)); euskarazko poesia konputazionaleko aurrekariak (Agirrezabal et al.: BertsoBot, Erato).
- **Poesia Hibridoa eta Ebaluazioa:** *LLMs Got Rhythm?* ([arXiv:2601.09631](https://arxiv.org/abs/2601.09631), LM puroa vs hibridoa metrika), *What's the plan?* ([arXiv:2601.20164](https://arxiv.org/abs/2601.20164), 85Mn `[OINAK]` plangintza esplizituaren beharra), *Shaer* ([arXiv:2610.09756](https://arxiv.org/abs/2610.09756), `[LERROAK: N]` baldintzatzea) eta *Language Models are Lazy Poets* ([arXiv:2610.24223](https://arxiv.org/abs/2610.24223), aniztasun-metrikak).

---

## Datuak, Egile-Eskubideak eta Lizentzia

- **Kodearen Lizentzia:** **GNU Affero General Public License v3.0 ([LICENSE](LICENSE))**. Python mendekotasun guztiak AGPL-3.0 bateragarriak dira (MIT / Apache-2.0 / BSD).
- **Pisu Irekietarako Oinarrizko Corpusa (`scripts/build_latxa.py`):** Pisuak libreki banatu ahal izateko (Hugging Face barne, Wikipedia, EusCrawl v2, ZelaiHandi eta HiTZ/Latxa v2 iturriak aipatuz eta **CC-BY-SA-4.0** lizentziapean), erabili `scripts/build_latxa.py`: [`HiTZ/latxa-corpus-v2`](https://huggingface.co/datasets/HiTZ/latxa-corpus-v2) streaming bidez jaisten du lizentzia irekien iragazki zorrotzarekin (CC-BY, CC-BY-SA, CC0, Jabari Publikoa eta Eusko Legebiltzarreko aktak — `NC`, `ND`, lizentziarik gabeko dokumentuak eta bertsolaritza/poesia domeinuak kanpoan utzita).
- **1. eta 3. Faseetako Egile-Eskubideen Oharra:** Biltegi honek ez du datasetik, corpus binariorik (`data/`) edo entrenatutako pisurik barne hartzen. 1. faseko prentsa/liburu iturri batzuk ikerketa pribatu eta ez-komertzialerako soilik dira. Era berean, 3. faseko **BDB (`bdb.bertsozale.eus`)** transkripzioak Bertsozale Elkartearen *lege-oharraren* menpe daude: **erabilera pertsonal, pribatu eta irabazi-asmorik gabeko ikerketa/hezkuntzarako soilik** dira (iturria aipatuz), eta ezin dira birbanatu ezta pisu eratorririk argitaratu Xenpelar Dokumentazio Zentroaren idatzizko baimenik gabe (`xenpelar@bertsozale.eus`). Libreki banatu daitezkeen 3. faseko ereduetarako, erabili jabari publikoko bertsolari klasikoak soilik (Armiarma).
