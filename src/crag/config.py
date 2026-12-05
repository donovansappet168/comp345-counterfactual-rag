"""All settings in one place - change values in this file ONLY."""

from pathlib import Path

# Paths
ROOT = Path(__file__).resolve().parents[2]
RAW_PAGES = ROOT / "data" / "raw" / "baker_pages.jsonl"         # scraped pages
PDF_DIR = ROOT / "data" / "raw" / "pdfs"                        # downloaded PDF files
RAW_PDFS = ROOT / "data" / "raw" / "baker_pdfs.jsonl"           # text pulled from the PDFs
PASSAGES = ROOT / "data" / "raw" / "passages.jsonl"             # chunked passages
INDEX = ROOT / "data" / "raw" / "passage_embeddings.npy"        # MiniLM vectors
FACTS = ROOT / "data" / "facts.json"                            # hand-checked facts
SELECTION = ROOT / "data" / "fact_selection.json"               # the group each fact was picked for (50/50/20 plan)
FACT_CANDIDATES = ROOT / "data" / "fact_candidates.csv"         # ranked list from mine_facts.py
FACT_SEARCH = ROOT / "data" / "fact_search"                     # drafts and review sheets from the fact search (results.py counts the drafts)
RESULTS = ROOT / "results"
FINAL_RUN = "colab-l4-full"                                     # the full experiment's run folder; results.py prints it

# Models
RETRIEVER = "sentence-transformers/all-MiniLM-L6-v2"
# unsloth's copy of llama has the same weights as meta-llama/Llama-3.1-8B-Instruct but does not
# need a Hugging Face access request. If you have access, switch to the Meta directory.
GENERATOR = "unsloth/Llama-3.1-8B-Instruct"

# Experiment
K = 5                   # passages per prompt
N_SAMPLES = 10          # sampled answers per prompt (true-answer rate)
MAX_NEW_TOKENS = 192    # max number of tokens used for answer - room for Llama to go through every passage
                        # (32 -> 64 on 2026-10-25, 64 -> 192 on 2026-10-28: mixed answers often name
                        # the second value after token 64; in a 50-answer test at 512 tokens, every
                        # label was already final by 128 and 96% of answers ended on their own by 192)
SEED = 345              # uniform seed for repeatability
REVERSED_DOSES = [1, 2] # values of m for Condition 4 (stored as condition 5), the reversed-order control: the same edited passages, shown
                        # least similar first, so a passage's position no longer matches its similarity rank.
                        # Only m = 1 and 2, where one or two edits make each passage's effect easy to read
                        # (600 prompts for 100 facts, about 3 hours on a Colab L4; added 2026-11-26)
# Llama 3.1's chat template always adds a system message "Today Date: ...". Its default is
# 26 Jul 2024, which made Llama call 2026 events "hypothetical". We pin one fixed date, the
# same in every condition (decided 2026-10-26). Format must be "DD Mon YYYY".
CHAT_DATE = "26 Oct 2026"
CHUNK_WORDS = 120       # minimum passage length in words; passages run longer because
                        # chunk() never splits a paragraph (see passages.chunk)
MAX_FACT_PASSAGE_WORDS = 250  # longest passage a fact may use (was 200 until 2026-11-26: too few post-2023 facts had
                              # 5 passages that short). Llama reads the whole passage either way
RETRIEVER_WORDS = 200   # MiniLM reads only the first ~256 tokens (~200 words), so the sentence stating the fact
                        # must start within this many words, or the retriever ranks the passage without seeing it
COPY_SIMILARITY = 0.9   # two sentences are copies if this share of the shorter one's words appear in the other, in order
                        # (a fact's 5 passages must state it in 5 non-identical sentences; since 2026-10-28
                        # they may come from the same document, before that each had to be a different document)

# Analysis (analyze.py, figures.py)
FLIP_THRESHOLD = 0.5    # flip point = smallest m where a rate drops below this
MAX_SLOPE = 20.0        # cap on the sigmoid slope s; a fact that drops in one step has no finite best s
EXAMPLE_QUESTIONS = [("nafta_start", 1, "NAFTA start"), ("nafta_start", 0, "NAFTA start"), ("crimea_annexation", 0, "Crimea annexation")] # (fact, 0-based wording, legend name) for
                        # fig_example_curves: a one-step flip (width 0.27), a two-step flip (1.84), and a slow one (2.63)
BOOTSTRAP_ROUNDS = 2000 # fact resamples for the 95% intervals on the slot effects
HANDCHECK_SAMPLE = 50   # script labels to check by hand (proposal: a random 50)

# Probes (probes.py)
PROBE_FOLDS = 5         # facts are split into this many folds; each fold is the test set once (an 80/20 split by fact, 5 times)
PROBE_STEPS = 500       # most full-batch Adam steps per probe; the step count actually used is chosen per fold (below)
PROBE_LR = 1e-2         # Adam learning rate (1e-3 left even the 1-input m-only baseline untrained after 300 steps)
PROBE_WEIGHT_DECAYS = [1e-2, 1e-1, 1.0, 10.0]  # L2 penalties tried. Inside each training fold, one fold of training facts is
                        # held out; the penalty and step count with the highest AUC on it are then used to train on all
                        # training folds, choosing by held-out AUC (added 2026-11-30: at a fixed 500 steps and 0.01, held-out loss bottomed at step 17)

# Probe demo (train_probe.py and demo.py)
PROBE_LAYER = 28        # the layer with the highest within-m AUC (0.74) in the full run, counted from 1
PROBE_EPOCHS = 28       # default epochs (full-batch Adam steps): layer 28's median chosen step count in probe_layers.csv
PROBE_DECAY = 1.0       # default L2 penalty: the one layer 28's folds chose most often
PROBE_DATA = RESULTS / FINAL_RUN / "probe_data"                 # committed training data and trained probe for one layer
HF_MODEL_DIR = ROOT / "hf" / "model"      # the Hugging Face model repo: probe weights, config.json, model card (hf/export_probes.py)
HF_DATASET_DIR = ROOT / "hf" / "dataset"  # the Hugging Face dataset repo: facts, prompts, answers, hidden states (hf/export_dataset.py)
BASE_MODEL = "meta-llama/Llama-3.1-8B-Instruct"  # Meta's model id, named as the base model on Hugging Face (GENERATOR is a copy of it)
LOSS_FOLD = 0           # test fold whose loss curves probe_loss.py draws (Figure 5 of the report)
MLP_HIDDEN = 64        # hidden units of the nonlinear probe in probe_checks.py (4096 -> 64 -> 1)
MLP_LR = 1e-3           # its Adam learning rate (lower than PROBE_LR, since the network has far more weights)
DEMO_FACT = "mexico_president_2024"  # demo.py's default fact; train_probe.py holds out this fact's fold so the probe never sees it.
                        # Picked from the held-out facts as a clear case (p = 0.79 at m = 0, 0.45 at m = 3); the probe
                        # is wrong on others, e.g. nafta_start in the same fold (p about 0.3 at every m)

# Fact mining (mine_facts.py)
MINE_MIN_PASSAGES = 5   # keep candidates stated in at least this many non-identical passages
MINE_MIN_LIFT = 3.0    # how much more often the value appears with this subject than in general
MINE_WINDOW = 12        # a subject and a value must be within this many words in one sentence
