EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

ALLOWED_EXTENSIONS = (".docx", ".txt", ".pdf")
MAX_FILES = 5
MAX_FILE_MB = 2
# pdfplumber keeps per-character data in memory; a 1000-page PDF under 1 MB used about 3 GB.
MAX_PDF_PAGES = 150
# A .docx is a zip; highly repetitive text compresses over 200:1, so cap the unpacked size.
MAX_DOCX_XML_MB = 20
# Embedding costs about 30 ms per chunk on a laptop CPU; this keeps one upload under ~20 s.
MAX_CHUNKS = 500

MIN_CHUNK_CHARS = 300
TARGET_CHUNK_CHARS = 900
MAX_CHUNK_CHARS = 1400
OVERLAP_CHARS = 150
MAX_CHUNK_TOKENS = 512

TOP_K = 5
SCORE_WINDOW = 0.15
# Midpoint of the gap measured by evaluation/calibrate_threshold.py on 2026-12-11:
# relevant questions scored >= 0.648, off-topic ones <= 0.502.
MIN_SCORE = 0.58

# Chosen 2026-12-11 from the evaluation run; free model availability on OpenRouter changes often.
LLM_MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"
LLM_FALLBACK_MODELS: list[str] = ["google/gemma-4-31b-it:free"]
LLM_TEMPERATURE = 0.2
# The chosen model spends part of this budget on hidden reasoning; 700 cut answers mid-sentence.
LLM_MAX_TOKENS = 2000
HISTORY_TURNS = 2
MAX_QUESTIONS_PER_SESSION = 15
# OpenRouter allows 50 free-model requests per UTC day without purchased credits (1000 with $10+);
# 40 leaves room for the owner's own testing. Raise to about 900 if credits are added.
MAX_LLM_CALLS_PER_DAY = 40
