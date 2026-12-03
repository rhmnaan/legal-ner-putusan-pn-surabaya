import sys
from spacy.util import load_config

src = sys.argv[1]
cfg = load_config("legal_NER/training/config.cfg")
for name in ("transformer", "ner"):
    cfg["components"][name] = {"source": src}
cfg.to_disk("legal_NER/training/config_resume.cfg")
print("OK: legal_NER/training/config_resume.cfg dibuat dari", src)
