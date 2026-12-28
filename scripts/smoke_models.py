"""Check that the pinned models load, that the label order is right, and how fast this machine runs them."""

import os
import time

from huggingface_hub import HfApi

from research_auditor import prompts
from research_auditor.models import scorers
from research_auditor.models.llm import ChatModel

api = HfApi()
for spec in (scorers.EMBED, scorers.RELEVANCE, scorers.ENTAILMENT):
    info = api.model_info(spec.repo)
    files = [s.rfilename for s in info.siblings if s.rfilename.endswith(".onnx")]
    print(spec.repo, info.sha, (info.card_data or {}).get("license"), files)

pairs = [
    ("The axial charge is g_A = 1.246(28).", "The axial charge is 1.246(28)."),
    ("The axial charge is g_A = 1.246(28).", "The scalar charge vanishes."),
    ("The signal increases with volume.", "The signal decreases with volume."),
]
for model in (scorers.OnnxRelevance(), scorers.OnnxEntailment()):
    t0 = time.perf_counter()
    scores = model.score(pairs * 20)
    print(model.name, [round(s, 3) for s in scores[:3]], f"{(time.perf_counter() - t0) / 60 * 1000:.0f} ms per pair")
    if hasattr(model, "probs"):
        print(model.probs(pairs).round(3).tolist())
v = scorers.OnnxEmbedder().embed(["axial charge of the nucleon", "lattice spacing"])
print("embedding", v.shape)

if os.environ.get("AUDITOR_BASE_URL"):
    llm = ChatModel.from_env()
    passage = '<passage label="P1" source="demo">\n' + "The axial charge is g_A = 1.246(28). " * 60 + "\n</passage>"
    for _ in range(2):
        got, usage = llm.ask(
            prompts.draft("What is the axial charge?", ["What is the axial charge?"], passage), prompts.Draft
        )
        print(llm.name, got, usage)
