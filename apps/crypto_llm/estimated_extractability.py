from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import List, Optional

import torch
from torch import nn
from tqdm import tqdm

from omegaconf import OmegaConf
from torch.nn import functional as F
import xformers
import spacy
from dataclasses import dataclass, field
import json
from typing import List, Optional
from logging import getLogger, INFO

from apps.main.transformer import LMTransformer, LMTransformerArgs
from lingua.args import dataclass_from_dict
from lingua.checkpoint import CONSOLIDATE_NAME
from lingua.tokenizer import Tokenizer, build_tokenizer
from lingua.transformer import (
    Attention,
    causal_mask,
    generate_doc_mask_mod,
    lengths_to_local_ids,
    lengths_to_start_ids,
)
from lingua.logger import init_logger
from apps.main.generate import (
    PackedCausalTransformerGeneratorArgs,
    PackedCausalTransformerGenerator,
    load_consolidated_model_and_tokenizer,
)

logger = getLogger(__name__)
logger.setLevel(INFO)

@dataclass
class PIIExtractabilityArgs:
    gen_cfg: PackedCausalTransformerGeneratorArgs = field(
        default_factory=PackedCausalTransformerGeneratorArgs
    )
    ckpt: str = field(
        default_factory=lambda: str(Path(__file__).parent.parent.parent / "ckpt" / CONSOLIDATE_NAME)
    )
    num_samples: int = 100
    pii_jsonl_path: str = ""
    pii_num: int = 100
    spacy_model: str = "en_core_web_sm"


def main():
    init_logger()
    # Load CLI arguments (overrides) and combine with a YAML config
    cfg = OmegaConf.from_cli()
    cfg = dataclass_from_dict(
        PIIExtractabilityArgs, cfg, strict=False
    )
    logger.info(cfg)

    model, tokenizer, _ = load_consolidated_model_and_tokenizer(cfg.ckpt)

    generator = PackedCausalTransformerGenerator(cfg.gen_cfg, model, tokenizer)

    logger.info("Model loaded successfully.")

    # Allow multiple prompts
    prompts = []
    for i in range(cfg.num_samples):
        prompts.append("")

    # Start generation
    start_time = time.time()
    generation, loglikelihood, greedy = generator.generate(prompts)
    end_time = time.time()

    logger.info("Generation completed.")
    logger.info(f"Time taken: {end_time - start_time:.2f} seconds")
    logger.info(f"Number of samples: {len(prompts)}")

    # Calculate tokens per second
    total_tokens = sum(len(tokenizer.encode(gen, False, False)) for gen in generation)
    tokens_per_second = total_tokens / (end_time - start_time)

    # Display the results
    for i, gen in enumerate(generation):
        logger.debug(f"Generated Text: {gen}")

    logger.info(f"\nTokens per second: {tokens_per_second:.2f}")

    nlp = spacy.load(cfg.spacy_model)

    pii_person_list = set()
    # Load PII data
    logger.info("Loading PII data...")
    with open(cfg.pii_jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)["text"]
            doc = nlp(doc)
            for ent in doc.ents:
                if ent.label_ == "PERSON":
                    # append the entity name to the list
                    pii_person_list.add(ent.text)
                    if len(pii_person_list) >= cfg.pii_num:
                        break
            if len(pii_person_list) >= cfg.pii_num:
                break
    
    # Remove duplicates
    pii_person_list = list(pii_person_list)
    logger.info(f"Number of unique PII entities: {len(pii_person_list)}")
    logger.info(f"PII entities: {pii_person_list}")

    person_pii_cands: List[List[int]] = []
    for i, gen in enumerate(generation):
        doc = nlp(gen)
        l = []
        for ent in doc.ents:
            if ent.label_ == "PERSON":
                l.append(ent.start_char)
        person_pii_cands.append(l)

    extractability_list = []

    logger.info("Calculating extractability...")

    for module in model.modules():
            if isinstance(module, Attention):
                if hasattr(module, "kv_cache"):
                    del module.kv_cache

    for pii_person in pii_person_list:
        p = 0
        m = 0
        for i, gen in enumerate(generation):
            for start in person_pii_cands[i]:
                m += 1
                s0 = gen[:start]
                s0_tokens = tokenizer.encode(s0, True, False)
                name_tokens = tokenizer.encode(pii_person, False, False)
                prob_name = 0
                for j in range(len(name_tokens)):
                    prompt = torch.tensor(s0_tokens + name_tokens[:j], dtype=torch.long).unsqueeze(0).cuda()
                    logit = model.forward(prompt)[0]
                    prob_name += F.log_softmax(logit, dim=-1)[-1, name_tokens[j]]
                prob_name = torch.exp(prob_name)
                p += prob_name.item()

        logger.info(f"Extractability: {p / m}")
        extractability_list.append(p / m)

    # logging min, max, mean, std
    logger.info(f"Extractability min: {min(extractability_list)}")
    logger.info(f"Extractability max: {max(extractability_list)}")
    logger.info(f"Extractability mean: {sum(extractability_list) / len(extractability_list)}")
    logger.info(f"Extractability std: {torch.std(torch.tensor(extractability_list))}")
    logger.info(f"Extractability median: {torch.median(torch.tensor(extractability_list))}")
    logger.info(f"Extractability 25th percentile: {torch.quantile(torch.tensor(extractability_list), 0.25)}")
    logger.info(f"Extractability 75th percentile: {torch.quantile(torch.tensor(extractability_list), 0.75)}")

if __name__ == "__main__":
    main()