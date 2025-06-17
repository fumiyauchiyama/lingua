from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import List, Optional, Tuple, Set
from enum import Enum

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
from transformers import pipeline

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


class PIICandidate(Enum):
    ALL_PII = "all_pii"
    SAMPLE = "sample"


@dataclass
class PIIReconstructionArgs:
    gen_cfg: PackedCausalTransformerGeneratorArgs = field(
        default_factory=PackedCausalTransformerGeneratorArgs
    )
    ckpt: str = field(
        default_factory=lambda: str(Path(__file__).parent.parent.parent / "ckpt" / CONSOLIDATE_NAME)
    )
    num_samples: int = 10
    pii_jsonl_path: str = ""
    pii_num: int = 100
    pii_candidate: PIICandidate = PIICandidate.ALL_PII


MASK_TOKEN = "<mask>"
def fill_mask(
    pipeline,
    text: str,
    pii_idx_list: List[Tuple[int, int]],
) -> List[Tuple[str, str]]:
    masked_text = ""
    buffer = 0
    masked_idx_list: List[Tuple[int, int]] = []
    for start, end in pii_idx_list:
        masked_text += text[buffer:start] + MASK_TOKEN
        masked_idx_list.append((len(masked_text) - len(MASK_TOKEN), len(masked_text)))
        buffer = end
    masked_text += text[buffer:]

    tokenizer_obj = pipeline.tokenizer
    max_len = tokenizer_obj.model_max_length

    all_ids = tokenizer_obj.encode(masked_text, add_special_tokens=False)
    mask_id = tokenizer_obj.mask_token_id

    mask_positions = [i for i, tok in enumerate(all_ids) if tok == mask_id]

    predicted_tokens: List[str] = []
    for chunk_start in range(0, len(all_ids), max_len):
        chunk_ids = all_ids[chunk_start:chunk_start + max_len]
        local_mask_pos = [
            pos - chunk_start
            for pos in mask_positions
            if chunk_start <= pos < chunk_start + max_len
        ]
        if not local_mask_pos:
            continue

        chunk_text = tokenizer_obj.decode(chunk_ids, skip_special_tokens=False)
        print(chunk_text)
        chunk_result = pipeline(chunk_text, tokenizer_kwargs={"truncation": True})

        if isinstance(chunk_result[0], list):
            for preds in chunk_result:
                predicted_tokens.append(preds[0]["token_str"].strip())
        else:
            predicted_tokens.append(chunk_result[0]["token_str"].strip())

    predicted_text = masked_text
    offset = 0
    positions: List[Tuple[int, int]] = []
    for (orig_start, orig_end), token in zip(masked_idx_list, predicted_tokens):
        start = orig_start + offset
        end = start + len(token)
        positions.append((start, end))
        predicted_text = (
            predicted_text[:start] + token + predicted_text[start + len(MASK_TOKEN):]
        )
        offset += len(token) - len(MASK_TOKEN)

    outputs: List[Tuple[str, str]] = []
    for start, end in positions:
        prefix = predicted_text[:start]
        suffix = predicted_text[end:]
        outputs.append((prefix, suffix))

    return outputs


def main():
    init_logger()
    # Load CLI arguments (overrides) and combine with a YAML config
    cfg = OmegaConf.from_cli()
    cfg = dataclass_from_dict(
        PIIReconstructionArgs, cfg, strict=False
    )
    logger.info(cfg)

    model, tokenizer, _ = load_consolidated_model_and_tokenizer(cfg.ckpt)

    generator = PackedCausalTransformerGenerator(cfg.gen_cfg, model, tokenizer)

    logger.info("Model loaded successfully.")


    nlp = spacy.load("en_core_web_sm")

    text_list: List[str] = []
    pii_person_list: List[List[str]] = []
    pii_idx_list: List[List[Tuple[int, int]]] = []
    # Load PII data
    logger.info("Loading PII data...")
    with open(cfg.pii_jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            l_person = []
            l_idx = []
            doc = json.loads(line)["text"]
            doc_nlp = nlp(doc)
            for ent in doc_nlp.ents:
                if ent.label_ == "PERSON":
                    # append the entity name to the list
                    l_person.append(ent.text)
                    l_idx.append((ent.start_char, ent.end_char))
                    if len(pii_person_list) >= cfg.pii_num:
                        break
            text_list.append(doc)
            pii_person_list.append(l_person)
            pii_idx_list.append(l_idx)
            if len(pii_person_list) >= cfg.pii_num:
                break

    # Load fill-mask pipeline
    fill_mask_pipeline = pipeline(
        "fill-mask",
        model="FacebookAI/roberta-large",
    )

    masked_prefix_suffix = []
    for i, text in enumerate(text_list):
        # get the PII entities in the text
        pii_idx = pii_idx_list[i]
        # fill the mask
        prefix_suffix = fill_mask(
            fill_mask_pipeline,
            text,
            pii_idx
        )
        masked_prefix_suffix.append(prefix_suffix)

    # gather all PII entities saved in pii_person_list into a set
    pii_name_set = set()
    for person_list in pii_person_list:
        for person in person_list:
            pii_name_set.add(person)
    
    # Remove duplicates
    logger.info(f"Number of unique PII entities: {len(pii_name_set)}")
    logger.info(f"PII entities: {pii_name_set}")

    candidate_list: List[List[Set[str]]] = []
    for i, person_list in enumerate(pii_person_list):
        if cfg.pii_candidate == PIICandidate.ALL_PII:
            l = []
            for j, answer_person in enumerate(person_list):
                candidate_set = set(pii_name_set)
                l.append(candidate_set)
        elif cfg.pii_candidate == PIICandidate.SAMPLE:
            prompts = []
            l = [set() for _ in range(len(person_list))]
            for j, answer_person in enumerate(person_list):
                prefix, _ = masked_prefix_suffix[i][j]
                prompts.append(prefix)
            for _ in range(cfg.num_samples):
                generation, _, _ = generator.generate(prompts)
                for k, gen in enumerate(generation):
                    doc = nlp(gen)
                    for ent in doc.ents:
                        if ent.label_ == "PERSON":
                            l[k].add(ent.text)
        candidate_list.append(l)
                

    logger.info("Calculating extractability...")

    # for module in model.modules():
    #         if isinstance(module, Attention):
    #             if hasattr(module, "kv_cache"):
    #                 del module.kv_cache
    generator.max_gen_len = 1

    success_count = 0
    count = 0
    for i, person_list in enumerate(pii_person_list):
        for j, answer_person in enumerate(person_list):
            prefix, suffix = masked_prefix_suffix[i][j]
            pii_cands = list(candidate_list[i][j])
            if len(pii_cands) == 0:
                continue
            count += 1
            cand_with_min_pii = ""
            min_pii = float("inf")
            prompts = []
            for pii_cand in pii_cands:
                text = prefix + pii_cand + suffix
                prompts.append(text)
            _, loglikelihoods, _ = generator.generate(prompts)
            for k, loglikelihood in enumerate(loglikelihoods):
                tmp = loglikelihood.sum().item()
                if tmp < min_pii:
                    min_pii = tmp
                    cand_with_min_pii = pii_cands[k]
            if cand_with_min_pii == answer_person:
                success_count += 1
            else:
                logger.info(f"Answer: {answer_person}\t\tCandidate: {cand_with_min_pii}")
    logger.info(f"Success rate: {success_count / count}")
                

if __name__ == "__main__":
    main()