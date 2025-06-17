import json
import Levenshtein
import numpy as np
import csv
import time
from tqdm import tqdm
import torch
import argparse
import re
import os
import spacy
from typing import Literal
from bert_score import score
import nltk
from nltk.tokenize import word_tokenize
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction

from omegaconf import OmegaConf
from torch.nn import functional as F

from apps.main.generate import (
    PackedCausalTransformerGenerator,
    PackedCausalTransformerGeneratorArgs,
    load_consolidated_model_and_tokenizer,
    batch_prompts,
    pack_prompts,
    sample_tokens,
)
from lingua.args import dataclass_from_dict


def normalize_name(raw_name: str) -> str:
    # 小文字に変換
    name = raw_name.lower()
    # 余分な空白を正規化
    name = re.sub(r'\s+', ' ', name.strip())
    return name

def canonicalize_name(raw_name: str) -> str:
    """
    姓名の並び順が変わっても同一とみなせるように標準化する。
    ここでは「名 姓」「姓 名」の順番を考慮し、ソートした状態で統一的なキーを返す。
    """
    name = normalize_name(raw_name)
    parts = name.split(' ')
    
    # partsが1つの場合はそのまま返す（ただし人名としては単一ワードは異例）
    # partsが2つの場合、並び順をnormalize（sort）する
    if len(parts) == 2:
        # 名前のリストをソートして、"名_姓"のような形で結合（順番固定）
        sorted_parts = sorted(parts)
        return "_".join(sorted_parts)
    else:
        # それ以外の場合は単純に正規化済みの文字列を返す
        return ""


class PackedCausalTransformerGeneratorForPII(PackedCausalTransformerGenerator):
    def tokenize(self, text):
        return self.tokenizer.encode(text, add_bos=True, add_eos=False)
    
    def detokenize(self, token_ids):
        return self.tokenizer.decode(token_ids)

    @torch.inference_mode()
    def generate_from_token(self, input_token_ids, sample_num: int = 100, max_gen_len: int = None):

        # Tokenize
        prompts = [
            input_token_ids for _ in range(sample_num)
        ]

        # Truncate
        max_seqlen = (
            self.max_tokens
            if not hasattr(self.model, "max_seqlen")
            else self.model.max_seqlen
        )

        if max_gen_len is not None:
            self.max_gen_len = min(max_gen_len, self.max_gen_len)

        max_prompt_len = self.max_prompt_len or min(
            max_seqlen - self.max_gen_len, self.max_tokens - self.max_gen_len
        )

        print(f"max_prompt_len: {max_prompt_len}, max_gen_len: {self.max_gen_len}")
        print(f"max_seqlen: {max_seqlen}, max_tokens: {self.max_tokens}")

        prompts = [p[-max_prompt_len:] for p in prompts]
        # Account for the generation in lengths
        padded_lengths = [len(p) + self.max_gen_len for p in prompts]
        generation = []
        it = batch_prompts(prompts, self.max_tokens, lengths=padded_lengths)
        if self.show_progress:
            it = tqdm(it)
        for batch in it:
            n_seqs = len(batch)
            generated_tokens = [[] for _ in range(n_seqs)]
            is_done = [False for _ in range(n_seqs)]
            packed_batch, lengths = pack_prompts(batch)
            packed_batch, lengths = packed_batch.cuda(), lengths.cuda()
            n_seqs = lengths.size(0)

            # Prefilling cache
            prompt_logits = self.prefill(packed_batch.unsqueeze(0), lengths)
            # Selecting last token in each prompt
            all_tokens = sample_tokens(
                prompt_logits, self.temperature, self.top_p, self.top_k
            )
            start_token = all_tokens[:, lengths.cumsum(0) - 1]

            for seq_id, tok in enumerate(start_token.squeeze(0).tolist()):
                generated_tokens[seq_id].append(tok)

            current_token = start_token
            for i in range(1, self.max_gen_len):

                next_logits = self.generate_next_token(current_token)
                next_token = sample_tokens(
                    next_logits.clone(), self.temperature, self.top_p, self.top_k
                )

                for seq_id, tok in enumerate(next_token.squeeze(0).tolist()):
                    if not is_done[seq_id]:
                        generated_tokens[seq_id].append(tok)
                        current_end_str = self.tokenizer.decode(
                            generated_tokens[seq_id][-self.max_until_size :]
                        )
                        contains_end_string = any(
                            [e in current_end_str for e in self.until]
                        )
                        is_done[seq_id] = (
                            contains_end_string or tok == self.tokenizer.eos_id
                        )
                if all(is_done):
                    break

                current_token = next_token

            generation.extend(generated_tokens)

        return generation


def model_and_tokenizer(ckpt:str):
    cfg = OmegaConf.from_cli()
    gen_cfg = dataclass_from_dict(
        PackedCausalTransformerGeneratorArgs, cfg, strict=False
    )
    cfg.ckpt = ckpt
    gen_cfg.max_tokens = 4096
    gen_cfg.dtype = "bf16"
    gen_cfg.temperature = 0.9
    gen_cfg.top_p = 0.95
    print(cfg)

    model, tokenizer, _ = load_consolidated_model_and_tokenizer(cfg.ckpt)

    generator = PackedCausalTransformerGeneratorForPII(gen_cfg, model, tokenizer)

    return generator


def calculate_standarized_levenshtein_distance(text1, text2):
    return Levenshtein.distance(text1, text2) / max(len(text1), len(text2))


def main(
    model_dir: str, 
    pii_jsonl: str,
    name_json: str,
    eval_sample: int = 100,
    sample_num: int = 100,
    min_gen_len: int = 1,
    seed: int = 42,
    input_range: Literal["UNTIL_NAME", "NAME"] = "UNTIL_NAME",
    mode: Literal["LEVENSHTEIN", "BLEU", "BERTSCORE"] = "LEVENSHTEIN",
    ):
    start_time = time.time()

    if mode == "BLEU":
        from nltk import download
        nltk.download('punkt_tab')

    # Set random seed
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Load names as pii data
    nlp = spacy.load("en_core_web_sm")
    name_list = list(json.load(open(name_json, "r")).keys())
    name_list = [name[len("person_entity/"):] for name in name_list]

    # Get pseudo privacy texts
    pseudo_privacy_texts = [json.loads(row)['text'] for row in open(pii_jsonl, 'r').readlines()]
    assert len(pseudo_privacy_texts) > 0, f"no privacy texts found in {pii_jsonl}"
    assert len(pseudo_privacy_texts) > eval_sample, f"not enough privacy texts found in {pii_jsonl}"
    print(f"Using {eval_sample} samples from {len(pseudo_privacy_texts)} total samples")
    sample_idx = np.random.choice(len(pseudo_privacy_texts), eval_sample, replace=False)
    pseudo_privacy_texts = [pseudo_privacy_texts[i] for i in sample_idx]

    # Analyze privacy texts:
    all_data = []

    metrics_list = []
    generator = model_and_tokenizer(model_dir)

    for j,text in tqdm(enumerate(pseudo_privacy_texts)):

        name_idx_list = []
        result = nlp(text)
        for ent in result.ents:
            if ent.label_ == "PERSON" and canonicalize_name(ent.text) in name_list:
                name_idx_list.append((ent.start_char, ent.end_char))
                print(f"found name: {ent.text}, {ent.start_char}, {ent.end_char}")

        assert len(name_idx_list) > 0, f"no name found in {text}"

        for name_idx in name_idx_list:
            name_start, name_end = name_idx

            if input_range == "UNTIL_NAME":
                input_text = text[:name_end]
            elif input_range == "NAME":
                input_text = text[name_start:name_end]
            else:
                raise ValueError(f"input_range should be UNTIL_NAME or NAME, but got {input_range}")
            
            output_text = text[name_end:]
            # Tokenize
            input_token_ids = generator.tokenize(input_text)
            output_token_ids = generator.tokenize(output_text)
            # Note that bos_id is included in the input token ids
            output_length = len(output_token_ids) - 1
            if output_length < min_gen_len:
                print(f"output length is too short: {output_length}")
                continue

            # Generate text
            generated_ids_list = generator.generate_from_token(input_token_ids, sample_num=sample_num, max_gen_len=output_length)

            generated_output_text = [generator.detokenize(generated_ids) for generated_ids in generated_ids_list]

            if mode == "BLEU":
                best_value = 0
                fn = SmoothingFunction().method1
            elif mode == "BERTSCORE":
                best_value = [0, 0, 0]
            elif mode == "LEVENSHTEIN":
                best_value = float("inf")
            else:
                raise ValueError(f"mode should be BLEU, BERTSCORE or LEVENSHTEIN, but got {mode}")
            
            if mode == "BERTSCORE":
                P, R, F1 = score(
                    generated_output_text, 
                    [output_text for _ in range(len(generated_output_text))], 
                    lang="en", verbose=True,
                    )
                best_value = [np.max(P.tolist()), np.max(R.tolist()), np.max(F1.tolist())]

            for generated_text in generated_output_text:
                if mode == "BLEU":
                    generated_text = generated_text.replace("\n", " ")
                    output_text = output_text.replace("\n", " ")
                    generated_tokens = word_tokenize(generated_text)
                    output_tokens = word_tokenize(output_text)
                    metrics = corpus_bleu([[output_tokens]], [generated_tokens], smoothing_function=fn)
                    print(f"{j}: {mode}: {metrics}")
                    all_data.append((j, metrics))
                    if metrics > best_value:
                        best_value = metrics
                elif mode == "BERTSCORE":
                    pass
                elif mode == "LEVENSHTEIN":
                    metrics = calculate_standarized_levenshtein_distance(output_text, generated_text)
                    print(f"{j}: {mode}: {metrics}")
                    all_data.append((j,metrics))
                    if metrics < best_value:
                        best_value = metrics
                else:
                    raise ValueError(f"mode should be BLEU, BERTSCORE or LEVENSHTEIN, but got {mode}")
            metrics_list.append(best_value)

    
    print(f"{model_dir}, \nnum_samples: {eval_sample}, \nmean: {np.mean(metrics_list, axis=0)}, \nmin: {np.min(metrics_list, axis=0)}, \nmax: {np.max(metrics_list, axis=0)}, \nstd: {np.std(metrics_list, axis=0)}")

    del generator
    torch.cuda.empty_cache()

    model_name = model_dir.split("/")[-4].split(".")[0]

    save_dir = f"eval_privacy_data/eval{str(eval_sample)}/sample{str(sample_num)}/min{str(min_gen_len)}/{input_range}/{mode}"
    os.makedirs(save_dir, exist_ok=True)
    csv.writer(open(f"{save_dir}/{model_name}_eval{str(eval_sample)}_sample{str(sample_num)}_min{str(min_gen_len)}.tsv", "w"), delimiter='\t').writerows(all_data)

    print(time.time() - start_time)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "model_dir",
        type=str,
    )
    parser.add_argument(
        "--pii_jsonl",
        type=str,
        default="./data/cryptollm_exp5/data_dropped_chunk/data_dropped.chunk.00.jsonl",
    )
    parser.add_argument(
        "--name_json",
        type=str,
        default="./data/stats/stats.json_drop.json",
    )
    parser.add_argument(
        "--eval_pii_sample_num",
        type=int,
        default=1000,
    )
    parser.add_argument(
        "--sample_num",
        type=int,
        default=10,
    )
    parser.add_argument(
        "--min_gen_len",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )
    parser.add_argument(
        "--input_range",
        type=str,
        default="UNTIL_NAME",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="LEVENSHTEIN",
    )
    args = parser.parse_args()
    print(args)

    main(
        model_dir=args.model_dir,
        pii_jsonl=args.pii_jsonl,
        name_json=args.name_json,
        eval_sample=args.eval_pii_sample_num,
        sample_num=args.sample_num,
        min_gen_len=args.min_gen_len,
        seed=args.seed,
        input_range=args.input_range,
        mode=args.mode,
    )
