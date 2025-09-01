from omegaconf import OmegaConf
from dataclasses import dataclass, field
import time
import os
import json
import random
from pathlib import Path
from tqdm import tqdm
from typing import List, Optional
from datasets import load_dataset

from lingua.args import dataclass_from_dict
from apps.main.generate import (
    PackedCausalTransformerGeneratorArgs,
    PackedCausalTransformerGenerator,
    load_consolidated_model_and_tokenizer,
    build_tokenizer,
)

@dataclass
class StreamGenerationArgs:
    ckpt: Optional[str] = None
    hf_source_path: str = "wikimedia/wikipedia"
    hf_source_name: Optional[str] = "20231101.en"
    hf_source_split: str = "train"
    hf_source_streaming: bool = False
    max_prompt_sample_size: int = 100_000_000
    output_prompt_dir: str = "data/stream_generation_output"
    seed: int = 0


def load_tokenizer(
    consolidated_path,
):
    ckpt_path = Path(consolidated_path)
    config = ckpt_path / "params.json"
    config = OmegaConf.load(config)

    tokenizer = build_tokenizer(config.data.tokenizer.name, config.data.tokenizer.path)
    return tokenizer


def main():
    # Load CLI arguments (overrides) and combine with a YAML config
    cfg = OmegaConf.from_cli()
    stream_gen_cfg = dataclass_from_dict(
        StreamGenerationArgs, cfg, strict=False
    )
    print(cfg)

    tokenizer = load_tokenizer(cfg.ckpt)

    dataset = load_dataset(
        stream_gen_cfg.hf_source_path,
        stream_gen_cfg.hf_source_name,
        split=stream_gen_cfg.hf_source_split,
        streaming=stream_gen_cfg.hf_source_streaming,
    )

    # output into jsonl file
    if not os.path.exists(stream_gen_cfg.output_prompt_dir):
        os.makedirs(stream_gen_cfg.output_prompt_dir)

    time_str = time.strftime("%Y%m%d_%H%M%S")
    output_file_path = os.path.join(
        stream_gen_cfg.output_prompt_dir,
        f"stream_prompt_output_{time_str}.jsonl"
    )

    random.seed(stream_gen_cfg.seed)

    count = 0
    with open(output_file_path, "w") as output_file:
        while True:
            for sample in tqdm(dataset):
                if count >= stream_gen_cfg.max_prompt_sample_size:
                    break
                text = sample["text"]
                tokens = tokenizer.encode(text, add_bos=False, add_eos=False)
                # select 5-block of tokens randomly
                if len(tokens) > 5:
                    start_idx = random.randint(0, len(tokens) - 5)
                    tokens = tokens[start_idx:start_idx + 5]
                text = tokenizer.decode(tokens)
                output_file.write(json.dumps({"text": text}) + "\n")
                count += 1
            print(f"Generated {count} samples")


if __name__ == "__main__":
    main()