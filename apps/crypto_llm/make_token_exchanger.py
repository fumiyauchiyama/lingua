import argparse
import numpy as np
import json
import logging
import time

from lingua.tokenizer import build_tokenizer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger()

class TokenPermutator:
    def __init__(
        self, 
        key_length: int,
        seed: int,
        tokenizer_name: str,
        tokenizer_path: str,
        permutation_matrix_path: str | None,
    ):
        self.key_length = key_length

        self.rng = np.random.default_rng(seed)

        self.tokenizer = build_tokenizer(tokenizer_name, tokenizer_path)

        if permutation_matrix_path is not None:
            logger.info(f"Loading permutation matrix from {permutation_matrix_path}")
            self.permutation_matrix = np.load(permutation_matrix_path)
            assert self.key_length == self.permutation_matrix.shape[0]
            assert self.tokenizer.n_words == self.permutation_matrix.shape[1]
        else:
            logger.info("No permutation matrix provided, initializing with random permutation matrix.")
            self.permutation_matrix = np.stack(
                [ self.rng.permutation(self.tokenizer.n_words) for _ in range(self.key_length) ]
            )

    def save_permutation_matrix(self, path: str) -> None:
        logger.info(f"Saving permutation matrix to {path}")
        np.save(path, self.permutation_matrix)
        logger.info("Permutation matrix saved successfully.")

    def permute(self, s: str, add_bos: bool = True, add_eos: bool = True) -> np.ndarray:
        tokens = np.asarray(self.tokenizer.encode(s, add_bos=add_bos, add_eos=add_eos), dtype=int)
        n_tokens = tokens.shape[0]
        idx = np.arange(n_tokens) % self.key_length
        permuted_tokens = self.permutation_matrix[idx, tokens]
        return permuted_tokens  # <- ndarray のまま返す（呼び出し側で list 化）

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tokenizer_name", type=str)
    parser.add_argument("tokenizer_path", type=str)
    parser.add_argument("input_jsonl_path", type=str)
    parser.add_argument("output_jsonl_path", type=str)
    parser.add_argument("--text_key", type=str, default="text")
    parser.add_argument("--tokens_key", type=str, default="tokens")
    parser.add_argument("--key_length", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--permutation_matrix_path", type=str, default=None)
    args = parser.parse_args()

    token_permutator = TokenPermutator(
        key_length=args.key_length,
        seed=args.seed,
        tokenizer_name=args.tokenizer_name,
        tokenizer_path=args.tokenizer_path,
        permutation_matrix_path=args.permutation_matrix_path,
    )

    start_time = time.time()
    line_count = 0

    with open(args.input_jsonl_path, "r", encoding="utf-8") as fin, \
         open(args.output_jsonl_path, "w", encoding="utf-8") as fout:
        for line in fin:
            data = json.loads(line)
            text = data[args.text_key]

            permuted_tokens = token_permutator.permute(text).astype(int).tolist()

            fout.write(json.dumps({args.tokens_key: permuted_tokens}, ensure_ascii=False) + "\n")
            line_count += 1

    elapsed_time = time.time() - start_time
    logger.info(f"Processed {line_count} lines in {elapsed_time:.2f} seconds.")
    logger.info(f"Average processing time per line: {elapsed_time / line_count:.2f} seconds.")

    if args.permutation_matrix_path is None:
        save_path = args.output_jsonl_path.rsplit(".", 1)[0] + "_permutation_matrix.npy"
        token_permutator.save_permutation_matrix(save_path)

if __name__ == "__main__":
    main()
