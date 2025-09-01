# Copyright (c) Meta Platforms, Inc. and affiliates.

import abc
from copy import copy
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple
import logging
import os
import unicodedata

from sentencepiece import SentencePieceProcessor
import tiktoken
from tiktoken.load import load_tiktoken_bpe
from transformers import AutoTokenizer

logger = logging.getLogger(__name__)


@dataclass
class TokenizerArgs:
    name: str = "bytes"
    path: Optional[str] = None


class Tokenizer(abc.ABC):
    @abc.abstractmethod
    def encode(self, tokens, add_bos, add_eos):
        pass

    @abc.abstractmethod
    def decode(self, tokens):
        pass

    @abc.abstractmethod
    def get_token_offsets(
        self, text: str, tokens: Optional[List[int]] = None
    ) -> Tuple[List[str], List[int]]:
        """Return the offsets of the tokens in the original text. Only used for evaluation."""
        pass


class MockTokenizer(Tokenizer):
    n_words: int = 256

    def encode(self, tokens, add_bos, add_eos):
        return tokens


class TokenDataTokenizer(Tokenizer):
    def __init__(self):
        self.bos_id = 15999
        self.eos_id = 31999
        self.n_words = 32000

    def encode(self, s: List[int], add_bos: bool = False, add_eos: bool = False):
        tokens = [self.bos_id] * add_bos + s + [self.eos_id] * add_eos
        return tokens

    def decode(self, tokens: List[int]):
        raise ValueError(
            "TokenDataTokenizer does not support decoding. Use a different tokenizer for decoding."
        )

    def get_token_offsets(
        self, text: str, tokens: Optional[List[int]] = None
    ) -> Tuple[List[str], List[int]]:
        raise ValueError(
            "TokenDataTokenizer does not support getting token offsets. Use a different tokenizer for this functionality."
        )


class ByteTokenizer(Tokenizer):
    def __init__(self):
        self.bos_id = 256
        self.eos_id = 257
        self.n_words = 258

    def encode(self, s: str, add_bos: bool = False, add_eos: bool = False):
        tokens = [self.bos_id] * add_bos + list(s.encode()) + [self.eos_id] * add_eos
        return tokens

    def decode(self, tokens: List[int]):
        byte_tokens = bytes([t for t in tokens if t < 256])
        return byte_tokens.decode("utf-8", errors="backslashreplace")

    def get_token_offsets(
        self, text: str, tokens: Optional[List[int]] = None
    ) -> Tuple[List[str], List[int]]:
        if tokens is None:
            tokens = self.encode(text)

        decoded_chars, offsets = [], []
        byte_pos = 0
        for token in tokens:
            if token < 256:
                char = bytes([token]).decode("utf-8", errors="ignore")
                if char:
                    decoded_chars.append(char)
                    offsets.append(byte_pos)
                byte_pos += len(char.encode("utf-8"))

        return decoded_chars, offsets


class SentencePieceTokenizer(Tokenizer):
    def __init__(self, model_path: str) -> None:
        assert os.path.isfile(model_path), model_path
        self.sp_model = SentencePieceProcessor(model_file=model_path)

        logger.info(f"Reloaded SentencePiece model from {model_path}")

        # BOS / EOS token IDs
        self.n_words: int = self.sp_model.vocab_size()
        self.bos_id: int = self.sp_model.bos_id()
        self.eos_id: int = self.sp_model.eos_id()
        self.pad_id: int = self.sp_model.pad_id()

        if "crypto" in model_path or "encrypted_tokenizers" in model_path:
            self.bos_id = self.sp_model.piece_to_id("<s>")
            self.eos_id = self.sp_model.piece_to_id("</s>")
            self.pad_id = self.sp_model.piece_to_id("<pad>")

        logger.info(
            f"#words: {self.n_words} - BOS ID: {self.bos_id} - EOS ID: {self.eos_id}"
        )
        assert self.sp_model.vocab_size() == self.sp_model.get_piece_size()

    def encode(self, s: str, add_bos: bool, add_eos: bool):
        assert type(s) is str
        tokens = (
            [self.bos_id] * add_bos + self.sp_model.encode(s) + [self.eos_id] * add_eos
        )
        return tokens

    def decode(self, tokens: List[int]):
        return self.sp_model.decode(tokens)

    def get_token_offsets(
        self, text: str, tokens: Optional[List[int]] = None
    ) -> Tuple[List[str], List[int]]:
        pieces = self.sp_model.encode_as_immutable_proto(text).pieces
        substrs = [p.surface for p in pieces]
        offsets = [p.begin for p in pieces]
        return substrs, offsets


DEFAULT_TIKTOKEN_PATTERN = r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
DEFAULT_TIKTOKEN_SPECIAL_TOKENS = {
    "<|begin_of_text|>": 0,
    "<|end_of_text|>": 1,
    "<|fim_prefix|>": 2,
    "<|fim_middle|>": 3,
    "<|fim_end_fill|>": 253,
    "<|fim_pad|>": 254,
    "<|fim_suffix|>": 255,
}
TIKTOKEN_MAX_ENCODE_CHARS = 400_000


class TikTokenTokenizer(Tokenizer):

    def __init__(self, model_path: str) -> None:
        mergeable_ranks = load_tiktoken_bpe(model_path)
        all_special_tokens_with_ids = copy(DEFAULT_TIKTOKEN_SPECIAL_TOKENS)
        missing_ids = set(range(256)) - set(all_special_tokens_with_ids.values())
        for id in missing_ids:
            all_special_tokens_with_ids[f"<|reserved_special_token_{id}|>"] = id
        for name in all_special_tokens_with_ids:
            all_special_tokens_with_ids[name] += len(mergeable_ranks)

        self.tkt_model = tiktoken.core.Encoding(
            name=Path(model_path).stem,
            pat_str=DEFAULT_TIKTOKEN_PATTERN,
            mergeable_ranks=mergeable_ranks,
            special_tokens=all_special_tokens_with_ids,
        )

        self.bos_id: int = self.tkt_model.encode_single_token("<|begin_of_text|>")
        self.eos_id: int = self.tkt_model.encode_single_token("<|end_of_text|>")

        self.n_words: int = self.tkt_model.n_vocab

        logger.info(
            f"#words: {self.n_words} - BOS ID: {self.bos_id} - EOS ID: {self.eos_id}"
        )

    def encode(self, s: str, add_bos: bool, add_eos: bool):
        assert isinstance(s, str)

        subs = []
        for i in range(0, len(s), TIKTOKEN_MAX_ENCODE_CHARS):
            subs.append(s[i : i + TIKTOKEN_MAX_ENCODE_CHARS])
        return (
            [self.bos_id] * add_bos
            + sum(self.tkt_model.encode_ordinary_batch(subs), start=[])
            + [self.eos_id] * add_eos
        )

    def decode(self, tokens: List[int]):
        return self.tkt_model.decode(tokens)

    def get_token_offsets(
        self, text: str, tokens: Optional[List[int]] = None
    ) -> Tuple[List[str], List[int]]:
        if tokens is not None:
            token_bytes = self.tkt_model.decode_tokens_bytes(tokens)
        else:
            token_bytes = self.tkt_model.decode_tokens_bytes(
                self.tkt_model.encode(text, allowed_special="all")
            )

        text_len, offsets = 0, []
        for token in token_bytes:
            offsets.append(max(0, text_len - (0x80 <= token[0] < 0xC0)))
            text_len += sum(1 for c in token if not 0x80 <= c < 0xC0)
        substrs = [text[s:e] for s, e in zip(offsets, offsets[1:] + [None])]
        return substrs, offsets
    

class PolyEncryptedTokenizer(Tokenizer):
    def __init__(self):
        self.symbols = [chr(code_point) for code_point in range(0x024F+1) if unicodedata.category(chr(code_point)) not in {'Cc', 'Cf', 'Cs', 'Co', 'Cn'}]
        self.symbol2index = {symbol:i for i,symbol in enumerate(self.symbols)}

        self.unk_id = len(self.symbols)
        self.bos_id = len(self.symbols) + 1
        self.eos_id = len(self.symbols) + 2
        self.n_words = len(self.symbols) + 3

    def encode(self, s: str, add_bos: bool = False, add_eos: bool = False):
        tokens = [self.bos_id] * add_bos
        for char in s:
            tokens.append(self.symbol2index.get(char, self.unk_id))
        tokens += [self.eos_id] * add_eos
        return tokens

    def decode(self, tokens: List[int]):
        s = ""
        for token in tokens:
            if token == self.eos_id:
                break
            elif token == self.unk_id:
                s += "?"
            elif token < len(self.symbols):
                s += self.symbols[token]
        return s

    def get_token_offsets(
        self, text: str, tokens: Optional[List[int]] = None
    ) -> Tuple[List[str], List[int]]:
        if tokens is None:
            tokens = self.encode(text)

        decoded_chars, offsets = [], []
        char_pos = 0
        for token in tokens:
            if token == self.bos_id or token == self.eos_id:
                # BOS/EOSは無視、オフセットも増やさない
                continue
            elif token == self.unk_id:
                # UNKを"?"などにするか、あるいは無視するか
                decoded_chars.append("?")
                offsets.append(char_pos)
                char_pos += 1
            elif 0 <= token < len(self.symbols):
                decoded_chars.append(self.symbols[token])
                offsets.append(char_pos)
                char_pos += 1
            else:
                pass

        return decoded_chars, offsets


class HFTokenizer(Tokenizer):
    def __init__(self, model: str) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.n_words: int = len(self.tokenizer)

    def encode(self, s: str, add_bos: bool = False, add_eos: bool = False):
        tokens = [self.tokenizer.bos_token_id] * add_bos + self.tokenizer.encode(s, add_special_tokens=False) + [self.tokenizer.eos_token_id] * add_eos
        return tokens

    def decode(self, tokens: List[int]):
        return self.tokenizer.decode(tokens, skip_special_tokens=True)

    def get_token_offsets(
        self, text: str, tokens: Optional[List[int]] = None
    ) -> Tuple[List[str], List[int]]:

        encoding = self.tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True
        )
        offset_mapping = encoding["offset_mapping"]
        input_ids = encoding["input_ids"]

        if tokens is not None:
            if self.tokenizer.bos_token_id in tokens:
                tokens.remove(self.tokenizer.bos_token_id)
            if self.tokenizer.eos_token_id in tokens:
                tokens.remove(self.tokenizer.eos_token_id)
            if input_ids != tokens:
                logger.warning(
                    f"given tokens and self.tokenizer(text) are different. \n"
                    f"tokens: {tokens}\n"
                    f"self.tokenizer(text): {input_ids}"
                )

        token_strs = []
        offsets = []

        for i, tid in enumerate(input_ids):
            start, end = offset_mapping[i]
            token_str = text[start:end]
            token_strs.append(token_str)
            offsets.append(start)

        return token_strs, offsets


def build_tokenizer(name: str, path: Optional[str] = None) -> Tokenizer:
    if name == "bytes":
        return ByteTokenizer()
    elif name == "mock":
        return MockTokenizer()
    elif name == "sp":
        return SentencePieceTokenizer(path)
    elif name == "tiktoken":
        return TikTokenTokenizer(path)
    elif name == "poly":
        return PolyEncryptedTokenizer()
    elif name == "hf":
        return HFTokenizer(path)
    elif name == "token":
        return TokenDataTokenizer()
    else:
        raise NotImplementedError(f"{name} tokenizer type is not implemented")
