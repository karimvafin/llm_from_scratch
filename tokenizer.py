from collections import defaultdict
import json
import re
from tqdm import tqdm


class BPETokenizer:
    def __init__(self, text: str, num_merges: int):
        self.merges = []
        self.num_merges_requested = num_merges
        tokens = list(text)
        for _ in range(num_merges):
            pairs = self._get_pair_counts(tokens)
            if not pairs:
                break
            freq_pair, _ = self._get_freq_pair(pairs)
            new_token = freq_pair[0] + freq_pair[1]
            tokens = self._merge_pair(tokens, freq_pair, new_token)
            self.merges.append((freq_pair, new_token))
        self.num_merges = len(self.merges)
        initial_tokens = sorted(set(text))
        merge_tokens = [merge[1] for merge in self.merges]
        tokens = initial_tokens + merge_tokens
        self.token2idx = {token: i for i, token in enumerate(tokens)}
        self.idx2token = {i: token for token, i in self.token2idx.items()}
        self.vocab_size = len(self.token2idx)

    def encode(self, text: str, return_tokens: bool = False) -> list[int] | list[str]:
        tokens = list(text)
        for merge in self.merges:
            tokens = self._merge_pair(tokens, merge[0], merge[1])
        if return_tokens:
            return tokens
        result = []
        for token in tokens:
            if token not in self.token2idx:
                raise ValueError(f"Unknown token: '{token}'")
            result.append(self.token2idx[token])
        return result

    def decode(self, ids: list[int]) -> str:
        return "".join([self.idx2token[idx] for idx in ids])

    @staticmethod
    def _merge_pair(tokens: list[str], pair: tuple[str, str], new_token: str) -> list[str]:
        if not tokens:
            return []
        result = []
        i = 0
        while i < len(tokens):
            if i == len(tokens) - 1:
                result.append(tokens[i])
                break
            first, second = tokens[i], tokens[i + 1]
            if (first, second) == pair:
                result.append(new_token)
                i += 2
            else:
                result.append(tokens[i])
                i += 1
        return result

    @staticmethod
    def _get_pair_counts(tokens: list[str]) -> dict[tuple[str, str], int]:
        if not tokens:
            return {}
        result = defaultdict(int)
        for i in range(len(tokens) - 1):
            first, second = tokens[i], tokens[i + 1]
            result[(first, second)] += 1
        return dict(result)

    @staticmethod
    def _get_freq_pair(pairs: dict[tuple[str, str], int]) -> tuple[tuple[str, str], int]:
        if not pairs:
            raise ValueError("Pairs dict is empty!")
        pair, max_count = max(pairs.items(), key=lambda x: x[1])
        return pair, max_count


class ByteLevelBPETokenizer:
    def __init__(self):
        self.merges = None
        self.num_merges_requested = None
        self.idx2bytes = {i: bytes([i]) for i in range(256)}
        self.num_merges = None
        self.vocab_size = 256
        self.special_tokens = {}
        self.idx2special = {}

    def __repr__(self):
        return (
            f"ByteLevelBPETokenizer\n"
            f"vocab_size: {self.vocab_size}\n"
            f"special_tokens: {self.special_tokens}\n"
            f"num_merges: {self.num_merges}"
        )

    def add_special_tokens(self, special_tokens: list[str]):
        if self.merges is None:
            raise ValueError("Tokenizer is not trained or loaded")
        for token in special_tokens:
            if token in self.special_tokens:
                continue
            self.special_tokens[token] = self.vocab_size
            self.idx2special[self.vocab_size] = token
            self.vocab_size += 1

    def train(self, text: str, num_merges: int, verbose: bool = False):
        self.merges = []
        self.num_merges_requested = num_merges

        tokens = list(self._convert_text_to_bytes(text))
        range_item = tqdm(range(num_merges)) if verbose else range(num_merges)
        for i in range_item:
            pairs = self._get_pair_counts(tokens)
            if not pairs:
                break
            freq_pair, _ = self._get_freq_pair(pairs)
            new_token_id = self.vocab_size
            self.vocab_size += 1
            tokens = self._merge_pair(tokens, freq_pair, new_token_id)
            self.idx2bytes[new_token_id] = self.idx2bytes[freq_pair[0]] + self.idx2bytes[freq_pair[1]]
            self.merges.append((freq_pair, new_token_id))
        self.num_merges = len(self.merges)

    def encode(
            self,
            text: str,
            return_tokens: bool = False,
            verbose: bool = False
    ) -> list[int]:
        if self.merges is None:
            raise ValueError("Tokenizer is not trained or loaded")
        if self.special_tokens:
            delimiters = sorted(self.special_tokens.keys(), key=len, reverse=True)
            pattern = rf"({'|'.join(map(re.escape, delimiters))})"
            splitted = re.split(pattern, text)
            splitted = [item for item in splitted if item]
        else:
            splitted = [text]

        result = []
        range_obj = tqdm(splitted) if verbose else splitted
        for part in range_obj:
            if part in self.special_tokens:
                idx = self.special_tokens[part]
                result.append(idx)
            else:
                ids = list(self._convert_text_to_bytes(part))
                for merge in self.merges:
                    ids = self._merge_pair(ids, merge[0], merge[1])
                result.extend(ids)

        if not return_tokens:
            return result
        return [repr(self.idx2bytes[idx]) if idx in self.idx2bytes else self.idx2special[idx] for idx in result]

    def decode(self, ids: list[int]) -> str:
        if self.merges is None:
            raise ValueError("Tokenizer is not trained or loaded")
        result = ""
        bytes_buffer = b""
        for idx in ids:
            if idx in self.idx2special:
                result += bytes_buffer.decode("utf-8", errors="replace")
                result += self.idx2special[idx]
                bytes_buffer = b""
            elif idx in self.idx2bytes:
                bytes_buffer += self.idx2bytes[idx]
            else:
                raise ValueError(f"Unknown token id: {idx}")
        if bytes_buffer:
            result += bytes_buffer.decode("utf-8", errors="replace")
        return result

    def save(self, path: str):
        if self.merges is None:
            raise ValueError("Tokenizer is not trained or loaded")
        idx2bytes_decoded = {k: v.hex() for k, v in self.idx2bytes.items()}
        merges_encoded = [[pair[0][0], pair[0][1], pair[1]] for pair in self.merges]
        state = {
            "merges": merges_encoded,
            "num_merges_requested": self.num_merges_requested,
            "num_merges": self.num_merges,
            "idx2bytes": idx2bytes_decoded,
            "vocab_size": self.vocab_size,
            "special_tokens": self.special_tokens,
            "idx2special": self.idx2special
        }
        with open(path, "w") as output_file:
            json.dump(state, output_file, indent=4)

    def load(self, path: str):
        with open(path) as input_file:
            state = json.load(input_file)
        fields = [
            "merges",
            "num_merges_requested",
            "num_merges",
            "idx2bytes",
            "vocab_size",
            "special_tokens",
            "idx2special",
        ]
        for field in fields:
            if field not in state:
                raise ValueError(f"Invalid state file! No '{field}' field")
        self.merges = []
        for merge in state["merges"]:
            p1, p2, v = merge
            self.merges.append(((p1, p2), v))
        self.num_merges_requested = state["num_merges_requested"]
        self.num_merges = state["num_merges"]
        self.idx2bytes = {int(k): bytes.fromhex(v) for k, v in state["idx2bytes"].items()}
        self.vocab_size = state["vocab_size"]
        self.special_tokens = state["special_tokens"]
        self.idx2special = {int(k): v for k, v in state["idx2special"].items()}

    @staticmethod
    def _convert_text_to_bytes(text: str) -> bytes:
        return text.encode("utf-8")

    @staticmethod
    def _merge_pair(tokens: list[int], pair: tuple[int, int], new_token: int) -> list[int]:
        if not tokens:
            return []
        result = []
        i = 0
        while i < len(tokens):
            if i == len(tokens) - 1:
                result.append(tokens[i])
                break
            first, second = tokens[i], tokens[i + 1]
            if (first, second) == pair:
                result.append(new_token)
                i += 2
            else:
                result.append(tokens[i])
                i += 1
        return result

    @staticmethod
    def _get_pair_counts(tokens: list[int]) -> dict[tuple[int, int], int]:
        if not tokens:
            return {}
        result = defaultdict(int)
        for i in range(len(tokens) - 1):
            first, second = tokens[i], tokens[i + 1]
            result[(first, second)] += 1
        return dict(result)

    @staticmethod
    def _get_freq_pair(pairs: dict[tuple[int, int], int]) -> tuple[tuple[int, int], int]:
        if not pairs:
            raise ValueError("Pairs dict is empty!")
        pair, max_count = max(pairs.items(), key=lambda x: x[1])
        return pair, max_count





if __name__ == "__main__":
    text = "hello hello"
    tokenizer = ByteLevelBPETokenizer()
    tokenizer.train(text, num_merges=5)
    ids = tokenizer.encode(text)
    decoded = tokenizer.decode(ids)

    print(ids)
    print(decoded)
    print(decoded == text)
    print(len(text.encode("utf-8")), len(ids))
    
    text = "hello 😊 Привет"
    tokenizer = ByteLevelBPETokenizer()
    tokenizer.train(text, num_merges=5)
    ids = tokenizer.encode(text)
    decoded = tokenizer.decode(ids)

    print(decoded)
    print(decoded == text)

    train_text = "hello world"
    test_text = "hello 😊 world Привет"

    tokenizer = ByteLevelBPETokenizer()
    tokenizer.train(train_text, num_merges=5)
    ids = tokenizer.encode(test_text)
    decoded = tokenizer.decode(ids)

    print(decoded)
    print(decoded == test_text)

    text = "hello world"
    tokenizer = ByteLevelBPETokenizer()
    tokenizer.train(text, num_merges=5)
    filename = "tokenizer.json"
    tokenizer.save(filename)

    tokenizer2 = ByteLevelBPETokenizer()
    tokenizer2.load(filename)

    print(tokenizer.encode(test_text) == tokenizer2.encode(test_text))
    print(tokenizer.encode(test_text))
    print(tokenizer2.encode(test_text))
    ids2 = tokenizer2.encode(test_text)
    print(tokenizer2.decode(ids2))
    print(tokenizer2.decode(ids2) == test_text)

    init_vocab_size = tokenizer.vocab_size
    tokenizer.add_special_tokens(["<eos>"])
    assert tokenizer.vocab_size > init_vocab_size

    text = "Hello!<eos>Goodbye!<eos>"
    tokenizer = ByteLevelBPETokenizer()
    tokenizer.train(text, num_merges=2, verbose=True)
    tokenizer.add_special_tokens(["<eos>"])
    print(tokenizer.special_tokens)
    print(tokenizer.encode(text))
    assert tokenizer.decode(tokenizer.encode(text)) == text
    tokenizer.save("tokenizer.json")

    tokenizer2 = ByteLevelBPETokenizer()
    tokenizer2.load("tokenizer.json")
    test_text = "Hello! My name is Karim <eos>"
    print(tokenizer2.special_tokens)
    print(tokenizer2.idx2special)
    assert tokenizer2.encode(test_text) == tokenizer.encode(test_text)
    assert tokenizer2.decode(tokenizer2.encode(test_text)) == test_text