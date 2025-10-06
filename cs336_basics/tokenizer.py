from __future__ import annotations

import multiprocessing
import os
import pickle
import struct
from collections.abc import Iterable, Iterator
from itertools import chain

import regex as re

from .common import PAT, _LinkNode, find_chunk_boundaries

A_IMPOSSIBLE_RANK = 1_000_000_000


class Tokenizer:
    """A Bpe Tokenizer"""

    vocab: dict[int, bytes]
    vocab_size: int
    reverse_vocab: dict[bytes, int]
    merges: list[tuple[bytes, bytes]]
    merges_to_rank: dict[tuple[bytes, bytes], int]
    special_tokens: list[str]

    def __init__(
        self, vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]], special_tokens: None | list[str] = None
    ) -> None:
        """Construct a tokenizer from a given vocabulary, list of merges, and (optionally) a list of special tokens"""
        self.vocab = vocab
        self.vocab_size = len(self.vocab)
        self.reverse_vocab = dict()
        for k in self.vocab:
            self.reverse_vocab[self.vocab[k]] = k

        self.merges = merges
        self.merges_to_rank = dict()
        for ix in range(len(merges)):
            self.merges_to_rank[merges[ix]] = ix

        if special_tokens is not None:
            # sort special token by lenght in descending order
            # so that we will match the longest pattern first
            special_tokens.sort(key=lambda s: len(s), reverse=True)
            self.special_tokens = special_tokens
            for token in special_tokens:
                token_bytes = token.encode()
                if token_bytes not in self.reverse_vocab:
                    self.vocab[self.vocab_size] = token_bytes
                    self.reverse_vocab[token_bytes] = self.vocab_size
                    self.vocab_size += 1
        else:
            self.special_tokens = []

    @staticmethod
    def from_files(model_filepath, speical_tokens=None) -> Tokenizer:
        """constructs and return a Tokenizer from a serialized vocabulary and list of merges"""
        with open(model_filepath, "rb") as fp:
            model = pickle.load(fp)
        vocab = model["vocab"]
        merges = model["merges"]
        return Tokenizer(vocab=vocab, merges=merges, special_tokens=speical_tokens)

    def encode(self, text: str) -> list[int]:
        if len(self.special_tokens) == 0:
            return self._encode_sentence(text)

        exp = f"({'|'.join([re.escape(token) for token in self.special_tokens])})"
        sentences = re.split(exp, text)
        return list(chain.from_iterable([self._encode_sentence(s) for s in sentences]))

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        """Given an iterable of strings (e.g., a Python file handle), return a generator that lazily yields token IDs."""
        for text in iterable:
            yield from self.encode(text=text)

    def decode(self, ids: list[int]) -> str:
        """ecode a sequence of token IDs into text."""
        byte_list: list[bytes] = list()
        for id in ids:
            byte_list.append(self.vocab[id])

        text_bytes = b"".join(byte_list)
        return text_bytes.decode(errors="replace")

    def _encode_sentence(self, sentence: str) -> list[int]:
        if sentence in self.special_tokens:
            return [self.reverse_vocab[sentence.encode()]]

        # pretokenize
        words: list[str] = re.findall(PAT, sentence)
        ret: list[int] = list()
        for word in words:
            word_bytes = word.encode()

            head = _LinkNode.create_from_list([bytes([b]) for b in word_bytes])
            while True:
                # find a merge with smallest rank
                best_merge: tuple[bytes, bytes] = (b"", b"")
                best_rank: int = A_IMPOSSIBLE_RANK
                node = head.next
                while node is not None and node.next is not None:
                    first = node.value
                    second = node.next.value
                    if first is not None and second is not None:
                        try_merge: tuple[bytes, bytes] = (first, second)
                        rank = self.merges_to_rank.get(try_merge, A_IMPOSSIBLE_RANK)
                        if rank < best_rank:
                            best_merge = try_merge
                            best_rank = rank
                    node = node.next
                if best_rank < A_IMPOSSIBLE_RANK:
                    # A valid match
                    node = head.next
                    while node is not None and node.next is not None:
                        first = node.value
                        second = node.next.value
                        if first is not None and second is not None:
                            merge = (first, second)
                            if merge == best_merge:
                                new_node = _LinkNode(value=first + second, next=node.next.next, prev=node.prev)
                                if node.next.next is not None:
                                    node.next.next.prev = new_node
                                if node.prev is not None:
                                    node.prev.next = new_node
                                node = node.next.next
                            else:
                                node = node.next
                        else:
                            node = node.next

                else:
                    break

            node = head
            while node is not None:
                val = node.value
                if val is not None:
                    ret.append(self.reverse_vocab[val])
                node = node.next
        return ret

    def _encode_file_chunk(self, start: int, end: int, input_path: str, pid: int, output_dir: str):
        with open(input_path, "rb") as fp:
            fp.seek(start)
            chunk = fp.read(end - start).decode("utf-8", errors="ignore")
            pattern = f"({'|'.join([re.escape(token) for token in self.special_tokens])})"
            sentences = re.split(pattern, chunk)

            tokens = list(chain.from_iterable([self._encode_sentence(s) for s in sentences]))

        save_file = output_dir + f"/part_{pid:03d}.bin"
        with open(save_file, "wb") as fp:
            buffer = struct.pack(f"{len(tokens)}H", *tokens)
            fp.write(buffer)

    def _tokenize_and_dump_to_files(
        self, tmp_dir: str, input_path: str, num_worker: int = 16, max_chunk_size_bytes: int = 100_000_000
    ) -> int:
        """tokenize and chuck of files and return the number of chunks"""
        meta_file = os.path.join(tmp_dir, "chunks.txt")
        if os.path.exists(tmp_dir):
            # use cached results
            with open(meta_file) as fp:
                return int(fp.read())

        os.mkdir(tmp_dir)
        pool = multiprocessing.Pool(
            processes=num_worker,
        )
        with open(input_path, "rb") as fp:
            boundaries = find_chunk_boundaries(fp, max_chunk_size_bytes, num_worker, self.special_tokens[0].encode())
            chunk_args = [
                (start, end, input_path, i, tmp_dir)
                for i, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:]))
            ]
            pool.starmap(self._encode_file_chunk, chunk_args)

        num_chunk = len(boundaries) - 1
        with open(meta_file, "w") as fp:
            fp.write(str(num_chunk))

        return num_chunk

    def _concat_dumped_parts(self, tmp_dir: str, num_chunk: int, target_file: str):
        """concat the dumped chunks of tokens"""
        with open(target_file, "wb") as output_fp:
            for i in range(num_chunk):
                filename = f"{tmp_dir}/part_{i:03d}.bin"
                with open(filename, "rb") as fp:
                    output_fp.write(fp.read())

    def encode_file_multi_worker(
        self,
        input_path: str,
        target_file: str,
        num_worker: int = 24,
        max_chunk_size_bytes: int = 100_000_000,
    ):
        """tokenize the text file in `input_path`, and save in `target_file` with 2-byte integer"""
        assert len(self.special_tokens) > 0 and len(self.special_tokens[0]) > 0

        input_filename = os.path.basename(input_path).split(".")[0]
        tmp_dir = f"/dev/shm/{input_filename}"

        num_chunk = self._tokenize_and_dump_to_files(
            tmp_dir=tmp_dir, input_path=input_path, num_worker=num_worker, max_chunk_size_bytes=max_chunk_size_bytes
        )

        self._concat_dumped_parts(tmp_dir=tmp_dir, num_chunk=num_chunk, target_file=target_file)

    def get_int_list_from_bin_file(self, target_file: str) -> list[int]:
        with open(target_file, "rb") as fp:
            data = fp.read()
        length = len(data) // 2  # each number takes 2 bytes
        return list(struct.unpack(f"{length}H", data))
