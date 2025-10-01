from __future__ import annotations

import heapq
import multiprocessing
import os
from collections import Counter
from itertools import chain
from typing import BinaryIO

import regex as re

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


class _PriorityQueueItem:
    """item stored in priority queue"""

    def __init__(self, pair: tuple[bytes, bytes], count: int):
        self.pair = pair
        self.count = count

    def __lt__(self, other: _PriorityQueueItem):
        """reverse the order, because python heapq is a min queue"""
        if self.count > other.count:
            return True
        if self.count == other.count:
            return self.pair > other.pair
        return False

    def __eq__(self, other: object):
        if not isinstance(other, _PriorityQueueItem):
            return False
        return (self.count == other.count) and (self.pair == other.pair)


class _PriorityQueue:
    def __init__(self):
        self.heap = []

    def push(self, pair: tuple[bytes, bytes], count: int):
        # heapq is a min-heap, so lower values = higher priority
        heapq.heappush(self.heap, _PriorityQueueItem(pair=pair, count=count))

    def pop(self) -> tuple[tuple[bytes, bytes], int]:
        if self.is_empty():
            raise IndexError("pop from empty priority queue")
        item = heapq.heappop(self.heap)
        return item.pair, item.count

    def is_empty(self):
        return len(self.heap) == 0


class _LinkNode:
    """a node in link list"""

    value: bytes | None
    next: _LinkNode | None
    prev: _LinkNode | None

    def __init__(self, value: bytes | None = None, next: _LinkNode | None = None, prev: _LinkNode | None = None):
        """_summary_

        Args:
            value (bytes | None, optional): the bytes for this node
            next (_LinkNode | None, optional): next node. Defaults to None.
            prev (_LinkNode | None, optional): previous node. Defaults to None.
        """
        self.value = value
        self.next = next
        self.prev = prev

    @staticmethod
    def create_from_list(word_bytes: list[bytes]) -> _LinkNode:
        dummy_head = _LinkNode()
        current_node = dummy_head
        for letter in word_bytes:
            next_node = _LinkNode(letter, None, current_node)
            current_node.next = next_node
            current_node = next_node

        return dummy_head


def find_chunk_boundaries(
    file: BinaryIO,
    max_chunk_size: int,
    worker_num: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_num = file_size // max_chunk_size
    desired_chunk_size = max_chunk_size

    if chunk_num < worker_num:
        chunk_num = worker_num
        desired_chunk_size = file_size // chunk_num

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * desired_chunk_size for i in range(chunk_num + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))


def worker_func(start: int, end: int, special_tokens: list[str], input_path: str | os.PathLike):
    with open(input_path, "rb") as fp:
        fp.seek(start)
        chunk = fp.read(end - start).decode("utf-8", errors="ignore")
        sentences = re.split("|".join([re.escape(token) for token in special_tokens]), chunk)
        pretokenized: list[str] = list(chain.from_iterable([re.findall(PAT, s) for s in sentences]))
        word_freq: dict[str, int] = {}
        for word in pretokenized:
            word_freq[word] = word_freq.get(word, 0) + 1
        return word_freq


class BpeTrainer:
    vocab: dict[int, bytes]
    merges: list[tuple[bytes, bytes]]
    vocab_size: int
    special_tokens: list[str]

    def __init__(self, vocab_size: int) -> None:
        self.vocab_size = vocab_size

    def train_tokenizer_from_text_file(
        self,
        input_path: str | os.PathLike,
        special_tokens: list[str],
        num_worker: int = 16,
        max_chunk_size_bytes=100_000_000,
    ) -> None:
        # vocab init
        self.vocab = dict()
        vocab_size_so_far = 0
        self.merges = list()

        # special tokens
        for token in special_tokens:
            self.vocab[vocab_size_so_far] = token.encode()
            vocab_size_so_far += 1

        # fill with bytes from 0 to 255
        for i in range(256):
            self.vocab[vocab_size_so_far] = bytes([i])
            vocab_size_so_far += 1

        # pretokenize
        pool = multiprocessing.Pool(processes=num_worker)
        with open(input_path, "rb") as fp:
            boundaries = find_chunk_boundaries(fp, max_chunk_size_bytes, num_worker, special_tokens[0].encode())
            chunk_args = [
                (start, end, special_tokens, input_path) for start, end in zip(boundaries[:-1], boundaries[1:])
            ]
            results = pool.starmap(worker_func, chunk_args)

        final_counter = Counter()
        for word_freq in results:
            final_counter.update(word_freq)

        word_freq: dict[str, int] = dict(final_counter)
        byte_pair_counter = _BytePairCounter(word_freq)
        while vocab_size_so_far < self.vocab_size:
            pair = byte_pair_counter.get_most_freq_pair()
            self.vocab[vocab_size_so_far] = pair[0] + pair[1]
            self.merges.append(pair)
            byte_pair_counter.update_byte_pair_counter_by_merge(pair)
            vocab_size_so_far += 1

    def get_vocab_and_merges(self) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
        return self.vocab, self.merges


class _BytePairCounter:
    word_freq: dict[tuple[str], tuple[_LinkNode, int]]
    byte_pair_count: dict[tuple[bytes, bytes], int]
    byte_pair_count_pq: _PriorityQueue
    byte_pair_to_word: dict[tuple[bytes, bytes], set[tuple[str]]]

    def __init__(self, word_freq: dict[str, int]):
        # build word freq to count map, keys looks like (b'h', b'e', b'l', b'l', b'o')
        self.word_freq = dict()
        for word in word_freq:
            count = word_freq[word]
            word_bytes = word.encode()
            linklist = _LinkNode.create_from_list([bytes([b]) for b in word_bytes])
            self.word_freq[(word,)] = (linklist, count)

        # build byte pair counter map
        self.byte_pair_count = dict()
        self.byte_pair_to_word = dict()
        for key in self.word_freq:
            node, count = self.word_freq[key]
            if node is not None:
                while node.next:
                    if node.value is not None and node.next.value is not None:
                        pair: tuple[bytes, bytes] = (node.value, node.next.value)
                        self.byte_pair_count[pair] = self.byte_pair_count.get(pair, 0) + count
                        if pair in self.byte_pair_to_word:
                            self.byte_pair_to_word[pair].add(key)
                        else:
                            self.byte_pair_to_word[pair] = set([key])
                    node = node.next

        self.byte_pair_count_pq = _PriorityQueue()
        for pair in self.byte_pair_count:
            count = self.byte_pair_count[pair]
            self.byte_pair_count_pq.push(pair, count)

    def get_most_freq_pair(self) -> tuple[bytes, bytes]:
        while True:
            pair, count = self.byte_pair_count_pq.pop()
            # check if this pair is a stale pair
            if self.byte_pair_count[pair] == count:
                # not a stale pair
                return pair

    def update_byte_pair_counter_by_merge(self, merge: tuple[bytes, bytes]) -> None:
        # update word_freq and byte_pair_count
        word_list = self.byte_pair_to_word[merge]
        updated_pairs: dict[tuple[bytes, bytes], int] = dict()
        for key in word_list:
            node, count = self.word_freq[key]
            if node is None:
                continue

            # loop in key
            while node is not None and node.next is not None:
                first = node.value
                second = node.next.value
                if (first == merge[0]) and (second == merge[1]):
                    if first is None or second is None:
                        continue
                    # find a match
                    token: bytes = first + second

                    # update counter
                    prev_node = node.prev
                    next_node = node.next.next

                    if prev_node is not None and prev_node.value is not None:
                        # we should update the left pair count
                        old_left_pair = (prev_node.value, first)
                        assert self.byte_pair_count[old_left_pair] >= count
                        self.byte_pair_count[old_left_pair] -= count

                        new_left_pair = (prev_node.value, token)
                        self.byte_pair_count[new_left_pair] = self.byte_pair_count.get(new_left_pair, 0) + count
                        if new_left_pair in self.byte_pair_to_word:
                            self.byte_pair_to_word[new_left_pair].add(key)
                        else:
                            self.byte_pair_to_word[new_left_pair] = set([key])
                        updated_pairs[new_left_pair] = 1
                        updated_pairs[old_left_pair] = 1

                    if next_node is not None and next_node.value is not None:
                        # we should update the right pair count
                        old_right_pair = (second, next_node.value)
                        assert self.byte_pair_count[old_right_pair] >= count
                        self.byte_pair_count[old_right_pair] -= count

                        new_right_pair = (token, next_node.value)
                        self.byte_pair_count[new_right_pair] = self.byte_pair_count.get(new_right_pair, 0) + count
                        if new_right_pair in self.byte_pair_to_word:
                            self.byte_pair_to_word[new_right_pair].add(key)
                        else:
                            self.byte_pair_to_word[new_right_pair] = set([key])
                        updated_pairs[new_right_pair] = 1
                        updated_pairs[old_right_pair] = 1

                    # update linkage
                    new_node = _LinkNode(token, next_node, prev_node)
                    if prev_node is not None:
                        prev_node.next = new_node
                    if next_node is not None:
                        next_node.prev = new_node

                    node = next_node
                else:
                    # not a match
                    node = node.next

        self.byte_pair_count[merge] = 0
        for pair in updated_pairs:
            count = self.byte_pair_count[pair]
            self.byte_pair_count_pq.push(pair, count)
