from __future__ import annotations

import os
from typing import BinaryIO

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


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
