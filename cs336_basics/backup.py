"""def encode(self, text: str) -> list[int]:

if len(self.special_tokens) == 0:
    return self._encode_sentence(text)

text_length = len(text)
desired_chunk_size = text_length // num_worker

chunk_boundaries = [i * desired_chunk_size for i in range(num_worker + 1)]
chunk_boundaries[-1] = text_length
mini_chunk_size = 4096  # Read ahead by 4k bytes at a time
for bi in range(1, len(chunk_boundaries) - 1):
    initial_end_position = chunk_boundaries[bi]
    while True:
        end_position = initial_end_position + mini_chunk_size
        if end_position >= text_length:
            chunk_boundaries[bi] = text_length
            break

        pos = text.find(self.special_tokens[0], initial_end_position, end_position)
        if pos != -1:
            chunk_boundaries[bi] = initial_end_position + pos
            break
        initial_end_position += mini_chunk_size

chunk_boundaries = sorted(set(chunk_boundaries))

chunk_args = [(text, start, end) for start, end in zip(chunk_boundaries[:-1], chunk_boundaries[1:])]

pool = multiprocessing.Pool(processes=num_worker)
return list(chain.from_iterable(pool.starmap(self.real_encode, chunk_args)))
"""
