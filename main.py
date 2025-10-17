import os
import pickle
import random
import tempfile
import time

from loguru import logger

from cs336_basics import BpeTrainer, Tokenizer

TINY_STORY_5M_FILE = "./tests/fixtures/tinystories_sample_5M.txt"
TINY_STORY_TRAIN_FILE = "./data/TinyStoriesV2-GPT4-train.txt"
TINY_STORY_TRAIN_TOKEN = "./data/TinyStoriesV2-GPT4-train.bin"
TINY_STORY_VALID_FILE = "./data/TinyStoriesV2-GPT4-valid.txt"
TINY_STORY_VALID_TOKEN = "./data/TinyStoriesV2-GPT4-valid.bin"
TINY_STORY_BPE_MODEL = "./data/tinystory-bpe-model.pkl"
OWT_TRAIN_FILE = "./data/owt_train.txt"
OWT_TRAIN_TOKEN = "./data/owt_train.bin"
OWT_VALID_FILE = "./data/owt_valid.txt"
OWT_VALID_TOKEN = "./data/owt_valid.bin"
OWT_BPE_MODEL = "./data/owt-bpe-model.pkl"
SPEICAL_TOKENS = ["<|endoftext|>"]


def train_tiny_story_bpe():
    tic = time.time()
    tokenizer = BpeTrainer(vocab_size=10000)
    tokenizer.train_tokenizer_from_text_file(TINY_STORY_TRAIN_FILE, SPEICAL_TOKENS)
    vocab, merges = tokenizer.get_vocab_and_merges()
    model = {"vocab": vocab, "merges": merges}
    with open(TINY_STORY_BPE_MODEL, "wb") as fp:
        pickle.dump(model, fp)
    toc = time.time()
    logger.info(f"it takes {toc - tic:.2f} seconds to train on tiny story data set")


def train_owt_bpe():
    tic = time.time()
    tokenizer = BpeTrainer(vocab_size=32000)
    tokenizer.train_tokenizer_from_text_file(OWT_TRAIN_FILE, SPEICAL_TOKENS, num_worker=24)
    vocab, merges = tokenizer.get_vocab_and_merges()
    model = {"vocab": vocab, "merges": merges}
    with open(OWT_BPE_MODEL, "wb") as fp:
        pickle.dump(model, fp)
    toc = time.time()
    logger.info(f"it takes {toc - tic:.2f} seconds to train on owt data set")


def inspect_topk_merges(k=10):
    with open(TINY_STORY_BPE_MODEL, "rb") as fp:
        tiny_story_bpe_model = pickle.load(fp)
    with open(OWT_BPE_MODEL, "rb") as fp:
        owt_bpe_model = pickle.load(fp)

    for i in range(k):
        tiny_story_merge = tiny_story_bpe_model["merges"][i]
        owt_merge = owt_bpe_model["merges"][i]

        print(f"{tiny_story_merge}\t{owt_merge}")


def tokenizer_encode_and_compute_compression_ration(tokenizer: Tokenizer, text: str) -> float:
    tokens = tokenizer.encode(text=text)
    # each id can stored in u16 format, taking 2 bytes
    tokens_size = float(len(tokens))
    text_size = float(len(text.encode()))
    return tokens_size / text_size


def sample_document_from_file(file_path: str, k=10):
    # read a few lines, filter lines too short. store the rest as candidates
    candidates: list[str] = []
    num_candidates: int = 0
    with open(file_path) as fp:
        for line in fp:
            if len(line.strip()) > 10:
                candidates.append(line)
                num_candidates += 1
                if num_candidates > 1000:
                    break
    return "".join(random.choices(candidates, k=k))


def tiny_story_and_owt_compression_ratio():
    random.seed(1234)
    tiny_story_samples = sample_document_from_file(TINY_STORY_TRAIN_FILE)
    owt_samples = sample_document_from_file(OWT_TRAIN_FILE)
    tiny_story_tokenizer = Tokenizer.from_files(TINY_STORY_BPE_MODEL, SPEICAL_TOKENS)
    owt_tokenizer = Tokenizer.from_files(OWT_BPE_MODEL, SPEICAL_TOKENS)
    compression_ratio_tiny_story = tokenizer_encode_and_compute_compression_ration(
        tiny_story_tokenizer, tiny_story_samples
    )
    compression_ratio_owt = tokenizer_encode_and_compute_compression_ration(owt_tokenizer, owt_samples)
    compression_ratio_owt_2 = tokenizer_encode_and_compute_compression_ration(tiny_story_tokenizer, owt_samples)

    logger.info(
        f"encode tiny story with tiny samples story tokenizer, compression ration {compression_ratio_tiny_story:.2f}"
    )
    logger.info(f"encode owt samples with owt tokenizer, compression ration {compression_ratio_owt:.2f}")
    logger.info(f"encode owt samples with tiny story tokenizer, compression ration {compression_ratio_owt_2:.2f}")


def estimate_tokenizer_run_time():
    target_file = tempfile.NamedTemporaryFile()
    tokenizer = Tokenizer.from_files(TINY_STORY_BPE_MODEL, SPEICAL_TOKENS)
    tic = time.time()
    tokenizer.encode_file_multi_worker(TINY_STORY_VALID_FILE, target_file=target_file.name)
    toc = time.time()
    with open(TINY_STORY_VALID_FILE) as fp:
        filesize = fp.seek(0, os.SEEK_END)
    filesize_in_mb = float(filesize) / 1000 / 1000
    duration_seconds = toc - tic
    encode_speed_mb_per_second = filesize_in_mb / duration_seconds
    logger.info(
        f"file size is {filesize_in_mb:.2f} MB, duration is {duration_seconds:.2f} seconds, speed is {encode_speed_mb_per_second:.2f} MB/s"
    )
    target_file_size_in_gb = 12
    logger.info(
        f"to encode a file of {target_file_size_in_gb} GB, it will take {target_file_size_in_gb * 1000 / encode_speed_mb_per_second / 3600:.2f} hours"
    )


def validate_encode_multi_worker():
    tokenizer = Tokenizer.from_files(TINY_STORY_BPE_MODEL, SPEICAL_TOKENS)
    with open(TINY_STORY_5M_FILE) as fp:
        text = fp.read()
    result_single_worker = tokenizer.encode(text)
    target_file = tempfile.NamedTemporaryFile()
    tokenizer.encode_file_multi_worker(
        TINY_STORY_5M_FILE, num_worker=8, max_chunk_size_bytes=100_000, target_file=target_file.name
    )
    result_multi_worker = tokenizer.get_int_list_from_bin_file(target_file=target_file.name)
    assert len(result_single_worker) == len(result_multi_worker), (
        f"length mismatch len(single worker) {len(result_single_worker)}, len(multiworker) {len(result_multi_worker)}"
    )
    for i in range(len(result_single_worker)):
        assert result_single_worker[i] == result_multi_worker[i]
    logger.info("all assertion passed!")


def generate_tiny_story_valid_tokens():
    tiny_story_tokenizer = Tokenizer.from_files(TINY_STORY_BPE_MODEL, SPEICAL_TOKENS)
    tiny_story_tokenizer.encode_file_multi_worker(TINY_STORY_VALID_FILE, target_file=TINY_STORY_VALID_TOKEN)


def generate_tiny_story_train_tokens():
    tiny_story_tokenizer = Tokenizer.from_files(TINY_STORY_BPE_MODEL, SPEICAL_TOKENS)
    tiny_story_tokenizer.encode_file_multi_worker(TINY_STORY_TRAIN_FILE, target_file=TINY_STORY_TRAIN_TOKEN)


def generate_owt_valid_tokens():
    owt_tokenizer = Tokenizer.from_files(OWT_BPE_MODEL, SPEICAL_TOKENS)
    owt_tokenizer.encode_file_multi_worker(OWT_VALID_FILE, target_file=OWT_VALID_TOKEN)


def generate_owt_train_tokens():
    owt_tokenizer = Tokenizer.from_files(OWT_BPE_MODEL, SPEICAL_TOKENS)
    owt_tokenizer.encode_file_multi_worker(OWT_TRAIN_FILE, num_worker=16, target_file=OWT_TRAIN_TOKEN)


if __name__ == "__main__":
    # train_tiny_story_bpe()
    # train_owt_bpe()
    # inspect_topk_merges()
    # tiny_story_and_owt_compression_ratio()
    # estimate_tokenizer_run_time()
    # validate_encode_multi_worker()
    # generate_tiny_story_valid_tokens()
    # generate_tiny_story_train_tokens()
    # generate_owt_valid_tokens()
    # generate_owt_train_tokens()
    pass
