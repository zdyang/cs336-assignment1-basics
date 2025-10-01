import pickle
import time

from loguru import logger

from cs336_basics import BpeTrainer

TINY_STORY_TRAIN_FILE = "./data/TinyStoriesV2-GPT4-train.txt"
TINY_STORY_VALID_FILE = "./data/TinyStoriesV2-GPT4-valid.txt"
TINY_STORY_BPE_MODEL = "./data/tinystory-bpe-model.pkl"
OWT_TRAIN_FILE = "./data/owt_train.txt"
OWT_TRAIN_FILE = "./data/owt_valid.txt"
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


if __name__ == "__main__":
    # train_tiny_story_bpe()
    # train_owt_bpe()
    inspect_topk_merges()
