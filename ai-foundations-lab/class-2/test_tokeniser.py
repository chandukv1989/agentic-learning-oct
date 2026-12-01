import re

text = "tokenization is awesome! Let's build a GPT-4 model..."
print(f"Original text: \"{text}\"\n")

# =====================================================================
# LEVEL 1: Naive Split (The simplest possible tokenization)
# =====================================================================
print("--- LEVEL 1: Simple Whitespace Splitting ---")
simple_words = text.split()
print(f"Tokens: {simple_words}\n")


# =====================================================================
# LEVEL 2: Mapping Words to Unique Numeric IDs (Encoding & Decoding)
# =====================================================================
print("--- LEVEL 2: Word-Level Vocabulary (Encoding/Decoding) ---")
# Create a basic vocabulary mapping unique words to unique integers
vocab = {word: idx for idx, word in enumerate(set(simple_words))}
vocab["<UNK>"] = len(vocab) # Out-of-Vocabulary token fallback
reverse_vocab = {idx: word for word, idx in vocab.items()}

# Encode text to numbers
encoded_ids = [vocab.get(w, vocab["<UNK>"]) for w in simple_words]
print(f"Vocabulary: {vocab}")
print(f"Encoded IDs: {encoded_ids}")

# Decode numbers back to text
decoded_text = " ".join([reverse_vocab[idx] for idx in encoded_ids])
print(f"Decoded Text: \"{decoded_text}\"\n")


# =====================================================================
# LEVEL 3: Regex-Based Tokenizers (Handling punctuation better)
# =====================================================================
print("--- LEVEL 3: Regex Tokenization Approaches ---")

# Split using regex to handle multiple spaces/newlines cleanly
regex_whitespace = re.split(r'\s+', text)
print(f"A. Regex Split on Space (\\s+):\n   {regex_whitespace}\n")

# Capture alphanumeric characters only (ignores punctuation)
regex_words_only = re.findall(r'\w+', text)
print(f"B. Regex Alphanumeric Only (\\w+):\n   {regex_words_only}\n")

# Capture word characters OR individual punctuation symbols (Standard Basic NLP Tokenizer)
regex_with_punctuation = re.findall(r'\w+|[^\w\s]', text)
print(f"C. Regex Words & Punctuation (\\w+|[^\\w\\s]):\n   {regex_with_punctuation}\n")


# =====================================================================
# LEVEL 4: Subword Tokenizer Simulation (How modern LLMs do it)
# =====================================================================
print("--- LEVEL 4: Subword/BPE-like Tokenization ---")
# Modern LLMs use subwords (like 'token' + 'ization') to handle prefixes,
# suffixes, and out-of-vocabulary words without enormous dictionary sizes.

mock_subword_vocab = {
    "token": 0,
    "ization": 1,
    " ": 2,
    "is": 3,
    "awe": 4,
    "some": 5,
    "!": 6,
    "Let": 7,
    "'s": 8,
    " build": 9
}
mock_subword_decoder = {v: k for k, v in mock_subword_vocab.items()}

# Manual decomposition representation of our input
subword_tokens = ["token", "ization", " ", "is", " ", "awe", "some", "!", " ", "Let", "'s", " build"]
print(f"Subword Tokens: {subword_tokens}")

# Encode
subword_encoded_ids = [mock_subword_vocab[t] for t in subword_tokens if t in mock_subword_vocab]
print(f"Encoded Subword IDs: {subword_encoded_ids}")

# Decode
subword_decoded_text = "".join([mock_subword_decoder[idx] for idx in subword_encoded_ids])
print(f"Decoded Subword Text: \"{subword_decoded_text}\"")