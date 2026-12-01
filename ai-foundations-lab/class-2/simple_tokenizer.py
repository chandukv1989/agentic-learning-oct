# Progressive Demonstration of Tokenizers: From Simple to Complex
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