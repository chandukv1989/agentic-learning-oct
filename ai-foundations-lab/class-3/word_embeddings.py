import gensim.downloader as api

print("Downloading and loading pre-trained GloVe model (50 dimensions)... This may take a minute...")

# Load a small, fast-loading pre-trained word embedding model
model = api.load("glove-wiki-gigaword-50")

print("Model loaded successfully!\n")

# 1. Looking up a single word's vector representation
word = "coffee"
vector = model[word]

print(f"1. Vector representation for '{word}' (First 10 of {len(vector)} dimensions):")
print(vector[:10])
print("")

# 2. Similarity between related and unrelated words
print("2. Calculating Word Similarities:")

sim_coffee_tea = model.similarity("coffee", "tea")
sim_coffee_stone = model.similarity("coffee", "stone")

print(f" Similarity ('coffee', 'tea'): {sim_coffee_tea:.4f}")
print(f" Similarity ('coffee', 'stone'): {sim_coffee_stone:.4f}\n")

# 3. Vector Math Analogy: King - Man + Woman = ?
print("3. Solving Word Analogy: king - man + woman = ?")

result = model.most_similar(positive=['king', 'woman'], negative=['man'], topn=1)
predicted_word, confidence = result[0]

print(f" Predicted: '{predicted_word}' (Confidence: {confidence:.4f})")
