import time

# 1. Define a mock "LLM" vocabulary and transition rules
# In reality, this is handled by a neural network's probability distribution over a vocabulary.
mock_llm_predictions = {
    "Once": "upon",
    "Once upon": "a",
    "Once upon a": "time,",
    "Once upon a time,": "there",
    "Once upon a time, there": "was",
    "Once upon a time, there was": "a",
    "Once upon a time, there was a": "creative",
    "Once upon a time, there was a creative": "AI."
}

def mock_predict_next_word(sequence: str) -> str:
    """
    Simulates a model's prediction based on the entire sequence context.
    """
    # Clean the sequence to match our transition dictionary
    key = sequence.strip()
    # Return the predicted next word, or '<EOS>' (End Of Sequence) if finished
    return mock_llm_predictions.get(key, "<EOS>")

# 2. Autoregressive Decoding Loop
def autoregressive_decode(prompt: str, max_tokens: int = 10):
    print(f"Initial Prompt: '{prompt}'\n")

    current_sequence = prompt

    for step in range(1, max_tokens + 1):
        # Step A: Feed the current sequence into the "model" to predict the NEXT token
        next_word = mock_predict_next_word(current_sequence)

        if next_word == "<EOS>":
            print(f"\n[Step {step}]: Model predicted <EOS> (End of Sequence). Stopping.")
            break

        # Step B: Append (concatenate) the predicted token to the existing sequence (Auto-regression)
        current_sequence = f"{current_sequence} {next_word}"

        # Step C: Output the progress
        print(f"[Step {step}]: Generated: '{next_word}'")
        print(f"        -> New Context: '{current_sequence}'")
        time.sleep(0.5)  # Pause briefly to visualize the step-by-step generation

    print(f"\nFinal Generated Output:\n{current_sequence}")

# Run the simulation
autoregressive_decode("Once")