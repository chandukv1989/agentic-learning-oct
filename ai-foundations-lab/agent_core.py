# agent_core.py
from dataclasses import dataclass, asdict
import json
import time

# 1. DATACLASSES: The modern alternative to standard classes for state management
@dataclass
class AgentProfile:
    agent_name: str
    model_engine: str
    temperature: float
    # We can assign default values easily
    max_retries: int = 3
    is_active: bool = True

print("--- INITIALIZING AGENT ---")
# Instantiate our agent profile
primary_agent = AgentProfile(
    agent_name="DataBot_v1", 
    model_engine="gpt-4-turbo", 
    temperature=0.2
)

print(f"Agent '{primary_agent.agent_name}' initialized on {primary_agent.model_engine}.")

# 2. CONTEXT MANAGERS & JSON EXPORT
config_filename = "agent_config.json"

print("\n--- SAVING CONFIGURATION ---")
# The 'with' statement acts as a Context Manager, automatically closing the file when done.
with open(config_filename, "w") as file:
    # We convert the Dataclass back to a dictionary (asdict), then to a JSON string (json.dump)
    json.dump(asdict(primary_agent), file, indent=4)
    
print(f"Configuration securely saved to {config_filename}.")


with open(config_filename, "r") as file:
    test = json.load(file)
    
test["agent_name"] = "Chittinaidu"
test["model_engine"] = "deepseek-chat"
test["temperature"] = 0.5

print(test)

sec_agent = AgentProfile(**test)
print(f"Agent '{sec_agent.agent_name}' initialized on {sec_agent.model_engine}.")

print(asdict(sec_agent))

with open("sec_agent_config.json", "w") as file:
    json.dump(asdict(sec_agent), file, indent=4)
    
print("Secondary agent configuration saved.")

# 3. ROBUST ERROR HANDLING (Try / Except / Finally)

def mock_api_call(payload: dict, simulate_timeout=False, simulate_missing_key=False):
    print("\n--- INITIATING API CALL ---")
    
    try:
        # Simulating a scenario where the LLM forgets to return a mandatory key
        if simulate_missing_key:
            malformed_response = {"text": "Bad Error Response!"}
            # This will trigger a KeyError because "usage_metrics" doesn't exist
            try:
                tokens = malformed_response["usage_metrics"] 
            except KeyError as e:
                print(f"the response u got is {malformed_response['text']}")
                # In a real app, we might trigger an automatic retry here
                raise e
            
        # Simulating a network timeout
        if simulate_timeout:
            time.sleep(1)
            raise TimeoutError("The LLM API endpoint took too long to respond.")
            
        print("API Call Successful!")
        return True

    # Catching SPECIFIC errors ensures we don't accidentally hide unrelated bugs
    except KeyError as e:
        print(f"[CRITICAL ERROR] LLM output parsing failed. Missing expected key: {e}")
        # In a real app, we might trigger an automatic retry here
        
    except TimeoutError as e:
        print(f"[NETWORK ERROR] {e} Switching to backup endpoint...")
        
    # The 'finally' block executes 100% of the time, regardless of success or failure.
    # Perfect for closing database connections or logging final timestamps.
    finally:
        print("API transaction finalized (Connection Closed).")

# 4. EXECUTION TESTS
# Let's test our resilient architecture
if __name__ == "__main__":
    # Test 1: Simulate a bad JSON output from the LLM
    mock_api_call(payload={"data": "test"}, simulate_missing_key=True)
    
    # Test 2: Simulate a server timeout
    mock_api_call(payload={"data": "test"}, simulate_timeout=True)

    # Test 3: Simulate a successful API call
    mock_api_call(payload={"data": "test"})
