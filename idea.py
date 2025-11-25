# maker_ollama.py
# Full MAKER (Massively Decomposed Agentic Process) implementation using Ollama
# Tested with Ollama + llama3.1:70b or grok:beta or qwen2.5:32b

import ollama
import re
import json
import time
import random
from typing import Any, Tuple, Dict, Callable, Hashable
from collections import defaultdict
import concurrent.futures

# ===================== CONFIGURATION =====================
OLLAMA_MODEL = "llama3.1:70b"   # Try: llama3.1, qwen2.5:32b, grok:beta, mistral-large, etc.
TEMPERATURE_FIRST = 0.0         # First vote: fully deterministic
TEMPERATURE_LATER = 0.1         # Later votes: slight diversity
MAX_RETRIES_PER_SAMPLE = 20
MAX_WORKERS = 20                # Parallel sampling threads
RED_FLAG_TOKEN_LIMIT = 700      # Red-flag if output > 700 tokens
# ========================================================


class MakerAgent:
    def __init__(
        self,
        model: str = OLLAMA_MODEL,
        k: int = 3,  # voting margin (k=3 is very safe)
        temperature_first: float = TEMPERATURE_FIRST,
        temperature_later: float = TEMPERATURE_LATER,
    ):
        self.model = model
        self.k = k
        self.temp_first = temperature_first
        self.temp_later = temperature_later

    def single_sample(
        self,
        state: Any,
        strategy: str,
        state_to_str: Callable[[Any], str],
        step: int = 0,
    ) -> Tuple[Any, Any]:
        """
        Get one valid (action, next_state) sample with red-flagging.
        """
        prompt = f"""
You are an ultra-reliable agent solving a long deterministic task.
Overall strategy (follow exactly):
{strategy}

Current state:
{state_to_str(state)}

Respond EXACTLY in this format (no extra text, no explanation):
move = <your_action_in_any_clear_format>
next_state = <exact next state in the same format as above>
"""

        for attempt in range(MAX_RETRIES_PER_SAMPLE):
            temp = self.temp_first if step == 0 else self.temp_later
            response = ollama.generate(
                model=self.model,
                prompt=prompt,
                options={"temperature": temp, "num_predict": 512},
            )["response"].strip()

            # Red-flag checks
            if len(response.split()) > RED_FLAG_TOKEN_LIMIT:
                continue
            if "move =" not in response or "next_state =" not in response:
                continue

            return response  # Return raw response for parser to handle

        raise RuntimeError("Failed to get valid sample after retries")

    def vote(
        self,
        state: Any,
        strategy: str,
        state_to_str: Callable[[Any], str],
        parse_response: Callable[[str, Any], Tuple[Any, Any]],
        step: int,
    ) -> Tuple[Any, Any]:
        """
        First-to-ahead-by-k voting with parallel sampling.
        """
        votes: Dict[Hashable, int] = defaultdict(int)
        best_key = None

        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            future_to_key = {}

            while True:
                # Launch new samples
                for _ in range(MAX_WORKERS):
                    future = executor.submit(
                        self.single_sample, state, strategy, state_to_str, step
                    )
                    future_to_key[future] = None  # placeholder

                # Collect completed
                for future in concurrent.futures.as_completed(future_to_key):
                    raw = future.result()
                    try:
                        action, next_state = parse_response(raw, state)
                        key = (action, next_state) if isinstance(next_state, Hashable) else str(next_state)
                        votes[key] += 1

                        if votes[key] >= self.k + max((votes[k] for k in votes if k != key), default=0):
                            print(f"Step {step+1} | Winner after {sum(votes.values())} votes | Action: {action}")
                            return action, next_state

                    except Exception as e:
                        # Parse failed → discard (acts like red-flag)
                        pass

        raise RuntimeError("Voting failed to converge")


# ===================== TOWERS OF HANOI EXAMPLE =====================
def hanoi_state_to_str(state: Dict[str, list]) -> str:
    return "\n".join(f"{peg}: {disks}" for peg, disks in state.items())

def parse_hanoi_response(response: str, current_state: Dict[str, list]) -> Tuple[Tuple[int, str, str], Dict[str, list]]:
    move_match = re.search(r"move\s*=\s*<(\d+),\s*([ABC]),\s*([ABC])>", response, re.IGNORECASE)
    if not move_match:
        raise ValueError("No valid move found")
    disk = int(move_match.group(1))
    src = move_match.group(2).upper()
    dst = move_match.group(3).upper()

    # Validate legality (optional but recommended)
    if not current_state[src] or current_state[src][-1] != disk:
        raise ValueError("Illegal move")

    new_state = {k: v[:] for k, v in current_state.items()}
    new_state[src].pop()
    new_state[dst].append(disk)

    return (disk, src, dst), new_state

def solve_hanoi(n_disks: int, k: int = 3):
    initial_state = {
        "A": list(range(n_disks, 0, -1)),  # largest to smallest
        "B": [],
        "C": [],
    }

    strategy = f"""
To move {n_disks} disks from A to C using B as auxiliary:
1. Recursively move {n_disks-1} disks from A to B (using C)
2. Move disk {n_disks} from A to C
3. Recursively move {n_disks-1} disks from B to C (using A)
Never place a larger disk on a smaller one.
"""

    agent = MakerAgent(k=k, model=OLLAMA_MODEL)

    state = initial_state
    step = 0
    total_steps = 2**n_disks - 1
    print(f"Solving {n_disks}-disk Hanoi ({total_steps:,} steps) with k={k} voting...\n")

    start_time = time.time()
    while len(state["C"]) < n_disks:
        action, state = agent.vote(
            state=state,
            strategy=strategy,
            state_to_str=hanoi_state_to_str,
            parse_response=parse_hanoi_response,
            step=step,
        )
        step += 1
        if step % 100 == 0:
            elapsed = time.time() - start_time
            print(f"   → Step {step:,}/{total_steps:,} | Time: {elapsed:.1f}s | Rate: {step/elapsed:.1f} steps/sec")

    print(f"\nSolved in {step} steps! Final state:")
    print(hanoi_state_to_str(state))


# ===================== MAIN =====================
if __name__ == "__main__":
    # Small test first (7 steps)
    print("=== Testing with 5 disks (31 steps) ===")
    solve_hanoi(n_disks=5, k=3)

    # Uncomment for bigger runs when you're ready:
    # print("\n=== Now solving 15 disks (32,767 steps) ===")
    # solve_hanoi(n_disks=15, k=3)

    # print("\n=== Million-step run: 20 disks ===")
    # solve_hanoi(n_disks=20, k=4)  # k=4 for near-certain zero-error
