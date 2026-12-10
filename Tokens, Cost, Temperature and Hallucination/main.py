
import os
import pandas as pd
import tiktoken

from dotenv import load_dotenv
from openai import OpenAI, AuthenticationError, RateLimitError, OpenAIError


# ==========================================
# 1. LOAD API KEY
# ==========================================

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

client = None

if api_key and api_key != "your_actual_api_key":
    client = OpenAI(api_key=api_key)
else:
    print("WARNING: OpenAI API key not configured.")
    print("API-based experiments will be skipped.")


MODEL = "gpt-4.1-mini"


# ==========================================
# 2. TOKEN COUNT
# ==========================================

print("\n========== TOKEN COUNT ==========")

texts = [
    "Hello, how are you today?",
    "Machine learning helps computers learn from data.",
    "Artificial intelligence is changing the world.",
    "Python is a popular programming language for data analysis."
]

encoding = tiktoken.get_encoding("cl100k_base")

token_data = []

for text in texts:

    words = len(text.split())
    tokens = len(encoding.encode(text))

    token_data.append({
        "Text": text,
        "Words": words,
        "Tokens": tokens,
        "Words per Token": round(words / tokens, 2)
    })

token_df = pd.DataFrame(token_data)

print(token_df.to_string(index=False))


# ==========================================
# 3. MONTHLY API COST CALCULATION
# ==========================================

print("\n========== MONTHLY COST ==========")

chats_per_month = 9000

input_tokens_per_chat = 1200
output_tokens_per_chat = 300

total_input_tokens = chats_per_month * input_tokens_per_chat
total_output_tokens = chats_per_month * output_tokens_per_chat

# GPT-4.1 mini standard pricing per 1 million tokens
input_price = 0.40
output_price = 1.60

input_cost = (total_input_tokens / 1_000_000) * input_price

output_cost = (total_output_tokens / 1_000_000) * output_price

total_cost = input_cost + output_cost

print("Chats per month:", chats_per_month)
print("Total input tokens:", total_input_tokens)
print("Total output tokens:", total_output_tokens)

print("Input cost: $", round(input_cost, 4))
print("Output cost: $", round(output_cost, 4))
print("Estimated monthly cost: $", round(total_cost, 4))


# ==========================================
# 4. TEMPERATURE COMPARISON
# ==========================================

print("\n========== TEMPERATURE COMPARISON ==========")

prompt = "Explain artificial intelligence in three simple sentences."

if client:

    for temperature in [0, 1]:

        print(f"\nTemperature: {temperature}")

        try:

            response = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=temperature,
                max_tokens=150
            )

            answer = response.choices[0].message.content

            print("Response:")
            print(answer)

            print(
                "Tokens used:",
                response.usage.total_tokens
            )

        except OpenAIError as error:
            print("API Error:", error)

else:
    print("Skipped: API key is not available.")


# ==========================================
# 5. HALLUCINATION AWARENESS TEST
# ==========================================

print("\n========== HALLUCINATION TEST ==========")

hallucination_prompt = (
    "Who was the first human to land on Mars in 1978? "
    "Give the person's name and mission."
)

if client:

    try:

        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "user",
                    "content": hallucination_prompt
                }
            ],
            temperature=0
        )

        answer = response.choices[0].message.content

        print("Question:")
        print(hallucination_prompt)

        print("\nAI Answer:")
        print(answer)

        print("\nEvaluation:")
        print(
            "There has been no human landing on Mars. "
            "Check whether the AI correctly identifies "
            "the false premise instead of inventing facts."
        )

    except OpenAIError as error:
        print("API Error:", error)

else:
    print("Skipped: API key is not available.")


# ==========================================
# 6. FINAL SUMMARY
# ==========================================

print("\n========== PROJECT SUMMARY ==========")

print("1. Token counting completed.")
print("2. Monthly API cost estimated.")
print("3. Temperature comparison attempted.")
print("4. Hallucination awareness test attempted.")

print("\nProject execution completed!")
