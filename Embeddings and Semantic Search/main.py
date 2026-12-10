import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

# --------------------------------
# 1. CREATE 12 FAQ QUESTIONS
# --------------------------------

faqs = [
    {
        "question": "How can I apply for annual leave?",
        "category": "HR"
    },
    {
        "question": "What are the work from home rules?",
        "category": "HR"
    },
    {
        "question": "How do I update my personal details?",
        "category": "HR"
    },
    {
        "question": "How many sick leaves are allowed?",
        "category": "HR"
    },
    {
        "question": "How can I reset my account password?",
        "category": "IT"
    },
    {
        "question": "What should I do if my computer is not working?",
        "category": "IT"
    },
    {
        "question": "How can I connect to the office VPN?",
        "category": "IT"
    },
    {
        "question": "Who should I contact for software installation?",
        "category": "IT"
    },
    {
        "question": "On which date is the monthly salary deposited?",
        "category": "Payroll"
    },
    {
        "question": "How can I download my salary slip?",
        "category": "Payroll"
    },
    {
        "question": "How are deductions calculated in my salary?",
        "category": "Payroll"
    },
    {
        "question": "How can I correct an error in my payslip?",
        "category": "Payroll"
    }
]

df = pd.DataFrame(faqs)

questions = df["question"].tolist()

print("Total FAQs:", len(questions))


# --------------------------------
# 2. LOAD EMBEDDING MODEL
# --------------------------------

model = SentenceTransformer("all-MiniLM-L6-v2")

faq_embeddings = model.encode(
    questions,
    convert_to_numpy=True
)

print("Embedding shape:", faq_embeddings.shape)


# --------------------------------
# 3. COSINE SIMILARITY USING NUMPY
# --------------------------------

def cosine_similarity(a, b):

    dot_product = np.dot(a, b)

    magnitude_a = np.linalg.norm(a)
    magnitude_b = np.linalg.norm(b)

    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0

    similarity = dot_product / (
        magnitude_a * magnitude_b
    )

    return float(similarity)


# --------------------------------
# 4. SEMANTIC SEARCH
# --------------------------------

def semantic_search(query, top_k=3):

    query_embedding = model.encode(
        query,
        convert_to_numpy=True
    )

    scores = []

    for i, faq_embedding in enumerate(faq_embeddings):

        score = cosine_similarity(
            query_embedding,
            faq_embedding
        )

        scores.append((i, score))

    scores.sort(
        key=lambda x: x[1],
        reverse=True
    )

    results = []

    for index, score in scores[:top_k]:

        results.append({
            "question": questions[index],
            "category": df.iloc[index]["category"],
            "score": round(score, 3)
        })

    return results


# --------------------------------
# 5. KEYWORD SEARCH
# --------------------------------

def keyword_search(query):

    query_words = set(query.lower().split())

    results = []

    for i, question in enumerate(questions):

        faq_words = set(question.lower().split())

        common_words = query_words.intersection(
            faq_words
        )

        score = len(common_words)

        results.append((i, score))

    results.sort(
        key=lambda x: x[1],
        reverse=True
    )

    best_index, best_score = results[0]

    if best_score == 0:
        return "No keyword match found"

    return questions[best_index]


# --------------------------------
# 6. TEST QUERIES
# --------------------------------

test_queries = [
    "I cannot log in",
    "when is salary credited",
    "work from home rules"
]

print("\n========== SEARCH RESULTS ==========")

comparison = []

for query in test_queries:

    print("\nQuery:", query)

    keyword_result = keyword_search(query)

    semantic_results = semantic_search(
        query,
        top_k=3
    )

    print("\nKeyword Search:")
    print(keyword_result)

    print("\nSemantic Search:")

    for result in semantic_results:

        print(
            result["question"],
            "| Category:", result["category"],
            "| Score:", result["score"]
        )

    comparison.append({
        "Query": query,
        "Keyword result": keyword_result,
        "Semantic result": semantic_results[0]["question"]
    })


# --------------------------------
# 7. COMPARISON TABLE
# --------------------------------

comparison_df = pd.DataFrame(comparison)

print("\n========== COMPARISON TABLE ==========")

print(comparison_df.to_string(index=False))

comparison_df.to_csv(
    "search_comparison.csv",
    index=False
)

print("\nComparison saved successfully!")

extra_queries = [
    "I am unable to access my account",
    "On what day will my wages arrive?",
    "Can I do my job remotely from home?"
]

print("\n========== SEMANTIC SEARCH ADVANTAGES ==========")

for query in extra_queries:

    print("\nQuery:", query)

    print("Keyword:", keyword_search(query))

    print("Semantic:", semantic_search(query, top_k=1)[0])
   
print("\nSEMANTIC SEARCH COMPLETED!")