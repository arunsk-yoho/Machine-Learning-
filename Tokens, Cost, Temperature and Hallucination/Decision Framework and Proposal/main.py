
# Decision Framework and Proposal
# Machine Learning Assignment

import os

# ==========================================
# 1. DECISION FRAMEWORK FOR 5 PROBLEMS
# ==========================================

problems = [
    {
        "Problem": "GST calculation on invoices",
        "Input Type": "Invoice amount, GST rate, item details",
        "Output Type": "GST amount and final invoice total",
        "Constraints": "High accuracy, low latency, explainability",
        "Tool Choice": "Python rule-based calculation",
        "Human Review": "Review exceptions and unusual invoices",
        "AI Should NOT Be Used": "Do not use generative AI for tax calculations"
    },
    {
        "Problem": "Current leave balance of an employee",
        "Input Type": "Employee ID, leave records, approved leave",
        "Output Type": "Available leave balance",
        "Constraints": "Real-time data, accuracy, privacy",
        "Tool Choice": "SQL database + Python",
        "Human Review": "HR reviews disputed leave records",
        "AI Should NOT Be Used": "Do not use AI to decide employee leave entitlement"
    },
    {
        "Problem": "Ranking resumes for a role",
        "Input Type": "Resume text, job description, skills",
        "Output Type": "Candidate relevance ranking",
        "Constraints": "Fairness, explainability, privacy",
        "Tool Choice": "NLP + skill matching",
        "Human Review": "Recruiter must review every shortlist and rejection",
        "AI Should NOT Be Used": "Do not allow AI to make final hiring decisions"
    },
    {
        "Problem": "Answering questions from a 60-page contract",
        "Input Type": "PDF contract and user questions",
        "Output Type": "Answers with page references and citations",
        "Constraints": "Accuracy, confidentiality, explainability",
        "Tool Choice": "RAG (Retrieval-Augmented Generation) + LLM",
        "Human Review": "Legal expert reviews important answers",
        "AI Should NOT Be Used": "Do not use AI as the final legal decision-maker"
    },
    {
        "Problem": "Forecasting next month's sales",
        "Input Type": "Historical sales, dates, products, seasonal data",
        "Output Type": "Next month's sales prediction",
        "Constraints": "Prediction accuracy, cost, explainability",
        "Tool Choice": "Time-series forecasting model",
        "Human Review": "Sales manager reviews forecasts before business decisions",
        "AI Should NOT Be Used": "Do not rely on AI predictions as guaranteed revenue"
    }
]


# ==========================================
# 2. DISPLAY DECISION FRAMEWORK
# ==========================================

print("\n==========================================")
print("       DECISION FRAMEWORK")
print("==========================================")

for index, problem in enumerate(problems, start=1):

    print(f"\nProblem {index}: {problem['Problem']}")

    for key, value in problem.items():

        if key != "Problem":
            print(f"{key}: {value}")


# ==========================================
# 3. TECHNICAL PROPOSAL
# ==========================================

proposal = """
TECHNICAL PROPOSAL
Contract Question Answering System

1. PROBLEM STATEMENT

The organization has a 60-page contract.
Employees need to find specific information quickly.
Manually searching the entire document takes time.

The proposed system answers questions using the
contract document and provides page references.

2. RECOMMENDED APPROACH

Use Retrieval-Augmented Generation (RAG).

System workflow:

Step 1: Upload the 60-page PDF contract.

Step 2: Extract text from the PDF.

Step 3: Split the extracted text into smaller chunks.

Step 4: Convert chunks into vector embeddings.

Step 5: Store embeddings in a vector database.

Step 6: Convert the user's question into an embedding.

Step 7: Retrieve the most relevant contract sections.

Step 8: Send retrieved sections to an LLM.

Step 9: Generate an answer with page references.

Step 10: If information is missing, the system
should clearly say that the answer is not available.

3. DATA REQUIREMENTS

- Original 60-page PDF contract.
- Extracted contract text.
- Page numbers and section headings.
- Document metadata.
- Sample questions and verified answers.
- Secure document storage.

4. EVALUATION METRICS

Primary metric: Answer correctness.

Target: At least 90% correct answers on a
human-reviewed test set.

Additional metrics:

- Retrieval Recall@5: At least 90%.
- Citation accuracy: At least 95%.
- Unsupported answer rate: Less than 5%.

5. ESTIMATED BUILD TIME

Week 1:
PDF extraction, text cleaning and chunking.

Week 2:
Embedding generation and vector database setup.

Week 3:
LLM integration and answer generation.

Week 4:
Testing, evaluation and improvements.

Estimated build time: 4 weeks.

6. KEY TRADE-OFFS

Advantages:
- Faster contract information retrieval.
- Answers include supporting references.
- Reduces manual document searching.

Limitations:
- Incorrect retrieval can produce incorrect answers.
- LLM responses may contain hallucinations.
- Confidential contracts require secure storage.
- Human legal review is still necessary.

7. HUMAN REVIEW

Legal professionals must review important
contract interpretations and decisions.

The system should not replace legal advice.

8. CONCLUSION

A RAG-based contract Q&A system provides a
faster and more explainable way to search
large contracts.

It combines document retrieval with an LLM
while keeping human experts involved.
"""


# ==========================================
# 4. SAVE TECHNICAL PROPOSAL
# ==========================================

os.makedirs("output", exist_ok=True)

with open(
    "output/technical_proposal.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write(proposal)


# ==========================================
# 5. SAVE DECISION FRAMEWORK
# ==========================================

with open(
    "output/decision_framework.txt",
    "w",
    encoding="utf-8"
) as file:

    for problem in problems:

        file.write("\n" + "=" * 50 + "\n")

        for key, value in problem.items():

            file.write(f"{key}: {value}\n")


# ==========================================
# 6. THREE-MINUTE PRESENTATION
# ==========================================

presentation = """
THREE-MINUTE PRESENTATION

Good morning everyone.

Today I am presenting my technical proposal
for a Contract Question Answering System.

The problem is that employees need to search
a 60-page contract to find specific information.
Manual searching takes time.

My recommendation is to use Retrieval-Augmented
Generation, also called RAG.

First, the system extracts text from the PDF.
Next, it divides the text into smaller chunks.
Then, it creates embeddings and stores them
in a vector database.

When a user asks a question, the system finds
the most relevant contract sections and sends
them to a Large Language Model.

The model generates an answer with page references.

For evaluation, I propose a target of at least
90 percent answer correctness on a human-reviewed
test set.

The estimated development time is four weeks.

There are some trade-offs. The system may retrieve
incorrect information or generate hallucinations.
Therefore, legal experts must review important
answers before decisions are made.

Why not just ask ChatGPT?

A normal ChatGPT conversation may not be grounded
in the specific contract or provide reliable
document-level citations.

A RAG system retrieves information from the
approved contract and provides supporting
references. It can also use access controls
to protect confidential information.

In conclusion, RAG provides a faster and more
traceable contract search solution while keeping
humans responsible for important legal decisions.

Thank you.
"""


with open(
    "output/three_minute_presentation.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write(presentation)


# ==========================================
# 7. FINAL OUTPUT
# ==========================================

print("\n==========================================")
print("       TECHNICAL PROPOSAL")
print("==========================================")

print(proposal)

print("\n==========================================")
print("       PRESENTATION")
print("==========================================")

print(presentation)

print("\n==========================================")
print("       PROJECT COMPLETED")
print("==========================================")

print("Total problems analyzed:", len(problems))

print("\nGenerated files:")
print("1. output/decision_framework.txt")
print("2. output/technical_proposal.txt")
print("3. output/three_minute_presentation.txt")
