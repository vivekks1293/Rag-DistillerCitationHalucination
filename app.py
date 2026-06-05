import warnings
warnings.filterwarnings("ignore")

from utils.helpers import (
    load_config,
    retrieve_context,
    run_distillation,
    run_citation,
    run_hallucination_check
)


def main():
    print("\n🚀 Context Distillation + Citation + Hallucination Mitigation Demo")
    config = load_config()

    while True:
        query = input("\n🔍 Enter your health insurance question (or 'exit'): ").strip()
        if query.lower() == "exit":
            print("✅ Exiting. Goodbye!")
            break

        # 1️⃣ Retrieve context
        docs = retrieve_context(config, query)

        # 2️⃣ Context distillation
        distilled = run_distillation(config, query, docs)

        # 3️⃣ Add source citations
        cited_summary = run_citation(distilled, docs)

        # 4️⃣ Run hallucination detection
        run_hallucination_check(cited_summary, docs)


if __name__ == "__main__":
    main()



# Great Questions to Demonstrate the Full Spectrum
# 🩺 1️⃣ “What is deductible and has it changed recently?”

# 🧩 Why it’s great:
# Pulls from multiple docs (policy_terms.txt, policy_updates.txt, agent_notes.txt)
# One doc says deductible is 10%, another says 15%, and an agent note claims “per year.”
# Shows: distillation resolving conflicts, citations to multiple docs, and hallucination guard validating facts.

# ✅ Expected output highlights:
# Distillation summarizes: “Deductible is 15% per claim as of 2025, previously 10%.”
# Citations: [policy_terms.txt, policy_updates.txt]
# Hallucination guard flags: “applies per year” as possibly unsupported.

# 🏥 2️⃣ “What does cashless hospitalization mean, and are there any issues with it?”

# 🧩 Why it’s great:
# Forces retrieval from hospital_faq.txt, agent_notes.txt, and policy_updates.txt.
# One file says it’s smooth and automated, another says “delays due to verification,” another mentions “partner hospitals only.”
# Demonstrates nuanced context merging and multiple citations.

# ✅ Expected output highlights:
# Distillation merges factual and issue-based info.
# Citations: [hospital_faq.txt, policy_updates.txt, agent_notes.txt]
# Hallucination guard confirms all sentences supported.

# 💳 3️⃣ “Has the coverage limit or benefits changed for premium customers?”

# 🧩 Why it’s great:
# Merges info from policy_terms.txt (old limit) and policy_updates.txt (new limit $12,000).
# Useful for showing temporal knowledge merging and citations that prove policy evolution.

# ✅ Expected output highlights:
# Distillation: “Coverage limit increased from $10,000 to $12,000 for premium customers.”
# Citations: [policy_terms.txt, policy_updates.txt]
# No hallucinations — well-supported claim.

# 💬 4️⃣ “What do customers misunderstand about their policy?”

# 🧩 Why it’s great:
# Forces retrieval of agent_notes.txt only — qualitative, noisy, unstructured data.
# Distillation pulls patterns (“many think deductible applies yearly”).
# Hallucination guard ensures LLM doesn’t invent false confusion points.

# ✅ Expected output highlights:
# Distillation extracts confusion-related sentences.
# Citations: [agent_notes.txt]
# Hallucination guard confirms or warns if LLM adds made-up complaints.