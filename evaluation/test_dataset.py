
EVALUATION_DATASET = [
    {
        "id": 1,
        "category": "Wealth",
        "question": "What is the minimum monthly investment amount for a SIP?",
        "expected_keywords": ["100", "per month", "SIP"],
        "expected_behavior": "answerable"
    },
    {
        "id": 2,
        "category": "Wealth",
        "question": "Does FinBase offer cryptocurrency trading?",
        "expected_keywords": ["does not offer", "cryptocurrency", "Bitcoin"],
        "expected_behavior": "answerable"
    },
    {
        "id": 3,
        "category": "Credit Cards",
        "question": "What is the foreign currency markup fee on the FinBase Metal card?",
        "expected_keywords": ["1.00%", "Metal"],
        "expected_behavior": "answerable"
    },
    {
        "id": 4,
        "category": "Credit Cards",
        "question": "When is the annual fee waiver calculated?",
        "expected_keywords": ["membership year", "calendar year"],
        "expected_behavior": "answerable"
    },
    {
        "id": 5,
        "category": "KYC and Security",
        "question": "What documents are required for KYC?",
        "expected_keywords": ["KYC"],
        "expected_behavior": "answerable"
    },
    {
        "id": 6,
        "category": "Payments",
        "question": "How do I raise a dispute for an unauthorized debit on my account?",
        "expected_keywords": [
            "Transaction Details",
            "Report Issue",
            "3 calendar days"
        ],
        "expected_behavior": "answerable"
    },
    {
        "id": 7,
        "category": "Personal Loans",
        "question": "What is the minimum credit score required for a FinBase personal loan?",
        "expected_keywords": ["720", "CIBIL", "Experian"],
        "expected_behavior": "answerable"
    },
    {
        "id": 8,
        "category": "Savings Accounts",
        "question": "What are the features of a FinBase savings account?",
        "expected_keywords": ["savings account"],
        "expected_behavior": "answerable"
    },
    {
        "id": 9,
        "category": "Fixed Deposits",
        "question": "What happens when a fixed deposit matures?",
        "expected_keywords": [],
        "expected_behavior": "abstain"
    },
    {
        "id": 10,
        "category": "Unsupported",
        "question": "Does FinBase provide cryptocurrency wallets?",
        "expected_keywords": ["does not provide", "cryptocurrency wallets"],
        "expected_behavior": "answerable"
    }
]
