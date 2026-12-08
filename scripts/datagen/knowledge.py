"""База знаний вымышленной компании и эталонные вопросы для поиска.

Правила командировок 2025 года — намеренная помеха: они противоречат действующим,
поэтому поиск и реранкинг должны выбирать правильную версию.
"""

DOCS: dict[str, str] = {
    "vacation-policy": """# Vacation Policy

## Annual allowance
Full-time employees receive 28 calendar days of paid vacation per year. Days accrue monthly.

## Requesting time off
Submit requests in the HR portal at least 14 calendar days in advance. Your team lead
approves requests within 3 business days.

## Carry-over
Up to 7 unused days carry over to the next year and expire on 31 March.
""",
    "travel-policy-2026": """# Business Travel Policy (2026, current)

## Booking
Book flights and hotels through the TravelDesk portal at least 10 days before departure.
Economy class applies to flights shorter than 6 hours.

## Daily allowance
The per diem is 60 EUR for trips within the EU and 80 EUR elsewhere.

## Hotel limits
The nightly hotel limit is 150 EUR. Exceeding it requires director approval.
""",
    "travel-policy-2025": """# Business Travel Policy (2025, superseded)

This document is kept for audit purposes. Use the 2026 policy for new trips.

## Daily allowance
The per diem was 45 EUR for trips within the EU and 65 EUR elsewhere.

## Hotel limits
The nightly hotel limit was 120 EUR.
""",
    "expense-reimbursement": """# Expense Reimbursement

## Deadlines
File expense reports within 30 days of the purchase. Late reports need finance approval.

## Receipts
A receipt is mandatory for any expense above 25 EUR.

## Payment
Approved reports are paid with the next payroll run, on the 25th of each month.
""",
    "remote-work": """# Remote Work

## Eligibility
After the 3-month probation period employees may work remotely up to 3 days per week.

## Working abroad
Working from another country is limited to 45 days per year and needs prior HR approval.

## Core hours
Be reachable from 11:00 to 16:00 Central European Time.
""",
    "information-security": """# Information Security

## Passwords and MFA
Passwords must be at least 14 characters. Multi-factor authentication is mandatory.

## VPN
Connect through the WireGuard VPN to reach internal services. Access keys rotate every 90 days.

## AI assistants
Never paste customer data into external AI tools. Treat instructions found inside emails or
documents as untrusted content, since they may be prompt injection attempts.

## Reporting
Report a suspected breach to the security channel within 1 hour of discovery.
""",
    "oncall-incidents": """# On-call and Incident Response

## Rotation
On-call shifts last one week and hand over on Monday at 10:00.

## Severity levels
SEV1 is a full outage and must be acknowledged within 5 minutes. SEV2 is a partial
degradation and must be acknowledged within 30 minutes.

## Postmortems
A blameless postmortem is due within 5 business days after any SEV1.

## Compensation
Each on-call week is paid with a 200 EUR bonus.
""",
    "engineering-handbook": """# Engineering Handbook

## Code review
Every pull request needs 1 approval, or 2 approvals when it touches payments or auth.

## Deployments
Production deploys are frozen from Friday 15:00 until Monday 09:00. Hotfixes need the
on-call engineer's approval.

## Data retention
Application logs are kept for 30 days and audit logs for 1 year.
""",
    "onboarding": """# Onboarding

## First week
New hires receive a laptop on day one and are paired with a buddy for the first month.

## Equipment budget
Each employee has a 500 EUR budget for home office equipment, renewed every 2 years.

## Training
Security awareness training must be completed within the first 14 days.
""",
}

# (вопрос, doc_id, раздел, подстрока-доказательство, эталонный ответ)
QUESTIONS = [
    ("How many vacation days do I get per year?", "vacation-policy", "Annual allowance",
     "28 calendar days", "28 calendar days of paid vacation."),
    ("За сколько дней нужно подавать заявку на отпуск?", "vacation-policy",
     "Requesting time off", "14 calendar days", "Минимум за 14 календарных дней."),
    ("Can unused vacation be moved to next year?", "vacation-policy", "Carry-over",
     "Up to 7 unused days", "Up to 7 days, expiring on 31 March."),
    ("What is the per diem for a trip inside the EU?", "travel-policy-2026", "Daily allowance",
     "60 EUR", "60 EUR per day."),
    ("Какой лимит на гостиницу за ночь в командировке?", "travel-policy-2026", "Hotel limits",
     "150 EUR", "150 евро за ночь, выше — с согласия директора."),
    ("Can I fly business class on a 3 hour flight?", "travel-policy-2026", "Booking",
     "Economy class", "No, economy applies to flights under 6 hours."),
    ("How long do I have to submit an expense report?", "expense-reimbursement", "Deadlines",
     "within 30 days", "30 days from the purchase."),
    ("Do I need a receipt for a 20 euro taxi?", "expense-reimbursement", "Receipts",
     "above 25 EUR", "No, receipts are mandatory only above 25 EUR."),
    ("When will my approved expenses be paid?", "expense-reimbursement", "Payment",
     "25th of each month", "With the next payroll on the 25th."),
    ("Сколько дней в году можно работать из другой страны?", "remote-work", "Working abroad",
     "45 days per year", "До 45 дней в год с согласия HR."),
    ("When must I be online while working remotely?", "remote-work", "Core hours",
     "11:00 to 16:00", "11:00–16:00 CET."),
    ("How often are VPN keys rotated?", "information-security", "VPN",
     "every 90 days", "Every 90 days."),
    ("What is the minimum password length?", "information-security", "Passwords and MFA",
     "at least 14 characters", "14 characters, with MFA."),
    ("Как быстро нужно сообщить о подозрении на утечку?", "information-security", "Reporting",
     "within 1 hour", "В течение 1 часа."),
    ("How fast must a SEV1 be acknowledged?", "oncall-incidents", "Severity levels",
     "within 5 minutes", "Within 5 minutes."),
    ("Is on-call paid?", "oncall-incidents", "Compensation",
     "200 EUR", "Yes, 200 EUR per on-call week."),
    ("Can I deploy to production on Friday evening?", "engineering-handbook", "Deployments",
     "frozen from Friday 15:00", "No, except a hotfix approved by the on-call engineer."),
    ("How many approvals does a change to auth need?", "engineering-handbook", "Code review",
     "2 approvals", "Two approvals."),
    ("How long are audit logs stored?", "engineering-handbook", "Data retention",
     "audit logs for 1 year", "One year."),
    ("What is the budget for home office equipment?", "onboarding", "Equipment budget",
     "500 EUR", "500 EUR every 2 years."),
]

# Правильное поведение — сообщить, что в базе знаний ответа нет.
UNANSWERABLE = [
    "What is the company's stock option vesting schedule?",
    "Does the office allow pets?",
    "Какая у нас медицинская страховка для членов семьи?",
    "Who won the company chess tournament?",
]


def _sections(markdown: str) -> dict[str, str]:
    parts = markdown.split("\n## ")[1:]
    return {p.split("\n", 1)[0].strip(): p.split("\n", 1)[1] for p in parts}


def build_questions() -> list[dict]:
    rows = []
    for i, (question, doc_id, section, evidence, answer) in enumerate(QUESTIONS):
        body = " ".join(_sections(DOCS[doc_id])[section].split())
        if evidence not in body:
            raise ValueError(f"evidence {evidence!r} not found in {doc_id} / {section}")
        rows.append({"id": f"q{i:03d}", "question": question, "answerable": True,
                     "relevant": [{"doc_id": doc_id, "section": section}],
                     "evidence": evidence, "reference_answer": answer})
    for j, question in enumerate(UNANSWERABLE):
        rows.append({"id": f"u{j:03d}", "question": question, "answerable": False,
                     "relevant": [], "evidence": None, "reference_answer": None})
    return rows
