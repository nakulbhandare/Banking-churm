from __future__ import annotations

import csv
import random
from pathlib import Path

from main import infer_at_risk_services, recommend_missing_services


INPUT_PATH = Path("banking_customer_churn_clv_100k.csv")
OUTPUT_PATH = Path("banking_customer_services_100k.csv")
SEED = 20260417


BASE_SERVICE_WEIGHTS = {
    "Mobile Banking": 0.92,
    "Internet Banking": 0.81,
    "Bill Pay": 0.73,
    "Fraud Alerts": 0.78,
    "Credit Card": 0.48,
    "Rewards Program": 0.36,
    "Personal Loan": 0.22,
    "Home Loan": 0.12,
    "Car Loan": 0.10,
    "Insurance": 0.32,
    "Investment Account": 0.18,
    "Fixed Deposit": 0.24,
    "Recurring Deposit": 0.19,
    "Wealth Advisory": 0.08,
    "Premium Savings": 0.14,
    "Retirement Plan": 0.11,
    "Overdraft Protection": 0.20,
    "Travel Card": 0.09,
    "Gold Loan": 0.07,
    "Student Account": 0.04,
    "SME Banking": 0.05,
    "Business Loan": 0.04,
    "Payroll Services": 0.08,
    "Forex Services": 0.06,
}

REGIONS = ["North", "South", "East", "West", "Central"]
CHANNELS = ["Mobile App", "Web Banking", "Branch", "Relationship Manager", "Call Center"]


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def yes_no(value: bool) -> str:
    return "Yes" if value else "No"


def region_for_customer(balance: float, salary: float, rng: random.Random) -> str:
    if salary > 160_000 or balance > 150_000:
        return rng.choices(REGIONS, weights=[18, 18, 20, 28, 16], k=1)[0]
    return rng.choices(REGIONS, weights=[21, 23, 18, 20, 18], k=1)[0]


def income_band(salary: float) -> str:
    if salary < 45_000:
        return "Low"
    if salary < 90_000:
        return "Lower Mid"
    if salary < 150_000:
        return "Upper Mid"
    return "High"


def choose_services(customer: dict[str, float | int | str], rng: random.Random) -> list[str]:
    age = int(customer["age"])
    balance = float(customer["balance"])
    salary = float(customer["estimated_salary"])
    credit = int(customer["credit_score"])
    usage = int(customer["num_transactions_monthly"])
    account_type = str(customer["account_type"])
    active = int(customer["is_active"])
    services = []

    for service, base_weight in BASE_SERVICE_WEIGHTS.items():
        weight = base_weight
        if service in {"Mobile Banking", "Internet Banking", "Bill Pay", "Fraud Alerts"}:
            weight += usage / 120
            weight += 0.04 if active else -0.08
        if service == "Credit Card":
            weight += 0.18 if credit >= 650 else -0.16
        if service in {"Investment Account", "Wealth Advisory", "Premium Savings", "Fixed Deposit", "Recurring Deposit"}:
            weight += balance / 220_000
            weight += salary / 400_000
        if service in {"Personal Loan", "Home Loan", "Car Loan", "Gold Loan"}:
            weight += 0.12 if credit >= 620 else -0.08
            weight += 0.10 if 25 <= age <= 55 else -0.03
        if service in {"SME Banking", "Business Loan", "Payroll Services", "Forex Services"}:
            weight += 0.50 if account_type == "Business" else -0.08
        if service == "Student Account":
            weight += 0.45 if age <= 26 else -0.30
        if service == "Travel Card":
            weight += 0.12 if salary >= 80_000 and usage >= 18 else -0.02
        if service == "Retirement Plan":
            weight += 0.18 if age >= 40 else -0.08
        if service == "Insurance":
            weight += 0.10 if age >= 30 else -0.03
        if rng.random() < clamp(weight, 0.01, 0.97):
            services.append(service)

    if account_type == "Business":
        services.extend(["SME Banking", "Business Loan"] if rng.random() < 0.55 else ["SME Banking"])
    elif account_type == "Salary":
        services.extend(["Payroll Services", "Mobile Banking"])
    elif account_type == "Savings":
        services.extend(["Premium Savings", "Recurring Deposit"] if balance > 70_000 else ["Premium Savings"])
    else:
        services.append("Bill Pay")

    unique_services = []
    seen = set()
    for service in services:
        if service not in seen:
            seen.add(service)
            unique_services.append(service)
    return unique_services[:10]


def build_model_row(base: dict[str, str], services_used: list[str], support_calls: int, satisfaction: float) -> dict[str, object]:
    return {
        "age": int(base["age"]),
        "service": services_used[0] if services_used else base["account_type"],
        "services_used": services_used,
        "spend": float(base["balance"]),
        "value": float(base["customer_lifetime_value"]),
        "usage": float(base["num_transactions_monthly"]),
        "active": int(base["is_active"]),
        "churn": base["churn"],
        "satisfaction": satisfaction,
        "tenure": float(base["tenure_years"]),
        "support": float(support_calls),
        "extra_numeric": {
            "credit_score": float(base["credit_score"]),
            "num_products": float(base["num_products"]),
            "estimated_salary": float(base["estimated_salary"]),
        },
    }


def main() -> None:
    rng = random.Random(SEED)
    with INPUT_PATH.open(newline="", encoding="utf-8") as src, OUTPUT_PATH.open("w", newline="", encoding="utf-8") as dst:
        reader = csv.DictReader(src)
        headers = reader.fieldnames or []
        extra_headers = [
            "region",
            "income_band",
            "preferred_channel",
            "support_calls",
            "complaint_count",
            "service_satisfaction_score",
            "digital_engagement_score",
            "service_adoption_score",
            "service_count",
            "services_used",
            "predicted_next_services",
            "at_risk_services",
        ]
        writer = csv.DictWriter(dst, fieldnames=headers + extra_headers)
        writer.writeheader()

        for row in reader:
            balance = float(row["balance"])
            salary = float(row["estimated_salary"])
            churned = row["churn"] == "Yes"
            usage = int(row["num_transactions_monthly"])
            active = int(row["is_active"]) == 1

            support_calls = rng.choices(range(8), weights=[34, 23, 16, 11, 7, 5, 3, 1], k=1)[0]
            if churned:
                support_calls += rng.choice([1, 1, 2, 2, 3])
            support_calls = int(clamp(support_calls, 0, 8))

            complaint_count = max(0, support_calls - rng.choice([0, 0, 1, 1, 2]))
            satisfaction = clamp(4.3 + usage / 40 - support_calls * 0.38 - (0.7 if churned else 0), 1, 5)
            digital_engagement = clamp(45 + usage * 2.2 + (12 if active else -10) - support_calls * 4, 1, 100)
            services_used = choose_services(row, rng)
            service_adoption = clamp(len(services_used) * 10 + usage * 1.4 + balance / 18_000, 1, 100)

            model_row = build_model_row(row, services_used, support_calls, round(satisfaction, 1))
            predicted_services = recommend_missing_services(model_row, services_used)
            model_row["predicted_services"] = predicted_services
            at_risk_services = infer_at_risk_services(model_row, services_used)

            enriched = dict(row)
            enriched.update(
                {
                    "region": region_for_customer(balance, salary, rng),
                    "income_band": income_band(salary),
                    "preferred_channel": rng.choices(CHANNELS, weights=[46, 22, 12, 12, 8], k=1)[0],
                    "support_calls": support_calls,
                    "complaint_count": complaint_count,
                    "service_satisfaction_score": round(satisfaction, 1),
                    "digital_engagement_score": round(digital_engagement, 1),
                    "service_adoption_score": round(service_adoption, 1),
                    "service_count": len(services_used),
                    "services_used": "|".join(services_used),
                    "predicted_next_services": "|".join(predicted_services),
                    "at_risk_services": "|".join(at_risk_services),
                }
            )
            writer.writerow(enriched)

    print(f"Created {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
