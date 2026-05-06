from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path


DEFAULT_ROWS = 200_000
DEFAULT_OUTPUT_DIR = Path("test_datasets")
SEED = 20260407


def pick_weighted(rng: random.Random, options: list[tuple[str, float]]) -> str:
    labels, weights = zip(*options)
    return rng.choices(labels, weights=weights, k=1)[0]


def yes_no(value: bool) -> str:
    return "Yes" if value else "No"


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def churn_label(probability: float, rng: random.Random) -> str:
    return yes_no(rng.random() < clamp(probability, 0.02, 0.92))


def write_csv(path: Path, headers: list[str], row_factory, rows: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        for index in range(1, rows + 1):
            writer.writerow(row_factory(index))


def streaming_rows(rows: int, output_dir: Path) -> Path:
    rng = random.Random(SEED + 1)
    headers = [
        "CustomerID",
        "Age",
        "Gender",
        "Subscription_Type",
        "Monthly_Bill",
        "Total_Usage_GB",
        "Subscription_Length_Months",
        "Customer_Support_Calls",
        "Churn",
        "Country",
        "Device",
        "Preferred_Genre",
        "Watch_Time_Hours",
        "Number_of_Profiles",
        "Auto_Renew",
        "Payment_Method",
        "Rating",
    ]
    plans = {"Basic": 8.99, "Standard": 13.99, "Premium": 19.99, "Family": 24.99}

    def row(index: int) -> list[object]:
        age = rng.randint(18, 74)
        plan = pick_weighted(rng, [("Basic", 0.34), ("Standard", 0.36), ("Premium", 0.22), ("Family", 0.08)])
        usage = max(0, rng.gauss({"Basic": 42, "Standard": 72, "Premium": 105, "Family": 132}[plan], 25))
        support = rng.choices([0, 1, 2, 3, 4, 5, 6, 7], weights=[45, 25, 14, 7, 4, 3, 1.5, 0.5], k=1)[0]
        rating = round(clamp(rng.gauss(4.2 - support * 0.28 + usage / 250, 0.8), 1, 5), 1)
        tenure = rng.randint(1, 72)
        churn_probability = 0.10 + support * 0.055 - usage / 850 - tenure / 850 + (0.08 if plan == "Basic" else 0)
        churn = churn_label(churn_probability, rng)
        return [
            f"STR_{index:06d}",
            age,
            pick_weighted(rng, [("Female", 0.49), ("Male", 0.48), ("Other", 0.03)]),
            plan,
            round(plans[plan] + rng.uniform(-1.0, 1.5), 2),
            round(usage, 2),
            tenure,
            support,
            churn,
            pick_weighted(rng, [("USA", 0.38), ("Canada", 0.12), ("UK", 0.14), ("India", 0.16), ("Brazil", 0.10), ("Germany", 0.10)]),
            pick_weighted(rng, [("Smart TV", 0.40), ("Mobile", 0.26), ("Laptop", 0.18), ("Tablet", 0.10), ("Console", 0.06)]),
            pick_weighted(rng, [("Drama", 0.22), ("Comedy", 0.19), ("Action", 0.18), ("Documentary", 0.13), ("Anime", 0.11), ("Kids", 0.10), ("Reality", 0.07)]),
            round(usage / rng.uniform(2.2, 4.8), 2),
            rng.randint(1, 6),
            yes_no(rng.random() < 0.82),
            pick_weighted(rng, [("Credit Card", 0.45), ("Debit Card", 0.25), ("PayPal", 0.18), ("UPI", 0.08), ("Gift Card", 0.04)]),
            rating,
        ]

    path = output_dir / "streaming_churn_200k.csv"
    write_csv(path, headers, row, rows)
    return path


def telecom_rows(rows: int, output_dir: Path) -> Path:
    rng = random.Random(SEED + 2)
    headers = [
        "Subscriber_ID",
        "Age",
        "Gender",
        "Plan_Type",
        "Monthly_Revenue",
        "Data_Usage_GB",
        "Tenure_Months",
        "Support_Tickets",
        "Churn_Flag",
        "Region",
        "Contract_Type",
        "Payment_Method",
        "Network_Type",
        "Call_Minutes",
        "SMS_Count",
        "Roaming_Usage",
        "Satisfaction_Score",
    ]

    def row(index: int) -> list[object]:
        plan = pick_weighted(rng, [("Prepaid", 0.30), ("Postpaid", 0.42), ("Family", 0.18), ("Unlimited", 0.10)])
        contract = pick_weighted(rng, [("Month-to-month", 0.48), ("One year", 0.32), ("Two year", 0.20)])
        data = max(0.1, rng.gauss({"Prepaid": 8, "Postpaid": 22, "Family": 35, "Unlimited": 55}[plan], 9))
        support = rng.choices(range(8), weights=[40, 24, 15, 9, 6, 3, 2, 1], k=1)[0]
        satisfaction = round(clamp(rng.gauss(4.0 - support * 0.25 + data / 90, 0.9), 1, 5), 1)
        revenue = {"Prepaid": 28, "Postpaid": 55, "Family": 88, "Unlimited": 96}[plan] + data * rng.uniform(0.12, 0.32)
        churn_probability = 0.09 + support * 0.05 + (0.12 if contract == "Month-to-month" else -0.03) - data / 700
        return [
            f"TEL_{index:06d}",
            rng.randint(18, 82),
            pick_weighted(rng, [("Female", 0.49), ("Male", 0.49), ("Other", 0.02)]),
            plan,
            round(revenue, 2),
            round(data, 2),
            rng.randint(1, 96),
            support,
            churn_label(churn_probability, rng),
            pick_weighted(rng, [("Northeast", 0.22), ("South", 0.30), ("Midwest", 0.20), ("West", 0.28)]),
            contract,
            pick_weighted(rng, [("Credit Card", 0.42), ("Bank Transfer", 0.28), ("Debit Card", 0.18), ("Digital Wallet", 0.12)]),
            pick_weighted(rng, [("4G", 0.35), ("5G", 0.50), ("Fiber Mobile", 0.10), ("Legacy", 0.05)]),
            rng.randint(30, 2500),
            rng.randint(0, 800),
            round(max(0, rng.gauss(1.4, 3.5)), 2),
            satisfaction,
        ]

    path = output_dir / "telecom_churn_200k.csv"
    write_csv(path, headers, row, rows)
    return path


def gym_rows(rows: int, output_dir: Path) -> Path:
    rng = random.Random(SEED + 3)
    headers = [
        "Member_ID",
        "Age",
        "Gender",
        "Plan",
        "Monthly_Fee",
        "Visits",
        "Membership_Duration",
        "Support_Tickets",
        "Member_Status",
        "Cancelled",
        "Location",
        "Trainer_Type",
        "Class_Type",
        "Locker_Usage",
        "App_Checkins",
        "Satisfaction_Score",
    ]

    def row(index: int) -> list[object]:
        plan = pick_weighted(rng, [("Basic", 0.36), ("Gold", 0.34), ("Platinum", 0.20), ("Family", 0.10)])
        visits = max(0, int(rng.gauss({"Basic": 5, "Gold": 10, "Platinum": 16, "Family": 8}[plan], 5)))
        support = rng.choices(range(7), weights=[50, 22, 12, 7, 5, 3, 1], k=1)[0]
        satisfaction = round(clamp(rng.gauss(3.8 + visits / 35 - support * 0.3, 0.8), 1, 5), 1)
        churn_probability = 0.18 + support * 0.06 - visits / 80 + (0.08 if plan == "Basic" else -0.03)
        cancelled = churn_label(churn_probability, rng)
        return [
            f"GYM_{index:06d}",
            rng.randint(16, 78),
            pick_weighted(rng, [("Female", 0.48), ("Male", 0.49), ("Other", 0.03)]),
            plan,
            round({"Basic": 29, "Gold": 59, "Platinum": 99, "Family": 119}[plan] + rng.uniform(-3, 5), 2),
            visits,
            rng.randint(1, 84),
            support,
            "inactive" if cancelled == "Yes" else "active",
            cancelled,
            pick_weighted(rng, [("Downtown", 0.26), ("Uptown", 0.20), ("Suburban", 0.30), ("Campus", 0.12), ("Westside", 0.12)]),
            pick_weighted(rng, [("None", 0.50), ("Group", 0.28), ("Personal", 0.22)]),
            pick_weighted(rng, [("Strength", 0.24), ("Cardio", 0.22), ("Yoga", 0.18), ("HIIT", 0.18), ("Pilates", 0.10), ("Cycling", 0.08)]),
            max(0, int(rng.gauss(visits * 0.8, 3))),
            max(0, int(rng.gauss(visits * 1.2, 4))),
            satisfaction,
        ]

    path = output_dir / "gym_membership_churn_200k.csv"
    write_csv(path, headers, row, rows)
    return path


def saas_rows(rows: int, output_dir: Path) -> Path:
    rng = random.Random(SEED + 4)
    headers = [
        "Account_ID",
        "Plan_Name",
        "MRR",
        "Login_Count",
        "Tenure_Months",
        "Support_Tickets",
        "Churn_Status",
        "Industry",
        "Region",
        "Company_Size",
        "Seats",
        "Feature_Usage_Score",
        "NPS",
        "Billing_Cycle",
        "Onboarding_Completed",
        "Admin_Users",
    ]

    def row(index: int) -> list[object]:
        plan = pick_weighted(rng, [("Starter", 0.38), ("Growth", 0.34), ("Business", 0.20), ("Enterprise", 0.08)])
        seats = max(1, int(rng.gauss({"Starter": 4, "Growth": 15, "Business": 55, "Enterprise": 160}[plan], 12)))
        feature_score = round(clamp(rng.gauss({"Starter": 42, "Growth": 58, "Business": 70, "Enterprise": 78}[plan], 17), 0, 100), 1)
        support = rng.choices(range(10), weights=[30, 22, 16, 11, 8, 5, 3, 2, 2, 1], k=1)[0]
        nps = round(clamp(rng.gauss(25 + feature_score / 2 - support * 5, 22), -100, 100), 1)
        churn_probability = 0.16 + support * 0.035 - feature_score / 500 + (0.09 if plan == "Starter" else 0)
        mrr = {"Starter": 79, "Growth": 299, "Business": 999, "Enterprise": 3999}[plan] + seats * rng.uniform(6, 18)
        return [
            f"SaaS_{index:06d}",
            plan,
            round(mrr, 2),
            max(0, int(rng.gauss(feature_score * 2.5, 45))),
            rng.randint(1, 72),
            support,
            churn_label(churn_probability, rng),
            pick_weighted(rng, [("Healthcare", 0.16), ("Finance", 0.17), ("Retail", 0.18), ("Education", 0.12), ("Manufacturing", 0.14), ("Technology", 0.23)]),
            pick_weighted(rng, [("North America", 0.45), ("Europe", 0.24), ("APAC", 0.20), ("LATAM", 0.08), ("MEA", 0.03)]),
            pick_weighted(rng, [("1-10", 0.25), ("11-50", 0.32), ("51-200", 0.24), ("201-1000", 0.14), ("1000+", 0.05)]),
            seats,
            feature_score,
            nps,
            pick_weighted(rng, [("Monthly", 0.58), ("Annual", 0.42)]),
            yes_no(rng.random() < 0.76),
            max(1, int(rng.gauss(seats / 12, 2))),
        ]

    path = output_dir / "saas_subscription_churn_200k.csv"
    write_csv(path, headers, row, rows)
    return path


def food_delivery_rows(rows: int, output_dir: Path) -> Path:
    rng = random.Random(SEED + 5)
    headers = [
        "Customer_ID",
        "Age",
        "Gender",
        "Subscription_Plan",
        "Monthly_Spend",
        "Orders",
        "Tenure_Months",
        "Support_Calls",
        "Churn",
        "City",
        "Delivery_Preference",
        "Cuisine_Preference",
        "App_Sessions",
        "Average_Rating",
        "Refund_Count",
        "Promo_Usage_Count",
        "Payment_Method",
    ]

    def row(index: int) -> list[object]:
        plan = pick_weighted(rng, [("Free", 0.42), ("Plus", 0.38), ("Premium", 0.20)])
        orders = max(0, int(rng.gauss({"Free": 4, "Plus": 9, "Premium": 14}[plan], 5)))
        support = rng.choices(range(8), weights=[48, 23, 13, 7, 4, 2, 2, 1], k=1)[0]
        rating = round(clamp(rng.gauss(4.1 + orders / 50 - support * 0.25, 0.7), 1, 5), 1)
        churn_probability = 0.15 + support * 0.055 - orders / 95 + (0.08 if plan == "Free" else -0.02)
        return [
            f"FD_{index:06d}",
            rng.randint(18, 76),
            pick_weighted(rng, [("Female", 0.50), ("Male", 0.47), ("Other", 0.03)]),
            plan,
            round(max(0, rng.gauss(orders * rng.uniform(16, 28), 22)), 2),
            orders,
            rng.randint(1, 60),
            support,
            churn_label(churn_probability, rng),
            pick_weighted(rng, [("New York", 0.18), ("Los Angeles", 0.16), ("Chicago", 0.13), ("Austin", 0.11), ("Seattle", 0.10), ("Miami", 0.10), ("Denver", 0.09), ("Boston", 0.13)]),
            pick_weighted(rng, [("Fastest", 0.34), ("Eco", 0.18), ("Scheduled", 0.20), ("Contactless", 0.28)]),
            pick_weighted(rng, [("Italian", 0.16), ("Mexican", 0.18), ("Indian", 0.14), ("Chinese", 0.16), ("American", 0.20), ("Thai", 0.08), ("Mediterranean", 0.08)]),
            max(0, int(rng.gauss(orders * 3.1, 8))),
            rating,
            max(0, int(rng.gauss(support * 0.8, 1.2))),
            max(0, int(rng.gauss(orders * 0.7, 3))),
            pick_weighted(rng, [("Credit Card", 0.42), ("Debit Card", 0.22), ("Apple Pay", 0.16), ("Google Pay", 0.10), ("PayPal", 0.10)]),
        ]

    path = output_dir / "food_delivery_churn_200k.csv"
    write_csv(path, headers, row, rows)
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic service-provider datasets.")
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS, help="Rows per dataset.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output directory.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    generators = [
        streaming_rows,
        telecom_rows,
        gym_rows,
        saas_rows,
        food_delivery_rows,
    ]
    print(f"Generating {len(generators)} datasets with {args.rows:,} rows each...")
    for generator in generators:
        path = generator(args.rows, args.output_dir)
        print(path)
    print("Done.")


if __name__ == "__main__":
    main()
