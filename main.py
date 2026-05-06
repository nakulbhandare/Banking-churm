from __future__ import annotations

import argparse
import csv
import io
import json
import math
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from statistics import mean
from typing import Any
from urllib.parse import parse_qs, urlparse


DATA_FILE = Path("banking_customer_services_100k.csv")
HOST = "127.0.0.1"
PORT = 8501

AGE_BINS = [
    ("18-25", 18, 25),
    ("26-35", 26, 35),
    ("36-45", 36, 45),
    ("46-55", 46, 55),
    ("56-65", 56, 65),
    ("66+", 66, 200),
]

FIELD_ALIASES = {
    "customer_id": ["customer_id", "customer id", "customerid", "user_id", "user id", "client_id", "client id", "member_id", "member id", "subscriber_id", "subscriber id", "account_id", "account id", "id"],
    "age": ["age", "customer_age", "customer age"],
    "gender": ["gender", "sex"],
    "service": ["service", "service_name", "service name", "product", "product_name", "product name", "account_type", "account type", "plan", "plan_type", "plan type", "plan_name", "plan name", "package", "subscription", "subscription_type", "subscription type", "membership_type", "membership type"],
    "services_used": ["services_used", "used_services", "subscribed_services", "active_services", "service_portfolio", "service portfolio", "services"],
    "predicted_services": ["predicted_next_services", "recommended_services", "next_best_services", "next best services", "unused_high_potential_services", "predicted_services"],
    "at_risk_services": ["at_risk_services", "focus_services", "services_needing_attention", "service_watchlist", "service_watch_list"],
    "segment": ["segment", "customer_segment", "customer segment", "region", "city", "state", "country", "location", "branch", "market", "industry", "category", "device", "primary_device", "primary device", "payment_method", "payment method", "preferred_genre", "preferred genre"],
    "spend": ["balance", "spend", "monthly_spend", "monthly spend", "monthly_bill", "monthly bill", "monthly_fee", "monthly fee", "monthly_revenue", "monthly revenue", "subscription_fee", "subscription fee", "bill_amount", "bill amount", "revenue", "amount", "payment", "mrr", "arr", "estimated_salary", "estimated salary"],
    "value": ["predicted_clv", "predicted clv", "customer_lifetime_value", "customer lifetime value", "clv", "lifetime_value", "lifetime value", "ltv", "total_revenue", "total revenue", "total_spend", "total spend"],
    "usage": ["usage", "usage_count", "usage count", "total_usage", "total usage", "total_usage_gb", "total usage gb", "data_usage_gb", "data usage gb", "data_usage", "data usage", "watch_time", "watch time", "watch_time_hours", "watch time hours", "viewing_hours", "viewing hours", "streaming_hours", "streaming hours", "content_hours", "content hours", "call_minutes", "call minutes", "minutes_used", "minutes used", "app_sessions", "app sessions", "num_transactions_monthly", "num transactions monthly", "transactions", "visits", "sessions", "orders", "logins", "login_count", "login count"],
    "active": ["is_active", "is active", "active", "status", "subscription_status", "subscription status", "account_status", "account status"],
    "churn": ["churn", "churned", "churn_status", "churn status", "churn_flag", "churn flag", "churn_label", "churn label", "cancelled", "canceled", "is_churned", "is churned"],
    "satisfaction": ["satisfaction", "satisfaction_score", "satisfaction score", "rating", "stars", "nps", "csat", "feedback_score", "feedback score", "average_rating", "average rating"],
    "tenure": ["tenure", "tenure_years", "tenure years", "tenure_months", "tenure months", "months_active", "months active", "customer_tenure", "customer tenure", "subscription_length", "subscription length", "subscription_length_months", "subscription length months", "months_subscribed", "months subscribed", "membership_duration", "membership duration", "plan_duration", "plan duration"],
    "support": ["support_calls", "support calls", "customer_support_calls", "customer support calls", "support_tickets", "support tickets", "complaints", "complaint_count", "complaint count"],
}

CANONICAL_KEYS = set(FIELD_ALIASES)

BANKING_SERVICE_CATALOG = [
    "Mobile Banking",
    "Internet Banking",
    "Bill Pay",
    "Fraud Alerts",
    "Credit Card",
    "Rewards Program",
    "Personal Loan",
    "Home Loan",
    "Car Loan",
    "Insurance",
    "Investment Account",
    "Fixed Deposit",
    "Recurring Deposit",
    "Wealth Advisory",
    "Premium Savings",
    "Retirement Plan",
    "Overdraft Protection",
    "Travel Card",
    "Gold Loan",
    "Student Account",
    "SME Banking",
    "Business Loan",
    "Payroll Services",
    "Forex Services",
]


def normalized_name(value: str) -> str:
    return value.strip().lower().replace("-", " ").replace("_", " ")


def loose_header_match(header: str, alias: str) -> bool:
    header_tokens = set(header.split())
    alias_tokens = alias.split()
    if len(alias_tokens) > 1:
        return all(token in header_tokens for token in alias_tokens)
    token = alias_tokens[0]
    return len(token) > 3 and token in header_tokens


def to_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        cleaned = str(value).replace("$", "").replace(",", "").strip()
        if cleaned == "":
            return default
        return float(cleaned)
    except ValueError:
        return default


def to_int(value: Any, default: int = 0) -> int:
    return int(to_float(value, default))


def to_bool(value: Any, default: int = 0) -> int:
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "active", "subscribed", "open", "current"}:
        return 1
    if text in {"0", "false", "no", "n", "inactive", "cancelled", "canceled", "closed", "churned"}:
        return 0
    return default


def money(value: float) -> str:
    if abs(value) >= 1_000_000:
        return f"${value / 1_000_000:.2f}M"
    if abs(value) >= 1_000:
        return f"${value / 1_000:.1f}k"
    return f"${value:,.0f}"


def percent(value: float) -> str:
    return f"{value * 100:.1f}%"


def safe_mean(rows: list[dict[str, Any]], key: str) -> float:
    if not rows:
        return 0.0
    return mean(row[key] for row in rows)


def rate(rows: list[dict[str, Any]], predicate) -> float:
    if not rows:
        return 0.0
    return sum(1 for row in rows if predicate(row)) / len(rows)


def display_name(value: str) -> str:
    return value.replace("_", " ").replace("-", " ").strip().title()


def split_multivalue(value: str) -> list[str]:
    if not value:
        return []
    normalized = str(value)
    for delimiter in ["|", ";", ","]:
        normalized = normalized.replace(delimiter, "|")
    return [part.strip() for part in normalized.split("|") if part.strip()]


def recommend_missing_services(row: dict[str, Any], services_used: list[str]) -> list[str]:
    used = set(services_used)
    candidates: list[tuple[float, str]] = []
    age = row["age"]
    balance = row["spend"]
    salary = row.get("extra_numeric", {}).get("estimated_salary", row["value"])
    usage = row["usage"]
    tenure = row["tenure"]
    support = row["support"]
    active = row["active"]
    satisfaction = row["satisfaction"]
    credit_hint = row.get("extra_numeric", {}).get("credit_score", 0)
    product_hint = row.get("extra_numeric", {}).get("num_products", 0)
    account_type = row.get("service", "Unknown service")

    for service in BANKING_SERVICE_CATALOG:
        if service in used:
            continue
        score = 0.0
        if service in {"Mobile Banking", "Internet Banking", "Bill Pay", "Fraud Alerts"}:
            score += 4 + usage / 18 + tenure / 30
        if service == "Credit Card":
            score += 4 + credit_hint / 230 + balance / 80_000
        if service in {"Rewards Program", "Travel Card"}:
            score += 2 + usage / 15 + (1 if active else 0)
        if service in {"Investment Account", "Wealth Advisory", "Premium Savings", "Fixed Deposit", "Recurring Deposit"}:
            score += balance / 45_000 + salary / 250_000 + tenure / 22
        if service in {"Personal Loan", "Car Loan", "Home Loan", "Gold Loan", "Overdraft Protection"}:
            score += credit_hint / 260 + salary / 260_000 + max(0, 48 - age) / 18
        if service == "Retirement Plan":
            score += max(0, age - 35) / 8 + salary / 300_000 + tenure / 24
        if service == "Student Account":
            score += 9 if age and age <= 26 else -2
        if service in {"SME Banking", "Business Loan", "Payroll Services", "Forex Services"}:
            score += 7 if account_type == "Business" else 0
            score += salary / 220_000 + usage / 16
        if service == "Insurance":
            score += age / 18 + salary / 350_000
        if support >= 4 and service in {"Mobile Banking", "Internet Banking"}:
            score -= 2
        if satisfaction and satisfaction >= 4 and service in {"Rewards Program", "Investment Account", "Travel Card"}:
            score += 2
        if product_hint:
            score += max(0, 4 - product_hint) * 0.6
        candidates.append((score, service))

    return [service for _, service in sorted(candidates, reverse=True)[:3]]


def infer_at_risk_services(row: dict[str, Any], services_used: list[str]) -> list[str]:
    if not services_used:
        return []
    risk_pool = []
    for service in services_used:
        score = 0.0
        if row["churn"] == "Yes":
            score += 3.5
        if row["active"] == 0:
            score += 2.5
        if row["support"] >= 3:
            score += row["support"] * 0.6
        if row["satisfaction"] and row["satisfaction"] <= 2.5:
            score += 2.5
        if service in {"Mobile Banking", "Internet Banking", "Bill Pay", "Fraud Alerts"} and row["support"] >= 2:
            score += 1.2
        if service in {"Credit Card", "Personal Loan", "Home Loan", "Car Loan"} and row.get("extra_numeric", {}).get("credit_score", 0) < 540:
            score += 1.1
        if service in {"Investment Account", "Wealth Advisory"} and row["usage"] < 10:
            score += 0.8
        risk_pool.append((score, service))

    risk_pool.sort(reverse=True)
    return [service for score, service in risk_pool if score >= 2.5][:2]


def find_fields(headers: list[str]) -> dict[str, str | None]:
    lookup = {normalized_name(header): header for header in headers}
    fields: dict[str, str | None] = {}
    for target, aliases in FIELD_ALIASES.items():
        fields[target] = None
        for alias in aliases:
            normalized = normalized_name(alias)
            if normalized in lookup:
                fields[target] = lookup[normalized]
                break
        if fields[target] is None:
            for normalized, original in lookup.items():
                if any(
                    loose_header_match(normalized, normalized_name(alias))
                    and not (
                        target == "service"
                        and normalized_name(alias) in {"plan", "subscription"}
                        and any(token in normalized.split() for token in {"duration", "length", "months"})
                    )
                    and not (
                        target == "active"
                        and normalized_name(alias) == "status"
                        and any(token in normalized.split() for token in {"churn", "cancelled", "canceled"})
                    )
                    for alias in aliases
                ):
                    fields[target] = original
                    break
    return fields


def infer_dynamic_fields(
    headers: list[str],
    raw_rows: list[dict[str, str]],
    fields: dict[str, str | None],
) -> dict[str, list[dict[str, Any]]]:
    mapped_columns = {column for column in fields.values() if column}
    candidates = [header for header in headers if header not in mapped_columns]
    dynamic_numeric: list[dict[str, Any]] = []
    dynamic_categorical: list[dict[str, Any]] = []

    for header in candidates:
        values = [str(row.get(header, "")).strip() for row in raw_rows if str(row.get(header, "")).strip()]
        if not values:
            continue

        numeric_values = []
        for value in values:
            cleaned = value.replace("$", "").replace(",", "")
            try:
                numeric_values.append(float(cleaned))
            except ValueError:
                pass

        if numeric_values and len(numeric_values) / len(values) >= 0.85:
            dynamic_numeric.append(
                {
                    "key": header,
                    "label": display_name(header),
                    "min": min(numeric_values),
                    "max": max(numeric_values),
                    "avg": mean(numeric_values),
                    "coverage": len(numeric_values) / max(len(raw_rows), 1),
                }
            )
            continue

        counts = Counter(values)
        unique_count = len(counts)
        if unique_count == len(values) and any(token in normalized_name(header).split() for token in {"id", "identifier"}):
            continue
        if unique_count <= 50 or unique_count <= max(10, len(values) * 0.20):
            dynamic_categorical.append(
                {
                    "key": header,
                    "label": display_name(header),
                    "options": [value for value, _ in counts.most_common(50)],
                    "unique": unique_count,
                    "coverage": len(values) / max(len(raw_rows), 1),
                }
            )

    return {
        "numeric": dynamic_numeric[:12],
        "categorical": dynamic_categorical[:12],
    }


def get_raw(row: dict[str, str], fields: dict[str, str | None], key: str, default: str = "") -> str:
    column = fields.get(key)
    if column is None:
        return default
    return row.get(column, default)


def focus_recommendations(row: dict[str, Any]) -> list[str]:
    recommendations: list[str] = []
    if row["churn"] == "Yes":
        recommendations.append("Retention focus")
    if row["active"] == 0:
        recommendations.append("Reactivation campaign")
    if row["satisfaction"] and row["satisfaction"] <= 2.5:
        recommendations.append("Improve service quality")
    if row["usage"] <= 2 and row["active"] == 1:
        recommendations.append("Increase adoption")
    if row["support"] >= 3:
        recommendations.append("Support pain follow-up")
    if row["support"] >= 5 and row["churn"] == "No":
        recommendations.append("Preventive churn outreach")
    if row["usage"] >= 20 and row["spend"] <= 50_000:
        recommendations.append("Upsell opportunity")
    if row["value"] >= 1_500_000 and row["churn"] == "Yes":
        recommendations.append("High-value save plan")
    if row["satisfaction"] >= 4 and row["usage"] >= 10:
        recommendations.append("Advocacy candidate")
    if row.get("at_risk_services"):
        recommendations.append("Service rescue needed")
    if row.get("predicted_services") and len(row.get("services_used", [])) <= 6:
        recommendations.append("Next best service offer")
    return recommendations or ["Maintain service"]


def parse_dataset(csv_text: str, source_name: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    reader = csv.DictReader(io.StringIO(csv_text))
    if not reader.fieldnames:
        raise ValueError("The CSV file has no headers.")

    fields = find_fields(reader.fieldnames)
    raw_rows = list(reader)
    dynamic_fields = infer_dynamic_fields(reader.fieldnames, raw_rows, fields)
    rows: list[dict[str, Any]] = []
    for index, raw in enumerate(raw_rows, start=1):
        service = get_raw(raw, fields, "service", "Unknown service") or "Unknown service"
        spend = to_float(get_raw(raw, fields, "spend"))
        value = to_float(get_raw(raw, fields, "value"), spend)
        active = to_bool(get_raw(raw, fields, "active", "1"), 1)
        churn_raw = get_raw(raw, fields, "churn", "")
        churn = "Yes" if to_bool(churn_raw, 0) == 1 else "No"
        if churn == "Yes" and fields.get("active") is None:
            active = 0
        if churn_raw == "" and active == 0:
            churn = "Yes"
        row = {
            "customer_id": get_raw(raw, fields, "customer_id", f"ROW_{index}") or f"ROW_{index}",
            "age": to_int(get_raw(raw, fields, "age"), 0),
            "gender": get_raw(raw, fields, "gender", "Unknown") or "Unknown",
            "service": service,
            "segment": get_raw(raw, fields, "segment", "General") or "General",
            "spend": spend,
            "value": value,
            "usage": to_float(get_raw(raw, fields, "usage")),
            "active": active,
            "churn": churn,
            "satisfaction": to_float(get_raw(raw, fields, "satisfaction")),
            "tenure": to_float(get_raw(raw, fields, "tenure")),
            "support": to_float(get_raw(raw, fields, "support")),
            "extra_numeric": {
                field["key"]: to_float(raw.get(field["key"], ""))
                for field in dynamic_fields["numeric"]
            },
            "extra_categorical": {
                field["key"]: str(raw.get(field["key"], "")).strip() or "Unknown"
                for field in dynamic_fields["categorical"]
            },
            "extra_display": {
                field["key"]: str(raw.get(field["key"], "")).strip()
                for field in [*dynamic_fields["categorical"][:4], *dynamic_fields["numeric"][:4]]
                if str(raw.get(field["key"], "")).strip()
            },
        }
        services_used = split_multivalue(get_raw(raw, fields, "services_used"))
        if not services_used:
            services_used = [service] if service and service != "Unknown service" else []
        predicted_services = split_multivalue(get_raw(raw, fields, "predicted_services"))
        if not predicted_services:
            predicted_services = recommend_missing_services(row, services_used)
        at_risk_services = split_multivalue(get_raw(raw, fields, "at_risk_services"))
        if not at_risk_services:
            at_risk_services = infer_at_risk_services(row, services_used)
        row["service"] = services_used[0] if services_used else service
        row["services_used"] = services_used
        row["predicted_services"] = predicted_services
        row["at_risk_services"] = at_risk_services
        row["recommendations"] = focus_recommendations(row)
        rows.append(row)

    profile = {
        "source": source_name,
        "rows": len(rows),
        "detected_fields": {key: value for key, value in fields.items() if value},
        "headers": reader.fieldnames,
        "dynamic_fields": dynamic_fields,
    }
    return rows, profile


def read_dataset(csv_path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    return parse_dataset(csv_path.read_text(encoding="utf-8"), csv_path.name)


def bin_label(value: float, bins: list[tuple[str, float, float]]) -> str:
    if value <= 0:
        return "Unknown"
    for label, low, high in bins:
        if low <= value <= high:
            return label
    return bins[-1][0]


def spend_bins(rows: list[dict[str, Any]]) -> list[tuple[str, float, float]]:
    max_spend = max((row["spend"] for row in rows), default=0)
    if max_spend <= 0:
        return [("Unknown", 0, math.inf)]
    step = max(1, math.ceil(max_spend / 5))
    bins = []
    start = 0
    for index in range(5):
        end = start + step
        label = f"{money(start)}-{money(end)}"
        bins.append((label, start, end))
        start = end
    bins.append((f"{money(start)}+", start, math.inf))
    return bins


def usage_bins(rows: list[dict[str, Any]]) -> list[tuple[str, float, float]]:
    max_usage = max((row["usage"] for row in rows), default=0)
    if max_usage <= 0:
        return [("Unknown", 0, math.inf)]
    step = max(1, math.ceil(max_usage / 5))
    bins = []
    start = 0
    for index in range(5):
        end = start + step
        bins.append((f"{start:.0f}-{end:.0f}", start, end))
        start = end
    bins.append((f"{start:.0f}+", start, math.inf))
    return bins


def grouped_metrics(
    rows: list[dict[str, Any]],
    labels: list[str],
    label_getter,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {label: [] for label in labels}
    for row in rows:
        grouped.setdefault(label_getter(row), []).append(row)

    return [
        {
            "label": label,
            "customers": len(items),
            "churn_rate": rate(items, lambda item: item["churn"] == "Yes"),
            "active_rate": rate(items, lambda item: item["active"] == 1),
            "liked_rate": rate(items, lambda item: item["satisfaction"] >= 4 or (item["active"] == 1 and item["churn"] == "No")),
            "avg_spend": safe_mean(items, "spend"),
            "avg_value": safe_mean(items, "value"),
            "avg_usage": safe_mean(items, "usage"),
            "avg_satisfaction": safe_mean(items, "satisfaction"),
            "avg_support": safe_mean(items, "support"),
        }
        for label, items in grouped.items()
    ]


def service_subscription_metrics(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    predicted_counter: Counter[str] = Counter()
    at_risk_counter: Counter[str] = Counter()

    for row in rows:
        services = row.get("services_used", [row["service"]])
        for service in services:
            grouped.setdefault(service, []).append(row)
        predicted_counter.update(row.get("predicted_services", []))
        at_risk_counter.update(row.get("at_risk_services", []))

    total_customers = len(rows) or 1
    metrics = []
    for service, items in grouped.items():
        subscribers = len(items)
        metrics.append(
            {
                "label": service,
                "customers": subscribers,
                "subscriber_share": subscribers / total_customers,
                "churn_rate": rate(items, lambda item: item["churn"] == "Yes"),
                "active_rate": rate(items, lambda item: item["active"] == 1),
                "liked_rate": rate(items, lambda item: item["satisfaction"] >= 4 or (item["active"] == 1 and item["churn"] == "No")),
                "avg_spend": safe_mean(items, "spend"),
                "avg_value": safe_mean(items, "value"),
                "avg_usage": safe_mean(items, "usage"),
                "avg_satisfaction": safe_mean(items, "satisfaction"),
                "avg_support": safe_mean(items, "support"),
                "attention_count": at_risk_counter[service],
                "attention_rate": at_risk_counter[service] / subscribers if subscribers else 0.0,
                "predicted_count": predicted_counter[service],
                "predicted_rate": predicted_counter[service] / total_customers,
            }
        )
    return sorted(metrics, key=lambda row: row["customers"], reverse=True)


def recommendation_metrics(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        for recommendation in row["recommendations"]:
            grouped.setdefault(recommendation, []).append(row)

    detail = []
    for recommendation, items in grouped.items():
        detail.append(
            {
                "label": recommendation,
                "customers": len(items),
                "avg_spend": safe_mean(items, "spend"),
                "avg_value": safe_mean(items, "value"),
                "avg_usage": safe_mean(items, "usage"),
                "avg_support": safe_mean(items, "support"),
                "avg_satisfaction": safe_mean(items, "satisfaction"),
                "churn_rate": rate(items, lambda item: item["churn"] == "Yes"),
                "active_rate": rate(items, lambda item: item["active"] == 1),
            }
        )
    return sorted(detail, key=lambda row: row["customers"], reverse=True)


def health_funnel(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    avg_usage = safe_mean(rows, "usage")
    steps = [
        ("All records", lambda row: True),
        ("Active", lambda row: row["active"] == 1),
        ("Liked", lambda row: row["satisfaction"] >= 4 or (row["active"] == 1 and row["churn"] == "No")),
        ("High usage", lambda row: row["usage"] >= avg_usage if avg_usage else row["usage"] > 0),
        ("Needs focus", lambda row: row["churn"] == "Yes" or row["active"] == 0 or (row["satisfaction"] and row["satisfaction"] <= 2.5) or row["support"] >= 3),
    ]
    total = len(rows) or 1
    funnel = []
    for label, predicate in steps:
        count = sum(1 for row in rows if predicate(row))
        funnel.append({"label": label, "customers": count, "rate": count / total})
    return funnel


def health_breakdown(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    labels = ["Healthy", "Watch", "Needs focus"]
    grouped: dict[str, list[dict[str, Any]]] = {label: [] for label in labels}
    for row in rows:
        if row["churn"] == "Yes" or row["active"] == 0 or (row["satisfaction"] and row["satisfaction"] <= 2.5) or row["support"] >= 3:
            grouped["Needs focus"].append(row)
        elif row["usage"] <= 2:
            grouped["Watch"].append(row)
        else:
            grouped["Healthy"].append(row)
    return [
        {
            "label": label,
            "customers": len(items),
            "avg_spend": safe_mean(items, "spend"),
            "avg_usage": safe_mean(items, "usage"),
            "avg_support": safe_mean(items, "support"),
            "churn_rate": rate(items, lambda item: item["churn"] == "Yes"),
            "active_rate": rate(items, lambda item: item["active"] == 1),
            "liked_rate": rate(items, lambda item: item["satisfaction"] >= 4 or (item["active"] == 1 and item["churn"] == "No")),
        }
        for label, items in grouped.items()
    ]


def age_service_matrix(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    top_services = [service for service, _ in Counter(service for row in rows for service in row.get("services_used", [row["service"]])).most_common(8)]
    top_service_set = set(top_services)
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = {
        service: {label: [] for label, _, _ in AGE_BINS}
        for service in top_services
    }
    for row in rows:
        for service in row.get("services_used", [row["service"]]):
            if service in top_service_set:
                grouped[service][bin_label(row["age"], AGE_BINS)].append(row)

    matrix = []
    for service in top_services:
        cells = []
        for label, _, _ in AGE_BINS:
            items = grouped[service][label]
            cells.append(
                {
                    "label": label,
                    "customers": len(items),
                    "churn_rate": rate(items, lambda row: row["churn"] == "Yes"),
                    "active_rate": rate(items, lambda row: row["active"] == 1),
                    "liked_rate": rate(items, lambda row: row["satisfaction"] >= 4 or (row["active"] == 1 and row["churn"] == "No")),
                    "avg_usage": safe_mean(items, "usage"),
                }
            )
        matrix.append({"service": service, "total": sum(len(grouped[service][label]) for label, _, _ in AGE_BINS), "cells": cells})
    return matrix


def count_rows(rows: list[dict[str, Any]], label: str, value_getter) -> dict[str, Any]:
    counts = Counter(value_getter(row) for row in rows)
    total = len(rows) or 1
    return {
        "title": label,
        "total": len(rows),
        "slices": [
            {
                "label": str(value),
                "customers": count,
                "rate": count / total,
            }
            for value, count in counts.most_common(12)
        ],
    }


def count_multivalue_rows(rows: list[dict[str, Any]], label: str, values_getter) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    total = 0
    for row in rows:
        values = values_getter(row)
        counts.update(values)
        total += len(values)
    total = total or 1
    return {
        "title": label,
        "total": total,
        "slices": [
            {
                "label": str(value),
                "customers": count,
                "rate": count / total,
            }
            for value, count in counts.most_common(12)
        ],
    }


def histogram_rows(
    rows: list[dict[str, Any]],
    title: str,
    value_getter,
    buckets: int = 8,
) -> dict[str, Any]:
    values = [value_getter(row) for row in rows]
    values = [value for value in values if isinstance(value, (int, float))]
    if not values:
        return {"title": title, "bars": []}

    low = min(values)
    high = max(values)
    total = len(values)
    average = mean(values)
    if low == high:
        return {
            "title": title,
            "total": total,
            "min": low,
            "max": high,
            "avg": average,
            "bars": [{"label": f"{low:.1f}", "customers": total, "rate": 1.0, "start": low, "end": high}],
        }

    step = (high - low) / buckets
    bars = []
    for index in range(buckets):
        start = low + step * index
        end = start + step
        if index == buckets - 1:
            count = sum(start <= value <= end for value in values)
        else:
            count = sum(start <= value < end for value in values)
        bars.append(
            {
                "label": f"{start:.1f}-{end:.1f}",
                "customers": count,
                "rate": count / total,
                "start": start,
                "end": end,
            }
        )
    return {"title": title, "total": total, "min": low, "max": high, "avg": average, "bars": bars}


def scatter_rows(
    rows: list[dict[str, Any]],
    title: str,
    x_label: str,
    y_label: str,
    x_getter,
    y_getter,
    max_points: int = 240,
) -> dict[str, Any]:
    if not rows:
        return {"title": title, "x_label": x_label, "y_label": y_label, "points": []}

    step = max(1, len(rows) // max_points)
    sampled = rows[::step][:max_points]
    points = []
    for row in sampled:
        x_value = x_getter(row)
        y_value = y_getter(row)
        if not isinstance(x_value, (int, float)) or not isinstance(y_value, (int, float)):
            continue
        points.append(
            {
                "x": x_value,
                "y": y_value,
                "service": row["service"],
                "customer_id": row["customer_id"],
                "segment": row["segment"],
                "churn": row["churn"],
                "active": "Active" if row["active"] else "Inactive",
                "satisfaction": row["satisfaction"],
                "support": row["support"],
            }
        )
    if not points:
        return {"title": title, "x_label": x_label, "y_label": y_label, "points": []}
    xs = [point["x"] for point in points]
    ys = [point["y"] for point in points]
    return {
        "title": title,
        "x_label": x_label,
        "y_label": y_label,
        "count": len(points),
        "x_min": min(xs),
        "x_max": max(xs),
        "y_min": min(ys),
        "y_max": max(ys),
        "avg_x": mean(xs),
        "avg_y": mean(ys),
        "points": points,
    }


def chart_gallery(rows: list[dict[str, Any]], profile: dict[str, Any]) -> dict[str, Any]:
    donuts = [
        count_multivalue_rows(rows, "Service subscriber mix", lambda row: row.get("services_used", [row["service"]])),
        count_multivalue_rows(rows, "Predicted next-service mix", lambda row: row.get("predicted_services", [])),
        count_multivalue_rows(rows, "At-risk service mix", lambda row: row.get("at_risk_services", [])),
        count_rows(rows, "Churn mix", lambda row: row["churn"]),
        count_rows(rows, "Active mix", lambda row: "Active" if row["active"] else "Inactive"),
        count_rows(rows, "Segment mix", lambda row: row["segment"]),
    ]
    if any(row["gender"] != "Unknown" for row in rows):
        donuts.append(count_rows(rows, "Audience mix", lambda row: row["gender"]))

    for field in profile.get("dynamic_fields", {}).get("categorical", [])[:6]:
        donuts.append(
            count_rows(
                rows,
                f"{field['label']} mix",
                lambda row, field=field: row.get("extra_categorical", {}).get(field["key"], "Unknown"),
            )
        )

    histograms = [
        histogram_rows(rows, "Spend distribution", lambda row: row["spend"]),
        histogram_rows(rows, "Usage distribution", lambda row: row["usage"]),
        histogram_rows(rows, "Tenure distribution", lambda row: row["tenure"]),
        histogram_rows(rows, "Support distribution", lambda row: row["support"]),
    ]
    if any(row["satisfaction"] for row in rows):
        histograms.append(histogram_rows(rows, "Satisfaction distribution", lambda row: row["satisfaction"]))
    for field in profile.get("dynamic_fields", {}).get("numeric", [])[:6]:
        histograms.append(
            histogram_rows(
                rows,
                f"{field['label']} distribution",
                lambda row, field=field: row.get("extra_numeric", {}).get(field["key"], 0),
            )
        )

    scatters = [
        scatter_rows(rows, "Usage vs spend", "Usage", "Spend", lambda row: row["usage"], lambda row: row["spend"]),
        scatter_rows(rows, "Support vs satisfaction", "Support", "Satisfaction", lambda row: row["support"], lambda row: row["satisfaction"]),
        scatter_rows(rows, "Tenure vs usage", "Tenure", "Usage", lambda row: row["tenure"], lambda row: row["usage"]),
    ]
    for field in profile.get("dynamic_fields", {}).get("numeric", [])[:3]:
        scatters.append(
            scatter_rows(
                rows,
                f"{field['label']} vs usage",
                field["label"],
                "Usage",
                lambda row, field=field: row.get("extra_numeric", {}).get(field["key"], 0),
                lambda row: row["usage"],
            )
        )

    return {
        "donuts": [chart for chart in donuts if chart["slices"]],
        "histograms": [chart for chart in histograms if chart["bars"]],
        "scatters": [chart for chart in scatters if chart["points"]],
    }


def dynamic_numeric_summary(
    rows: list[dict[str, Any]],
    profile: dict[str, Any],
) -> list[dict[str, Any]]:
    summaries = []
    for field in profile.get("dynamic_fields", {}).get("numeric", [])[:12]:
        values = [row.get("extra_numeric", {}).get(field["key"], 0) for row in rows]
        if not values:
            continue
        summaries.append(
            {
                "key": field["key"],
                "label": field["label"],
                "avg": mean(values),
                "min": min(values),
                "max": max(values),
                "records": len(values),
                "coverage": field["coverage"],
            }
        )
    return summaries


def dynamic_categorical_summary(
    rows: list[dict[str, Any]],
    profile: dict[str, Any],
) -> list[dict[str, Any]]:
    summaries = []
    for field in profile.get("dynamic_fields", {}).get("categorical", [])[:12]:
        grouped: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            value = row.get("extra_categorical", {}).get(field["key"], "Unknown")
            grouped.setdefault(value, []).append(row)
        bars = []
        for value, items in sorted(grouped.items(), key=lambda item: len(item[1]), reverse=True)[:12]:
            bars.append(
                {
                    "label": value,
                    "customers": len(items),
                    "churn_rate": rate(items, lambda row: row["churn"] == "Yes"),
                    "active_rate": rate(items, lambda row: row["active"] == 1),
                    "avg_usage": safe_mean(items, "usage"),
                    "avg_spend": safe_mean(items, "spend"),
                }
            )
        summaries.append(
            {
                "key": field["key"],
                "label": field["label"],
                "unique": field["unique"],
                "coverage": field["coverage"],
                "bars": bars,
            }
        )
    return summaries


def get_first(query: dict[str, list[str]], key: str, default: str) -> str:
    return query.get(key, [default])[0]


def get_float(query: dict[str, list[str]], key: str, default: float) -> float:
    try:
        return float(get_first(query, key, str(default)))
    except ValueError:
        return default


def customer_matches(
    row: dict[str, Any],
    query: dict[str, list[str]],
    profile: dict[str, Any] | None = None,
) -> bool:
    age_min = get_float(query, "age_min", 0)
    age_max = get_float(query, "age_max", 120)
    spend_min = get_float(query, "spend_min", 0)
    spend_max = get_float(query, "spend_max", math.inf)
    service = get_first(query, "service", "All")
    recommendation = get_first(query, "recommendation", "All")
    churn = get_first(query, "churn", "All")
    active = get_first(query, "active", "All")
    search = get_first(query, "search", "").strip().lower()

    if row["age"] and not age_min <= row["age"] <= age_max:
        return False
    if not spend_min <= row["spend"] <= spend_max:
        return False
    if service != "All" and service not in row.get("services_used", [row["service"]]):
        return False
    if recommendation != "All" and recommendation not in row["recommendations"]:
        return False
    if churn != "All" and row["churn"] != churn:
        return False
    if active != "All" and row["active"] != int(active):
        return False
    if search:
        haystack = " ".join(
            [
                row["customer_id"],
                row["gender"],
                row["service"],
                " ".join(row.get("services_used", [])),
                " ".join(row.get("predicted_services", [])),
                " ".join(row.get("at_risk_services", [])),
                row["segment"],
                row["churn"],
                " ".join(row["recommendations"]),
                " ".join(str(value) for value in row.get("extra_display", {}).values()),
            ]
        ).lower()
        if search not in haystack:
            return False
    if profile:
        for index, field in enumerate(profile.get("dynamic_fields", {}).get("categorical", [])[:8]):
            selected = get_first(query, f"dyn_cat_{index}", "All")
            if selected != "All" and row.get("extra_categorical", {}).get(field["key"], "Unknown") != selected:
                return False
        for index, field in enumerate(profile.get("dynamic_fields", {}).get("numeric", [])[:4]):
            value = row.get("extra_numeric", {}).get(field["key"], 0)
            minimum = get_float(query, f"dyn_num_min_{index}", field["min"])
            maximum = get_float(query, f"dyn_num_max_{index}", field["max"])
            if not minimum <= value <= maximum:
                return False
    return True


def build_options(rows: list[dict[str, Any]], profile: dict[str, Any]) -> dict[str, Any]:
    recommendations = sorted({rec for row in rows for rec in row["recommendations"]})
    ages = [row["age"] for row in rows if row["age"] > 0]
    services = sorted({service for row in rows for service in row.get("services_used", [row["service"]])})
    return {
        "source": profile["source"],
        "rows": profile["rows"],
        "detected_fields": profile["detected_fields"],
        "services": ["All"] + services,
        "recommendations": ["All"] + recommendations,
        "dynamic_categorical": [
            {
                "key": field["key"],
                "label": field["label"],
                "options": ["All", *field["options"]],
                "unique": field["unique"],
                "coverage": field["coverage"],
            }
            for field in profile.get("dynamic_fields", {}).get("categorical", [])[:8]
        ],
        "dynamic_numeric": [
            {
                "key": field["key"],
                "label": field["label"],
                "min": field["min"],
                "max": field["max"],
                "avg": field["avg"],
                "coverage": field["coverage"],
            }
            for field in profile.get("dynamic_fields", {}).get("numeric", [])[:4]
        ],
        "age_min": min(ages, default=0),
        "age_max": max(ages, default=100),
        "spend_min": 0,
        "spend_max": math.ceil(max((row["spend"] for row in rows), default=0)),
    }


def serialize_customer(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "customer_id": row["customer_id"],
        "age": row["age"] or "Unknown",
        "gender": row["gender"],
        "service": row["service"],
        "segment": row["segment"],
        "spend": money(row["spend"]),
        "value": money(row["value"]),
        "usage": f"{row['usage']:.1f}",
        "active": "Yes" if row["active"] else "No",
        "churn": row["churn"],
        "satisfaction": f"{row['satisfaction']:.1f}" if row["satisfaction"] else "Unknown",
        "tenure": f"{row['tenure']:.1f}" if row["tenure"] else "Unknown",
        "support": f"{row['support']:.1f}" if row["support"] else "0.0",
        "services_used": ", ".join(row.get("services_used", [])) or "None",
        "predicted_services": ", ".join(row.get("predicted_services", [])) or "None",
        "at_risk_services": ", ".join(row.get("at_risk_services", [])) or "None",
        "dataset_fields": " | ".join(
            f"{display_name(key)}: {value}"
            for key, value in row.get("extra_display", {}).items()
        ) or "None",
        "recommendations": ", ".join(row["recommendations"]),
    }


def service_scorecards(grouped_services: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    focus_cards = []
    liked_cards = []
    for service in grouped_services:
        customers = service["customers"]
        if customers == 0:
            continue
        focus_score = (
            service["churn_rate"] * 0.28
            + (1 - service["active_rate"]) * 0.14
            + max(0, 1 - service["liked_rate"]) * 0.14
            + min(service["avg_support"] / 10, 1) * 0.12
            + min(service.get("attention_rate", 0), 1) * 0.20
            + min(service.get("predicted_rate", 0) * 4, 1) * 0.12
        )
        focus_cards.append(
            {
                "service": service["label"],
                "score": focus_score,
                "customers": customers,
                "churn_rate": service["churn_rate"],
                "active_rate": service["active_rate"],
                "avg_usage": service["avg_usage"],
                "avg_support": service["avg_support"],
                "avg_spend": service["avg_spend"],
                "attention_rate": service.get("attention_rate", 0),
                "predicted_count": service.get("predicted_count", 0),
                "reason": "Service complaints and churn pressure" if service.get("attention_rate", 0) >= 0.18 else ("High unmet demand" if service.get("predicted_count", 0) >= max(100, service["customers"] * 0.08) else ("High churn/inactivity" if service["churn_rate"] >= 0.25 else "Adoption can improve")),
            }
        )
        liked_cards.append(
            {
                "service": service["label"],
                "score": service["liked_rate"],
                "customers": customers,
                "liked_rate": service["liked_rate"],
                "active_rate": service["active_rate"],
                "avg_usage": service["avg_usage"],
                "avg_support": service["avg_support"],
                "avg_spend": service["avg_spend"],
                "predicted_count": service.get("predicted_count", 0),
                "reason": "Strong satisfaction/adoption",
            }
        )
    return (
        sorted(focus_cards, key=lambda row: row["score"], reverse=True)[:8],
        sorted(liked_cards, key=lambda row: row["score"], reverse=True)[:8],
    )


def insight_cards(filtered: list[dict[str, Any]], service_groups: list[dict[str, Any]]) -> list[dict[str, str]]:
    if not filtered:
        return [{"title": "No matching data", "body": "Relax the filters to bring records back into the dashboard."}]

    focus_services, liked_services = service_scorecards(service_groups)
    top_focus = focus_services[0] if focus_services else None
    top_liked = liked_services[0] if liked_services else None
    top_support = max(service_groups, key=lambda row: row["avg_support"], default=None)
    top_demand = max(service_groups, key=lambda row: row.get("predicted_count", 0), default=None)
    most_common_rec = Counter(rec for row in filtered for rec in row["recommendations"]).most_common(1)
    top_segment = Counter(row["segment"] for row in filtered).most_common(1)

    insights = []
    if top_focus:
        insights.append(
            {
                "title": f"Focus on {top_focus['service']}",
                "body": f"{percent(top_focus['churn_rate'])} churn, {percent(top_focus['active_rate'])} active, {top_focus['customers']:,} records.",
            }
        )
    if top_liked:
        insights.append(
            {
                "title": f"{top_liked['service']} is performing well",
                "body": f"{percent(top_liked['liked_rate'])} liked rate with {top_liked['avg_usage']:.1f} average usage.",
            }
        )
    if most_common_rec:
        insights.append(
            {
                "title": f"Top action: {most_common_rec[0][0]}",
                "body": f"{most_common_rec[0][1]:,} records currently fall into this action queue.",
            }
        )
    if top_support and top_support["avg_support"] > 0:
        insights.append(
            {
                "title": f"Support pressure: {top_support['label']}",
                "body": f"{top_support['avg_support']:.1f} average support calls/tickets in this service group.",
            }
        )
    if top_demand and top_demand.get("predicted_count", 0) > 0:
        insights.append(
            {
                "title": f"Demand gap: {top_demand['label']}",
                "body": f"{top_demand['predicted_count']:,} customers are predicted to need this service next.",
            }
        )
    if top_segment:
        insights.append(
            {
                "title": f"Largest segment: {top_segment[0][0]}",
                "body": f"{top_segment[0][1]:,} records are in this filtered segment.",
            }
        )
    return insights


def build_summary(
    rows: list[dict[str, Any]],
    query: dict[str, list[str]],
    profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    profile = profile or {"dynamic_fields": {"numeric": [], "categorical": []}}
    filtered = [row for row in rows if customer_matches(row, query, profile)]
    rec_counter: Counter[str] = Counter()
    for row in filtered:
        rec_counter.update(row["recommendations"])

    age_labels = [label for label, _, _ in AGE_BINS]
    current_spend_bins = spend_bins(rows)
    current_usage_bins = usage_bins(rows)
    segment_labels = sorted({row["segment"] for row in rows})[:12]
    gender_labels = sorted({row["gender"] for row in rows})
    sorted_customers = sorted(
        filtered,
        key=lambda row: (
            row["churn"] != "Yes",
            row["satisfaction"] if row["satisfaction"] else 5,
            -row["value"],
        ),
    )

    service_groups = service_subscription_metrics(filtered)
    focus_services, liked_services = service_scorecards(service_groups)

    return {
        "metrics": [
            {"label": "Records visible", "value": f"{len(filtered):,}", "note": "After current filters"},
            {"label": "Avg spend", "value": money(safe_mean(filtered, "spend")), "note": "Revenue or balance column"},
            {"label": "Avg value", "value": money(safe_mean(filtered, "value")), "note": "CLV, LTV, or spend fallback"},
            {"label": "Avg usage", "value": f"{safe_mean(filtered, 'usage'):.1f}", "note": "Transactions, visits, sessions, or usage"},
            {"label": "Avg support calls", "value": f"{safe_mean(filtered, 'support'):.1f}", "note": "Support tickets, calls, or complaints"},
            {"label": "Liked services", "value": percent(rate(filtered, lambda row: row["satisfaction"] >= 4 or (row["active"] == 1 and row["churn"] == "No"))), "note": "Satisfied or active non-churned"},
            {"label": "Needs focus", "value": percent(rate(filtered, lambda row: row["churn"] == "Yes" or row["active"] == 0 or (row["satisfaction"] and row["satisfaction"] <= 2.5) or row["support"] >= 3)), "note": "Churned, inactive, low satisfaction, or support pain"},
        ],
        "age": grouped_metrics(filtered, age_labels, lambda row: bin_label(row["age"], AGE_BINS)),
        "spend": grouped_metrics(filtered, [label for label, _, _ in current_spend_bins], lambda row: bin_label(row["spend"], current_spend_bins)),
        "usage": grouped_metrics(filtered, [label for label, _, _ in current_usage_bins], lambda row: bin_label(row["usage"], current_usage_bins)),
        "services": service_groups,
        "segments": grouped_metrics(filtered, segment_labels, lambda row: row["segment"] if row["segment"] in segment_labels else "Other"),
        "gender": grouped_metrics(filtered, gender_labels, lambda row: row["gender"]),
        "health": health_breakdown(filtered),
        "funnel": health_funnel(filtered),
        "insights": insight_cards(filtered, service_groups),
        "focus_services": focus_services,
        "liked_services": liked_services,
        "recommendations": [{"label": label, "customers": count} for label, count in rec_counter.most_common()],
        "recommendation_detail": recommendation_metrics(filtered),
        "age_service_matrix": age_service_matrix(filtered),
        "dynamic_numeric": dynamic_numeric_summary(filtered, profile),
        "dynamic_categorical": dynamic_categorical_summary(filtered, profile),
        "chart_gallery": chart_gallery(filtered, profile),
        "customers": [serialize_customer(row) for row in sorted_customers[:300]],
    }


INDEX_HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>General Service Provider Dashboard</title>
  <style>
    :root {
      --bg: #f3f6fa;
      --panel: #ffffff;
      --panel-soft: #f8fafc;
      --text: #172033;
      --muted: #5e6a7e;
      --line: #dce3ee;
      --blue: #2364aa;
      --green: #2a9d8f;
      --red: #d62828;
      --gold: #e9c46a;
      --orange: #f77f00;
      --shadow: 0 10px 28px rgba(23, 32, 51, 0.08);
    }
    * { box-sizing: border-box; }
    body { margin: 0; background: var(--bg); color: var(--text); font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
    .app { display: grid; grid-template-columns: 340px minmax(0, 1fr); min-height: 100vh; }
    aside { position: sticky; top: 0; height: 100vh; overflow: auto; padding: 24px; background: #122033; color: #fff; }
    aside h1 { margin: 0 0 8px; font-size: 1.55rem; line-height: 1.08; }
    aside p { margin: 0 0 20px; color: rgba(255,255,255,0.72); font-size: 0.9rem; }
    .filter { display: grid; gap: 8px; margin: 15px 0; }
    label { color: rgba(255,255,255,0.78); font-size: 0.78rem; text-transform: uppercase; }
    input, select, button { width: 100%; border: 1px solid rgba(255,255,255,0.20); border-radius: 8px; padding: 10px 12px; background: rgba(255,255,255,0.08); color: #fff; font: inherit; }
    input::placeholder { color: rgba(255,255,255,0.48); }
    option { color: #172033; }
    button { margin-top: 8px; cursor: pointer; background: #fff; color: #122033; font-weight: 800; }
    .hint { padding: 12px; border: 1px solid rgba(255,255,255,0.18); border-radius: 8px; color: rgba(255,255,255,0.74); font-size: 0.82rem; line-height: 1.4; }
    main { padding: 28px; }
    .topbar { display: flex; justify-content: space-between; gap: 16px; align-items: end; margin-bottom: 18px; }
    .topbar h2 { margin: 0 0 6px; font-size: 2rem; line-height: 1.1; }
    .topbar p, .status { margin: 0; color: var(--muted); }
    .status { text-align: right; font-size: 0.9rem; }
    .tabs { display: flex; flex-wrap: wrap; gap: 10px; margin: 0 0 18px; }
    .tab {
      width: auto;
      border: 1px solid var(--line);
      background: var(--panel);
      color: var(--text);
      box-shadow: var(--shadow);
      padding: 10px 14px;
    }
    .tab.active { background: #122033; color: #fff; }
    .view { display: none; }
    .view.active { display: block; }
    .metrics { display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 14px; margin-bottom: 18px; }
    .metric, .panel { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; box-shadow: var(--shadow); }
    .metric { padding: 16px; }
    .metric span { display: block; color: var(--muted); font-size: 0.8rem; }
    .metric strong { display: block; margin: 8px 0; font-size: 1.35rem; }
    .grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 18px; }
    .panel { padding: 20px; overflow: hidden; }
    .wide { grid-column: 1 / -1; }
    h3 { margin: 0 0 16px; font-size: 1rem; }
    .bar-row, .stack-row { display: grid; grid-template-columns: 112px minmax(0, 1fr) 86px; gap: 10px; align-items: start; margin: 12px 0; }
    .stack-row { grid-template-columns: 112px minmax(0, 1fr); }
    .label { color: var(--muted); font-size: 0.85rem; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .bar-main, .stack-main { display: grid; gap: 6px; }
    .track { height: 17px; background: #edf2f7; border-radius: 8px; overflow: hidden; }
    .fill { height: 100%; border-radius: 8px; background: var(--blue); transition: width 0.2s ease; }
    .value { text-align: right; color: var(--muted); font-size: 0.82rem; }
    .stack-track { display: flex; height: 17px; background: #edf2f7; border-radius: 8px; overflow: hidden; }
    .bar-detail, .stack-meta, .chart-meta, .scatter-legend { display: flex; flex-wrap: wrap; gap: 6px; }
    .chart-meta, .scatter-legend { margin-bottom: 12px; }
    .bar-detail span, .stack-meta span, .chart-meta span, .scatter-legend span {
      display: inline-flex;
      align-items: center;
      border-radius: 8px;
      padding: 3px 7px;
      background: #edf2f7;
      color: var(--muted);
      font-size: 0.72rem;
      line-height: 1.2;
    }
    .legend { display: flex; flex-wrap: wrap; gap: 12px; color: var(--muted); font-size: 0.78rem; margin-bottom: 12px; }
    .legend i { display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 5px; }
    .scatter-legend i { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 6px; }
    .recommendations { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; }
    .rec { border: 1px solid var(--line); border-radius: 8px; padding: 14px; background: var(--panel-soft); }
    .rec strong, .rec span { display: block; }
    .rec span { margin-top: 6px; color: var(--muted); }
    .insights, .service-cards, .schema-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 14px; margin-bottom: 18px; }
    .insight, .service-card, .schema-card {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      box-shadow: var(--shadow);
      padding: 16px;
    }
    .insight strong, .service-card strong, .schema-card strong { display: block; margin-bottom: 8px; }
    .insight span, .service-card span, .schema-card span { color: var(--muted); font-size: 0.86rem; }
    .score { display: flex; align-items: center; gap: 10px; margin-top: 12px; color: var(--muted); font-size: 0.82rem; }
    .pill { display: inline-flex; align-items: center; border-radius: 8px; padding: 5px 8px; background: #edf2f7; color: var(--text); font-weight: 700; font-size: 0.78rem; }
    .toolbar { display: flex; flex-wrap: wrap; gap: 10px; justify-content: space-between; align-items: center; margin-bottom: 14px; }
    .secondary-button { width: auto; background: #122033; color: #fff; border-color: #122033; }
    .matrix { display: grid; gap: 10px; }
    .matrix-row { display: grid; grid-template-columns: 160px repeat(6, minmax(62px, 1fr)); gap: 8px; align-items: stretch; }
    .matrix-label, .matrix-cell {
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 10px;
      background: var(--panel-soft);
      font-size: 0.82rem;
    }
    .matrix-cell { background: rgba(35, 100, 170, var(--alpha)); color: #102033; }
    .matrix-cell strong, .matrix-cell span { display: block; }
    .matrix-cell span { margin-top: 4px; color: var(--muted); font-size: 0.76rem; }
    .chart-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 18px; margin-bottom: 18px; }
    .donut-card, .scatter-card { min-height: 320px; }
    .donut-wrap { display: grid; grid-template-columns: 138px minmax(0, 1fr); gap: 18px; align-items: center; }
    .donut-svg {
      width: 138px;
      height: 138px;
    }
    .donut-base { fill: none; stroke: #edf2f7; stroke-width: 22; }
    .donut-segment {
      fill: none;
      stroke-width: 22;
      stroke-linecap: butt;
      transition: opacity 0.15s ease, stroke-width 0.15s ease;
      transform: rotate(-90deg);
      transform-origin: 70px 70px;
    }
    .donut-segment:hover { opacity: 0.86; stroke-width: 24; }
    .donut-center-value { font-size: 0.9rem; font-weight: 800; fill: var(--text); text-anchor: middle; }
    .donut-center-note { font-size: 0.66rem; fill: var(--muted); text-anchor: middle; }
    .slice-list { display: grid; gap: 7px; color: var(--muted); font-size: 0.82rem; }
    .slice-list span { display: flex; align-items: center; gap: 7px; padding: 4px 0; }
    .slice-list i { width: 10px; height: 10px; border-radius: 3px; display: inline-block; }
    .histogram { display: flex; align-items: end; gap: 8px; height: 220px; padding-top: 12px; }
    .hist-bar { flex: 1; min-width: 20px; display: grid; align-items: end; gap: 8px; height: 100%; }
    .hist-fill { background: var(--blue); border-radius: 8px 8px 0 0; min-height: 4px; }
    .hist-label { color: var(--muted); font-size: 0.68rem; transform: rotate(-35deg); transform-origin: top left; white-space: nowrap; }
    .scatter {
      position: relative;
      height: 260px;
      border-left: 1px solid var(--line);
      border-bottom: 1px solid var(--line);
      background: linear-gradient(#edf2f7 1px, transparent 1px), linear-gradient(90deg, #edf2f7 1px, transparent 1px);
      background-size: 25% 25%;
      border-radius: 8px;
      overflow: hidden;
    }
    .dot {
      position: absolute;
      width: 8px;
      height: 8px;
      border-radius: 50%;
      transform: translate(-50%, 50%);
      background: var(--green);
      border: 1px solid #fff;
      transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    .dot:hover { transform: translate(-50%, 50%) scale(1.35); box-shadow: 0 0 0 4px rgba(35, 100, 170, 0.10); }
    .dot.churned { background: var(--red); }
    .axis-note { display: flex; justify-content: space-between; color: var(--muted); font-size: 0.76rem; margin-top: 8px; }
    [data-tooltip] { cursor: help; }
    .chart-tooltip {
      position: fixed;
      left: 0;
      top: 0;
      z-index: 50;
      max-width: 300px;
      padding: 12px;
      border-radius: 8px;
      background: rgba(18, 32, 51, 0.96);
      color: #fff;
      box-shadow: 0 18px 40px rgba(18, 32, 51, 0.28);
      font-size: 0.8rem;
      line-height: 1.35;
      opacity: 0;
      visibility: hidden;
      pointer-events: none;
      transform: translate3d(0, 0, 0);
      transition: opacity 0.12s ease;
    }
    .chart-tooltip.visible { opacity: 1; visibility: visible; }
    .tip-title { font-weight: 800; margin-bottom: 8px; }
    .tip-row { display: flex; justify-content: space-between; gap: 14px; margin: 5px 0; }
    .tip-row span { color: rgba(255, 255, 255, 0.72); }
    .tip-row strong { color: #fff; font-weight: 700; text-align: right; }
    .tip-footer { margin-top: 8px; color: rgba(255, 255, 255, 0.75); font-size: 0.75rem; }
    .table-wrap { overflow-x: auto; }
    table { width: 100%; min-width: 1120px; border-collapse: collapse; }
    th, td { border-bottom: 1px solid var(--line); padding: 11px 10px; text-align: left; vertical-align: top; font-size: 0.85rem; }
    th { color: var(--muted); text-transform: uppercase; font-size: 0.75rem; }
    @media (max-width: 1180px) { .app { grid-template-columns: 1fr; } aside { position: static; height: auto; } .metrics { grid-template-columns: repeat(3, minmax(0, 1fr)); } .recommendations, .insights, .service-cards, .schema-grid, .chart-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
    @media (max-width: 760px) { main { padding: 18px; } .topbar { display: block; } .status { text-align: left; margin-top: 8px; } .metrics, .grid, .recommendations, .insights, .service-cards, .schema-grid, .chart-grid { grid-template-columns: 1fr; } .wide { grid-column: auto; } .bar-row { grid-template-columns: 92px minmax(0, 1fr); } .value { grid-column: 2; text-align: left; } .matrix-row { grid-template-columns: 1fr; } .donut-wrap { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
  <div class="app">
    <aside>
      <h1>Service provider dashboard</h1>
      <p>Upload any service-provider CSV. The backend infers common columns and rebuilds the dashboard.</p>
      <div class="filter">
        <label for="csv-file">Feed data from UI</label>
        <input id="csv-file" type="file" accept=".csv,text/csv">
        <button id="upload">Upload and process CSV</button>
      </div>
      <div class="hint" id="detected">Loading schema...</div>
      <div class="filter"><label for="search">Search</label><input id="search" type="search" placeholder="Customer, service, segment, focus area"></div>
      <div class="filter"><label for="service">Service</label><select id="service"></select></div>
      <div class="filter"><label for="recommendation">Focus recommendation</label><select id="recommendation"></select></div>
      <div class="filter"><label for="churn">Churn</label><select id="churn"><option>All</option><option>Yes</option><option>No</option></select></div>
      <div class="filter"><label for="active">Active status</label><select id="active"><option value="All">All</option><option value="1">Active only</option><option value="0">Inactive only</option></select></div>
      <div class="filter"><label for="age_min">Minimum age</label><input id="age_min" type="number"></div>
      <div class="filter"><label for="age_max">Maximum age</label><input id="age_max" type="number"></div>
      <div class="filter"><label for="spend_min">Minimum spend/value</label><input id="spend_min" type="number" step="1000"></div>
      <div class="filter"><label for="spend_max">Maximum spend/value</label><input id="spend_max" type="number" step="1000"></div>
      <div id="dynamic-filters"></div>
      <button id="reset">Reset filters</button>
    </aside>
    <main>
      <div class="topbar">
        <div>
          <h2>Fully fledged service analytics UI</h2>
          <p>See who likes services, which services need focus, and where usage or revenue is moving.</p>
        </div>
        <div id="status" class="status">Loading data...</div>
      </div>
      <nav class="tabs" aria-label="Dashboard sections">
        <button class="tab active" data-view="overview">Overview</button>
        <button class="tab" data-view="services">Service intelligence</button>
        <button class="tab" data-view="details-view">Detailed breakdown</button>
        <button class="tab" data-view="graph-gallery-view">Graph gallery</button>
        <button class="tab" data-view="dynamic-view">Dataset-specific</button>
        <button class="tab" data-view="customers-view">Customer explorer</button>
        <button class="tab" data-view="schema-view">Data intake</button>
      </nav>
      <section id="metrics" class="metrics"></section>
      <section id="overview" class="view active">
        <section id="insights" class="insights"></section>
        <section class="grid">
          <section class="panel"><h3>Customers by age group</h3><div id="age-customers"></div></section>
          <section class="panel"><h3>Average spend/value by age group</h3><div id="age-spend"></div></section>
          <section class="panel"><h3>Health funnel</h3><div id="health-funnel"></div></section>
          <section class="panel"><h3>Health breakdown</h3><div id="health-breakdown"></div></section>
          <section class="panel"><h3>Service health by age group</h3><div class="legend"><span><i style="background:#2a9d8f"></i>Active</span><span><i style="background:#e9c46a"></i>Liked</span><span><i style="background:#d62828"></i>Churn</span></div><div id="age-health"></div></section>
          <section class="panel"><h3>Service health by spend group</h3><div class="legend"><span><i style="background:#2a9d8f"></i>Active</span><span><i style="background:#e9c46a"></i>Liked</span><span><i style="background:#d62828"></i>Churn</span></div><div id="spend-health"></div></section>
          <section class="panel wide"><h3>Focus recommendation queue</h3><div id="recommendations" class="recommendations"></div></section>
        </section>
      </section>
      <section id="services" class="view">
        <section class="service-cards" id="focus-services"></section>
        <section class="grid">
          <section class="panel"><h3>Subscribers by service</h3><div id="service-subscribers"></div></section>
          <section class="panel"><h3>Services needing focus</h3><div id="service-attention"></div></section>
          <section class="panel"><h3>Usage by service</h3><div id="service-usage"></div></section>
          <section class="panel"><h3>Services people like</h3><div id="service-liked"></div></section>
          <section class="panel"><h3>Predicted next-service demand</h3><div id="service-demand"></div></section>
          <section class="panel"><h3>Spend by service</h3><div id="service-spend"></div></section>
          <section class="panel wide"><h3>Support pressure by service</h3><div id="service-support"></div></section>
        </section>
      </section>
      <section id="details-view" class="view">
        <section class="grid">
          <section class="panel"><h3>Usage distribution</h3><div id="usage-distribution"></div></section>
          <section class="panel"><h3>Segment usage</h3><div id="segment-usage"></div></section>
          <section class="panel"><h3>Segment focus pressure</h3><div id="segment-focus"></div></section>
          <section class="panel"><h3>Gender or audience breakdown</h3><div id="gender-breakdown"></div></section>
          <section class="panel wide"><h3>Recommendation detail metrics</h3><div class="table-wrap"><table><thead><tr><th>Recommendation</th><th>Records</th><th>Avg spend</th><th>Avg value</th><th>Avg usage</th><th>Avg support</th><th>Churn</th><th>Active</th></tr></thead><tbody id="recommendation-detail"></tbody></table></div></section>
          <section class="panel wide"><h3>Age by service matrix</h3><div id="age-service-matrix" class="matrix"></div></section>
        </section>
      </section>
      <section id="dynamic-view" class="view">
        <section class="schema-grid" id="dynamic-numeric-cards"></section>
        <section class="grid" id="dynamic-categorical-charts"></section>
      </section>
      <section id="graph-gallery-view" class="view">
        <section class="chart-grid" id="donut-gallery"></section>
        <section class="chart-grid" id="histogram-gallery"></section>
        <section class="chart-grid" id="scatter-gallery"></section>
      </section>
      <section id="customers-view" class="view">
        <section class="panel wide">
          <div class="toolbar">
            <h3>Customer/service detail explorer</h3>
            <button id="export" class="secondary-button">Export visible rows</button>
          </div>
          <div class="table-wrap"><table><thead><tr><th>Customer</th><th>Age</th><th>Gender</th><th>Primary service</th><th>Used services</th><th>Predicted services</th><th>At-risk services</th><th>Segment</th><th>Spend</th><th>Value</th><th>Usage</th><th>Active</th><th>Churn</th><th>Satisfaction</th><th>Tenure</th><th>Support</th><th>Dataset fields</th><th>Focus recommendation</th></tr></thead><tbody id="customers"></tbody></table></div>
        </section>
      </section>
      <section id="schema-view" class="view">
        <section class="schema-grid" id="schema-cards"></section>
        <section class="panel wide">
          <h3>Upload workflow</h3>
          <p class="status" style="text-align:left">Use the CSV uploader in the left panel. The backend will infer fields and immediately rebuild every graph. Netflix-style column names are supported, including CustomerID, Subscription_Type, Monthly_Bill, Monthly_Revenue, Total_Usage_GB, Watch_Time_Hours, Subscription_Length_Months, Customer_Support_Calls, Country, Device, Rating, and Churn.</p>
        </section>
      </section>
    </main>
  </div>
  <div id="chart-tooltip" class="chart-tooltip" aria-hidden="true"></div>
  <script>
    const baseControls = ["search", "service", "recommendation", "churn", "active", "age_min", "age_max", "spend_min", "spend_max"];
    let dynamicControlIds = [];
    let currentOptions = null;
    let visibleRows = [];

    function money(value) {
      if (Math.abs(value) >= 1000000) return `$${(value / 1000000).toFixed(2)}M`;
      if (Math.abs(value) >= 1000) return `$${(value / 1000).toFixed(1)}k`;
      return `$${Math.round(value).toLocaleString()}`;
    }
    function percent(value) { return `${(value * 100).toFixed(1)}%`; }
    function formatNumber(value, digits=1) {
      const number = Number(value);
      if (!Number.isFinite(number)) return "0";
      return number.toLocaleString(undefined, {minimumFractionDigits: digits, maximumFractionDigits: digits});
    }
    function compactNumber(value) {
      const number = Number(value);
      if (!Number.isFinite(number)) return "0";
      return number.toLocaleString(undefined, {maximumFractionDigits: Math.abs(number) >= 100 ? 0 : 1});
    }
    function esc(value) {
      return String(value).replace(/[&<>"']/g, (char) => ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#39;"
      })[char]);
    }
    const metricLabels = {
      customers: "Records",
      subscriber_share: "Subscriber share",
      rate: "Share",
      active_rate: "Active rate",
      liked_rate: "Liked rate",
      churn_rate: "Churn rate",
      attention_rate: "Needs attention",
      predicted_count: "Predicted demand",
      predicted_rate: "Predicted demand rate",
      avg_spend: "Avg spend",
      avg_value: "Avg value",
      avg_usage: "Avg usage",
      avg_support: "Avg support",
      avg_satisfaction: "Avg satisfaction",
      avg: "Average",
      min: "Minimum",
      max: "Maximum",
      total: "Total",
    };
    function formatMetricValue(key, value) {
      if (typeof value === "string") return value;
      const number = Number(value);
      if (!Number.isFinite(number)) return String(value);
      if (key.includes("spend") || key.includes("value")) return money(number);
      if (key.endsWith("_rate") || key === "rate" || key === "subscriber_share" || key === "predicted_rate" || key === "score") return percent(number);
      if (key.includes("usage") || key.includes("support") || key.includes("satisfaction") || key.includes("tenure")) return formatNumber(number, 1);
      return Number.isInteger(number) ? number.toLocaleString() : compactNumber(number);
    }
    function tipRow(label, value) {
      if (value === undefined || value === null || value === "") return "";
      return `<div class="tip-row"><span>${esc(label)}</span><strong>${esc(value)}</strong></div>`;
    }
    function tipCard(title, rows, footer="") {
      return `<div class="tip-title">${esc(title)}</div>${rows.filter(Boolean).join("")}${footer ? `<div class="tip-footer">${esc(footer)}</div>` : ""}`;
    }
    function tooltipAttr(content) {
      return content ? `data-tooltip="${esc(content)}"` : "";
    }
    function primaryMetricLabel(row, key) {
      if (key === "customers" && row.subscriber_share !== undefined) return "Subscribers";
      return metricLabels[key] || key.replaceAll("_", " ");
    }
    function buildMetricRows(row, primaryKey, formatter) {
      const items = [];
      const seen = new Set();
      const add = (key, value, label=metricLabels[key] || key.replaceAll("_", " ")) => {
        if (seen.has(key) || value === undefined || value === null || value === "") return;
        seen.add(key);
        items.push(tipRow(label, value));
      };
      add(primaryKey, formatter(row[primaryKey]), primaryMetricLabel(row, primaryKey));
      [
        "customers",
        "subscriber_share",
        "rate",
        "active_rate",
        "liked_rate",
        "churn_rate",
        "attention_rate",
        "predicted_count",
        "predicted_rate",
        "avg_usage",
        "avg_spend",
        "avg_value",
        "avg_support",
        "avg_satisfaction",
      ].forEach((key) => {
        if (key === primaryKey || row[key] === undefined) return;
        add(key, formatMetricValue(key, row[key]));
      });
      return items.slice(0, 6);
    }
    function buildBarMeta(row, primaryKey) {
      const chips = [];
      if (row.customers !== undefined && primaryKey !== "customers") chips.push(`${row.customers.toLocaleString()} records`);
      if (row.subscriber_share !== undefined && primaryKey !== "customers" && chips.length < 2) chips.push(`${percent(row.subscriber_share)} share`);
      if (row.active_rate !== undefined && primaryKey !== "active_rate" && chips.length < 2) chips.push(`${percent(row.active_rate)} active`);
      if (row.liked_rate !== undefined && primaryKey !== "liked_rate" && chips.length < 2) chips.push(`${percent(row.liked_rate)} liked`);
      if (row.churn_rate !== undefined && primaryKey !== "churn_rate" && chips.length < 2) chips.push(`${percent(row.churn_rate)} churn`);
      if (row.attention_rate !== undefined && primaryKey !== "attention_rate" && chips.length < 2) chips.push(`${percent(row.attention_rate)} attention`);
      if (row.avg_usage !== undefined && primaryKey !== "avg_usage" && chips.length < 2) chips.push(`${formatNumber(row.avg_usage, 1)} avg usage`);
      if (row.avg_spend !== undefined && primaryKey !== "avg_spend" && chips.length < 2) chips.push(`${money(row.avg_spend)} avg spend`);
      return chips.slice(0, 2);
    }
    function bindTooltipLayer() {
      if (window.__tooltipBound) return;
      const tooltip = document.getElementById("chart-tooltip");
      const hide = () => {
        tooltip.classList.remove("visible");
        tooltip.setAttribute("aria-hidden", "true");
      };
      const place = (event) => {
        const padding = 16;
        const rect = tooltip.getBoundingClientRect();
        let left = event.clientX + 16;
        let top = event.clientY + 16;
        if (left + rect.width > window.innerWidth - padding) left = event.clientX - rect.width - 16;
        if (top + rect.height > window.innerHeight - padding) top = event.clientY - rect.height - 16;
        tooltip.style.left = `${Math.max(padding, left)}px`;
        tooltip.style.top = `${Math.max(padding, top)}px`;
      };
      document.addEventListener("pointermove", (event) => {
        const target = event.target.closest("[data-tooltip]");
        if (!target) {
          hide();
          return;
        }
        const content = target.getAttribute("data-tooltip");
        if (!content) {
          hide();
          return;
        }
        if (tooltip.innerHTML !== content) tooltip.innerHTML = content;
        tooltip.classList.add("visible");
        tooltip.setAttribute("aria-hidden", "false");
        place(event);
      });
      document.addEventListener("pointerdown", hide);
      document.addEventListener("scroll", hide, true);
      window.addEventListener("blur", hide);
      window.__tooltipBound = true;
    }
    function setOptions(id, values) {
      const select = document.getElementById(id);
      select.textContent = "";
      values.forEach((value) => {
        const option = document.createElement("option");
        option.value = value;
        option.textContent = value;
        select.appendChild(option);
      });
    }
    function bindFilterEvents() {
      [...baseControls, ...dynamicControlIds].forEach((id) => {
        const control = document.getElementById(id);
        if (!control) return;
        control.oninput = refresh;
        control.onchange = refresh;
      });
    }
    function renderDynamicFilters() {
      const holder = document.getElementById("dynamic-filters");
      dynamicControlIds = [];
      const categorical = (currentOptions.dynamic_categorical || []).map((field, index) => {
        const id = `dyn_cat_${index}`;
        dynamicControlIds.push(id);
        return `<div class="filter"><label for="${id}">${esc(field.label)}</label><select id="${id}">${field.options.map((value) => `<option value="${esc(value)}">${esc(value)}</option>`).join("")}</select></div>`;
      });
      const numeric = (currentOptions.dynamic_numeric || []).map((field, index) => {
        const minId = `dyn_num_min_${index}`;
        const maxId = `dyn_num_max_${index}`;
        dynamicControlIds.push(minId, maxId);
        return `<div class="filter"><label>${esc(field.label)} range</label><input id="${minId}" type="number" value="${field.min}" step="1"><input id="${maxId}" type="number" value="${field.max}" step="1"></div>`;
      });
      holder.innerHTML = [...categorical, ...numeric].length
        ? `<div class="hint"><strong>Dataset-specific filters</strong><br>Generated from uploaded columns.</div>${[...categorical, ...numeric].join("")}`
        : "";
    }
    function params() {
      const query = new URLSearchParams();
      [...baseControls, ...dynamicControlIds].forEach((id) => query.set(id, document.getElementById(id).value));
      return query.toString();
    }
    function renderBars(id, rows, key, formatter, color, reverse=false) {
      const target = document.getElementById(id);
      const data = reverse ? [...rows].sort((a, b) => b[key] - a[key]) : rows;
      const max = Math.max(1, ...data.map((row) => row[key]));
      target.innerHTML = data.map((row) => {
        const width = Math.max(3, row[key] / max * 100);
        const detail = buildBarMeta(row, key);
        const tooltip = tipCard(row.label, buildMetricRows(row, key, formatter));
        return `
          <div class="bar-row" ${tooltipAttr(tooltip)}>
            <div class="label" title="${esc(row.label)}">${esc(row.label)}</div>
            <div class="bar-main">
              <div class="track"><div class="fill" style="width:${width}%;background:${color}"></div></div>
              ${detail.length ? `<div class="bar-detail">${detail.map((item) => `<span>${esc(item)}</span>`).join("")}</div>` : ""}
            </div>
            <div class="value">${formatter(row[key])}</div>
          </div>
        `;
      }).join("");
    }
    function renderHealth(id, rows) {
      document.getElementById(id).innerHTML = rows.map((row) => `
        <div class="stack-row" ${tooltipAttr(tipCard(row.label, [
          tipRow("Records", row.customers.toLocaleString()),
          tipRow("Active rate", percent(row.active_rate)),
          tipRow("Liked rate", percent(row.liked_rate)),
          tipRow("Churn rate", percent(row.churn_rate)),
          tipRow("Avg spend", money(row.avg_spend)),
          tipRow("Avg usage", formatNumber(row.avg_usage, 1)),
        ]))}>
          <div class="label" title="${esc(row.label)}">${esc(row.label)}</div>
          <div class="stack-main">
            <div class="stack-track">
              <span style="width:${row.active_rate * 100}%;background:#2a9d8f"></span>
              <span style="width:${row.liked_rate * 100}%;background:#e9c46a"></span>
              <span style="width:${row.churn_rate * 100}%;background:#d62828"></span>
            </div>
            <div class="stack-meta">
              <span>${row.customers.toLocaleString()} records</span>
              <span>${percent(row.active_rate)} active</span>
              <span>${percent(row.churn_rate)} churn</span>
            </div>
          </div>
        </div>`).join("");
    }
    function renderMetrics(metrics) {
      document.getElementById("metrics").innerHTML = metrics.map((metric) => `<article class="metric"><span>${metric.label}</span><strong>${metric.value}</strong><span>${metric.note}</span></article>`).join("");
    }
    function renderInsights(rows) {
      document.getElementById("insights").innerHTML = rows.map((row) => `
        <article class="insight"><strong>${row.title}</strong><span>${row.body}</span></article>
      `).join("");
    }
    function renderServiceCards(focusRows, likedRows) {
      const focus = focusRows.map((row) => `
        <article class="service-card" ${tooltipAttr(tipCard(row.service, [
          tipRow("Focus score", percent(row.score)),
          tipRow("Subscribers", row.customers.toLocaleString()),
          tipRow("Needs attention", percent(row.attention_rate || 0)),
          tipRow("Predicted demand", (row.predicted_count || 0).toLocaleString()),
          tipRow("Churn rate", percent(row.churn_rate)),
          tipRow("Avg spend", money(row.avg_spend)),
        ], row.reason))}>
          <strong>${row.service}</strong>
          <span>${row.reason}</span>
          <div class="score"><span class="pill">${percent(row.score)} focus score</span><span>${row.customers.toLocaleString()} subscribers</span></div>
          <div class="score"><span>${percent(row.attention_rate || 0)} need attention</span><span>${(row.predicted_count || 0).toLocaleString()} predicted demand</span></div>
          <div class="track" style="margin-top:12px"><div class="fill" style="width:${Math.max(3, row.score * 100)}%;background:#d62828"></div></div>
        </article>
      `);
      const liked = likedRows.slice(0, 4).map((row) => `
        <article class="service-card" ${tooltipAttr(tipCard(row.service, [
          tipRow("Liked score", percent(row.score)),
          tipRow("Subscribers", row.customers.toLocaleString()),
          tipRow("Active rate", percent(row.active_rate)),
          tipRow("Avg usage", formatNumber(row.avg_usage, 1)),
          tipRow("Avg support", formatNumber(row.avg_support, 1)),
          tipRow("Predicted demand", (row.predicted_count || 0).toLocaleString()),
        ], row.reason))}>
          <strong>${row.service}</strong>
          <span>${row.reason}</span>
          <div class="score"><span class="pill">${percent(row.score)} liked</span><span>${row.avg_usage.toFixed(1)} avg usage</span></div>
          <div class="score"><span>${(row.predicted_count || 0).toLocaleString()} next-best predictions</span><span>${row.avg_support.toFixed(1)} avg support</span></div>
          <div class="track" style="margin-top:12px"><div class="fill" style="width:${Math.max(3, row.score * 100)}%;background:#2a9d8f"></div></div>
        </article>
      `);
      document.getElementById("focus-services").innerHTML = [...focus, ...liked].join("") || `<article class="service-card"><strong>No service data</strong><span>Upload data with a service, product, plan, or account type column.</span></article>`;
    }
    function renderRecommendations(rows) {
      const target = document.getElementById("recommendations");
      const max = Math.max(1, ...rows.map((row) => row.customers));
      const total = rows.reduce((sum, row) => sum + row.customers, 0) || 1;
      target.innerHTML = rows.length ? rows.map((row) => `
        <article class="rec" ${tooltipAttr(tipCard(row.label, [
          tipRow("Records", row.customers.toLocaleString()),
          tipRow("Queue share", percent(row.customers / total)),
        ]))}>
          <strong>${row.label}</strong>
          <span>${row.customers.toLocaleString()} records</span>
          <div class="track" style="margin-top:12px"><div class="fill" style="width:${Math.max(3, row.customers / max * 100)}%"></div></div>
        </article>
      `).join("") : `<div>No recommendation matches the current filters.</div>`;
    }
    function renderRecommendationDetail(rows) {
      const target = document.getElementById("recommendation-detail");
      target.innerHTML = rows.length ? rows.map((row) => `
        <tr>
          <td>${row.label}</td>
          <td>${row.customers.toLocaleString()}</td>
          <td>${money(row.avg_spend)}</td>
          <td>${money(row.avg_value)}</td>
          <td>${row.avg_usage.toFixed(1)}</td>
          <td>${row.avg_support.toFixed(1)}</td>
          <td>${percent(row.churn_rate)}</td>
          <td>${percent(row.active_rate)}</td>
        </tr>
      `).join("") : `<tr><td colspan="8">No recommendation details match the current filters.</td></tr>`;
    }
    function renderAgeServiceMatrix(rows) {
      const target = document.getElementById("age-service-matrix");
      const max = Math.max(1, ...rows.flatMap((row) => row.cells.map((cell) => cell.customers)));
      target.innerHTML = rows.length ? rows.map((row) => `
        <div class="matrix-row">
          <div class="matrix-label"><strong>${row.service}</strong><br>${row.total.toLocaleString()} records</div>
          ${row.cells.map((cell) => `
            <div class="matrix-cell" style="--alpha:${Math.max(0.10, cell.customers / max * 0.78)}" ${tooltipAttr(tipCard(`${row.service} · ${cell.label}`, [
              tipRow("Records", cell.customers.toLocaleString()),
              tipRow("Active rate", percent(cell.active_rate)),
              tipRow("Liked rate", percent(cell.liked_rate)),
              tipRow("Churn rate", percent(cell.churn_rate)),
              tipRow("Avg usage", formatNumber(cell.avg_usage, 1)),
            ]))}>
              <strong>${cell.label}</strong>
              <span>${cell.customers.toLocaleString()} records</span>
              <span>${percent(cell.churn_rate)} churn</span>
            </div>
          `).join("")}
        </div>
      `).join("") : `<div>No age/service matrix available for the current filters.</div>`;
    }
    function renderDynamicSections(numericRows, categoricalRows) {
      const numericTarget = document.getElementById("dynamic-numeric-cards");
      numericTarget.innerHTML = numericRows.length ? numericRows.map((row) => `
        <article class="schema-card">
          <strong>${esc(row.label)}</strong>
          <span>Average: ${row.avg.toFixed(2)}<br>Min: ${row.min.toFixed(2)}<br>Max: ${row.max.toFixed(2)}<br>${row.records.toLocaleString()} matching records</span>
        </article>
      `).join("") : `<article class="schema-card"><strong>No extra numeric fields</strong><span>Upload a dataset with additional numeric columns to generate field-specific cards.</span></article>`;

      const categoricalTarget = document.getElementById("dynamic-categorical-charts");
      categoricalTarget.innerHTML = categoricalRows.length ? categoricalRows.map((field) => {
        const max = Math.max(1, ...field.bars.map((row) => row.customers));
        const bars = field.bars.map((row) => {
          const width = Math.max(3, row.customers / max * 100);
          const tooltip = tipCard(`${field.label} · ${row.label}`, [
            tipRow("Records", row.customers.toLocaleString()),
            tipRow("Active rate", percent(row.active_rate)),
            tipRow("Churn rate", percent(row.churn_rate)),
            tipRow("Avg usage", formatNumber(row.avg_usage, 1)),
            tipRow("Avg spend", money(row.avg_spend)),
          ]);
          return `
            <div class="bar-row" ${tooltipAttr(tooltip)}>
              <div class="label" title="${esc(row.label)}">${esc(row.label)}</div>
              <div class="bar-main">
                <div class="track"><div class="fill" style="width:${width}%;background:#2364aa"></div></div>
                <div class="bar-detail"><span>${percent(row.active_rate)} active</span><span>${percent(row.churn_rate)} churn</span></div>
              </div>
              <div class="value">${row.customers.toLocaleString()}</div>
            </div>
          `;
        }).join("");
        return `<section class="panel"><h3>${esc(field.label)}</h3>${bars}</section>`;
      }).join("") : `<section class="panel wide"><h3>No extra categorical fields</h3><p class="status" style="text-align:left">Upload a dataset with columns like device, city, contract type, genre, channel, or payment method to generate dataset-specific charts.</p></section>`;
    }
    const palette = ["#2364aa", "#2a9d8f", "#e9c46a", "#f77f00", "#d62828", "#264653", "#6c757d", "#8ecae6", "#219ebc", "#fb8500", "#4d908e", "#577590"];
    function renderDonuts(charts) {
      const target = document.getElementById("donut-gallery");
      target.innerHTML = charts.length ? charts.map((chart) => {
        const total = chart.total || chart.slices.reduce((sum, slice) => sum + slice.customers, 0);
        const topSlice = chart.slices[0];
        const radius = 54;
        const circumference = 2 * Math.PI * radius;
        let offset = 0;
        const rings = chart.slices.map((slice, index) => {
          const segmentLength = Math.max(slice.rate * circumference, slice.customers ? 1 : 0);
          const dashArray = `${segmentLength} ${circumference}`;
          const dashOffset = -offset;
          offset += segmentLength;
          return `<circle class="donut-segment" cx="70" cy="70" r="${radius}" stroke="${palette[index % palette.length]}" stroke-dasharray="${dashArray}" stroke-dashoffset="${dashOffset}" ${tooltipAttr(tipCard(`${chart.title} · ${slice.label}`, [
            tipRow("Customers", slice.customers.toLocaleString()),
            tipRow("Share", percent(slice.rate)),
            tipRow("Chart total", total.toLocaleString()),
          ]))}></circle>`;
        }).join("");
        const legend = chart.slices.slice(0, 8).map((slice, index) => `
          <span ${tooltipAttr(tipCard(`${chart.title} · ${slice.label}`, [
            tipRow("Customers", slice.customers.toLocaleString()),
            tipRow("Share", percent(slice.rate)),
            tipRow("Chart total", total.toLocaleString()),
          ]))}><i style="background:${palette[index % palette.length]}"></i>${esc(slice.label)} · ${slice.customers.toLocaleString()} · ${percent(slice.rate)}</span>
        `).join("");
        return `
          <section class="panel donut-card">
            <h3>${esc(chart.title)}</h3>
            <div class="chart-meta">
              <span>${total.toLocaleString()} total</span>
              ${topSlice ? `<span>Largest ${esc(topSlice.label)} ${percent(topSlice.rate)}</span>` : ""}
            </div>
            <div class="donut-wrap">
              <svg class="donut-svg" viewBox="0 0 140 140" aria-label="${esc(chart.title)}">
                <circle class="donut-base" cx="70" cy="70" r="${radius}"></circle>
                ${rings}
                <text x="70" y="67" class="donut-center-value">${compactNumber(total)}</text>
                <text x="70" y="84" class="donut-center-note">total</text>
              </svg>
              <div class="slice-list">${legend}</div>
            </div>
          </section>
        `;
      }).join("") : `<section class="panel wide"><h3>No donut charts available</h3></section>`;
    }
    function renderHistograms(charts) {
      const target = document.getElementById("histogram-gallery");
      target.innerHTML = charts.length ? charts.map((chart) => {
        const max = Math.max(1, ...chart.bars.map((bar) => bar.customers));
        const total = chart.total || chart.bars.reduce((sum, bar) => sum + bar.customers, 0);
        const peak = [...chart.bars].sort((a, b) => b.customers - a.customers)[0];
        const bars = chart.bars.map((bar) => `
          <div class="hist-bar" ${tooltipAttr(tipCard(`${chart.title} · ${bar.label}`, [
            tipRow("Customers", bar.customers.toLocaleString()),
            tipRow("Share", percent(bar.rate || 0)),
            tipRow("Bucket range", `${compactNumber(bar.start)} to ${compactNumber(bar.end)}`),
          ]))}>
            <div class="hist-fill" style="height:${Math.max(3, bar.customers / max * 100)}%"></div>
            <div class="hist-label">${esc(bar.label)}</div>
          </div>
        `).join("");
        return `
          <section class="panel">
            <h3>${esc(chart.title)}</h3>
            <div class="chart-meta">
              <span>${total.toLocaleString()} values</span>
              ${peak ? `<span>Peak ${esc(peak.label)} with ${peak.customers.toLocaleString()}</span>` : ""}
              ${chart.avg !== undefined ? `<span>Avg ${compactNumber(chart.avg)}</span>` : ""}
              ${chart.min !== undefined && chart.max !== undefined ? `<span>Range ${compactNumber(chart.min)} to ${compactNumber(chart.max)}</span>` : ""}
            </div>
            <div class="histogram">${bars}</div>
          </section>
        `;
      }).join("") : `<section class="panel wide"><h3>No histograms available</h3></section>`;
    }
    function renderScatters(charts) {
      const target = document.getElementById("scatter-gallery");
      target.innerHTML = charts.length ? charts.map((chart) => {
        const minX = chart.x_min;
        const maxX = chart.x_max;
        const minY = chart.y_min;
        const maxY = chart.y_max;
        const xRange = maxX - minX || 1;
        const yRange = maxY - minY || 1;
        const dots = chart.points.map((point) => {
          const left = ((point.x - minX) / xRange) * 100;
          const bottom = ((point.y - minY) / yRange) * 100;
          const cls = point.churn === "Yes" ? "dot churned" : "dot";
          const tooltip = tipCard(point.customer_id || point.service, [
            tipRow("Service", point.service),
            tipRow(chart.x_label, compactNumber(point.x)),
            tipRow(chart.y_label, compactNumber(point.y)),
            tipRow("Segment", point.segment),
            tipRow("Status", point.active),
            tipRow("Churn", point.churn),
            tipRow("Satisfaction", point.satisfaction ? formatNumber(point.satisfaction, 1) : "Unknown"),
            tipRow("Support", formatNumber(point.support || 0, 1)),
          ]);
          return `<span class="${cls}" style="left:${left}%;bottom:${bottom}%" ${tooltipAttr(tooltip)}></span>`;
        }).join("");
        return `
          <section class="panel scatter-card">
            <h3>${esc(chart.title)}</h3>
            <div class="chart-meta">
              <span>${(chart.count || chart.points.length).toLocaleString()} sampled points</span>
              <span>Avg ${esc(chart.x_label)} ${compactNumber(chart.avg_x)}</span>
              <span>Avg ${esc(chart.y_label)} ${compactNumber(chart.avg_y)}</span>
            </div>
            <div class="scatter-legend">
              <span><i style="background:#2a9d8f"></i> Active / retained</span>
              <span><i style="background:#d62828"></i> Churned</span>
            </div>
            <div class="scatter">${dots}</div>
            <div class="axis-note">
              <span>${esc(chart.x_label)} ${compactNumber(minX)} to ${compactNumber(maxX)}</span>
              <span>${esc(chart.y_label)} ${compactNumber(minY)} to ${compactNumber(maxY)}</span>
            </div>
          </section>
        `;
      }).join("") : `<section class="panel wide"><h3>No scatter plots available</h3></section>`;
    }
    function renderChartGallery(gallery) {
      renderDonuts(gallery.donuts || []);
      renderHistograms(gallery.histograms || []);
      renderScatters(gallery.scatters || []);
    }
    function renderCustomers(rows) {
      visibleRows = rows;
      const target = document.getElementById("customers");
      target.innerHTML = rows.length ? rows.map((row) => `
        <tr><td>${row.customer_id}</td><td>${row.age}</td><td>${row.gender}</td><td>${row.service}</td><td>${row.services_used}</td><td>${row.predicted_services}</td><td>${row.at_risk_services}</td><td>${row.segment}</td><td>${row.spend}</td><td>${row.value}</td><td>${row.usage}</td><td>${row.active}</td><td>${row.churn}</td><td>${row.satisfaction}</td><td>${row.tenure}</td><td>${row.support}</td><td>${row.dataset_fields}</td><td>${row.recommendations}</td></tr>
      `).join("") : `<tr><td colspan="18">No rows match the current filters.</td></tr>`;
    }
    function renderSchema() {
      const fields = Object.entries(currentOptions.detected_fields);
      const dynamicCategorical = (currentOptions.dynamic_categorical || []).map((field) => `<article class="schema-card"><strong>${esc(field.label)}</strong><span>Dynamic category field<br>${field.unique} unique values<br>${(field.coverage * 100).toFixed(1)}% coverage</span></article>`);
      const dynamicNumeric = (currentOptions.dynamic_numeric || []).map((field) => `<article class="schema-card"><strong>${esc(field.label)}</strong><span>Dynamic numeric field<br>Avg ${field.avg.toFixed(2)}<br>${(field.coverage * 100).toFixed(1)}% coverage</span></article>`);
      const cards = [
        `<article class="schema-card"><strong>Dataset</strong><span>${esc(currentOptions.source)}<br>${currentOptions.rows.toLocaleString()} records processed</span></article>`,
        ...fields.map(([key, value]) => `<article class="schema-card"><strong>${esc(key)}</strong><span>Mapped from column: ${esc(value)}</span></article>`),
        ...dynamicCategorical,
        ...dynamicNumeric
      ];
      document.getElementById("schema-cards").innerHTML = cards.join("");
    }
    function exportVisibleRows() {
      if (!visibleRows.length) {
        alert("No rows to export.");
        return;
      }
      const headers = Object.keys(visibleRows[0]);
      const csv = [
        headers.join(","),
        ...visibleRows.map((row) => headers.map((key) => `"${String(row[key]).replaceAll('"', '""')}"`).join(","))
      ].join("\n");
      const blob = new Blob([csv], {type: "text/csv"});
      const link = document.createElement("a");
      link.href = URL.createObjectURL(blob);
      link.download = "visible_service_rows.csv";
      link.click();
      URL.revokeObjectURL(link.href);
    }
    async function refresh() {
      document.getElementById("status").textContent = "Updating...";
      const data = await fetch(`/api/summary?${params()}`).then((response) => response.json());
      renderMetrics(data.metrics);
      renderInsights(data.insights);
      renderBars("age-customers", data.age, "customers", (value) => value.toLocaleString(), "#2364aa");
      renderBars("age-spend", data.age, "avg_spend", money, "#2a9d8f");
      renderBars("health-funnel", data.funnel, "customers", (value) => value.toLocaleString(), "#2364aa");
      renderBars("health-breakdown", data.health, "customers", (value) => value.toLocaleString(), "#264653");
      renderHealth("age-health", data.age);
      renderHealth("spend-health", data.spend);
      renderBars("service-subscribers", data.services, "customers", (value) => value.toLocaleString(), "#2364aa", true);
      renderBars("service-attention", data.services, "attention_rate", percent, "#d62828", true);
      renderBars("service-usage", data.services, "avg_usage", (value) => value.toFixed(1), "#f77f00", true);
      renderBars("service-liked", data.services, "liked_rate", percent, "#2a9d8f", true);
      renderBars("service-demand", data.services, "predicted_count", (value) => value.toLocaleString(), "#264653", true);
      renderBars("service-spend", data.services, "avg_spend", money, "#2364aa", true);
      renderBars("service-support", data.services, "avg_support", (value) => value.toFixed(1), "#d62828", true);
      renderBars("usage-distribution", data.usage, "customers", (value) => value.toLocaleString(), "#2364aa");
      renderBars("segment-usage", data.segments, "avg_usage", (value) => value.toFixed(1), "#f77f00", true);
      renderBars("segment-focus", data.segments, "churn_rate", percent, "#d62828", true);
      renderBars("gender-breakdown", data.gender, "customers", (value) => value.toLocaleString(), "#2a9d8f", true);
      renderServiceCards(data.focus_services, data.liked_services);
      renderRecommendations(data.recommendations);
      renderRecommendationDetail(data.recommendation_detail);
      renderAgeServiceMatrix(data.age_service_matrix);
      renderDynamicSections(data.dynamic_numeric, data.dynamic_categorical);
      renderChartGallery(data.chart_gallery || {});
      renderCustomers(data.customers);
      document.getElementById("status").textContent = `${currentOptions.source} | showing ${data.metrics[0].value} records`;
    }
    async function loadOptions() {
      currentOptions = await fetch("/api/options").then((response) => response.json());
      setOptions("service", currentOptions.services);
      setOptions("recommendation", currentOptions.recommendations);
      document.getElementById("age_min").value = currentOptions.age_min;
      document.getElementById("age_max").value = currentOptions.age_max;
      document.getElementById("spend_min").value = currentOptions.spend_min;
      document.getElementById("spend_max").value = currentOptions.spend_max;
      renderDynamicFilters();
      bindFilterEvents();
      const fields = Object.entries(currentOptions.detected_fields).map(([key, value]) => `${key}: ${value}`).join("<br>");
      document.getElementById("detected").innerHTML = `<strong>${currentOptions.source}</strong><br>${currentOptions.rows.toLocaleString()} records processed<br><br>${fields || "No common fields detected yet."}`;
      renderSchema();
    }
    async function uploadCsv() {
      const file = document.getElementById("csv-file").files[0];
      if (!file) {
        alert("Choose a CSV file first.");
        return;
      }
      document.getElementById("status").textContent = "Uploading and processing CSV...";
      const text = await file.text();
      const response = await fetch("/api/upload", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({filename: file.name, content: text})
      });
      if (!response.ok) {
        alert(await response.text());
        return;
      }
      document.getElementById("search").value = "";
      document.getElementById("churn").value = "All";
      document.getElementById("active").value = "All";
      await loadOptions();
      refresh();
    }
    async function boot() {
      bindTooltipLayer();
      await loadOptions();
      document.getElementById("upload").addEventListener("click", uploadCsv);
      document.getElementById("export").addEventListener("click", exportVisibleRows);
      document.querySelectorAll(".tab").forEach((button) => {
        button.addEventListener("click", () => {
          document.querySelectorAll(".tab").forEach((tab) => tab.classList.remove("active"));
          document.querySelectorAll(".view").forEach((view) => view.classList.remove("active"));
          button.classList.add("active");
          document.getElementById(button.dataset.view).classList.add("active");
        });
      });
      document.getElementById("reset").addEventListener("click", async () => {
        document.getElementById("search").value = "";
        document.getElementById("service").value = "All";
        document.getElementById("recommendation").value = "All";
        document.getElementById("churn").value = "All";
        document.getElementById("active").value = "All";
        document.getElementById("age_min").value = currentOptions.age_min;
        document.getElementById("age_max").value = currentOptions.age_max;
        document.getElementById("spend_min").value = currentOptions.spend_min;
        document.getElementById("spend_max").value = currentOptions.spend_max;
        renderDynamicFilters();
        bindFilterEvents();
        refresh();
      });
      refresh();
    }
    boot();
  </script>
</body>
</html>
"""


class DashboardServer(ThreadingHTTPServer):
    def __init__(
        self,
        server_address: tuple[str, int],
        handler_class: type[BaseHTTPRequestHandler],
        rows: list[dict[str, Any]],
        profile: dict[str, Any],
    ) -> None:
        super().__init__(server_address, handler_class)
        self.rows = rows
        self.profile = profile

    def update_dataset(self, rows: list[dict[str, Any]], profile: dict[str, Any]) -> None:
        self.rows = rows
        self.profile = profile


class DashboardHandler(BaseHTTPRequestHandler):
    server: DashboardServer

    def send_json(self, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_text(self, status: int, payload: str) -> None:
        body = payload.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_html(self, payload: str) -> None:
        body = payload.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self.send_html(INDEX_HTML)
            return
        if parsed.path == "/api/options":
            self.send_json(build_options(self.server.rows, self.server.profile))
            return
        if parsed.path == "/api/summary":
            self.send_json(build_summary(self.server.rows, parse_qs(parsed.query), self.server.profile))
            return
        self.send_text(404, "Not found")

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/api/upload":
            self.send_text(404, "Not found")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length).decode("utf-8")
            payload = json.loads(body)
            rows, profile = parse_dataset(payload["content"], payload.get("filename", "uploaded.csv"))
            self.server.update_dataset(rows, profile)
            self.send_json({"ok": True, "rows": len(rows), "source": profile["source"]})
        except Exception as exc:
            self.send_text(400, f"Could not process CSV: {exc}")

    def log_message(self, format: str, *args: Any) -> None:
        return


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the generalized service-provider dashboard.")
    parser.add_argument("--input", type=Path, default=DATA_FILE, help="Optional default CSV file to load.")
    parser.add_argument("--host", default=HOST, help="Host for the dashboard server.")
    parser.add_argument("--port", type=int, default=PORT, help="Port for the dashboard server.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows, profile = read_dataset(args.input)
    server = DashboardServer((args.host, args.port), DashboardHandler, rows, profile)
    url = f"http://{args.host}:{args.port}"
    print(f"General service dashboard running at {url}")
    print(f"Default dataset loaded: {profile['source']} ({len(rows):,} records)")
    print("Upload any service-provider CSV from the UI to rebuild the dashboard.")
    print("Press Ctrl+C to stop the server.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nDashboard stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
