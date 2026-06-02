"""
Business logic layer for inaction analytics.
Aggregates synthetic data into dashboard-ready structures.
"""

import random
from data.synthetic_data import (
    generate_users,
    generate_sessions,
    generate_session_events,
    FUNNEL_STEPS,
    EXPLANATION_CLASSES,
    INDUSTRIES,
)


def get_inaction_summary():
    """High-level KPIs for the main dashboard."""
    users = generate_users(100)
    sessions = generate_sessions(200)

    high_risk = sum(1 for u in users if u["risk_level"] == "High")
    medium_risk = sum(1 for u in users if u["risk_level"] == "Medium")
    low_risk = sum(1 for u in users if u["risk_level"] == "Low")
    completed = sum(1 for s in sessions if s["completed"])
    dropped = len(sessions) - completed
    avg_score = round(sum(u["inaction_score"] for u in users) / len(users), 3)

    return {
        "total_users": len(users),
        "total_sessions": len(sessions),
        "completed_sessions": completed,
        "dropped_sessions": dropped,
        "completion_rate": round(completed / len(sessions) * 100, 1),
        "avg_inaction_score": avg_score,
        "risk_distribution": {
            "High": high_risk,
            "Medium": medium_risk,
            "Low": low_risk,
        },
        "industry_breakdown": {
            industry: sum(1 for u in users if u["industry"] == industry)
            for industry in INDUSTRIES
        },
    }


def get_user_inaction_score(user_id):
    """Returns inaction score details for a specific user."""
    score = round(random.uniform(0.1, 0.99), 3)
    risk = "High" if score >= 0.7 else "Medium" if score >= 0.4 else "Low"
    sessions = generate_sessions(5, user_id=user_id)

    return {
        "user_id": user_id,
        "inaction_score": score,
        "risk_level": risk,
        "sessions_analyzed": len(sessions),
        "avg_steps_completed": round(
            sum(s["steps_completed"] for s in sessions) / len(sessions), 1
        ),
        "primary_explanation": random.choice(EXPLANATION_CLASSES),
        "recent_sessions": sessions[:3],
    }


def get_session_details(session_id):
    """Returns full event timeline for a session."""
    return generate_session_events(session_id)


def get_funnel_data(industry="SaaS"):
    """Returns funnel drop-off counts per step for a given industry."""
    steps = FUNNEL_STEPS.get(industry, FUNNEL_STEPS["SaaS"])
    sessions = generate_sessions(300)
    industry_sessions = [s for s in sessions if s["industry"] == industry]

    if not industry_sessions:
        industry_sessions = sessions[:50]

    funnel = []
    total = len(industry_sessions)
    remaining = total

    for i, step in enumerate(steps):
        dropped_here = sum(
            1 for s in industry_sessions
            if not s["completed"] and s["dropoff_step"] == step
        )
        funnel.append({
            "step": step,
            "step_index": i + 1,
            "users_reached": remaining,
            "users_dropped": dropped_here,
            "drop_rate": round(dropped_here / remaining * 100, 1) if remaining > 0 else 0,
        })
        remaining -= dropped_here

    return {
        "industry": industry,
        "total_sessions": total,
        "funnel": funnel,
    }


def get_heatmap_data():
    """Returns simulated heatmap interaction data for UI zones."""
    zones = [
        "header_nav", "hero_cta", "pricing_section", "feature_list",
        "testimonials", "footer_cta", "signup_form", "login_link",
        "help_icon", "back_button",
    ]
    return [
        {
            "zone": zone,
            "clicks": random.randint(10, 500),
            "hovers": random.randint(50, 1000),
            "avg_time_spent_seconds": round(random.uniform(1, 30), 1),
            "inaction_rate": round(random.uniform(0.1, 0.9), 2),
        }
        for zone in zones
    ]


def get_top_dropoff_points():
    """Returns the most common drop-off steps across all industries."""
    sessions = generate_sessions(500)
    dropped = [s for s in sessions if not s["completed"] and s["dropoff_step"]]

    counts = {}
    for s in dropped:
        key = f"{s['industry']} → {s['dropoff_step']}"
        counts[key] = counts.get(key, 0) + 1

    sorted_points = sorted(counts.items(), key=lambda x: x[1], reverse=True)
    total = len(dropped) or 1
    return [
        {"dropoff_point": k, "count": v, "percentage": round(v / total * 100, 1)}
        for k, v in sorted_points[:10]
    ]


def get_inaction_explanations():
    """Returns distribution of inaction explanation categories."""
    sessions = generate_sessions(300)
    dropped = [s for s in sessions if not s["completed"] and s["explanation"]]

    counts = {cls: 0 for cls in EXPLANATION_CLASSES}
    for s in dropped:
        if s["explanation"] in counts:
            counts[s["explanation"]] += 1

    total = sum(counts.values()) or 1
    return {
        "total_analyzed": len(dropped),
        "distribution": [
            {
                "explanation": k,
                "count": v,
                "percentage": round(v / total * 100, 1),
            }
            for k, v in counts.items()
        ],
    }
