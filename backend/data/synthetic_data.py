"""
Synthetic data generator for the Action-Inaction Intelligence System.
Produces realistic user sessions, events, and inaction signals.
"""

import random
import uuid
from datetime import datetime, timedelta

# ─── Constants ───────────────────────────────────────────────────────────────

INDUSTRIES = ["SaaS", "FinTech", "EdTech", "E-commerce", "GovTech"]

FUNNEL_STEPS = {
    "SaaS": [
        "landing_page", "signup_start", "email_entered", "password_set",
        "onboarding_step1", "onboarding_step2", "onboarding_step3", "dashboard_reached"
    ],
    "FinTech": [
        "app_open", "kyc_start", "id_upload", "selfie_capture",
        "address_entered", "review_screen", "payment_setup", "account_active"
    ],
    "EdTech": [
        "course_browse", "course_detail", "enroll_click", "payment_page",
        "payment_complete", "lesson1_start", "lesson1_complete", "quiz_attempt"
    ],
    "E-commerce": [
        "product_view", "add_to_cart", "cart_review", "checkout_start",
        "address_entry", "payment_entry", "order_review", "order_placed"
    ],
    "GovTech": [
        "portal_login", "form_select", "section1_fill", "section2_fill",
        "document_upload", "review_form", "declaration_check", "form_submit"
    ],
}

EXPLANATION_CLASSES = [
    "UI Friction",
    "Cognitive Overload",
    "Confusion",
    "Trust Issues",
    "Lack of Intent",
]


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _random_timestamp(base, max_gap_seconds=300):
    return base + timedelta(seconds=random.randint(5, max_gap_seconds))


def _inaction_score():
    return round(random.uniform(0.1, 0.99), 3)


def _risk_from_score(score):
    if score >= 0.7:
        return "High"
    elif score >= 0.4:
        return "Medium"
    return "Low"


# ─── Users ───────────────────────────────────────────────────────────────────

def generate_users(n=100):
    users = []
    for i in range(n):
        score = _inaction_score()
        users.append({
            "user_id": f"USR-{str(uuid.uuid4())[:8].upper()}",
            "name": f"User {i + 1}",
            "industry": random.choice(INDUSTRIES),
            "sessions_count": random.randint(1, 20),
            "last_active": (datetime.now() - timedelta(days=random.randint(0, 30))).isoformat(),
            "inaction_score": score,
            "risk_level": _risk_from_score(score),
            "primary_dropoff": random.choice(["onboarding", "payment", "form", "checkout"]),
        })
    return users


# ─── Sessions ────────────────────────────────────────────────────────────────

def generate_sessions(n=200, user_id=None):
    sessions = []
    for _ in range(n):
        industry = random.choice(INDUSTRIES)
        steps = FUNNEL_STEPS[industry]
        drop_at = random.randint(1, len(steps))
        completed = drop_at == len(steps)
        score = _inaction_score()

        sessions.append({
            "session_id": f"SES-{str(uuid.uuid4())[:8].upper()}",
            "user_id": user_id or f"USR-{str(uuid.uuid4())[:8].upper()}",
            "industry": industry,
            "started_at": (datetime.now() - timedelta(hours=random.randint(1, 720))).isoformat(),
            "duration_seconds": random.randint(30, 1800),
            "steps_completed": drop_at,
            "total_steps": len(steps),
            "completed": completed,
            "dropoff_step": None if completed else steps[drop_at - 1],
            "inaction_score": score,
            "risk_level": _risk_from_score(score),
            "explanation": random.choice(EXPLANATION_CLASSES) if not completed else None,
        })
    return sessions


# ─── Session Detail (Event Timeline) ─────────────────────────────────────────

def generate_session_events(session_id):
    industry = random.choice(INDUSTRIES)
    steps = FUNNEL_STEPS[industry]
    drop_at = random.randint(2, len(steps))
    completed = drop_at == len(steps)

    events = []
    ts = datetime.now() - timedelta(minutes=random.randint(10, 600))

    for i, step in enumerate(steps[:drop_at]):
        ts = _random_timestamp(ts, max_gap_seconds=120 if i < drop_at - 1 else 600)
        events.append({
            "event_id": str(uuid.uuid4()),
            "action": step,
            "timestamp": ts.isoformat(),
            "time_gap_seconds": random.randint(5, 300),
            "is_dropoff": (i == drop_at - 1) and not completed,
        })

    score = _inaction_score()
    return {
        "session_id": session_id,
        "industry": industry,
        "completed": completed,
        "events": events,
        "inaction_score": score,
        "risk_level": _risk_from_score(score),
        "explanation": random.choice(EXPLANATION_CLASSES) if not completed else None,
        "total_steps": len(steps),
        "steps_completed": drop_at,
    }
