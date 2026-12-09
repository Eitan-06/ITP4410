"""Companies: sign-in, saved data files, and saved settings, one folder per company.

Where it is kept:
  * Supabase Storage (private bucket "reorderdesk") when SUPABASE_URL / SUPABASE_SECRET_KEY are set.
    The bucket is created automatically; no SQL needed. Only the server-side secret key can read it.
  * Otherwise a local folder, outputs/companies/, so the app still works offline.

Layout:  companies/<slug>/profile.json      name, password hash, settings, file list, column mappings
         companies/<slug>/files/<key>.csv   the latest version of each data file, already in our column names
"""
from __future__ import annotations

import copy
import hashlib
import hmac
import json
import re
import secrets
from datetime import datetime, timezone
from pathlib import Path

from . import store

BUCKET = "reorderdesk"
LOCAL_ROOT = Path(__file__).resolve().parent.parent / "outputs"   # local fallback: outputs/companies/...
PBKDF2_ROUNDS = 200_000

# Rules a company may change in Settings (section, key) -> (label, min, max, step, help)
EDITABLE_RULES = {
    ("planning", "review_period_days"): ("Days between orders", 1, 60, 1,
                                         "How often you order (the review period P). 7 = weekly."),
    ("planning", "demand_window_days"): ("Days of sales history to average", 14, 365, 7,
                                         "The moving-average window for the demand forecast."),
    ("planning", "service_level_pct"): ("Service level %", 50.0, 99.9, 0.05,
                                        "Chance of NOT running out during a cycle. Sets z for safety stock."),
    ("planning", "outlier_sigma"): ("Ignore sales spikes above (robust std devs)", 2.0, 10.0, 0.5,
                                    "Days far above normal (e.g. a one-off bulk sale) are left out of the average."),
    ("planning", "overstock_weeks"): ("Overstock above (weeks of supply)", 1.0, 52.0, 0.5,
                                      "Items with more stock than this are flagged as overstocked."),
    ("planning", "perishable_shelf_life_days"): ("Perishable if shelf life is at most (days)", 0, 365, 1,
                                                 "Perishable orders are capped to what can sell before it spoils."),
    ("guardrails", "po_value_limit"): ("Sign-off needed above ($ per order)", 0.0, 1_000_000.0, 100.0,
                                       "Any purchase order over this needs your explicit approval."),
    ("guardrails", "max_multiple_of_normal"): ("Sign-off if a line is more than (× usual order)", 1.0, 20.0, 0.5,
                                               "Unusually large lines need your explicit approval."),
    ("guardrails", "followup_after_days"): ("Follow up on unconfirmed orders after (days)", 1, 30, 1,
                                            "No supplier reply after this many days → a follow-up is drafted."),
}
SAFETY_MODES = {
    "review_plus_lead": "Review period + lead time  (textbook periodic review: z·σ·√(P+L))",
    "lead_only": "Lead time only  (continuous review: z·σ·√L)",
}
DATE_MODES = {
    "today": "Today's date",
    "after_last_sale": "The day after the last date in my sales file",
}


class CompanyError(Exception):
    pass


# ------------------------------------------------------------------ helpers
def slugify(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-")
    return s[:60]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _hash(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), PBKDF2_ROUNDS).hex()


def backend() -> str:
    return "supabase" if store.configured() else "local"


# ------------------------------------------------------------------ raw object storage
_bucket_ready = False


def _bucket():
    global _bucket_ready
    sb = store.client()
    if not _bucket_ready:
        try:
            names = [b.name for b in sb.storage.list_buckets()]
            if BUCKET not in names:
                sb.storage.create_bucket(BUCKET, options={"public": False})
        except Exception:  # noqa: BLE001  (already exists / race with another session)
            pass
        _bucket_ready = True
    return sb.storage.from_(BUCKET)


def _put(path: str, data: bytes, content_type: str):
    if backend() == "supabase":
        _bucket().upload(path, data, {"content-type": content_type, "upsert": "true"})
    else:
        p = LOCAL_ROOT / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)


def _get(path: str) -> bytes | None:
    if backend() == "supabase":
        try:
            return _bucket().download(path)
        except Exception:  # noqa: BLE001  (not found)
            return None
    p = LOCAL_ROOT / path
    return p.read_bytes() if p.exists() else None


def _delete(path: str):
    if backend() == "supabase":
        try:
            _bucket().remove([path])
        except Exception:  # noqa: BLE001
            pass
    else:
        p = LOCAL_ROOT / path
        if p.exists():
            p.unlink()


def _profile_path(slug: str) -> str:
    return f"companies/{slug}/profile.json"


def _file_path(slug: str, key: str) -> str:
    return f"companies/{slug}/files/{key}.csv"


# ------------------------------------------------------------------ profiles
def load(slug: str) -> dict | None:
    raw = _get(_profile_path(slug))
    return json.loads(raw) if raw else None


def save(profile: dict):
    profile["updated_at"] = _now()
    _put(_profile_path(profile["slug"]), json.dumps(profile, indent=1).encode(), "application/json")


def public(profile: dict) -> dict:
    """The profile without the password fields (safe to keep in the session)."""
    return {k: v for k, v in profile.items() if k != "auth"}


def create(name: str, password: str, defaults: dict) -> dict:
    name = name.strip()
    slug = slugify(name)
    if len(slug) < 2:
        raise CompanyError("Use a company name with at least 2 letters or numbers.")
    if len(password) < 6:
        raise CompanyError("Pick a password with at least 6 characters.")
    if load(slug):
        raise CompanyError(f"“{name}” is already registered. Sign in instead, or pick another name.")
    salt = secrets.token_hex(16)
    profile = {
        "name": name, "slug": slug, "created_at": _now(),
        "auth": {"salt": salt, "hash": _hash(password, salt), "algo": f"pbkdf2-sha256-{PBKDF2_ROUNDS}"},
        "settings": {"store_name": name, "business_type": defaults.get("business_type", "retail store")},
        "files": {}, "column_maps": {},
    }
    save(profile)
    return profile


def verify(name: str, password: str) -> dict | None:
    profile = load(slugify(name))
    if not profile:
        return None
    a = profile["auth"]
    return profile if hmac.compare_digest(_hash(password, a["salt"]), a["hash"]) else None


def change_password(slug: str, old: str, new: str):
    profile = load(slug)
    if not profile or not verify(profile["name"], old):
        raise CompanyError("Current password is wrong.")
    if len(new) < 6:
        raise CompanyError("Pick a password with at least 6 characters.")
    salt = secrets.token_hex(16)
    profile["auth"] = {"salt": salt, "hash": _hash(new, salt), "algo": f"pbkdf2-sha256-{PBKDF2_ROUNDS}"}
    save(profile)


# ------------------------------------------------------------------ settings
def effective_config(base: dict, settings: dict) -> dict:
    """config.yaml defaults with this company's choices on top."""
    cfg = copy.deepcopy(base)
    s = settings or {}
    cfg["store_name"] = s.get("store_name") or cfg["store_name"]
    cfg["business_type"] = s.get("business_type") or cfg.get("business_type", "retail store")
    for (section, key), _ in EDITABLE_RULES.items():
        val = (s.get(section) or {}).get(key)
        if val is not None:
            cfg[section][key] = val
    # service level % -> z (inverse normal), unless the company never set one
    pct = (s.get("planning") or {}).get("service_level_pct")
    if pct is not None:
        from statistics import NormalDist
        cfg["planning"]["service_level_z"] = round(NormalDist().inv_cdf(float(pct) / 100.0), 3)
    cfg["planning"]["safety_stock_mode"] = s.get("safety_stock_mode") or cfg["planning"].get(
        "safety_stock_mode", "review_plus_lead")
    cfg["planning"]["date_mode"] = s.get("date_mode") or cfg["planning"].get("date_mode", "today")
    return cfg


def update_settings(slug: str, changes: dict) -> dict:
    profile = load(slug)
    for k, v in changes.items():
        if isinstance(v, dict):
            profile["settings"].setdefault(k, {}).update(v)
        else:
            profile["settings"][k] = v
    save(profile)
    return profile


# ------------------------------------------------------------------ data files
def save_file(slug: str, key: str, csv_bytes: bytes, original_name: str, rows: int,
              mapping: dict | None = None) -> dict:
    _put(_file_path(slug, key), csv_bytes, "text/csv")
    profile = load(slug)
    profile["files"][key] = {"original_name": original_name, "rows": rows, "uploaded_at": _now()}
    if mapping:
        profile["column_maps"][key] = {k: v for k, v in mapping.items() if v}
    save(profile)
    return profile


def save_recipe(slug: str, saved: dict) -> dict:
    """Remember how this company's exports convert, so next week's are converted without AI."""
    profile = load(slug)
    profile["convert_recipe"] = saved
    save(profile)
    return profile


def load_files(profile: dict) -> dict[str, tuple[str, bytes]]:
    """key -> (display name, bytes) for every saved file."""
    out = {}
    for key, meta in (profile.get("files") or {}).items():
        data = _get(_file_path(profile["slug"], key))
        if data is not None:
            out[key] = (meta.get("original_name") or f"{key}.csv", data)
    return out


def delete_file(slug: str, key: str) -> dict:
    _delete(_file_path(slug, key))
    profile = load(slug)
    profile["files"].pop(key, None)
    save(profile)
    return profile
