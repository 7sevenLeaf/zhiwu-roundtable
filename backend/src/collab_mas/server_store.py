"""Unified SQLite WAL Server Store for Zhiwu Roundtable Server Mode.

Replaces ephemeral browser-only `localStorage` and flat `sessions.json` with durable,
multi-user isolated SQLite WAL persistence unifying:
- Salted PBKDF2 user accounts & bearer token auth (plus backward-compatible anonymous tokens)
- User-scoped live roundtable sessions & idempotency keys
- User-scoped projects & roundtable history sync across clients
- User-scoped custom personas (physically isolated from LEPIS V4 group archetypes)
- Complete student persona preservation: `StudentProfileState`, cross-session `StudentTwin`
  (`mvp_twins`), `MemoryUnit`s, and `LayeredPersona` (Fixed / Stable / Adaptive)
- Read-only LEPIS V4 catalog (`LepisPersonaCatalog`) enforcing M9 Physical Isolation
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import secrets
import sqlite3
import time
import uuid
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any, Iterator

from .persona_lab.roundtable_modes import match_user_to_student_personas
from .persona_lab.schema import Persona as LepisPersona
from .substrate.layered_persona import LayeredPersona, StateEvidence, student_persona
from .substrate.world_model import SharedWorldModel, StudentProfileState, StudentTwin

BACKEND_ROOT = Path(__file__).resolve().parents[2]
LEPIS_RELEASE_DIR = BACKEND_ROOT / "deliverables" / "lepis_persona_v4_release"
ROUNDTABLE_PERSONAS_PATH = BACKEND_ROOT / "roundtable" / "personas.json"

PBKDF2_ITERATIONS = 120_000


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _hash_password(password: str, salt_hex: str) -> str:
    dk = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt_hex),
        PBKDF2_ITERATIONS,
    )
    return dk.hex()


def _to_epoch_ms(ts: float | int | None = None) -> int:
    """Normalize epoch seconds or milliseconds consistently to integer epoch milliseconds."""
    if ts is None:
        return int(time.time() * 1000)
    val = float(ts)
    if val < 1e11:
        return int(round(val * 1000))
    return int(round(val))


def _grade_num_to_label(grade: int | str | None) -> str | None:
    if grade is None:
        return None
    if isinstance(grade, int) and 1 <= grade <= 5:
        return ("大一", "大二", "大三", "大四", "研一")[grade - 1]
    text = str(grade).strip()
    if text in {"1", "2", "3", "4", "5"}:
        return ("大一", "大二", "大三", "大四", "研一")[int(text) - 1]
    return text or None


def _migrate_server_v1(db: sqlite3.Connection) -> None:
    db.executescript(
        """
        CREATE TABLE IF NOT EXISTS server_users (
            user_id TEXT PRIMARY KEY,
            username TEXT NOT NULL UNIQUE,
            raw_username TEXT NOT NULL,
            display_name TEXT NOT NULL,
            password_salt TEXT NOT NULL,
            password_hash TEXT NOT NULL,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL
        );

        CREATE TABLE IF NOT EXISTS server_tokens (
            token_hash TEXT PRIMARY KEY,
            user_id TEXT,
            token_kind TEXT NOT NULL,
            created_at REAL NOT NULL,
            expires_at REAL
        );
        CREATE INDEX IF NOT EXISTS idx_server_tokens_user ON server_tokens(user_id);

        CREATE TABLE IF NOT EXISTS server_sessions (
            session_id TEXT PRIMARY KEY,
            owner_id TEXT NOT NULL,
            user_id TEXT,
            access_id TEXT NOT NULL,
            case_id TEXT,
            status TEXT NOT NULL,
            version INTEGER NOT NULL,
            payload_json TEXT NOT NULL,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_server_sessions_owner ON server_sessions(owner_id, updated_at DESC);
        CREATE INDEX IF NOT EXISTS idx_server_sessions_user ON server_sessions(user_id, updated_at DESC);

        CREATE TABLE IF NOT EXISTS server_idempotency (
            scope_key TEXT PRIMARY KEY,
            request_hash TEXT NOT NULL,
            session_id TEXT NOT NULL,
            created_at REAL NOT NULL
        );

        CREATE TABLE IF NOT EXISTS mvp_twins (
            user_id TEXT PRIMARY KEY,
            twin TEXT NOT NULL,
            updated_at REAL NOT NULL
        );

        CREATE TABLE IF NOT EXISTS server_user_personas (
            user_id TEXT PRIMARY KEY,
            layered_persona_json TEXT NOT NULL,
            fixed_layer_json TEXT NOT NULL,
            stable_layer_json TEXT NOT NULL,
            adaptive_layer_json TEXT NOT NULL,
            preferences_json TEXT NOT NULL,
            updated_at REAL NOT NULL
        );

        CREATE TABLE IF NOT EXISTS server_custom_personas (
            persona_id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            kind TEXT NOT NULL,
            name TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_server_custom_personas_user ON server_custom_personas(user_id);

        CREATE TABLE IF NOT EXISTS server_projects (
            project_id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            title TEXT NOT NULL,
            description TEXT NOT NULL DEFAULT '',
            mode TEXT NOT NULL DEFAULT 'live',
            pinned INTEGER NOT NULL DEFAULT 0,
            config_json TEXT NOT NULL DEFAULT '{}',
            role_ids_json TEXT NOT NULL DEFAULT '[]',
            session_ids_json TEXT NOT NULL DEFAULT '[]',
            custom_personas_json TEXT NOT NULL DEFAULT '[]',
            meta_json TEXT NOT NULL DEFAULT '{}',
            notes TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL DEFAULT 'active',
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_server_projects_user ON server_projects(user_id, updated_at DESC);
        """
    )


SERVER_MIGRATIONS = ((1, _migrate_server_v1),)


class LepisPersonaCatalog:
    """Read-only LEPIS V4 archetype catalog + roundtable teacher roster (M9 Physical Isolation).

    Never mutates underlying archetype files or in-memory archetype models when matching users.
    """

    def __init__(
        self,
        lepis_dir: Path = LEPIS_RELEASE_DIR,
        roundtable_personas_path: Path = ROUNDTABLE_PERSONAS_PATH,
    ):
        self.lepis_dir = Path(lepis_dir)
        self.roundtable_personas_path = Path(roundtable_personas_path)
        self._student_raw: list[dict[str, Any]] = []
        self._teacher_raw: list[dict[str, Any]] = []
        self._student_models: list[LepisPersona] = []
        self._teacher_models: list[LepisPersona] = []
        self._ui_cards: dict[str, Any] = {"students": [], "teachers": []}
        self._roundtable_teachers: list[dict[str, Any]] = []
        self._digests: dict[str, str] = {}
        self._load()

    def _load(self) -> None:
        s_path = self.lepis_dir / "student_personas_8_v4.json"
        if s_path.exists():
            raw_text = s_path.read_text(encoding="utf-8")
            self._digests["student_personas_8_v4.json"] = _sha256(raw_text)
            data = json.loads(raw_text)
            self._student_raw = list(data.get("personas") or [])
            self._student_models = [LepisPersona.model_validate(item) for item in self._student_raw]

        t_path = self.lepis_dir / "teacher_personas_5_v4.json"
        if t_path.exists():
            raw_text = t_path.read_text(encoding="utf-8")
            self._digests["teacher_personas_5_v4.json"] = _sha256(raw_text)
            data = json.loads(raw_text)
            self._teacher_raw = list(data.get("personas") or [])
            self._teacher_models = [LepisPersona.model_validate(item) for item in self._teacher_raw]

        ui_path = self.lepis_dir / "persona_cards_ui_v4.json"
        if ui_path.exists():
            raw_text = ui_path.read_text(encoding="utf-8")
            self._digests["persona_cards_ui_v4.json"] = _sha256(raw_text)
            self._ui_cards = json.loads(raw_text)

        if self.roundtable_personas_path.exists():
            raw_text = self.roundtable_personas_path.read_text(encoding="utf-8")
            self._digests["roundtable_personas.json"] = _sha256(raw_text)
            self._roundtable_teachers = json.loads(raw_text)

    @property
    def digests(self) -> dict[str, str]:
        return dict(self._digests)

    def match_student_profile(self, user_profile: dict[str, Any], *, top_k: int = 5) -> list[dict[str, Any]]:
        """M9 read-only dynamic archetype match: never writes back to archetype definitions."""
        if not self._student_models:
            return []
        frozen_copies = [copy.deepcopy(model) for model in self._student_models]
        return match_user_to_student_personas(user_profile, frozen_copies, top_k=top_k)

    def readonly_payload(self) -> dict[str, Any]:
        ui_students_by_id = {
            card.get("persona_id"): card
            for card in (self._ui_cards.get("students") or [])
            if isinstance(card, dict) and card.get("persona_id")
        }
        ui_teachers_by_id = {
            card.get("persona_id"): card
            for card in (self._ui_cards.get("teachers") or [])
            if isinstance(card, dict) and card.get("persona_id")
        }
        students_merged = [
            {
                **copy.deepcopy(item),
                "highlights": copy.deepcopy(ui_students_by_id.get(item.get("persona_id"), {}).get("highlights", [])),
            }
            for item in self._student_raw
        ]
        teachers_merged = [
            {
                **copy.deepcopy(item),
                "highlights": copy.deepcopy(ui_teachers_by_id.get(item.get("persona_id"), {}).get("highlights", [])),
            }
            for item in self._teacher_raw
        ]
        rt_copy = copy.deepcopy(self._roundtable_teachers)
        return {
            "version": "lepis-v4",
            "readOnly": True,
            "m9_isolated": True,
            "m9PhysicalIsolation": True,
            "digests": copy.deepcopy(self._digests),
            "counts": {
                "lepisStudents": len(self._student_raw),
                "lepisTeachers": len(self._teacher_raw),
                "roundtableTeachers": len(self._roundtable_teachers),
            },
            "students": students_merged,
            "teachers": teachers_merged,
            "roundtable_teachers": rt_copy,
            "roundtableTeachers": copy.deepcopy(rt_copy),
            "lepisStudents": copy.deepcopy(self._student_raw),
            "lepisTeachers": copy.deepcopy(self._teacher_raw),
            "uiCards": copy.deepcopy(self._ui_cards),
        }


class ServerStore:
    """Thread-safe SQLite WAL persistence for Server Mode accounts, personas, twins, projects & sessions."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=NORMAL")
            db.commit()
        self.schema_version = self._migrate()

    def _connect(self, timeout: float = 30.0) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=timeout)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA busy_timeout = 30000")
        db.execute("PRAGMA temp_store = MEMORY")
        db.execute("PRAGMA cache_size = -32000")
        db.execute("PRAGMA foreign_keys = ON")
        return db

    def _migrate(self) -> int:
        with closing(self._connect()) as db:
            version = int(db.execute("PRAGMA user_version").fetchone()[0])
            for target, step in SERVER_MIGRATIONS:
                if version >= target:
                    continue
                step(db)
                db.execute(f"PRAGMA user_version = {int(target)}")
                db.commit()
                version = target
            return version

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            yield db

    def healthy(self) -> bool:
        try:
            with closing(self._connect()) as db:
                db.execute("SELECT 1").fetchone()
            return True
        except Exception:
            return False

    # ---- Users & Authentication ---------------------------------------------

    @staticmethod
    def _user_public(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["user_id"],
            "userId": row["user_id"],
            "username": row["raw_username"],
            "displayName": row["display_name"],
            "createdAt": row["created_at"],
            "updatedAt": row["updated_at"],
        }

    def register_user(
        self,
        username: str,
        password: str,
        *,
        display_name: str | None = None,
    ) -> tuple[dict[str, Any], str]:
        raw_username = username.strip()
        norm_username = raw_username.lower()
        display = (display_name or raw_username).strip() or raw_username
        now = time.time()
        user_id = f"usr-{uuid.uuid4().hex[:12]}"
        salt_hex = secrets.token_hex(16)
        pw_hash = _hash_password(password, salt_hex)
        raw_token = secrets.token_urlsafe(32)
        token_hash = _sha256(raw_token)

        initial_twin = StudentTwin(user_id=user_id, created_at=now, updated_at=now)
        initial_layered = student_persona(user_id, {}, version=0)
        fixed_layer = {"user_id": user_id, "username": raw_username, "display_name": display}
        stable_layer = {"speaking_preference": "直接给出可验证步骤", "preferred_role_ids": []}
        adaptive_layer = initial_twin.dynamic_state().model_dump()
        preferences = {"courses": [], "constraints": [], "preferredRoleIds": []}

        with self.transaction() as db:
            existing = db.execute(
                "SELECT user_id FROM server_users WHERE username = ?", (norm_username,)
            ).fetchone()
            if existing is not None:
                raise ValueError("username_exists")
            db.execute(
                """INSERT INTO server_users
                   (user_id, username, raw_username, display_name, password_salt, password_hash, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (user_id, norm_username, raw_username, display, salt_hex, pw_hash, now, now),
            )
            db.execute(
                """INSERT INTO server_tokens(token_hash, user_id, token_kind, created_at, expires_at)
                   VALUES (?, ?, 'user', ?, NULL)""",
                (token_hash, user_id, now),
            )
            db.execute(
                """INSERT INTO mvp_twins(user_id, twin, updated_at) VALUES (?, ?, ?)""",
                (user_id, initial_twin.model_dump_json(), now),
            )
            db.execute(
                """INSERT INTO server_user_personas
                   (user_id, layered_persona_json, fixed_layer_json, stable_layer_json,
                    adaptive_layer_json, preferences_json, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    user_id,
                    initial_layered.model_dump_json(),
                    json.dumps(fixed_layer, ensure_ascii=False),
                    json.dumps(stable_layer, ensure_ascii=False),
                    json.dumps(adaptive_layer, ensure_ascii=False),
                    json.dumps(preferences, ensure_ascii=False),
                    now,
                ),
            )
            row = db.execute("SELECT * FROM server_users WHERE user_id = ?", (user_id,)).fetchone()
            return self._user_public(row), raw_token

    def login_user(self, username: str, password: str) -> tuple[dict[str, Any], str] | None:
        norm_username = username.strip().lower()
        with self.transaction() as db:
            row = db.execute(
                "SELECT * FROM server_users WHERE username = ?", (norm_username,)
            ).fetchone()
            if row is None:
                return None
            expected = _hash_password(password, row["password_salt"])
            if not secrets.compare_digest(expected, row["password_hash"]):
                return None
            raw_token = secrets.token_urlsafe(32)
            token_hash = _sha256(raw_token)
            now = time.time()
            db.execute(
                """INSERT INTO server_tokens(token_hash, user_id, token_kind, created_at, expires_at)
                   VALUES (?, ?, 'user', ?, NULL)""",
                (token_hash, row["user_id"], now),
            )
            return self._user_public(row), raw_token

    def issue_anonymous_token(self) -> tuple[str, str]:
        raw_token = secrets.token_urlsafe(32)
        token_hash = _sha256(raw_token)
        now = time.time()
        with self.transaction() as db:
            db.execute(
                """INSERT INTO server_tokens(token_hash, user_id, token_kind, created_at, expires_at)
                   VALUES (?, NULL, 'anonymous', ?, NULL)""",
                (token_hash, now),
            )
        return raw_token, token_hash

    def register_anonymous_token_hash(self, token_hash: str) -> None:
        now = time.time()
        with self.transaction() as db:
            db.execute(
                """INSERT OR IGNORE INTO server_tokens(token_hash, user_id, token_kind, created_at, expires_at)
                   VALUES (?, NULL, 'anonymous', ?, NULL)""",
                (token_hash, now),
            )

    def revoke_token(self, raw_token: str) -> bool:
        token_hash = _sha256(raw_token.strip())
        with self.transaction() as db:
            cur = db.execute("DELETE FROM server_tokens WHERE token_hash = ?", (token_hash,))
            return cur.rowcount > 0

    def resolve_token(self, raw_token: str) -> dict[str, Any] | None:
        token_hash = _sha256(raw_token.strip())
        now = time.time()
        with closing(self._connect()) as db:
            row = db.execute(
                "SELECT token_hash, user_id, token_kind, expires_at FROM server_tokens WHERE token_hash = ?",
                (token_hash,),
            ).fetchone()
            if row is None:
                return None
            if row["expires_at"] is not None and float(row["expires_at"]) < now:
                return None
            user_id = row["user_id"]
            user_public = None
            if user_id:
                u_row = db.execute("SELECT * FROM server_users WHERE user_id = ?", (user_id,)).fetchone()
                if u_row is None:
                    return None
                user_public = self._user_public(u_row)
            return {
                "tokenHash": row["token_hash"],
                "tokenKind": row["token_kind"],
                "userId": user_id,
                "ownerId": f"user:{user_id}" if user_id else row["token_hash"],
                "user": user_public,
            }

    def list_token_hashes(self) -> set[str]:
        with closing(self._connect()) as db:
            rows = db.execute("SELECT token_hash FROM server_tokens").fetchall()
        return {row["token_hash"] for row in rows}

    # ---- Profile, StudentTwin, LayeredPersona, Custom Personas --------------

    def _load_twin_in_db(self, db: sqlite3.Connection, user_id: str) -> StudentTwin:
        row = db.execute("SELECT twin FROM mvp_twins WHERE user_id = ?", (user_id,)).fetchone()
        if row is None:
            return StudentTwin(user_id=user_id)
        return StudentTwin.model_validate_json(row["twin"])

    def _save_twin_in_db(self, db: sqlite3.Connection, twin: StudentTwin) -> None:
        db.execute(
            """INSERT INTO mvp_twins(user_id, twin, updated_at) VALUES (?, ?, ?)
               ON CONFLICT(user_id) DO UPDATE SET twin=excluded.twin, updated_at=excluded.updated_at""",
            (twin.user_id, twin.model_dump_json(), twin.updated_at),
        )

    def _load_persona_layers_in_db(
        self, db: sqlite3.Connection, user_id: str, twin: StudentTwin
    ) -> tuple[LayeredPersona, dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
        row = db.execute("SELECT * FROM server_user_personas WHERE user_id = ?", (user_id,)).fetchone()
        if row is None:
            layered = student_persona(
                user_id,
                twin.profile.model_dump(exclude_none=True),
                focus_topic=twin.dynamic_state().focus_topic,
                current_goal=twin.dynamic_state().current_goal,
                pending_slots=twin.dynamic_state().pending_slots,
                key_points=twin.dynamic_state().key_points,
                version=twin.turn_count,
            )
            return (
                layered,
                {"user_id": user_id},
                {},
                twin.dynamic_state().model_dump(),
                {"courses": [], "constraints": [], "preferredRoleIds": []},
            )
        layered = LayeredPersona.model_validate_json(row["layered_persona_json"])
        fixed_layer = json.loads(row["fixed_layer_json"])
        stable_layer = json.loads(row["stable_layer_json"])
        adaptive_layer = json.loads(row["adaptive_layer_json"])
        preferences = json.loads(row["preferences_json"])
        return layered, fixed_layer, stable_layer, adaptive_layer, preferences

    def _save_persona_layers_in_db(
        self,
        db: sqlite3.Connection,
        user_id: str,
        layered: LayeredPersona,
        fixed_layer: dict[str, Any],
        stable_layer: dict[str, Any],
        adaptive_layer: dict[str, Any],
        preferences: dict[str, Any],
    ) -> None:
        now = time.time()
        db.execute(
            """INSERT INTO server_user_personas
               (user_id, layered_persona_json, fixed_layer_json, stable_layer_json,
                adaptive_layer_json, preferences_json, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(user_id) DO UPDATE SET
                   layered_persona_json=excluded.layered_persona_json,
                   fixed_layer_json=excluded.fixed_layer_json,
                   stable_layer_json=excluded.stable_layer_json,
                   adaptive_layer_json=excluded.adaptive_layer_json,
                   preferences_json=excluded.preferences_json,
                   updated_at=excluded.updated_at""",
            (
                user_id,
                layered.model_dump_json(),
                json.dumps(fixed_layer, ensure_ascii=False),
                json.dumps(stable_layer, ensure_ascii=False),
                json.dumps(adaptive_layer, ensure_ascii=False),
                json.dumps(preferences, ensure_ascii=False),
                now,
            ),
        )

    def _list_custom_personas_in_db(self, db: sqlite3.Connection, user_id: str) -> list[dict[str, Any]]:
        rows = db.execute(
            """SELECT persona_id, kind, name, payload_json, created_at, updated_at
               FROM server_custom_personas WHERE user_id = ? ORDER BY updated_at DESC""",
            (user_id,),
        ).fetchall()
        items: list[dict[str, Any]] = []
        for row in rows:
            payload = json.loads(row["payload_json"])
            items.append(
                {
                    "id": row["persona_id"],
                    "kind": row["kind"],
                    "name": row["name"],
                    **payload,
                    "createdAt": row["created_at"],
                    "updatedAt": row["updated_at"],
                }
            )
        return items

    def _build_profile_bundle(
        self,
        db: sqlite3.Connection,
        user_id: str,
        lepis_catalog: LepisPersonaCatalog | None = None,
    ) -> dict[str, Any]:
        u_row = db.execute("SELECT * FROM server_users WHERE user_id = ?", (user_id,)).fetchone()
        if u_row is None:
            raise KeyError(f"Unknown user: {user_id}")
        twin = self._load_twin_in_db(db, user_id)
        layered, fixed_layer, stable_layer, adaptive_layer, preferences = self._load_persona_layers_in_db(
            db, user_id, twin
        )
        custom_personas = self._list_custom_personas_in_db(db, user_id)

        twin_snap = twin.snapshot()
        # Keep LayeredPersona synchronized with latest StudentProfileState & dynamic state.
        profile_keys = set(StudentProfileState.model_fields.keys())
        non_profile_stable = {k: v for k, v in layered.stable.items() if k not in profile_keys}
        layered.stable = {
            **non_profile_stable,
            **twin.profile.model_dump(exclude_none=True),
            **stable_layer,
        }
        layered.dynamic = {
            **twin.dynamic_state().model_dump(),
            **adaptive_layer,
        }

        match_input = {
            "major": twin.profile.major or "",
            "grade": twin.profile.grade or "",
            "school_tier": twin.profile.school_tier or "",
            "goal": (twin.goals[-1] if twin.goals else "") or " ".join(twin.profile.target_paths),
            "concern": " ".join(twin.profile.key_constraints or []) + " " + (preferences.get("background") or ""),
        }
        lepis_matches = (
            lepis_catalog.match_student_profile(match_input, top_k=5)
            if lepis_catalog is not None
            else []
        )

        profile_dict = twin.profile.model_dump()
        if "weeklyHours" in preferences and preferences["weeklyHours"] is not None:
            profile_dict["weekly_hours"] = preferences["weeklyHours"]
        layered_payload = {
            **layered.model_dump(),
            "layers": {
                "fixed": fixed_layer,
                "stable": layered.stable,
                "adaptive": layered.dynamic,
            },
        }
        current_goal = twin.goals[-1] if twin.goals else ""

        return {
            "user": self._user_public(u_row),
            "profile": profile_dict,
            "goal": current_goal,
            "coverage": twin_snap["coverage"],
            "missingRequiredSlots": twin_snap["missing_required_slots"],
            "missing_required_slots": twin_snap["missing_required_slots"],
            "twin": twin_snap,
            "layeredPersona": layered_payload,
            "layered_persona": layered_payload,
            "preferences": preferences,
            "customPersonas": custom_personas,
            "lepisMatches": lepis_matches,
            "lepis_matches": lepis_matches,
            "m9IsolationVerified": True,
            "m9_isolated": True,
        }

    def get_user_profile(
        self, user_id: str, *, lepis_catalog: LepisPersonaCatalog | None = None
    ) -> dict[str, Any]:
        with closing(self._connect()) as db:
            return self._build_profile_bundle(db, user_id, lepis_catalog=lepis_catalog)

    def update_user_profile(
        self,
        user_id: str,
        *,
        display_name: str | None = None,
        profile_updates: dict[str, Any] | None = None,
        goal: str | None = None,
        courses: list[str] | None = None,
        background: str | None = None,
        constraints: list[str] | None = None,
        weekly_hours: float | None = None,
        preferred_role_ids: list[str] | None = None,
        layered_updates: dict[str, Any] | None = None,
        memory_note: str | None = None,
        custom_personas: list[dict[str, Any]] | None = None,
        source_session_id: str = "profile-editor",
        lepis_catalog: LepisPersonaCatalog | None = None,
    ) -> dict[str, Any]:
        now = time.time()
        with self.transaction() as db:
            u_row = db.execute("SELECT * FROM server_users WHERE user_id = ?", (user_id,)).fetchone()
            if u_row is None:
                raise KeyError(f"Unknown user: {user_id}")

            if display_name is not None and display_name.strip():
                db.execute(
                    "UPDATE server_users SET display_name = ?, updated_at = ? WHERE user_id = ?",
                    (display_name.strip(), now, user_id),
                )

            twin = self._load_twin_in_db(db, user_id)
            layered, fixed_layer, stable_layer, adaptive_layer, preferences = self._load_persona_layers_in_db(
                db, user_id, twin
            )

            if display_name is not None and display_name.strip():
                fixed_layer["display_name"] = display_name.strip()

            merged_profile = twin.profile.model_dump()
            explicit_time_constraint = False
            explicit_key_constraints = False
            weekly_hours_cleared = False
            if profile_updates:
                if "weekly_hours" in profile_updates:
                    raw_wh = profile_updates["weekly_hours"]
                    if raw_wh is None or (isinstance(raw_wh, str) and not raw_wh.strip()):
                        weekly_hours_cleared = True
                    elif weekly_hours is None:
                        try:
                            weekly_hours = float(raw_wh)
                        except (TypeError, ValueError):
                            pass
                for key, val in profile_updates.items():
                    if key not in merged_profile:
                        continue
                    if key in {"target_paths", "key_constraints"}:
                        if key == "key_constraints":
                            explicit_key_constraints = True
                        if val is None:
                            merged_profile[key] = []
                        elif isinstance(val, list):
                            merged_profile[key] = list(
                                dict.fromkeys(str(item).strip() for item in val if str(item).strip())
                            )
                        continue
                    if val is None or (isinstance(val, str) and not val.strip()):
                        merged_profile[key] = None
                        continue
                    if key == "grade":
                        val = _grade_num_to_label(val)
                    if key == "time_constraint":
                        explicit_time_constraint = True
                    merged_profile[key] = val

            if weekly_hours is not None:
                preferences["weeklyHours"] = float(weekly_hours)
                if not explicit_time_constraint:
                    merged_profile["time_constraint"] = f"每周约{weekly_hours:g}小时"
            elif weekly_hours_cleared:
                preferences.pop("weeklyHours", None)
                if not explicit_time_constraint and re.fullmatch(
                    r"每周约[\d.]+小时", str(merged_profile.get("time_constraint") or "")
                ):
                    merged_profile["time_constraint"] = None

            if constraints is not None:
                cleaned_constraints = list(dict.fromkeys(c.strip() for c in constraints if c and c.strip()))
                preferences["constraints"] = cleaned_constraints
                if not explicit_key_constraints:
                    merged_profile["key_constraints"] = list(cleaned_constraints)

            twin.profile = StudentProfileState.model_validate(merged_profile)
            if goal is not None and goal.strip():
                g_text = goal.strip()
                twin.goals = [g for g in twin.goals if g != g_text][-9:] + [g_text]

            if courses is not None:
                preferences["courses"] = list(dict.fromkeys(c.strip() for c in courses if c and c.strip()))
            if background is not None:
                preferences["background"] = background.strip()
            if preferred_role_ids is not None:
                preferences["preferredRoleIds"] = list(dict.fromkeys(preferred_role_ids))

            if layered_updates:
                if isinstance(layered_updates.get("fixed"), dict):
                    fixed_layer.update(layered_updates["fixed"])
                if isinstance(layered_updates.get("stable"), dict):
                    stable_layer.update(layered_updates["stable"])
                if isinstance(layered_updates.get("adaptive"), dict):
                    adaptive_layer.update(layered_updates["adaptive"])

            summary = (memory_note or "").strip() or (
                f"更新个人升学画像（目标：{goal.strip()}）" if goal and goal.strip() else "手动更新了服务端个人升学画像"
            )
            twin.remember(source_session_id, "profile", summary)

            ev = StateEvidence.from_utterance(
                f"PROF_{uuid.uuid4().hex[:8]}",
                summary,
                round_no=twin.turn_count,
                source="user_confirmed",
                reason="服务端档案同步更新",
            )
            non_profile_stable = {k: v for k, v in layered.stable.items() if k not in merged_profile}
            layered.stable = {
                **non_profile_stable,
                **twin.profile.model_dump(exclude_none=True),
                **stable_layer,
            }
            layered.apply_evidence(ev, {**twin.dynamic_state().model_dump(), **adaptive_layer})

            if custom_personas is not None:
                db.execute("DELETE FROM server_custom_personas WHERE user_id = ?", (user_id,))
                for item in custom_personas:
                    pid = str(item.get("id") or f"custom-{uuid.uuid4().hex[:10]}")
                    kind = str(item.get("kind") or "student")
                    if kind not in {"student", "teacher"}:
                        kind = "student"
                    name = str(item.get("name") or pid).strip()[:80]
                    payload_copy = {k: v for k, v in item.items() if k not in {"id", "kind", "name", "createdAt", "updatedAt"}}
                    db.execute(
                        """INSERT INTO server_custom_personas
                           (persona_id, user_id, kind, name, payload_json, created_at, updated_at)
                           VALUES (?, ?, ?, ?, ?, ?, ?)""",
                        (pid, user_id, kind, name, json.dumps(payload_copy, ensure_ascii=False), now, now),
                    )

            self._save_twin_in_db(db, twin)
            self._save_persona_layers_in_db(
                db, user_id, layered, fixed_layer, stable_layer, adaptive_layer, preferences
            )
            return self._build_profile_bundle(db, user_id, lepis_catalog=lepis_catalog)

    def sync_session_to_user_twin(
        self,
        user_id: str,
        session_id: str,
        *,
        config: dict[str, Any] | None = None,
        memories: list[dict[str, Any]] | None = None,
        open_questions: list[str] | None = None,
        recommendations: list[dict[str, Any]] | None = None,
        student_utterance: str | None = None,
        kind: str = "turn",
        summary: str | None = None,
        increment_turn: bool = False,
    ) -> StudentTwin | None:
        """Persist new session config, clause-split memories, and roundtable insights back into StudentTwin."""
        with self.transaction() as db:
            exists = db.execute("SELECT 1 FROM server_users WHERE user_id = ?", (user_id,)).fetchone()
            if exists is None:
                return None

            twin = self._load_twin_in_db(db, user_id)
            layered, fixed_layer, stable_layer, adaptive_layer, preferences = self._load_persona_layers_in_db(
                db, user_id, twin
            )

            world = SharedWorldModel(
                session_id=session_id,
                session_goal=(config or {}).get("goal") or (twin.goals[-1] if twin.goals else "制定针对性升学规划与可执行时间表"),
                profile=copy.deepcopy(twin.profile),
                open_questions=list(open_questions) if open_questions is not None else list(twin.open_questions),
            )
            updates: dict[str, Any] = {}
            if config:
                if config.get("major"):
                    updates["major"] = str(config["major"]).strip()
                if config.get("grade") is not None:
                    updates["grade"] = _grade_num_to_label(config["grade"])
                if config.get("weeklyHours") is not None:
                    updates["time_constraint"] = f"每周约{config['weeklyHours']:g}小时"
                    preferences["weeklyHours"] = float(config["weeklyHours"])
                if config.get("courses"):
                    preferences["courses"] = list(
                        dict.fromkeys([*(preferences.get("courses") or []), *config["courses"]])
                    )
                if config.get("background"):
                    preferences["background"] = str(config["background"]).strip()
                if config.get("constraints"):
                    updates["key_constraints"] = list(config["constraints"])
                    preferences["constraints"] = list(
                        dict.fromkeys([*(preferences.get("constraints") or []), *config["constraints"]])
                    )

            # Extract typed slots from student utterance and MemoryBot extracted items
            combined_text = "；".join(
                part
                for part in [
                    (config or {}).get("goal", ""),
                    (config or {}).get("background", ""),
                    student_utterance or "",
                    *(f"{m.get('key', '')}：{m.get('value', '')}" for m in (memories or [])),
                ]
                if part
            )
            if combined_text:
                extracted = world.extract_profile_patch_from_utterance(combined_text, twin.turn_count + 1)
                for k, v in extracted.profile_updates.items():
                    updates.setdefault(k, v)
                for fact in extracted.verified_facts_add:
                    if fact not in world.verified_facts:
                        world.verified_facts.append(fact)

            if updates:
                merged_prof = world.profile.model_dump()
                for k, v in updates.items():
                    if k not in merged_prof or v is None:
                        continue
                    if isinstance(merged_prof[k], list) and isinstance(v, list):
                        merged_prof[k] = list(dict.fromkeys([*merged_prof[k], *v]))
                    else:
                        merged_prof[k] = v
                world.profile = StudentProfileState.model_validate(merged_prof)

            for item in memories or []:
                val = f"{item.get('key', '')}：{item.get('value', '')}".strip("：")
                if val and val not in world.verified_facts:
                    world.verified_facts.append(val)

            if recommendations:
                if "roundtable_completed" not in world.milestones_covered:
                    world.milestones_covered.append("roundtable_completed")
                for rec in recommendations[:3]:
                    rec_text = str(rec.get("text") or "").strip()
                    if rec_text:
                        world.verified_facts.append(rec_text[:140])

            note = (summary or "").strip()
            if not note:
                if recommendations:
                    note = f"完成圆桌访谈（{len(recommendations)} 条导师建议）：{world.session_goal[:80]}"
                elif student_utterance:
                    note = student_utterance.strip()[:180]
                else:
                    note = f"发起圆桌访谈：{world.session_goal[:120]}"

            twin.merge(world, kind if increment_turn else ("profile" if kind == "profile" else "session"), note)
            if increment_turn and kind != "turn":
                twin.turn_count += 1

            ev = StateEvidence.from_utterance(
                f"SESS_{session_id}",
                note,
                round_no=twin.turn_count,
                source="user_confirmed" if student_utterance else "long_term_memory",
                reason="圆桌会话进展自动回写服务端数据分身",
            )
            layered.stable = {
                **layered.stable,
                **twin.profile.model_dump(exclude_none=True),
                **stable_layer,
            }
            adaptive_layer = {**adaptive_layer, **twin.dynamic_state().model_dump()}
            layered.apply_evidence(ev, adaptive_layer)

            self._save_twin_in_db(db, twin)
            self._save_persona_layers_in_db(
                db, user_id, layered, fixed_layer, stable_layer, adaptive_layer, preferences
            )
            return twin

    def seed_memories_for_user(self, user_id: str) -> list[dict[str, Any]]:
        """Project persisted StudentTwin / profile slots into RoundtableEngine MemoryBot entries."""
        with closing(self._connect()) as db:
            if db.execute("SELECT 1 FROM server_users WHERE user_id = ?", (user_id,)).fetchone() is None:
                return []
            twin = self._load_twin_in_db(db, user_id)
            _, _, _, _, preferences = self._load_persona_layers_in_db(db, user_id, twin)

        p = twin.profile
        seeded: list[dict[str, Any]] = []
        if p.major or p.grade or p.school_tier:
            val = " ".join(x for x in (p.school_tier, p.major, p.grade) if x)
            seeded.append({"key": "专业与年级", "value": val, "turn": 0, "source": "student"})
        grade_bits = [
            f"GPA {p.gpa:g}" if p.gpa is not None else "",
            f"均分 {p.avg_score:g}" if p.avg_score is not None else "",
            f"排名 {p.rank_pct:g}%" if p.rank_pct is not None else "",
            p.language_score or "",
        ]
        grade_text = "，".join(x for x in grade_bits if x)
        if grade_text:
            seeded.append({"key": "成绩与排名", "value": grade_text, "turn": 0, "source": "student"})
        goal_bits = list(dict.fromkeys([*(p.target_paths or []), *(twin.goals[-2:] if twin.goals else [])]))
        if goal_bits:
            seeded.append({"key": "升学目标", "value": "；".join(goal_bits)[:120], "turn": 0, "source": "student"})
        if p.time_constraint:
            seeded.append({"key": "可用时间", "value": p.time_constraint, "turn": 0, "source": "student"})
        pref_bits = [
            p.target_region or "",
            p.budget_note or "",
            *(p.key_constraints or []),
            *(preferences.get("constraints") or []),
        ]
        pref_text = "，".join(dict.fromkeys(x for x in pref_bits if x))
        if pref_text:
            seeded.append({"key": "偏好与限制", "value": pref_text[:120], "turn": 0, "source": "student"})
        if p.experience:
            seeded.append({"key": "困难与顾虑", "value": f"已有经历：{p.experience[:100]}", "turn": 0, "source": "student"})
        return seeded

    # ---- Projects Persistence -----------------------------------------------

    def _project_dict(self, row: sqlite3.Row, sessions_by_id: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
        session_ids = json.loads(row["session_ids_json"])
        meta = json.loads(row["meta_json"] or "{}")
        linked_sessions = []
        if sessions_by_id is not None:
            for sid in session_ids:
                if sid in sessions_by_id:
                    linked_sessions.append(sessions_by_id[sid])
        result: dict[str, Any] = {
            "id": row["project_id"],
            "userId": row["user_id"],
            "mode": row["mode"],
            "title": row["title"],
            "pinned": bool(row["pinned"]),
            "description": row["description"],
            "config": json.loads(row["config_json"]),
            "roleIds": json.loads(row["role_ids_json"]),
            "sessionIds": session_ids,
            "sessions": linked_sessions,
            "customPersonas": json.loads(row["custom_personas_json"]),
            "notes": row["notes"],
            "status": row["status"],
            "createdAt": _to_epoch_ms(row["created_at"]),
            "updatedAt": _to_epoch_ms(row["updated_at"]),
        }
        for key in ("liveStatus", "liveTurns", "liveMaxTurns", "liveRoles"):
            if key in meta and meta[key] is not None:
                result[key] = meta[key]
        return result

    def list_projects(self, user_id: str) -> list[dict[str, Any]]:
        with closing(self._connect()) as db:
            s_rows = db.execute(
                "SELECT session_id, payload_json, updated_at FROM server_sessions WHERE user_id = ? ORDER BY updated_at DESC",
                (user_id,),
            ).fetchall()
            sessions_by_id: dict[str, dict[str, Any]] = {}
            for sr in s_rows:
                persisted = json.loads(sr["payload_json"])
                snap = persisted.get("snapshot") or {}
                sessions_by_id[sr["session_id"]] = {
                    "id": snap.get("id", sr["session_id"]),
                    "status": snap.get("status"),
                    "stage": snap.get("stage"),
                    "version": snap.get("version"),
                    "turnCount": len(snap.get("turns") or []),
                    "goal": (snap.get("config") or {}).get("goal", ""),
                    "updatedAt": _to_epoch_ms(sr["updated_at"]),
                }
            rows = db.execute(
                "SELECT * FROM server_projects WHERE user_id = ? ORDER BY updated_at DESC",
                (user_id,),
            ).fetchall()
            return [self._project_dict(row, sessions_by_id) for row in rows]

    def upsert_project(self, user_id: str, payload: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        now_ms = _to_epoch_ms()
        requested_id = (payload.get("id") or "").strip() or None
        with self.transaction() as db:
            created = True
            if requested_id:
                existing = db.execute(
                    "SELECT * FROM server_projects WHERE project_id = ?", (requested_id,)
                ).fetchone()
                if existing is not None:
                    if existing["user_id"] != user_id:
                        raise PermissionError("project_forbidden")
                    created = False
                    project_id = requested_id
                    created_at = _to_epoch_ms(existing["created_at"])
                else:
                    project_id = requested_id
                    created_at = now_ms
            else:
                project_id = f"proj-{uuid.uuid4().hex[:12]}"
                created_at = now_ms

            title = str(payload.get("title") or "未命名圆桌项目").strip()[:120]
            description = str(payload.get("description") or "").strip()[:1000]
            mode = str(payload.get("mode") or "live").strip()[:16]
            if mode not in {"live", "local", "replay"}:
                mode = "live"
            pinned = 1 if payload.get("pinned") else 0
            config_json = json.dumps(payload.get("config") or {}, ensure_ascii=False)
            role_ids_json = json.dumps(list(payload.get("roleIds") or []), ensure_ascii=False)
            session_ids_json = json.dumps(
                list(dict.fromkeys(payload.get("sessionIds") or [])), ensure_ascii=False
            )
            custom_personas_json = json.dumps(list(payload.get("customPersonas") or []), ensure_ascii=False)
            meta: dict[str, Any] = {}
            for key in ("liveStatus", "liveTurns", "liveMaxTurns", "liveRoles"):
                if payload.get(key) is not None:
                    meta[key] = payload[key]
            meta_json = json.dumps(meta, ensure_ascii=False)
            notes = str(payload.get("notes") or "")[:4000]
            status = str(payload.get("status") or "active")[:32]
            updated_at = (
                _to_epoch_ms(payload["updatedAt"])
                if isinstance(payload.get("updatedAt"), (int, float))
                else now_ms
            )

            db.execute(
                """INSERT INTO server_projects
                   (project_id, user_id, title, description, mode, pinned, config_json, role_ids_json,
                    session_ids_json, custom_personas_json, meta_json, notes, status, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(project_id) DO UPDATE SET
                       title=excluded.title,
                       description=excluded.description,
                       mode=excluded.mode,
                       pinned=excluded.pinned,
                       config_json=excluded.config_json,
                       role_ids_json=excluded.role_ids_json,
                       session_ids_json=excluded.session_ids_json,
                       custom_personas_json=excluded.custom_personas_json,
                       meta_json=excluded.meta_json,
                       notes=excluded.notes,
                       status=excluded.status,
                       updated_at=excluded.updated_at""",
                (
                    project_id, user_id, title, description, mode, pinned, config_json, role_ids_json,
                    session_ids_json, custom_personas_json, meta_json, notes, status, created_at, updated_at,
                ),
            )
            row = db.execute("SELECT * FROM server_projects WHERE project_id = ?", (project_id,)).fetchone()
            return self._project_dict(row), created

    def attach_session_to_project(self, user_id: str, project_id: str, session_id: str) -> bool:
        now_ms = _to_epoch_ms()
        with self.transaction() as db:
            row = db.execute(
                "SELECT session_ids_json FROM server_projects WHERE project_id = ? AND user_id = ?",
                (project_id, user_id),
            ).fetchone()
            if row is None:
                return False
            sids = list(dict.fromkeys([*json.loads(row["session_ids_json"]), session_id]))
            db.execute(
                "UPDATE server_projects SET session_ids_json = ?, updated_at = ? WHERE project_id = ? AND user_id = ?",
                (json.dumps(sids, ensure_ascii=False), now_ms, project_id, user_id),
            )
            return True

    def delete_project(self, user_id: str, project_id: str) -> bool:
        with self.transaction() as db:
            cur = db.execute(
                "DELETE FROM server_projects WHERE project_id = ? AND user_id = ?",
                (project_id, user_id),
            )
            return cur.rowcount > 0

    # ---- Sessions & Idempotency Persistence ---------------------------------

    def save_session(
        self,
        session_id: str,
        *,
        owner_id: str,
        user_id: str | None,
        access_id: str,
        case_id: str | None,
        status: str,
        version: int,
        persisted_payload: dict[str, Any],
    ) -> None:
        now = time.time()
        with self.transaction() as db:
            db.execute(
                """INSERT INTO server_sessions
                   (session_id, owner_id, user_id, access_id, case_id, status, version, payload_json, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(session_id) DO UPDATE SET
                       owner_id=excluded.owner_id,
                       user_id=excluded.user_id,
                       access_id=excluded.access_id,
                       case_id=excluded.case_id,
                       status=excluded.status,
                       version=excluded.version,
                       payload_json=excluded.payload_json,
                       updated_at=excluded.updated_at""",
                (
                    session_id,
                    owner_id,
                    user_id,
                    access_id,
                    case_id,
                    status,
                    int(version),
                    json.dumps(persisted_payload, ensure_ascii=False),
                    now,
                    now,
                ),
            )

    def load_all_sessions(self) -> list[dict[str, Any]]:
        with closing(self._connect()) as db:
            rows = db.execute("SELECT owner_id, user_id, payload_json FROM server_sessions ORDER BY created_at ASC").fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            data = json.loads(row["payload_json"])
            data.setdefault("ownerId", row["owner_id"])
            data.setdefault("userId", row["user_id"])
            results.append(data)
        return results

    def list_user_sessions(self, user_id: str) -> list[dict[str, Any]]:
        with closing(self._connect()) as db:
            rows = db.execute(
                "SELECT session_id, status, version, payload_json, created_at, updated_at "
                "FROM server_sessions WHERE user_id = ? ORDER BY updated_at DESC",
                (user_id,),
            ).fetchall()
        items: list[dict[str, Any]] = []
        for row in rows:
            persisted = json.loads(row["payload_json"])
            snap = persisted.get("snapshot") or {}
            items.append(
                {
                    "id": row["session_id"],
                    "status": row["status"],
                    "version": row["version"],
                    "stage": snap.get("stage"),
                    "config": snap.get("config") or {},
                    "turnCount": len(snap.get("turns") or []),
                    "createdAt": _to_epoch_ms(row["created_at"]),
                    "updatedAt": _to_epoch_ms(row["updated_at"]),
                }
            )
        return items

    def idem_get(self, scope_key: str) -> dict[str, str] | None:
        with closing(self._connect()) as db:
            row = db.execute(
                "SELECT request_hash, session_id FROM server_idempotency WHERE scope_key = ?",
                (scope_key,),
            ).fetchone()
        if row is None:
            return None
        return {"requestHash": row["request_hash"], "sessionId": row["session_id"]}

    def idem_put(self, scope_key: str, request_hash: str, session_id: str) -> None:
        now = time.time()
        with self.transaction() as db:
            db.execute(
                """INSERT INTO server_idempotency(scope_key, request_hash, session_id, created_at)
                   VALUES (?, ?, ?, ?)
                   ON CONFLICT(scope_key) DO NOTHING""",
                (scope_key, request_hash, session_id, now),
            )

    def load_all_idempotency(self) -> dict[str, dict[str, str]]:
        with closing(self._connect()) as db:
            rows = db.execute("SELECT scope_key, request_hash, session_id FROM server_idempotency").fetchall()
        return {
            row["scope_key"]: {"requestHash": row["request_hash"], "sessionId": row["session_id"]}
            for row in rows
        }
