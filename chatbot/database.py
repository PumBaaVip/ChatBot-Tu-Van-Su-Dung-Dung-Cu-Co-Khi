"""
Quản lý cơ sở dữ liệu SQLite cho MECH AI (lịch sử hội thoại, ảnh đính kèm, kết quả nhận diện & thực nghiệm).
Tương thích 100% với tệp `database/mech_ai.db` hiện có.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence

from chatbot.config import DB_PATH

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS tool_categories (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    slug            TEXT NOT NULL UNIQUE,
    name_vi         TEXT NOT NULL,
    name_en         TEXT NOT NULL,
    description     TEXT NOT NULL DEFAULT '',
    created_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tools (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    tool_key            TEXT NOT NULL UNIQUE,
    category_id         INTEGER NOT NULL,
    name_en             TEXT NOT NULL,
    name_vi             TEXT NOT NULL,
    dataset_labels_json TEXT NOT NULL DEFAULT '[]',
    summary             TEXT NOT NULL DEFAULT '',
    is_mechanical_tool  INTEGER NOT NULL DEFAULT 1 CHECK (is_mechanical_tool IN (0, 1)),
    created_at          TEXT NOT NULL,
    updated_at          TEXT NOT NULL,
    FOREIGN KEY (category_id) REFERENCES tool_categories(id) ON DELETE RESTRICT ON UPDATE CASCADE
);

CREATE TABLE IF NOT EXISTS tool_knowledge (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    tool_id             INTEGER NOT NULL UNIQUE,
    purpose             TEXT NOT NULL,
    usage_guide         TEXT NOT NULL,
    maintenance_guide   TEXT NOT NULL,
    safety_warnings     TEXT NOT NULL,
    common_errors       TEXT NOT NULL DEFAULT '',
    ppe_requirements    TEXT NOT NULL DEFAULT '',
    source_reference    TEXT NOT NULL DEFAULT '',
    updated_at          TEXT NOT NULL,
    FOREIGN KEY (tool_id) REFERENCES tools(id) ON DELETE CASCADE ON UPDATE CASCADE
);

CREATE TABLE IF NOT EXISTS model_experiments (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_name            TEXT NOT NULL CHECK (dataset_name IN ('dataset_1', 'dataset_2', 'dataset_3')),
    architecture            TEXT NOT NULL CHECK (architecture IN ('resnet50', 'mobilenet_v2', 'efficientnet_b0', 'densenet121', 'vgg16')),
    num_classes             INTEGER NOT NULL CHECK (num_classes >= 2),
    train_samples           INTEGER NOT NULL CHECK (train_samples >= 0),
    val_samples             INTEGER NOT NULL CHECK (val_samples >= 0),
    test_samples            INTEGER NOT NULL CHECK (test_samples >= 0),
    epochs_completed        INTEGER NOT NULL CHECK (epochs_completed >= 1),
    best_epoch              INTEGER NOT NULL CHECK (best_epoch >= 1),
    best_val_accuracy       REAL NOT NULL CHECK (best_val_accuracy >= 0.0 AND best_val_accuracy <= 1.0),
    test_accuracy           REAL NOT NULL CHECK (test_accuracy >= 0.0 AND test_accuracy <= 1.0),
    precision_macro         REAL NOT NULL CHECK (precision_macro >= 0.0 AND precision_macro <= 1.0),
    recall_macro            REAL NOT NULL CHECK (recall_macro >= 0.0 AND recall_macro <= 1.0),
    f1_macro                REAL NOT NULL CHECK (f1_macro >= 0.0 AND f1_macro <= 1.0),
    f1_weighted             REAL NOT NULL CHECK (f1_weighted >= 0.0 AND f1_weighted <= 1.0),
    training_time_sec       REAL NOT NULL CHECK (training_time_sec >= 0.0),
    inference_ms_per_image  REAL NOT NULL CHECK (inference_ms_per_image >= 0.0),
    checkpoint_size_mb      REAL NOT NULL CHECK (checkpoint_size_mb >= 0.0),
    evaluation_device       TEXT NOT NULL DEFAULT 'cpu',
    is_recommended          INTEGER NOT NULL DEFAULT 0 CHECK (is_recommended IN (0, 1)),
    evaluated_at            TEXT NOT NULL,
    UNIQUE (dataset_name, architecture)
);

CREATE TABLE IF NOT EXISTS users (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    username        TEXT NOT NULL UNIQUE,
    full_name       TEXT NOT NULL DEFAULT '',
    password_hash   TEXT NOT NULL,
    created_at      TEXT NOT NULL,
    last_login_at   TEXT
);

CREATE TABLE IF NOT EXISTS conversations (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id         INTEGER,
    session_id      TEXT NOT NULL UNIQUE,
    title           TEXT NOT NULL DEFAULT 'Cuộc trò chuyện mới',
    active_tool_id  INTEGER,
    llm_provider    TEXT NOT NULL DEFAULT 'ml_intent_vision',
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE ON UPDATE CASCADE,
    FOREIGN KEY (active_tool_id) REFERENCES tools(id) ON DELETE SET NULL ON UPDATE CASCADE
);

CREATE TABLE IF NOT EXISTS model_results (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    image_filename          TEXT NOT NULL,
    image_path              TEXT NOT NULL DEFAULT '',
    image_sha256            TEXT NOT NULL DEFAULT '',
    dataset_name            TEXT NOT NULL CHECK (dataset_name IN ('dataset_1', 'dataset_2', 'dataset_3')),
    architecture            TEXT NOT NULL CHECK (architecture IN ('resnet50', 'mobilenet_v2', 'efficientnet_b0', 'densenet121', 'vgg16')),
    experiment_id           INTEGER,
    predicted_tool_id       INTEGER,
    predicted_label         TEXT NOT NULL,
    predicted_label_vi      TEXT NOT NULL,
    confidence              REAL NOT NULL CHECK (confidence >= 0.0 AND confidence <= 1.0),
    is_uncertain            INTEGER NOT NULL CHECK (is_uncertain IN (0, 1)),
    confidence_threshold    REAL NOT NULL CHECK (confidence_threshold > 0.0 AND confidence_threshold <= 1.0),
    top_predictions_json    TEXT NOT NULL DEFAULT '[]',
    inference_time_ms       REAL NOT NULL CHECK (inference_time_ms >= 0.0),
    conversation_id         INTEGER,
    created_at              TEXT NOT NULL,
    FOREIGN KEY (experiment_id) REFERENCES model_experiments(id) ON DELETE SET NULL ON UPDATE CASCADE,
    FOREIGN KEY (predicted_tool_id) REFERENCES tools(id) ON DELETE SET NULL ON UPDATE CASCADE,
    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE SET NULL ON UPDATE CASCADE
);

CREATE TABLE IF NOT EXISTS chat_messages (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id         INTEGER NOT NULL,
    role                    TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
    content                 TEXT NOT NULL CHECK (length(trim(content)) > 0),
    sources_json            TEXT NOT NULL DEFAULT '[]',
    related_prediction_id   INTEGER,
    latency_ms              REAL NOT NULL DEFAULT 0.0 CHECK (latency_ms >= 0.0),
    created_at              TEXT NOT NULL,
    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE ON UPDATE CASCADE,
    FOREIGN KEY (related_prediction_id) REFERENCES model_results(id) ON DELETE SET NULL ON UPDATE CASCADE
);
"""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _row_to_dict(row: Optional[sqlite3.Row]) -> Optional[Dict[str, Any]]:
    return dict(row) if row is not None else None


def _rows_to_dicts(rows: Sequence[sqlite3.Row]) -> List[Dict[str, Any]]:
    return [dict(r) for r in rows]


_PBKDF2_ITERATIONS = 200_000
_USERNAME_PATTERN = re.compile(r"^[a-z0-9_.-]{3,32}$")


def hash_password(password: str) -> str:
    """Băm mật khẩu an toàn bằng PBKDF2-HMAC-SHA256 kèm salt ngẫu nhiên."""
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), _PBKDF2_ITERATIONS)
    return f"pbkdf2_sha256${_PBKDF2_ITERATIONS}${salt}${digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Kiểm tra mật khẩu khớp với chuỗi băm lưu trong SQLite."""
    parts = (stored_hash or "").split("$")
    if len(parts) != 4 or parts[0] != "pbkdf2_sha256":
        return False
    try:
        iterations = int(parts[1])
        salt = parts[2]
        expected = bytes.fromhex(parts[3])
    except ValueError:
        return False
    computed = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), iterations)
    return hmac.compare_digest(computed, expected)


def _sanitize_user_dict(row: Optional[sqlite3.Row]) -> Optional[Dict[str, Any]]:
    if row is None:
        return None
    data = dict(row)
    data.pop("password_hash", None)
    return data


class MechAIDatabase:
    """Giao diện SQLite gọn nhẹ lưu lịch sử chat, tài khoản, ảnh nhận diện và hiệu năng 15 mô hình."""

    def __init__(self, db_path: Optional[Path | str] = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else Path(DB_PATH)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.executescript(SCHEMA_SQL)
            cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(conversations)").fetchall()}
            if "user_id" not in cols:
                conn.execute("ALTER TABLE conversations ADD COLUMN user_id INTEGER REFERENCES users(id) ON DELETE CASCADE")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_conversations_user_updated ON conversations(user_id, updated_at DESC, id DESC)"
            )

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), detect_types=sqlite3.PARSE_DECLTYPES)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def list_model_experiments(self, dataset_name: Optional[str] = None) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            if dataset_name is not None:
                rows = conn.execute(
                    "SELECT * FROM model_experiments WHERE dataset_name = ? ORDER BY test_accuracy DESC",
                    (dataset_name,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM model_experiments ORDER BY dataset_name ASC, test_accuracy DESC"
                ).fetchall()
            return _rows_to_dicts(rows)

    def get_model_experiment(self, dataset_name: str, architecture: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM model_experiments WHERE dataset_name = ? AND architecture = ?",
                (dataset_name, architecture),
            ).fetchone()
            return _row_to_dict(row)

    def get_tool_id_by_key_or_label(self, tool_key: str, label: str = "") -> Optional[int]:
        with self.connect() as conn:
            row = conn.execute("SELECT id FROM tools WHERE tool_key = ?", (tool_key,)).fetchone()
            if row:
                return int(row["id"])
            if label:
                rows = conn.execute("SELECT id, name_en, dataset_labels_json FROM tools").fetchall()
                target = label.strip().lower()
                for r in rows:
                    if str(r["name_en"]).strip().lower() == target:
                        return int(r["id"])
                    try:
                        labels = [str(x).strip().lower() for x in json.loads(r["dataset_labels_json"] or "[]")]
                        if target in labels:
                            return int(r["id"])
                    except json.JSONDecodeError:
                        pass
            return None

    def get_tool_key_by_id(self, tool_id: int) -> Optional[str]:
        with self.connect() as conn:
            row = conn.execute("SELECT tool_key FROM tools WHERE id = ?", (tool_id,)).fetchone()
            return str(row["tool_key"]) if row else None

    # ------------------------------------------------------------------
    # users CRUD & Authentication
    # ------------------------------------------------------------------
    def create_user(self, username: str, password: str, full_name: str = "") -> Dict[str, Any]:
        norm_username = (username or "").strip().lower()
        if not _USERNAME_PATTERN.fullmatch(norm_username):
            raise ValueError(
                "Tên đăng nhập phải dài 3-32 ký tự, chỉ gồm chữ thường không dấu, số hoặc '_', '.', '-'."
            )
        if len(password or "") < 6:
            raise ValueError("Mật khẩu phải có ít nhất 6 ký tự.")

        clean_name = (full_name or "").strip() or norm_username
        pw_hash = hash_password(password)
        now = utc_now_iso()
        try:
            with self.connect() as conn:
                cur = conn.execute(
                    """
                    INSERT INTO users (username, full_name, password_hash, created_at, last_login_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (norm_username, clean_name[:80], pw_hash, now, now),
                )
                uid = int(cur.lastrowid)
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"Tên đăng nhập '{norm_username}' đã tồn tại. Vui lòng chọn tên khác.") from exc
        user = self.get_user(uid)
        assert user is not None
        return user

    def get_user(self, user_id: int) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE id = ?", (int(user_id),)).fetchone()
            return _sanitize_user_dict(row)

    def authenticate_user(self, username: str, password: str) -> Optional[Dict[str, Any]]:
        norm_username = (username or "").strip().lower()
        if not norm_username or not password:
            return None
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE username = ?", (norm_username,)).fetchone()
            if row is None or not verify_password(password, str(row["password_hash"])):
                return None
            now = utc_now_iso()
            conn.execute("UPDATE users SET last_login_at = ? WHERE id = ?", (now, int(row["id"])))
            refreshed = conn.execute("SELECT * FROM users WHERE id = ?", (int(row["id"]),)).fetchone()
            return _sanitize_user_dict(refreshed)

    # ------------------------------------------------------------------
    # conversations CRUD
    # ------------------------------------------------------------------
    def get_or_create_conversation(
        self,
        session_id: str,
        title: str = "Cuộc trò chuyện mới",
        llm_provider: str = "ml_intent_vision",
        user_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        existing = self.get_conversation_by_session(session_id)
        if existing is not None:
            if user_id is not None and existing.get("user_id") not in (None, int(user_id)):
                raise PermissionError("Cuộc trò chuyện này thuộc về tài khoản khác.")
            return existing
        now = utc_now_iso()
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO conversations (user_id, session_id, title, active_tool_id, llm_provider, created_at, updated_at)
                VALUES (?, ?, ?, NULL, ?, ?, ?)
                """,
                (user_id, session_id.strip(), title.strip(), llm_provider.strip(), now, now),
            )
            conv_id = int(cur.lastrowid)
        conv = self.get_conversation(conv_id)
        assert conv is not None
        return conv

    def get_conversation(self, conversation_id: int) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM conversations WHERE id = ?", (conversation_id,)).fetchone()
            return _row_to_dict(row)

    def get_conversation_by_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM conversations WHERE session_id = ?", (session_id.strip(),)).fetchone()
            return _row_to_dict(row)

    def list_conversations(self, limit: int = 50, user_id: Optional[int] = None) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            if user_id is not None:
                rows = conn.execute(
                    "SELECT * FROM conversations WHERE user_id = ? ORDER BY updated_at DESC, id DESC LIMIT ?",
                    (int(user_id), int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM conversations ORDER BY updated_at DESC, id DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
            return _rows_to_dicts(rows)

    def update_conversation(
        self,
        conversation_id: int,
        title: Optional[str] = None,
        active_tool_id: Optional[int] = None,
        clear_active_tool: bool = False,
        llm_provider: Optional[str] = None,
    ) -> bool:
        existing = self.get_conversation(conversation_id)
        if existing is None:
            return False
        next_tool = None if clear_active_tool else (
            active_tool_id if active_tool_id is not None else existing["active_tool_id"]
        )
        with self.connect() as conn:
            conn.execute(
                """
                UPDATE conversations
                SET title = ?, active_tool_id = ?, llm_provider = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    title if title is not None else existing["title"],
                    next_tool,
                    llm_provider if llm_provider is not None else existing["llm_provider"],
                    utc_now_iso(),
                    conversation_id,
                ),
            )
        return True

    def delete_conversation(self, conversation_id: int) -> bool:
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # model_results & chat_messages CRUD
    # ------------------------------------------------------------------
    def log_model_result(
        self,
        image_filename: str,
        dataset_name: str,
        architecture: str,
        predicted_label: str,
        predicted_label_vi: str,
        confidence: float,
        is_uncertain: bool,
        confidence_threshold: float,
        top_predictions: List[Dict[str, Any]],
        inference_time_ms: float,
        image_path: str = "",
        image_sha256: str = "",
        predicted_tool_id: Optional[int] = None,
        conversation_id: Optional[int] = None,
    ) -> int:
        exp = self.get_model_experiment(dataset_name, architecture)
        experiment_id = int(exp["id"]) if exp is not None else None
        now = utc_now_iso()
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO model_results (
                    image_filename, image_path, image_sha256,
                    dataset_name, architecture, experiment_id,
                    predicted_tool_id, predicted_label, predicted_label_vi,
                    confidence, is_uncertain, confidence_threshold,
                    top_predictions_json, inference_time_ms,
                    conversation_id, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    image_filename,
                    image_path,
                    image_sha256,
                    dataset_name,
                    architecture,
                    experiment_id,
                    predicted_tool_id,
                    predicted_label,
                    predicted_label_vi,
                    float(confidence),
                    1 if is_uncertain else 0,
                    float(confidence_threshold),
                    json.dumps(top_predictions, ensure_ascii=False),
                    float(inference_time_ms),
                    conversation_id,
                    now,
                ),
            )
            return int(cur.lastrowid)

    def list_model_results(self, conversation_id: Optional[int] = None, limit: int = 50) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            if conversation_id is not None:
                rows = conn.execute(
                    "SELECT * FROM model_results WHERE conversation_id = ? ORDER BY id DESC LIMIT ?",
                    (conversation_id, int(limit)),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM model_results ORDER BY id DESC LIMIT ?", (int(limit),)).fetchall()
            return _rows_to_dicts(rows)

    def add_chat_message(
        self,
        conversation_id: int,
        role: str,
        content: str,
        sources: Any = (),
        related_prediction_id: Optional[int] = None,
        latency_ms: float = 0.0,
    ) -> int:
        now = utc_now_iso()
        serialized = json.dumps(sources if isinstance(sources, dict) else list(sources), ensure_ascii=False)
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO chat_messages (
                    conversation_id, role, content, sources_json,
                    related_prediction_id, latency_ms, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (conversation_id, role.strip(), content.strip(), serialized, related_prediction_id, float(latency_ms), now),
            )
            conn.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conversation_id))
            return int(cur.lastrowid)

    def list_chat_messages(self, conversation_id: int) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM chat_messages WHERE conversation_id = ? ORDER BY id ASC",
                (conversation_id,),
            ).fetchall()
            return _rows_to_dicts(rows)
