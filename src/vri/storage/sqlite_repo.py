"""SQLite + NumPy vector repository implementation for local dev, testing, and single-node deployments."""

import json
import sqlite3
import threading
from pathlib import Path

import numpy as np

from vri.schemas.v1 import (
    AnalysisJob,
    ContributionConsent,
    EvaluationV1,
    HumanReviewDecision,
    PermissionStatus,
    SceneSequenceV1,
    TakedownReport,
    TriageDecision,
    VideoV1,
    Visibility,
)
from vri.storage.base import (
    APIKeyRecord,
    CreditLedgerEntry,
    Repository,
    TeamRecord,
    UserRecord,
    utc_now_iso,
)


class InsufficientCreditsError(ValueError):
    """Raised when a credit debit would make a user's balance negative."""


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / denom)


class SQLiteNumpyRepository(Repository):
    """Thread-safe SQLite + NumPy cosine-vector repository."""

    def __init__(self, db_path: str = "./vri_dev.db") -> None:
        self.db_path = db_path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
        self.init_schema()

    def init_schema(self) -> None:
        ddl = """
        CREATE TABLE IF NOT EXISTS teams (
            team_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            owner_id TEXT NOT NULL,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS users (
            user_id TEXT PRIMARY KEY,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            full_name TEXT NOT NULL DEFAULT '',
            role TEXT NOT NULL DEFAULT 'user',
            tier TEXT NOT NULL DEFAULT 'free',
            team_id TEXT,
            credits_balance INTEGER NOT NULL DEFAULT 20,
            monthly_analyses_used INTEGER NOT NULL DEFAULT 0,
            monthly_api_queries_used INTEGER NOT NULL DEFAULT 0,
            stripe_customer_id TEXT,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS api_keys (
            key_id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            team_id TEXT,
            name TEXT NOT NULL,
            key_prefix TEXT NOT NULL,
            key_hash TEXT UNIQUE NOT NULL,
            scopes_json TEXT NOT NULL,
            revoked INTEGER NOT NULL DEFAULT 0,
            last_used_at TEXT,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS credit_ledger (
            entry_id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            delta INTEGER NOT NULL,
            balance_after INTEGER NOT NULL,
            reason TEXT NOT NULL,
            idempotency_key TEXT UNIQUE NOT NULL,
            reference_id TEXT,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS stripe_events (
            event_id TEXT PRIMARY KEY,
            event_type TEXT NOT NULL,
            processed_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS videos (
            video_id TEXT PRIMARY KEY,
            owner_id TEXT NOT NULL,
            team_id TEXT,
            visibility TEXT NOT NULL,
            source_url TEXT,
            source_platform TEXT NOT NULL,
            product_category TEXT NOT NULL,
            video_type TEXT NOT NULL,
            duration_seconds REAL NOT NULL,
            payload_json TEXT NOT NULL,
            embedding_blob BLOB,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_videos_visibility ON videos(visibility);
        CREATE INDEX IF NOT EXISTS idx_videos_owner ON videos(owner_id);
        CREATE INDEX IF NOT EXISTS idx_videos_source_url ON videos(source_url);

        CREATE TABLE IF NOT EXISTS sequences (
            sequence_id TEXT PRIMARY KEY,
            video_id TEXT NOT NULL,
            sequence_index INTEGER NOT NULL,
            start_time REAL NOT NULL,
            end_time REAL NOT NULL,
            duration_seconds REAL NOT NULL,
            narrative_role TEXT NOT NULL,
            audio_mode TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            embedding_blob BLOB
        );
        CREATE INDEX IF NOT EXISTS idx_sequences_video ON sequences(video_id);

        CREATE TABLE IF NOT EXISTS analysis_jobs (
            job_id TEXT PRIMARY KEY,
            video_id TEXT NOT NULL,
            owner_id TEXT NOT NULL,
            status TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS evaluations (
            evaluation_id TEXT PRIMARY KEY,
            video_id TEXT UNIQUE NOT NULL,
            triage_decision TEXT NOT NULL,
            human_review_decision TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS contribution_consents (
            consent_id TEXT PRIMARY KEY,
            video_id TEXT UNIQUE NOT NULL,
            user_id TEXT NOT NULL,
            opted_in INTEGER NOT NULL,
            payload_json TEXT NOT NULL,
            consented_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS takedown_reports (
            takedown_id TEXT PRIMARY KEY,
            target_video_id TEXT,
            target_source_url TEXT,
            status TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        """
        with self._lock:
            self._conn.executescript(ddl)
            self._conn.commit()

    def _row_to_user(self, row: sqlite3.Row | None) -> UserRecord | None:
        if row is None:
            return None
        return UserRecord(
            user_id=row["user_id"],
            email=row["email"],
            password_hash=row["password_hash"],
            full_name=row["full_name"],
            role=row["role"],
            tier=row["tier"],
            team_id=row["team_id"],
            credits_balance=row["credits_balance"],
            monthly_analyses_used=row["monthly_analyses_used"],
            monthly_api_queries_used=row["monthly_api_queries_used"],
            stripe_customer_id=row["stripe_customer_id"],
            created_at=row["created_at"],
        )

    def create_user(self, user: UserRecord) -> UserRecord:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO users (
                    user_id, email, password_hash, full_name, role, tier, team_id,
                    credits_balance, monthly_analyses_used, monthly_api_queries_used,
                    stripe_customer_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user.user_id,
                    user.email.lower().strip(),
                    user.password_hash,
                    user.full_name,
                    user.role,
                    user.tier,
                    user.team_id,
                    user.credits_balance,
                    user.monthly_analyses_used,
                    user.monthly_api_queries_used,
                    user.stripe_customer_id,
                    user.created_at,
                ),
            )
            self._conn.commit()
        return user

    def get_user_by_email(self, email: str) -> UserRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM users WHERE email = ?", (email.lower().strip(),)
            ).fetchone()
            return self._row_to_user(row)

    def get_user_by_id(self, user_id: str) -> UserRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM users WHERE user_id = ?", (user_id,)
            ).fetchone()
            return self._row_to_user(row)

    def update_user_tier_and_customer(
        self, user_id: str, *, tier: str | None = None, stripe_customer_id: str | None = None
    ) -> UserRecord | None:
        with self._lock:
            if tier is not None:
                self._conn.execute("UPDATE users SET tier = ? WHERE user_id = ?", (tier, user_id))
            if stripe_customer_id is not None:
                self._conn.execute(
                    "UPDATE users SET stripe_customer_id = ? WHERE user_id = ?",
                    (stripe_customer_id, user_id),
                )
            self._conn.commit()
        return self.get_user_by_id(user_id)

    def increment_user_usage(
        self, user_id: str, *, analyses_delta: int = 0, api_queries_delta: int = 0
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                UPDATE users
                SET monthly_analyses_used = monthly_analyses_used + ?,
                    monthly_api_queries_used = monthly_api_queries_used + ?
                WHERE user_id = ?
                """,
                (analyses_delta, api_queries_delta, user_id),
            )
            self._conn.commit()

    def create_team(self, team: TeamRecord) -> TeamRecord:
        with self._lock:
            self._conn.execute(
                "INSERT INTO teams (team_id, name, owner_id, created_at) VALUES (?, ?, ?, ?)",
                (team.team_id, team.name, team.owner_id, team.created_at),
            )
            self._conn.commit()
        return team

    def get_team(self, team_id: str) -> TeamRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM teams WHERE team_id = ?", (team_id,)).fetchone()
            if row is None:
                return None
            return TeamRecord(
                team_id=row["team_id"],
                name=row["name"],
                owner_id=row["owner_id"],
                created_at=row["created_at"],
            )

    def set_user_team(self, user_id: str, team_id: str) -> None:
        with self._lock:
            self._conn.execute("UPDATE users SET team_id = ? WHERE user_id = ?", (team_id, user_id))
            self._conn.commit()

    def create_api_key(self, record: APIKeyRecord) -> APIKeyRecord:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO api_keys (
                    key_id, user_id, team_id, name, key_prefix, key_hash, scopes_json,
                    revoked, last_used_at, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.key_id,
                    record.user_id,
                    record.team_id,
                    record.name,
                    record.key_prefix,
                    record.key_hash,
                    json.dumps(record.scopes),
                    1 if record.revoked else 0,
                    record.last_used_at,
                    record.created_at,
                ),
            )
            self._conn.commit()
        return record

    def _row_to_api_key(self, row: sqlite3.Row | None) -> APIKeyRecord | None:
        if row is None:
            return None
        return APIKeyRecord(
            key_id=row["key_id"],
            user_id=row["user_id"],
            team_id=row["team_id"],
            name=row["name"],
            key_prefix=row["key_prefix"],
            key_hash=row["key_hash"],
            scopes=json.loads(row["scopes_json"]),
            revoked=bool(row["revoked"]),
            last_used_at=row["last_used_at"],
            created_at=row["created_at"],
        )

    def get_api_key_by_hash(self, key_hash: str) -> APIKeyRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM api_keys WHERE key_hash = ?", (key_hash,)
            ).fetchone()
            return self._row_to_api_key(row)

    def list_api_keys(self, user_id: str) -> list[APIKeyRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM api_keys WHERE user_id = ? ORDER BY created_at DESC", (user_id,)
            ).fetchall()
            return [r for r in (self._row_to_api_key(row) for row in rows) if r is not None]

    def revoke_api_key(self, key_id: str, user_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "UPDATE api_keys SET revoked = 1 WHERE key_id = ? AND user_id = ?",
                (key_id, user_id),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def touch_api_key(self, key_id: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE api_keys SET last_used_at = ? WHERE key_id = ?",
                (utc_now_iso(), key_id),
            )
            self._conn.commit()

    def apply_credit_delta(
        self,
        *,
        entry_id: str,
        user_id: str,
        delta: int,
        reason: str,
        idempotency_key: str,
        reference_id: str | None = None,
    ) -> CreditLedgerEntry:
        with self._lock:
            existing = self._conn.execute(
                "SELECT * FROM credit_ledger WHERE idempotency_key = ?", (idempotency_key,)
            ).fetchone()
            if existing is not None:
                return CreditLedgerEntry(
                    entry_id=existing["entry_id"],
                    user_id=existing["user_id"],
                    delta=existing["delta"],
                    balance_after=existing["balance_after"],
                    reason=existing["reason"],
                    idempotency_key=existing["idempotency_key"],
                    reference_id=existing["reference_id"],
                    created_at=existing["created_at"],
                )

            user_row = self._conn.execute(
                "SELECT credits_balance FROM users WHERE user_id = ?", (user_id,)
            ).fetchone()
            if user_row is None:
                raise KeyError(f"User not found: {user_id}")
            new_balance = int(user_row["credits_balance"]) + int(delta)
            if new_balance < 0:
                raise InsufficientCreditsError(
                    f"Insufficient credits: balance={user_row['credits_balance']}, required={abs(delta)}"
                )

            now = utc_now_iso()
            self._conn.execute(
                "UPDATE users SET credits_balance = ? WHERE user_id = ?",
                (new_balance, user_id),
            )
            self._conn.execute(
                """
                INSERT INTO credit_ledger (
                    entry_id, user_id, delta, balance_after, reason, idempotency_key,
                    reference_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (entry_id, user_id, delta, new_balance, reason, idempotency_key, reference_id, now),
            )
            self._conn.commit()
            return CreditLedgerEntry(
                entry_id=entry_id,
                user_id=user_id,
                delta=delta,
                balance_after=new_balance,
                reason=reason,
                idempotency_key=idempotency_key,
                reference_id=reference_id,
                created_at=now,
            )

    def list_credit_ledger(self, user_id: str, limit: int = 50) -> list[CreditLedgerEntry]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM credit_ledger WHERE user_id = ? ORDER BY created_at DESC LIMIT ?",
                (user_id, limit),
            ).fetchall()
            return [
                CreditLedgerEntry(
                    entry_id=r["entry_id"],
                    user_id=r["user_id"],
                    delta=r["delta"],
                    balance_after=r["balance_after"],
                    reason=r["reason"],
                    idempotency_key=r["idempotency_key"],
                    reference_id=r["reference_id"],
                    created_at=r["created_at"],
                )
                for r in rows
            ]

    def record_stripe_event_if_new(self, event_id: str, event_type: str) -> bool:
        with self._lock:
            existing = self._conn.execute(
                "SELECT event_id FROM stripe_events WHERE event_id = ?", (event_id,)
            ).fetchone()
            if existing is not None:
                return False
            self._conn.execute(
                "INSERT INTO stripe_events (event_id, event_type, processed_at) VALUES (?, ?, ?)",
                (event_id, event_type, utc_now_iso()),
            )
            self._conn.commit()
            return True

    def save_job(self, job: AnalysisJob) -> AnalysisJob:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO analysis_jobs (job_id, video_id, owner_id, status, payload_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET
                    status = excluded.status,
                    payload_json = excluded.payload_json,
                    updated_at = excluded.updated_at
                """,
                (
                    job.job_id,
                    job.video_id,
                    job.owner_id,
                    job.status.value,
                    job.model_dump_json(),
                    job.created_at.isoformat(),
                    job.updated_at.isoformat(),
                ),
            )
            self._conn.commit()
        return job

    def get_job(self, job_id: str) -> AnalysisJob | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM analysis_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            if row is None:
                return None
            return AnalysisJob.model_validate_json(row["payload_json"])

    def list_jobs_for_user(self, user_id: str, limit: int = 50) -> list[AnalysisJob]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT payload_json FROM analysis_jobs WHERE owner_id = ? ORDER BY created_at DESC LIMIT ?",
                (user_id, limit),
            ).fetchall()
            return [AnalysisJob.model_validate_json(r["payload_json"]) for r in rows]

    def save_video(self, video: VideoV1) -> VideoV1:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO videos (
                    video_id, owner_id, team_id, visibility, source_url, source_platform,
                    product_category, video_type, duration_seconds, payload_json,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(video_id) DO UPDATE SET
                    visibility = excluded.visibility,
                    product_category = excluded.product_category,
                    video_type = excluded.video_type,
                    duration_seconds = excluded.duration_seconds,
                    payload_json = excluded.payload_json,
                    updated_at = excluded.updated_at
                """,
                (
                    video.video_id,
                    video.owner_id,
                    video.team_id,
                    video.visibility.value,
                    video.source_url,
                    video.source_platform.value,
                    video.product_category,
                    video.video_type,
                    video.duration_seconds,
                    video.model_dump_json(),
                    video.created_at.isoformat(),
                    video.updated_at.isoformat(),
                ),
            )
            self._conn.commit()
        return video

    def get_video(self, video_id: str) -> VideoV1 | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM videos WHERE video_id = ?", (video_id,)
            ).fetchone()
            if row is None:
                return None
            return VideoV1.model_validate_json(row["payload_json"])

    def list_videos_for_user(self, user_id: str, team_id: str | None = None) -> list[VideoV1]:
        with self._lock:
            if team_id:
                rows = self._conn.execute(
                    """
                    SELECT payload_json FROM videos
                    WHERE owner_id = ? OR (visibility = 'team' AND team_id = ?)
                    ORDER BY created_at DESC
                    """,
                    (user_id, team_id),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT payload_json FROM videos WHERE owner_id = ? ORDER BY created_at DESC",
                    (user_id,),
                ).fetchall()
            return [VideoV1.model_validate_json(r["payload_json"]) for r in rows]

    def update_video_visibility(
        self, video_id: str, visibility: Visibility, permission_status: str | None = None
    ) -> VideoV1 | None:
        video = self.get_video(video_id)
        if video is None:
            return None
        video.visibility = visibility
        if permission_status is not None:
            video.provenance.permission_status = PermissionStatus(permission_status)
        return self.save_video(video)

    def save_sequences(self, video_id: str, sequences: list[SceneSequenceV1]) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM sequences WHERE video_id = ?", (video_id,))
            for seq in sequences:
                self._conn.execute(
                    """
                    INSERT INTO sequences (
                        sequence_id, video_id, sequence_index, start_time, end_time,
                        duration_seconds, narrative_role, audio_mode, payload_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        seq.sequence_id,
                        seq.video_id,
                        seq.sequence_index,
                        seq.start_time,
                        seq.end_time,
                        seq.duration_seconds,
                        seq.creative_interpretation.narrative_role.value,
                        seq.creative_interpretation.audio_storytelling_mode.value,
                        seq.model_dump_json(),
                    ),
                )
            self._conn.commit()

    def get_sequences_for_video(self, video_id: str) -> list[SceneSequenceV1]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT payload_json FROM sequences WHERE video_id = ? ORDER BY sequence_index ASC",
                (video_id,),
            ).fetchall()
            return [SceneSequenceV1.model_validate_json(r["payload_json"]) for r in rows]

    def get_sequence(self, sequence_id: str) -> SceneSequenceV1 | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM sequences WHERE sequence_id = ?", (sequence_id,)
            ).fetchone()
            if row is None:
                return None
            return SceneSequenceV1.model_validate_json(row["payload_json"])

    def save_sequence_embedding(self, sequence_id: str, video_id: str, vector: list[float]) -> None:
        arr = np.asarray(vector, dtype=np.float32)
        with self._lock:
            self._conn.execute(
                "UPDATE sequences SET embedding_blob = ? WHERE sequence_id = ? AND video_id = ?",
                (arr.tobytes(), sequence_id, video_id),
            )
            self._conn.commit()

    def save_video_embedding(self, video_id: str, vector: list[float]) -> None:
        arr = np.asarray(vector, dtype=np.float32)
        with self._lock:
            self._conn.execute(
                "UPDATE videos SET embedding_blob = ? WHERE video_id = ?",
                (arr.tobytes(), video_id),
            )
            self._conn.commit()

    def search_sequence_vectors(
        self,
        *,
        query_vector: list[float] | None,
        viewer_user_id: str | None,
        viewer_team_id: str | None,
        include_private: bool = True,
        include_team: bool = True,
        include_shared: bool = True,
        product_category: str | None = None,
        video_type: str | None = None,
        narrative_role: str | None = None,
        audio_mode: str | None = None,
        min_duration: float | None = None,
        max_duration: float | None = None,
        limit: int = 50,
    ) -> list[tuple[SceneSequenceV1, VideoV1, float]]:
        vis_clauses: list[str] = []
        params: list[object] = []

        if include_shared:
            vis_clauses.append("v.visibility = 'shared'")
        if include_private and viewer_user_id:
            vis_clauses.append("(v.visibility = 'private' AND v.owner_id = ?)")
            params.append(viewer_user_id)
        if include_team and viewer_team_id:
            vis_clauses.append("(v.visibility = 'team' AND v.team_id = ?)")
            params.append(viewer_team_id)

        if not vis_clauses:
            return []

        where_parts = [f"({' OR '.join(vis_clauses)})"]
        if product_category:
            where_parts.append("LOWER(v.product_category) = LOWER(?)")
            params.append(product_category)
        if video_type:
            where_parts.append("LOWER(v.video_type) = LOWER(?)")
            params.append(video_type)
        if narrative_role:
            where_parts.append("s.narrative_role = ?")
            params.append(narrative_role)
        if audio_mode:
            where_parts.append("s.audio_mode = ?")
            params.append(audio_mode)
        if min_duration is not None:
            where_parts.append("s.duration_seconds >= ?")
            params.append(min_duration)
        if max_duration is not None:
            where_parts.append("s.duration_seconds <= ?")
            params.append(max_duration)

        sql = f"""
            SELECT s.payload_json AS seq_json, s.embedding_blob AS seq_vec, v.payload_json AS vid_json
            FROM sequences s
            JOIN videos v ON v.video_id = s.video_id
            WHERE {' AND '.join(where_parts)}
        """
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()

        q_arr = np.asarray(query_vector, dtype=np.float32) if query_vector else None
        results: list[tuple[SceneSequenceV1, VideoV1, float]] = []
        for row in rows:
            video = VideoV1.model_validate_json(row["vid_json"])
            if video.provenance.permission_status == PermissionStatus.TAKEDOWN_REMOVED:
                continue
            seq = SceneSequenceV1.model_validate_json(row["seq_json"])
            score = 0.5
            if q_arr is not None and row["seq_vec"] is not None:
                vec = np.frombuffer(row["seq_vec"], dtype=np.float32)
                if vec.shape == q_arr.shape:
                    score = _cosine_similarity(q_arr, vec)
            results.append((seq, video, score))

        results.sort(key=lambda item: item[2], reverse=True)
        return results[:limit]

    def find_most_similar_shared_video(
        self, video_vector: list[float], exclude_video_id: str | None = None
    ) -> tuple[str | None, float]:
        q_arr = np.asarray(video_vector, dtype=np.float32)
        with self._lock:
            rows = self._conn.execute(
                "SELECT video_id, embedding_blob FROM videos WHERE visibility = 'shared' AND embedding_blob IS NOT NULL"
            ).fetchall()
        best_id: str | None = None
        best_sim = 0.0
        for row in rows:
            vid = row["video_id"]
            if exclude_video_id and vid == exclude_video_id:
                continue
            vec = np.frombuffer(row["embedding_blob"], dtype=np.float32)
            if vec.shape == q_arr.shape:
                sim = _cosine_similarity(q_arr, vec)
                if sim > best_sim:
                    best_sim = sim
                    best_id = vid
        return best_id, best_sim

    def save_evaluation(self, evaluation: EvaluationV1) -> EvaluationV1:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO evaluations (evaluation_id, video_id, triage_decision, human_review_decision, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(video_id) DO UPDATE SET
                    triage_decision = excluded.triage_decision,
                    human_review_decision = excluded.human_review_decision,
                    payload_json = excluded.payload_json
                """,
                (
                    evaluation.evaluation_id,
                    evaluation.video_id,
                    evaluation.triage_decision.value,
                    evaluation.human_review_decision.value,
                    evaluation.model_dump_json(),
                    evaluation.created_at.isoformat(),
                ),
            )
            self._conn.commit()
        return evaluation

    def get_evaluation_for_video(self, video_id: str) -> EvaluationV1 | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM evaluations WHERE video_id = ?", (video_id,)
            ).fetchone()
            if row is None:
                return None
            return EvaluationV1.model_validate_json(row["payload_json"])

    def list_admin_review_queue(
        self, include_resolved: bool = False
    ) -> list[tuple[VideoV1, EvaluationV1]]:
        with self._lock:
            if include_resolved:
                rows = self._conn.execute(
                    """
                    SELECT v.payload_json AS v_json, e.payload_json AS e_json
                    FROM evaluations e
                    JOIN videos v ON v.video_id = e.video_id
                    WHERE e.triage_decision = ?
                    ORDER BY e.created_at DESC
                    """,
                    (TriageDecision.ADMIN_REVIEW.value,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT v.payload_json AS v_json, e.payload_json AS e_json
                    FROM evaluations e
                    JOIN videos v ON v.video_id = e.video_id
                    WHERE e.human_review_decision = ?
                    ORDER BY e.created_at ASC
                    """,
                    (HumanReviewDecision.PENDING.value,),
                ).fetchall()
            return [
                (
                    VideoV1.model_validate_json(r["v_json"]),
                    EvaluationV1.model_validate_json(r["e_json"]),
                )
                for r in rows
            ]

    def save_consent(self, consent: ContributionConsent) -> ContributionConsent:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO contribution_consents (consent_id, video_id, user_id, opted_in, payload_json, consented_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(video_id) DO UPDATE SET
                    opted_in = excluded.opted_in,
                    payload_json = excluded.payload_json,
                    consented_at = excluded.consented_at
                """,
                (
                    consent.consent_id,
                    consent.video_id,
                    consent.user_id,
                    1 if consent.opted_in else 0,
                    consent.model_dump_json(),
                    consent.consented_at.isoformat(),
                ),
            )
            self._conn.commit()
        return consent

    def get_consent_for_video(self, video_id: str) -> ContributionConsent | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM contribution_consents WHERE video_id = ?", (video_id,)
            ).fetchone()
            if row is None:
                return None
            return ContributionConsent.model_validate_json(row["payload_json"])

    def save_takedown(self, report: TakedownReport) -> TakedownReport:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO takedown_reports (takedown_id, target_video_id, target_source_url, status, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(takedown_id) DO UPDATE SET
                    status = excluded.status,
                    payload_json = excluded.payload_json
                """,
                (
                    report.takedown_id,
                    report.target_video_id,
                    report.target_source_url,
                    report.status.value,
                    report.model_dump_json(),
                    report.created_at.isoformat(),
                ),
            )
            self._conn.commit()
        return report

    def get_takedown(self, takedown_id: str) -> TakedownReport | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM takedown_reports WHERE takedown_id = ?", (takedown_id,)
            ).fetchone()
            if row is None:
                return None
            return TakedownReport.model_validate_json(row["payload_json"])

    def list_takedowns(self, status: str | None = None) -> list[TakedownReport]:
        with self._lock:
            if status:
                rows = self._conn.execute(
                    "SELECT payload_json FROM takedown_reports WHERE status = ? ORDER BY created_at DESC",
                    (status,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT payload_json FROM takedown_reports ORDER BY created_at DESC"
                ).fetchall()
            return [TakedownReport.model_validate_json(r["payload_json"]) for r in rows]

    def find_videos_by_source_url(self, source_url: str) -> list[VideoV1]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT payload_json FROM videos WHERE source_url = ?", (source_url,)
            ).fetchall()
            return [VideoV1.model_validate_json(r["payload_json"]) for r in rows]
