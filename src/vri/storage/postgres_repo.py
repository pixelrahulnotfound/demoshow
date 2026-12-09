"""Production PostgreSQL + pgvector repository implementation."""

import json
from pathlib import Path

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


def _vector_literal(vec: list[float]) -> str:
    return "[" + ",".join(f"{float(x):.6f}" for x in vec) + "]"


class PostgresPgVectorRepository(Repository):
    """PostgreSQL + pgvector production repository (requires psycopg[binary] and pgvector)."""

    def __init__(self, database_url: str) -> None:
        try:
            import psycopg  # type: ignore[import-not-found]
            from psycopg.rows import dict_row  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "PostgreSQL backend requires 'psycopg[binary]' and 'pgvector'. "
                "Install with: pip install 'video-reference-intelligence[postgres]'"
            ) from exc
        self._psycopg = psycopg
        self._dict_row = dict_row
        self.database_url = database_url
        self.init_schema()

    def _connect(self):
        return self._psycopg.connect(self.database_url, row_factory=self._dict_row)

    def init_schema(self) -> None:
        migration = Path(__file__).parent / "migrations" / "001_init_pgvector.sql"
        sql = migration.read_text(encoding="utf-8")
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql)
            conn.commit()

    def _row_to_user(self, row: dict | None) -> UserRecord | None:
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
            created_at=str(row["created_at"]),
        )

    def create_user(self, user: UserRecord) -> UserRecord:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO users (
                    user_id, email, password_hash, full_name, role, tier, team_id,
                    credits_balance, monthly_analyses_used, monthly_api_queries_used,
                    stripe_customer_id
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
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
                ),
            )
            conn.commit()
        return user

    def get_user_by_email(self, email: str) -> UserRecord | None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT * FROM users WHERE email = %s", (email.lower().strip(),))
            return self._row_to_user(cur.fetchone())

    def get_user_by_id(self, user_id: str) -> UserRecord | None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT * FROM users WHERE user_id = %s", (user_id,))
            return self._row_to_user(cur.fetchone())

    def update_user_tier_and_customer(
        self, user_id: str, *, tier: str | None = None, stripe_customer_id: str | None = None
    ) -> UserRecord | None:
        with self._connect() as conn, conn.cursor() as cur:
            if tier is not None:
                cur.execute("UPDATE users SET tier = %s WHERE user_id = %s", (tier, user_id))
            if stripe_customer_id is not None:
                cur.execute(
                    "UPDATE users SET stripe_customer_id = %s WHERE user_id = %s",
                    (stripe_customer_id, user_id),
                )
            conn.commit()
        return self.get_user_by_id(user_id)

    def increment_user_usage(
        self, user_id: str, *, analyses_delta: int = 0, api_queries_delta: int = 0
    ) -> None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                UPDATE users
                SET monthly_analyses_used = monthly_analyses_used + %s,
                    monthly_api_queries_used = monthly_api_queries_used + %s
                WHERE user_id = %s
                """,
                (analyses_delta, api_queries_delta, user_id),
            )
            conn.commit()

    def create_team(self, team: TeamRecord) -> TeamRecord:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                "INSERT INTO teams (team_id, name, owner_id) VALUES (%s, %s, %s)",
                (team.team_id, team.name, team.owner_id),
            )
            conn.commit()
        return team

    def get_team(self, team_id: str) -> TeamRecord | None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT * FROM teams WHERE team_id = %s", (team_id,))
            row = cur.fetchone()
            if not row:
                return None
            return TeamRecord(
                team_id=row["team_id"],
                name=row["name"],
                owner_id=row["owner_id"],
                created_at=str(row["created_at"]),
            )

    def set_user_team(self, user_id: str, team_id: str) -> None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("UPDATE users SET team_id = %s WHERE user_id = %s", (team_id, user_id))
            conn.commit()

    def create_api_key(self, record: APIKeyRecord) -> APIKeyRecord:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO api_keys (key_id, user_id, team_id, name, key_prefix, key_hash, scopes_json, revoked)
                VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s)
                """,
                (
                    record.key_id,
                    record.user_id,
                    record.team_id,
                    record.name,
                    record.key_prefix,
                    record.key_hash,
                    json.dumps(record.scopes),
                    record.revoked,
                ),
            )
            conn.commit()
        return record

    def _row_to_key(self, row: dict | None) -> APIKeyRecord | None:
        if not row:
            return None
        scopes = row["scopes_json"] if isinstance(row["scopes_json"], list) else json.loads(row["scopes_json"])
        return APIKeyRecord(
            key_id=row["key_id"],
            user_id=row["user_id"],
            team_id=row["team_id"],
            name=row["name"],
            key_prefix=row["key_prefix"],
            key_hash=row["key_hash"],
            scopes=scopes,
            revoked=bool(row["revoked"]),
            last_used_at=str(row["last_used_at"]) if row["last_used_at"] else None,
            created_at=str(row["created_at"]),
        )

    def get_api_key_by_hash(self, key_hash: str) -> APIKeyRecord | None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT * FROM api_keys WHERE key_hash = %s", (key_hash,))
            return self._row_to_key(cur.fetchone())

    def list_api_keys(self, user_id: str) -> list[APIKeyRecord]:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT * FROM api_keys WHERE user_id = %s ORDER BY created_at DESC", (user_id,))
            return [k for k in (self._row_to_key(r) for r in cur.fetchall()) if k is not None]

    def revoke_api_key(self, key_id: str, user_id: str) -> bool:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                "UPDATE api_keys SET revoked = TRUE WHERE key_id = %s AND user_id = %s",
                (key_id, user_id),
            )
            conn.commit()
            return cur.rowcount > 0

    def touch_api_key(self, key_id: str) -> None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("UPDATE api_keys SET last_used_at = NOW() WHERE key_id = %s", (key_id,))
            conn.commit()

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
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT * FROM credit_ledger WHERE idempotency_key = %s", (idempotency_key,)
            )
            existing = cur.fetchone()
            if existing:
                return CreditLedgerEntry(
                    entry_id=existing["entry_id"],
                    user_id=existing["user_id"],
                    delta=existing["delta"],
                    balance_after=existing["balance_after"],
                    reason=existing["reason"],
                    idempotency_key=existing["idempotency_key"],
                    reference_id=existing["reference_id"],
                    created_at=str(existing["created_at"]),
                )
            cur.execute(
                "SELECT credits_balance FROM users WHERE user_id = %s FOR UPDATE", (user_id,)
            )
            row = cur.fetchone()
            if not row:
                raise KeyError(f"User not found: {user_id}")
            new_balance = int(row["credits_balance"]) + int(delta)
            if new_balance < 0:
                raise ValueError(
                    f"Insufficient credits: balance={row['credits_balance']}, required={abs(delta)}"
                )
            cur.execute(
                "UPDATE users SET credits_balance = %s WHERE user_id = %s",
                (new_balance, user_id),
            )
            cur.execute(
                """
                INSERT INTO credit_ledger (entry_id, user_id, delta, balance_after, reason, idempotency_key, reference_id)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                """,
                (entry_id, user_id, delta, new_balance, reason, idempotency_key, reference_id),
            )
            conn.commit()
            return CreditLedgerEntry(
                entry_id=entry_id,
                user_id=user_id,
                delta=delta,
                balance_after=new_balance,
                reason=reason,
                idempotency_key=idempotency_key,
                reference_id=reference_id,
                created_at=utc_now_iso(),
            )

    def list_credit_ledger(self, user_id: str, limit: int = 50) -> list[CreditLedgerEntry]:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT * FROM credit_ledger WHERE user_id = %s ORDER BY created_at DESC LIMIT %s",
                (user_id, limit),
            )
            return [
                CreditLedgerEntry(
                    entry_id=r["entry_id"],
                    user_id=r["user_id"],
                    delta=r["delta"],
                    balance_after=r["balance_after"],
                    reason=r["reason"],
                    idempotency_key=r["idempotency_key"],
                    reference_id=r["reference_id"],
                    created_at=str(r["created_at"]),
                )
                for r in cur.fetchall()
            ]

    def record_stripe_event_if_new(self, event_id: str, event_type: str) -> bool:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO stripe_events (event_id, event_type)
                VALUES (%s, %s)
                ON CONFLICT (event_id) DO NOTHING
                """,
                (event_id, event_type),
            )
            inserted = cur.rowcount > 0
            conn.commit()
            return inserted

    def save_job(self, job: AnalysisJob) -> AnalysisJob:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO analysis_jobs (job_id, video_id, owner_id, status, payload_json)
                VALUES (%s, %s, %s, %s, %s::jsonb)
                ON CONFLICT (job_id) DO UPDATE SET
                    status = EXCLUDED.status,
                    payload_json = EXCLUDED.payload_json,
                    updated_at = NOW()
                """,
                (job.job_id, job.video_id, job.owner_id, job.status.value, job.model_dump_json()),
            )
            conn.commit()
        return job

    def get_job(self, job_id: str) -> AnalysisJob | None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT payload_json FROM analysis_jobs WHERE job_id = %s", (job_id,))
            row = cur.fetchone()
            if not row:
                return None
            return AnalysisJob.model_validate(row["payload_json"])

    def list_jobs_for_user(self, user_id: str, limit: int = 50) -> list[AnalysisJob]:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT payload_json FROM analysis_jobs WHERE owner_id = %s ORDER BY created_at DESC LIMIT %s",
                (user_id, limit),
            )
            return [AnalysisJob.model_validate(r["payload_json"]) for r in cur.fetchall()]

    def save_video(self, video: VideoV1) -> VideoV1:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO videos (
                    video_id, owner_id, team_id, visibility, source_url, source_platform,
                    product_category, video_type, duration_seconds, payload_json
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                ON CONFLICT (video_id) DO UPDATE SET
                    visibility = EXCLUDED.visibility,
                    product_category = EXCLUDED.product_category,
                    video_type = EXCLUDED.video_type,
                    duration_seconds = EXCLUDED.duration_seconds,
                    payload_json = EXCLUDED.payload_json,
                    updated_at = NOW()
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
                ),
            )
            conn.commit()
        return video

    def get_video(self, video_id: str) -> VideoV1 | None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT payload_json FROM videos WHERE video_id = %s", (video_id,))
            row = cur.fetchone()
            if not row:
                return None
            return VideoV1.model_validate(row["payload_json"])

    def list_videos_for_user(self, user_id: str, team_id: str | None = None) -> list[VideoV1]:
        with self._connect() as conn, conn.cursor() as cur:
            if team_id:
                cur.execute(
                    """
                    SELECT payload_json FROM videos
                    WHERE owner_id = %s OR (visibility = 'team' AND team_id = %s)
                    ORDER BY created_at DESC
                    """,
                    (user_id, team_id),
                )
            else:
                cur.execute(
                    "SELECT payload_json FROM videos WHERE owner_id = %s ORDER BY created_at DESC",
                    (user_id,),
                )
            return [VideoV1.model_validate(r["payload_json"]) for r in cur.fetchall()]

    def update_video_visibility(
        self, video_id: str, visibility: Visibility, permission_status: str | None = None
    ) -> VideoV1 | None:
        video = self.get_video(video_id)
        if not video:
            return None
        video.visibility = visibility
        if permission_status is not None:
            video.provenance.permission_status = PermissionStatus(permission_status)
        return self.save_video(video)

    def save_sequences(self, video_id: str, sequences: list[SceneSequenceV1]) -> None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("DELETE FROM sequences WHERE video_id = %s", (video_id,))
            for seq in sequences:
                cur.execute(
                    """
                    INSERT INTO sequences (
                        sequence_id, video_id, sequence_index, start_time, end_time,
                        duration_seconds, narrative_role, audio_mode, payload_json
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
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
            conn.commit()

    def get_sequences_for_video(self, video_id: str) -> list[SceneSequenceV1]:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT payload_json FROM sequences WHERE video_id = %s ORDER BY sequence_index ASC",
                (video_id,),
            )
            return [SceneSequenceV1.model_validate(r["payload_json"]) for r in cur.fetchall()]

    def get_sequence(self, sequence_id: str) -> SceneSequenceV1 | None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT payload_json FROM sequences WHERE sequence_id = %s", (sequence_id,))
            row = cur.fetchone()
            if not row:
                return None
            return SceneSequenceV1.model_validate(row["payload_json"])

    def save_sequence_embedding(self, sequence_id: str, video_id: str, vector: list[float]) -> None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                "UPDATE sequences SET embedding = %s::vector WHERE sequence_id = %s AND video_id = %s",
                (_vector_literal(vector), sequence_id, video_id),
            )
            conn.commit()

    def save_video_embedding(self, video_id: str, vector: list[float]) -> None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                "UPDATE videos SET embedding = %s::vector WHERE video_id = %s",
                (_vector_literal(vector), video_id),
            )
            conn.commit()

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
            vis_clauses.append("(v.visibility = 'private' AND v.owner_id = %s)")
            params.append(viewer_user_id)
        if include_team and viewer_team_id:
            vis_clauses.append("(v.visibility = 'team' AND v.team_id = %s)")
            params.append(viewer_team_id)
        if not vis_clauses:
            return []

        where_parts = [f"({' OR '.join(vis_clauses)})"]
        if product_category:
            where_parts.append("LOWER(v.product_category) = LOWER(%s)")
            params.append(product_category)
        if video_type:
            where_parts.append("LOWER(v.video_type) = LOWER(%s)")
            params.append(video_type)
        if narrative_role:
            where_parts.append("s.narrative_role = %s")
            params.append(narrative_role)
        if audio_mode:
            where_parts.append("s.audio_mode = %s")
            params.append(audio_mode)
        if min_duration is not None:
            where_parts.append("s.duration_seconds >= %s")
            params.append(min_duration)
        if max_duration is not None:
            where_parts.append("s.duration_seconds <= %s")
            params.append(max_duration)

        if query_vector:
            vec_lit = _vector_literal(query_vector)
            sql = f"""
                SELECT s.payload_json AS seq_json, v.payload_json AS vid_json,
                       1.0 - (s.embedding <=> %s::vector) AS similarity
                FROM sequences s
                JOIN videos v ON v.video_id = s.video_id
                WHERE {' AND '.join(where_parts)} AND s.embedding IS NOT NULL
                ORDER BY s.embedding <=> %s::vector ASC
                LIMIT %s
            """
            exec_params = [vec_lit, *params, vec_lit, limit]
        else:
            sql = f"""
                SELECT s.payload_json AS seq_json, v.payload_json AS vid_json, 0.5 AS similarity
                FROM sequences s
                JOIN videos v ON v.video_id = s.video_id
                WHERE {' AND '.join(where_parts)}
                ORDER BY v.created_at DESC, s.sequence_index ASC
                LIMIT %s
            """
            exec_params = [*params, limit]

        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(sql, tuple(exec_params))
            rows = cur.fetchall()

        out: list[tuple[SceneSequenceV1, VideoV1, float]] = []
        for r in rows:
            vid = VideoV1.model_validate(r["vid_json"])
            if vid.provenance.permission_status == PermissionStatus.TAKEDOWN_REMOVED:
                continue
            seq = SceneSequenceV1.model_validate(r["seq_json"])
            out.append((seq, vid, float(r["similarity"] or 0.0)))
        return out

    def find_most_similar_shared_video(
        self, video_vector: list[float], exclude_video_id: str | None = None
    ) -> tuple[str | None, float]:
        vec_lit = _vector_literal(video_vector)
        with self._connect() as conn, conn.cursor() as cur:
            if exclude_video_id:
                cur.execute(
                    """
                    SELECT video_id, 1.0 - (embedding <=> %s::vector) AS similarity
                    FROM videos
                    WHERE visibility = 'shared' AND embedding IS NOT NULL AND video_id != %s
                    ORDER BY embedding <=> %s::vector ASC
                    LIMIT 1
                    """,
                    (vec_lit, exclude_video_id, vec_lit),
                )
            else:
                cur.execute(
                    """
                    SELECT video_id, 1.0 - (embedding <=> %s::vector) AS similarity
                    FROM videos
                    WHERE visibility = 'shared' AND embedding IS NOT NULL
                    ORDER BY embedding <=> %s::vector ASC
                    LIMIT 1
                    """,
                    (vec_lit, vec_lit),
                )
            row = cur.fetchone()
            if not row:
                return None, 0.0
            return row["video_id"], float(row["similarity"] or 0.0)

    def save_evaluation(self, evaluation: EvaluationV1) -> EvaluationV1:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO evaluations (evaluation_id, video_id, triage_decision, human_review_decision, payload_json)
                VALUES (%s, %s, %s, %s, %s::jsonb)
                ON CONFLICT (video_id) DO UPDATE SET
                    triage_decision = EXCLUDED.triage_decision,
                    human_review_decision = EXCLUDED.human_review_decision,
                    payload_json = EXCLUDED.payload_json
                """,
                (
                    evaluation.evaluation_id,
                    evaluation.video_id,
                    evaluation.triage_decision.value,
                    evaluation.human_review_decision.value,
                    evaluation.model_dump_json(),
                ),
            )
            conn.commit()
        return evaluation

    def get_evaluation_for_video(self, video_id: str) -> EvaluationV1 | None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT payload_json FROM evaluations WHERE video_id = %s", (video_id,))
            row = cur.fetchone()
            if not row:
                return None
            return EvaluationV1.model_validate(row["payload_json"])

    def list_admin_review_queue(
        self, include_resolved: bool = False
    ) -> list[tuple[VideoV1, EvaluationV1]]:
        with self._connect() as conn, conn.cursor() as cur:
            if include_resolved:
                cur.execute(
                    """
                    SELECT v.payload_json AS v_json, e.payload_json AS e_json
                    FROM evaluations e JOIN videos v ON v.video_id = e.video_id
                    WHERE e.triage_decision = %s
                    ORDER BY e.created_at DESC
                    """,
                    (TriageDecision.ADMIN_REVIEW.value,),
                )
            else:
                cur.execute(
                    """
                    SELECT v.payload_json AS v_json, e.payload_json AS e_json
                    FROM evaluations e JOIN videos v ON v.video_id = e.video_id
                    WHERE e.human_review_decision = %s
                    ORDER BY e.created_at ASC
                    """,
                    (HumanReviewDecision.PENDING.value,),
                )
            return [
                (VideoV1.model_validate(r["v_json"]), EvaluationV1.model_validate(r["e_json"]))
                for r in cur.fetchall()
            ]

    def save_consent(self, consent: ContributionConsent) -> ContributionConsent:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO contribution_consents (consent_id, video_id, user_id, opted_in, payload_json)
                VALUES (%s, %s, %s, %s, %s::jsonb)
                ON CONFLICT (video_id) DO UPDATE SET
                    opted_in = EXCLUDED.opted_in,
                    payload_json = EXCLUDED.payload_json,
                    consented_at = NOW()
                """,
                (
                    consent.consent_id,
                    consent.video_id,
                    consent.user_id,
                    consent.opted_in,
                    consent.model_dump_json(),
                ),
            )
            conn.commit()
        return consent

    def get_consent_for_video(self, video_id: str) -> ContributionConsent | None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT payload_json FROM contribution_consents WHERE video_id = %s", (video_id,)
            )
            row = cur.fetchone()
            if not row:
                return None
            return ContributionConsent.model_validate(row["payload_json"])

    def save_takedown(self, report: TakedownReport) -> TakedownReport:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO takedown_reports (takedown_id, target_video_id, target_source_url, status, payload_json)
                VALUES (%s, %s, %s, %s, %s::jsonb)
                ON CONFLICT (takedown_id) DO UPDATE SET
                    status = EXCLUDED.status,
                    payload_json = EXCLUDED.payload_json
                """,
                (
                    report.takedown_id,
                    report.target_video_id,
                    report.target_source_url,
                    report.status.value,
                    report.model_dump_json(),
                ),
            )
            conn.commit()
        return report

    def get_takedown(self, takedown_id: str) -> TakedownReport | None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT payload_json FROM takedown_reports WHERE takedown_id = %s", (takedown_id,)
            )
            row = cur.fetchone()
            if not row:
                return None
            return TakedownReport.model_validate(row["payload_json"])

    def list_takedowns(self, status: str | None = None) -> list[TakedownReport]:
        with self._connect() as conn, conn.cursor() as cur:
            if status:
                cur.execute(
                    "SELECT payload_json FROM takedown_reports WHERE status = %s ORDER BY created_at DESC",
                    (status,),
                )
            else:
                cur.execute("SELECT payload_json FROM takedown_reports ORDER BY created_at DESC")
            return [TakedownReport.model_validate(r["payload_json"]) for r in cur.fetchall()]

    def find_videos_by_source_url(self, source_url: str) -> list[VideoV1]:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT payload_json FROM videos WHERE source_url = %s", (source_url,))
            return [VideoV1.model_validate(r["payload_json"]) for r in cur.fetchall()]
