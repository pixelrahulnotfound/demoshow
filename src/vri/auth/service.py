"""Authentication service: scrypt passwords, JWT sessions, teams, and vri_live_ API keys."""

import hashlib
import hmac
import secrets
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import jwt

from vri.config import Settings
from vri.storage.base import APIKeyRecord, Repository, TeamRecord, UserRecord


class AuthError(PermissionError):
    """Raised on authentication, token, or scope failure."""


@dataclass(frozen=True)
class AuthenticatedPrincipal:
    user: UserRecord
    auth_method: str  # "jwt" | "api_key"
    scopes: tuple[str, ...]
    api_key_id: str | None = None


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1)
    return f"scrypt${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        scheme, salt_hex, digest_hex = stored_hash.split("$", 2)
        if scheme != "scrypt":
            return False
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(digest_hex)
        actual = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1)
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


def hash_api_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


class AuthService:
    """User accounts, JWT sessions, team workspaces, and scoped API keys."""

    def __init__(self, repo: Repository, settings: Settings) -> None:
        self.repo = repo
        self.settings = settings

    def signup(
        self,
        *,
        email: str,
        password: str,
        full_name: str = "",
        team_name: str | None = None,
    ) -> tuple[UserRecord, str]:
        normalized = email.lower().strip()
        if self.repo.get_user_by_email(normalized) is not None:
            raise AuthError("An account with this email already exists.")

        user_id = f"usr_{uuid.uuid4().hex[:16]}"
        role = "admin" if normalized in self.settings.admin_email_set() else "user"
        user = UserRecord(
            user_id=user_id,
            email=normalized,
            password_hash=hash_password(password),
            full_name=full_name.strip(),
            role=role,
            tier="free",
            credits_balance=25,  # starter grant
        )
        self.repo.create_user(user)
        self.repo.apply_credit_delta(
            entry_id=f"led_{uuid.uuid4().hex[:16]}",
            user_id=user.user_id,
            delta=0,
            reason="account_initialized_starter_grant",
            idempotency_key=f"init:{user.user_id}",
        )

        if team_name:
            team = TeamRecord(
                team_id=f"tm_{uuid.uuid4().hex[:14]}",
                name=team_name.strip(),
                owner_id=user.user_id,
            )
            self.repo.create_team(team)
            self.repo.set_user_team(user.user_id, team.team_id)
            user.team_id = team.team_id

        token = self.create_access_token(user)
        return user, token

    def login(self, *, email: str, password: str) -> tuple[UserRecord, str]:
        user = self.repo.get_user_by_email(email)
        if user is None or not verify_password(password, user.password_hash):
            raise AuthError("Invalid email or password.")
        return user, self.create_access_token(user)

    def create_team(self, user: UserRecord, name: str) -> TeamRecord:
        team = TeamRecord(
            team_id=f"tm_{uuid.uuid4().hex[:14]}",
            name=name.strip(),
            owner_id=user.user_id,
        )
        self.repo.create_team(team)
        self.repo.set_user_team(user.user_id, team.team_id)
        return team

    def create_access_token(self, user: UserRecord) -> str:
        now = datetime.now(timezone.utc)
        exp = now + timedelta(minutes=self.settings.jwt_expire_minutes)
        payload = {
            "sub": user.user_id,
            "email": user.email,
            "role": user.role,
            "iat": int(now.timestamp()),
            "exp": int(exp.timestamp()),
        }
        return jwt.encode(
            payload,
            self.settings.jwt_secret.get_secret_value(),
            algorithm=self.settings.jwt_algorithm,
        )

    def authenticate_jwt(self, token: str) -> AuthenticatedPrincipal:
        try:
            payload = jwt.decode(
                token,
                self.settings.jwt_secret.get_secret_value(),
                algorithms=[self.settings.jwt_algorithm],
            )
        except jwt.PyJWTError as exc:
            raise AuthError("Invalid or expired session token.") from exc

        user_id = payload.get("sub")
        if not user_id:
            raise AuthError("Invalid token subject.")
        user = self.repo.get_user_by_id(user_id)
        if user is None:
            raise AuthError("Account not found.")
        return AuthenticatedPrincipal(
            user=user,
            auth_method="jwt",
            scopes=("*",),
        )

    def issue_api_key(
        self, user: UserRecord, *, name: str, scopes: list[str]
    ) -> tuple[APIKeyRecord, str]:
        raw_secret = f"vri_live_{secrets.token_urlsafe(24)}"
        record = APIKeyRecord(
            key_id=f"key_{uuid.uuid4().hex[:14]}",
            user_id=user.user_id,
            team_id=user.team_id,
            name=name.strip(),
            key_prefix=raw_secret[:16],
            key_hash=hash_api_key(raw_secret),
            scopes=scopes,
        )
        self.repo.create_api_key(record)
        return record, raw_secret

    def authenticate_api_key(
        self, raw_key: str, *, required_scope: str | None = None
    ) -> AuthenticatedPrincipal:
        if not raw_key.startswith("vri_live_"):
            raise AuthError("Malformed API key.")
        record = self.repo.get_api_key_by_hash(hash_api_key(raw_key))
        if record is None or record.revoked:
            raise AuthError("API key is invalid or revoked.")
        if required_scope and "*" not in record.scopes and required_scope not in record.scopes:
            raise AuthError(f"API key lacks required scope '{required_scope}'.")
        user = self.repo.get_user_by_id(record.user_id)
        if user is None:
            raise AuthError("API key owner account not found.")
        self.repo.touch_api_key(record.key_id)
        return AuthenticatedPrincipal(
            user=user,
            auth_method="api_key",
            scopes=tuple(record.scopes),
            api_key_id=record.key_id,
        )
