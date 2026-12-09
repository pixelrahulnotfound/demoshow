"""Authentication, team workspaces, JWT sessions, and scoped platform API keys."""

from vri.auth.service import AuthError, AuthService, AuthenticatedPrincipal

__all__ = ["AuthError", "AuthService", "AuthenticatedPrincipal"]
