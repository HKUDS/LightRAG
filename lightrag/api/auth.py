import hashlib
import hmac
from datetime import datetime, timedelta, timezone

import jwt
from dotenv import load_dotenv
from fastapi import HTTPException, status
from pydantic import BaseModel

from ..utils import logger
from .config import DEFAULT_TOKEN_SECRET, global_args
from .passwords import BCRYPT_PASSWORD_PREFIX, verify_password

# use the .env that is inside the current folder
# allows to use different .env file for each lightrag instance
# the OS environment variables take precedence over the .env file
load_dotenv(dotenv_path=".env", override=False)

# A syntactically valid bcrypt spec used only to equalize login timing (see
# AuthHandler.verify_password). It is a bcrypt hash of a throwaway value that
# never matches any real password, and it is not a secret. Every login path
# runs exactly one bcrypt verification (a real one for {bcrypt} accounts, this
# dummy for unknown usernames and for plaintext accounts) so response time does
# not reveal whether an account exists or whether it is stored as plaintext
# (username enumeration via the ~100 ms bcrypt delay, CWE-208).
#
# The cost factor is 12, matching hash_password()/bcrypt.gensalt() defaults.
# Accounts stored with a hand-chosen, different bcrypt cost will still differ
# somewhat; fully closing that gap requires enforcing a uniform cost (or
# dropping plaintext support altogether). See GHSA-c759-cx9p-mrwq.
_DUMMY_VERIFY_SPEC = (
    BCRYPT_PASSWORD_PREFIX
    + "$2b$12$ilI0sY2jGfy4h0AVtn6WuutU6BFwzZq5MVvrQYY9fbyQ59NI2NBKa"
)


# Upper bound on the JWT "sub" (username) claim accepted by validate_token.
# Deliberately generous: real subjects are either the literal "guest" or a key
# of AUTH_ACCOUNTS, both far shorter. The bound exists so an attacker-forged
# claim cannot be used as an arbitrarily large payload downstream -- see the
# comment in validate_token.
MAX_TOKEN_SUBJECT_LENGTH = 256

# Domain separator for the principal in the security event log.
_SECURITY_PRINCIPAL_CONTEXT = b"lightrag-security-principal-v1"

# Domain separator for the credential-version claim, so the HMAC it carries
# can never be confused with any other value derived from TOKEN_SECRET.
_CREDENTIAL_VERSION_CONTEXT = b"lightrag-auth-credential-version-v1"


class TokenPayload(BaseModel):
    sub: str  # Username
    exp: datetime  # Expiration time
    role: str = "user"  # User role, default is regular user
    metadata: dict = {}  # Additional metadata
    # Credential version of an account token (see AuthHandler._credential_version).
    # None for guest tokens, and then left out of the encoded payload.
    cred: str | None = None


class TokenRejected(HTTPException):
    """A bearer token that does not authenticate, with the reason for the log.

    ``reason`` is ``signature``, ``malformed``, ``revoked`` or ``expired``. The
    client is told only ``detail``.
    """

    def __init__(
        self,
        reason: str,
        *,
        principal: str | None = None,
        detail: str = "Invalid token",
    ) -> None:
        super().__init__(status_code=status.HTTP_401_UNAUTHORIZED, detail=detail)
        self.reason = reason
        self.principal = principal


class AuthHandler:
    def __init__(self):
        auth_accounts = global_args.auth_accounts
        self.secret = global_args.token_secret
        if not self.secret:
            if auth_accounts:
                raise ValueError(
                    "TOKEN_SECRET must be explicitly set to a non-default value when AUTH_ACCOUNTS is configured."
                )
            self.secret = DEFAULT_TOKEN_SECRET
            logger.warning(
                "TOKEN_SECRET not set and AUTH_ACCOUNTS is not configured. "
                "Falling back to the default guest-mode JWT secret. "
            )
        algorithm = global_args.jwt_algorithm
        if not algorithm or algorithm.lower() == "none":
            raise ValueError(
                "JWT_ALGORITHM must be set to a secure algorithm (e.g. HS256). "
                "The 'none' algorithm is not permitted."
            )
        self.algorithm = algorithm
        self.expire_hours = global_args.token_expire_hours
        self.guest_expire_hours = global_args.guest_token_expire_hours
        self.accounts = {}
        invalid_positions = []
        oversized_username_lengths = []
        if auth_accounts:
            for position, account in enumerate(auth_accounts.split(","), start=1):
                try:
                    username, password = account.split(":", 1)
                    # Whitespace around the username is list padding; the
                    # password is the credential and is kept byte-for-byte.
                    username = username.strip()
                    if not username or not password:
                        raise ValueError
                except ValueError:
                    invalid_positions.append(position)
                    continue
                if len(username) > MAX_TOKEN_SUBJECT_LENGTH:
                    # Rejected at configuration time, not at login. create_token
                    # signs the username into the "sub" claim and validate_token
                    # caps that claim at the same bound, so accepting the account
                    # here would let it authenticate at /login and then fail every
                    # subsequent request with 401 -- an unusable account and a
                    # baffling symptom. Both ends of the claim share one constant.
                    oversized_username_lengths.append(len(username))
                    continue
                self.accounts[username] = password
        if invalid_positions:
            # Only the 1-based positions are logged: a malformed entry is often
            # a password, whole or in part (the tail of one containing a comma,
            # an entry with no username, a missing colon).
            logger.error(
                "Invalid account format in AUTH_ACCOUNTS at comma-separated "
                f"position(s) {invalid_positions}: each entry must be "
                "user:password, and a password cannot contain a comma"
            )
            raise ValueError(
                "AUTH_ACCOUNTS must use comma-separated user:password pairs."
            )
        if oversized_username_lengths:
            # Only the lengths are logged: the offending entry carries a password.
            logger.error(
                f"AUTH_ACCOUNTS contains {len(oversized_username_lengths)} username(s) "
                f"longer than {MAX_TOKEN_SUBJECT_LENGTH} characters "
                f"(lengths: {oversized_username_lengths})"
            )
            raise ValueError(
                "AUTH_ACCOUNTS usernames must be at most "
                f"{MAX_TOKEN_SUBJECT_LENGTH} characters."
            )

    def verify_password(self, username: str, plain_password: str) -> bool:
        """
        Verify password for a user. Supports explicit bcrypt values and plaintext.

        Args:
            username: Username to verify
            plain_password: Plaintext password to check

        Returns:
            bool: True if password is correct, False otherwise
        """
        # Every branch performs exactly one bcrypt verification so response time
        # cannot be used to enumerate usernames or distinguish plaintext from
        # bcrypt accounts (CWE-208). See _DUMMY_VERIFY_SPEC.
        stored_password = self.accounts.get(username)

        if stored_password is None:
            # Unknown username: run the dummy bcrypt, then fail.
            verify_password(plain_password, _DUMMY_VERIFY_SPEC)
            return False

        if not stored_password.startswith(BCRYPT_PASSWORD_PREFIX):
            # Known plaintext account: the constant-time plaintext compare is
            # only microseconds, so add one dummy bcrypt to match the cost of an
            # unknown username and a {bcrypt} account. Keep the real result.
            password_matches = verify_password(plain_password, stored_password)
            verify_password(plain_password, _DUMMY_VERIFY_SPEC)
            return password_matches

        # Known {bcrypt} account: the real verification already costs one bcrypt.
        return verify_password(plain_password, stored_password)

    def security_principal(self, username: str) -> str:
        """Pseudonym of ``username`` in the security event log.

        Keyed, so a log reader cannot confirm a guessed username. Rotating
        TOKEN_SECRET changes every principal.
        """
        message = _SECURITY_PRINCIPAL_CONTEXT + username.encode("utf-8")
        digest = hmac.new(self.secret.encode("utf-8"), message, hashlib.sha256)
        return digest.hexdigest()[:16]

    def _credential_version(self, username: str) -> str | None:
        """Version tag of ``username``'s configured credential, or None if unknown.

        Embedded in every account token as the ``cred`` claim and compared by
        ``validate_token``, so a token stops authenticating once its account is
        removed from ``AUTH_ACCOUNTS`` or its password is changed (after the
        restart that applies the new configuration).

        It MUST stay a keyed HMAC: the JWT payload is readable by its holder,
        and an unkeyed hash of a plaintext password would hand them an
        offline-crackable digest of it.
        """
        stored_password = self.accounts.get(username)
        if stored_password is None:
            return None
        message = b"\0".join(
            (
                _CREDENTIAL_VERSION_CONTEXT,
                username.encode("utf-8"),
                stored_password.encode("utf-8"),
            )
        )
        digest = hmac.new(self.secret.encode("utf-8"), message, hashlib.sha256)
        return digest.hexdigest()

    def create_token(
        self,
        username: str,
        role: str = "user",
        custom_expire_hours: int = None,
        metadata: dict = None,
    ) -> str:
        """
        Create JWT token

        Args:
            username: Username
            role: User role, default is "user", guest is "guest"
            custom_expire_hours: Custom expiration time (hours), if None use default value
            metadata: Additional metadata

        Returns:
            str: Encoded JWT token
        """
        # Choose default expiration time based on role
        if custom_expire_hours is None:
            if role == "guest":
                expire_hours = self.guest_expire_hours
            else:
                expire_hours = self.expire_hours
        else:
            expire_hours = custom_expire_hours

        expire = datetime.now(timezone.utc) + timedelta(hours=expire_hours)

        # Create payload
        payload = TokenPayload(
            sub=username,
            exp=expire,
            role=role,
            metadata=metadata or {},
            cred=None if role == "guest" else self._credential_version(username),
        )

        return jwt.encode(
            payload.model_dump(exclude_none=True),
            self.secret,
            algorithm=self.algorithm,
        )

    def validate_token(self, token: str) -> dict:
        """
        Validate JWT token

        Args:
            token: JWT token

        Returns:
            dict: Dictionary containing user information

        Raises:
            TokenRejected: If token is invalid or expired
        """
        try:
            # Explicitly exclude 'none' to prevent algorithm confusion attacks
            allowed_algorithms = [self.algorithm]
            if "none" in (a.lower() for a in allowed_algorithms):
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail="Insecure JWT algorithm configuration",
                )
            payload = jwt.decode(token, self.secret, algorithms=allowed_algorithms)

            # Claim validation. In any profile that runs on DEFAULT_TOKEN_SECRET
            # (no AUTH_ACCOUNTS, see __init__) the whole payload is attacker-
            # forgeable, so every claim read below is untrusted input. This method
            # is the single choke point all authenticated paths pass through, so
            # bounding the claims here lets callers treat "username" as a short,
            # well-typed string. A malformed claim is an invalid token, not a
            # server error: the previous bare payload["sub"] / payload["exp"]
            # raised KeyError, which jwt.PyJWTError does not cover, so a
            # signature-valid token missing either claim surfaced as HTTP 500.
            username = payload.get("sub")
            if not isinstance(username, str) or not username:
                raise TokenRejected("malformed")
            if len(username) > MAX_TOKEN_SUBJECT_LENGTH:
                # Bounds every downstream use of the claim at once: the renewal
                # cache key, the renewal log line, and the cost of re-signing it.
                # Without this an attacker mints a ~100 KB "sub" per request
                # (CWE-770 / CWE-117, GHSA-3wg5-5w54-3rfm).
                raise TokenRejected("malformed")

            expire_timestamp = payload.get("exp")
            if expire_timestamp is None:
                raise TokenRejected("malformed")
            try:
                # jwt.decode already rejects a non-numeric "exp", but a numeric
                # one far outside the datetime range reaches here intact.
                expire_time = datetime.fromtimestamp(expire_timestamp, timezone.utc)
            except (OverflowError, OSError, ValueError):
                raise TokenRejected("malformed")

            role = payload.get("role", "user")
            if self.accounts and role != "guest":
                # An account token is valid only while the account it names
                # still exists with the credential it was issued under. The
                # signature alone cannot say that: removing an account or
                # changing its password must also end the sessions issued
                # before, including their auto-renewed successors. A token
                # without the claim predates this check and is rejected too,
                # which costs one re-login after the upgrade.
                expected = self._credential_version(username)
                presented = payload.get("cred")
                if (
                    expected is None
                    or not isinstance(presented, str)
                    # bytes: compare_digest raises TypeError on non-ASCII str.
                    or not hmac.compare_digest(
                        presented.encode("utf-8"), expected.encode("utf-8")
                    )
                ):
                    raise TokenRejected(
                        "revoked", principal=self.security_principal(username)
                    )

            # Return complete payload instead of just username
            return {
                "username": username,
                "role": role,
                "metadata": payload.get("metadata", {}),
                "exp": expire_time,
            }
        except jwt.ExpiredSignatureError:
            raise TokenRejected("expired")
        except jwt.InvalidSignatureError:
            raise TokenRejected("signature")
        except jwt.PyJWTError:
            raise TokenRejected("malformed")


auth_handler = AuthHandler()
