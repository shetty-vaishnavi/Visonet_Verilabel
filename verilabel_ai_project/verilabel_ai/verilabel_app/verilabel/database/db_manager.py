"""
VeriLabel AI - Module 7: Database Manager
Team: Brahmastra | GITAM University
Provides clean transactional operations, data persistence, and traceability queries.
"""

import json
import logging
import hashlib
import hmac
import os
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, Optional, List
from sqlalchemy import create_engine, desc, func, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker, Session

from verilabel.config import (
    DATABASE_PATH,
    get_database_url,
    is_render_environment,
    normalize_database_url,
    redact_database_url,
)
from verilabel.database.models import (
    Base,
    ProductReference,
    LabelUpload,
    ValidationRun,
    ViolationLog,
    HumanReview,
    User
)
from verilabel.modules.compliance.models import LabelComplianceReport, RuleCheckOutcome
from verilabel.exceptions import DatabaseError

logger = logging.getLogger("VeriLabel.Database")


class DatabaseManager:
    """Manages PostgreSQL and SQLite connections, schema setup, and audit transactions."""

    def __init__(self, db_path: Optional[Path] = None, db_url: Optional[str] = None):
        explicit_url = normalize_database_url(db_url or "")
        env_url = get_database_url()

        if explicit_url:
            self.db_url = explicit_url
            self.db_path = None
        elif db_path is not None:
            self.db_path = Path(db_path)
            self.db_url = f"sqlite:///{self.db_path}"
        elif env_url:
            self.db_url = env_url
            self.db_path = None
        else:
            allow_sqlite = os.environ.get("ALLOW_SQLITE_FALLBACK", "").strip().lower() in ("1", "true", "yes")
            if is_render_environment() and not allow_sqlite:
                raise DatabaseError(
                    "DATABASE_URL environment variable is not set on Render. "
                    "Attach a PostgreSQL database and set DATABASE_URL so user accounts persist across restarts."
                )
            self.db_path = DATABASE_PATH
            self.db_url = f"sqlite:///{self.db_path}"

        self.is_sqlite = self.db_url.startswith("sqlite")
        self.backend_name = "sqlite" if self.is_sqlite else "postgresql"

        if self.is_sqlite:
            self.engine = create_engine(
                self.db_url,
                connect_args={"check_same_thread": False},
                echo=False,
            )
        else:
            self.engine = create_engine(
                self.db_url,
                pool_pre_ping=True,
                pool_recycle=300,
                pool_size=int(os.environ.get("DB_POOL_SIZE", "5")),
                max_overflow=int(os.environ.get("DB_MAX_OVERFLOW", "10")),
                echo=False,
            )

        self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)
        self.create_tables()

    def create_tables(self):
        """Creates database schema tables automatically if not already present."""
        try:
            Base.metadata.create_all(bind=self.engine)
            logger.info(
                f"Database schema initialized ({self.backend_name}): {redact_database_url(self.db_url)}"
            )
        except Exception as e:
            raise DatabaseError(f"Failed to initialize database tables: {e}") from e

    def check_connection(self) -> Dict[str, Any]:
        """Verifies live database connectivity cleanly (safe for health checks)."""
        session = self.get_session()
        try:
            session.execute(text("SELECT 1"))
            return {"connected": True, "backend": self.backend_name}
        finally:
            session.close()

    def get_session(self) -> Session:
        """Returns a new database session."""
        return self.SessionLocal()

    def save_validation_run(
        self,
        file_meta: Dict[str, Any],
        report: LabelComplianceReport,
        product_code: Optional[str] = None
    ) -> int:
        """
        Atomically records file upload metadata, compliance validation run,
        and all detected violations into the database.
        Returns the new validation_id.
        """
        session = self.get_session()
        try:
            # 1. Record Upload
            upload = LabelUpload(
                file_name=file_meta.get("file_name", report.file_name),
                file_hash=file_meta.get("sha256", report.file_hash),
                file_size_kb=file_meta.get("file_size_kb", 0.0),
                extension=file_meta.get("extension", ".png"),
                image_width=file_meta.get("width"),
                image_height=file_meta.get("height"),
                uploaded_at=datetime.now(timezone.utc)
            )
            session.add(upload)
            session.flush()

            # 2. Match Product Reference if provided
            product_id = None
            if product_code:
                prod = session.query(ProductReference).filter_by(product_code=product_code).first()
                if prod:
                    product_id = prod.id

            # 3. Record Validation Run
            val_run = ValidationRun(
                upload_id=upload.id,
                product_id=product_id,
                verdict=report.verdict.value,
                compliance_score=report.compliance_score,
                total_checks=report.total_checks,
                passed_checks=report.passed_checks,
                failed_checks=report.failed_checks,
                critical_count=report.critical_violations_count,
                major_count=report.major_violations_count,
                minor_count=report.minor_violations_count,
                processing_time_ms=report.processing_time_ms,
                report_json=report.model_dump_json(),
                created_at=datetime.now(timezone.utc)
            )
            session.add(val_run)
            session.flush()

            # 4. Record Granular Violations
            for check in report.checks:
                if not check.passed:
                    violation = ViolationLog(
                        validation_id=val_run.id,
                        rule_id=check.rule_id,
                        rule_name=check.rule_name,
                        category=check.category,
                        severity=check.severity.value,
                        observed_value=check.observed_value,
                        expected_condition=check.expected_condition,
                        message=check.message,
                        remediation_hint=check.remediation_hint
                    )
                    session.add(violation)

            session.commit()
            report.label_id = val_run.id
            logger.info(f"Validation run #{val_run.id} saved with verdict {report.verdict.value}")
            return val_run.id

        except Exception as e:
            session.rollback()
            raise DatabaseError(f"Failed to persist validation record: {e}") from e
        finally:
            session.close()

    def record_human_review(
        self,
        validation_id: int,
        reviewer_name: str,
        reviewer_role: str,
        decision: str,
        review_notes: Optional[str] = None
    ) -> int:
        """
        Records human expert sign-off decision (APPROVED, REJECTED, CHANGES_REQUESTED).
        """
        valid_decisions = {"APPROVED", "REJECTED", "CHANGES_REQUESTED"}
        dec_upper = decision.strip().upper()
        if dec_upper not in valid_decisions:
            raise ValueError(f"Invalid decision '{decision}'. Must be one of: {valid_decisions}")

        session = self.get_session()
        try:
            val_run = session.query(ValidationRun).filter_by(id=validation_id).first()
            if not val_run:
                raise DatabaseError(f"ValidationRun ID {validation_id} does not exist.")

            review = HumanReview(
                validation_id=validation_id,
                reviewer_name=reviewer_name.strip(),
                reviewer_role=reviewer_role.strip(),
                decision=dec_upper,
                review_notes=review_notes.strip() if review_notes else None,
                reviewed_at=datetime.now(timezone.utc)
            )
            session.add(review)
            session.commit()
            logger.info(f"Human review logged for validation #{validation_id}: {dec_upper} by {reviewer_name}")
            return review.id

        except Exception as e:
            session.rollback()
            raise DatabaseError(f"Failed to record human review: {e}") from e
        finally:
            session.close()

    def get_validation_record(self, validation_id: int) -> Optional[Dict[str, Any]]:
        """Retrieves a validation run by ID along with violations and human reviews."""
        session = self.get_session()
        try:
            val = session.query(ValidationRun).filter_by(id=validation_id).first()
            if not val:
                return None

            report_data = json.loads(val.report_json)

            # Get human reviews
            reviews = [
                {
                    "id": r.id,
                    "reviewer_name": r.reviewer_name,
                    "reviewer_role": r.reviewer_role,
                    "decision": r.decision,
                    "notes": r.review_notes,
                    "timestamp": r.reviewed_at.isoformat()
                }
                for r in val.reviews
            ]

            return {
                "validation_id": val.id,
                "file_name": val.upload.file_name,
                "file_hash": val.upload.file_hash,
                "verdict": val.verdict,
                "compliance_score": val.compliance_score,
                "created_at": val.created_at.isoformat(),
                "processing_time_ms": val.processing_time_ms,
                "report": report_data,
                "reviews": reviews,
                "latest_review_status": reviews[-1]["decision"] if reviews else "PENDING_REVIEW"
            }
        finally:
            session.close()

    def list_validations(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Lists recent validation runs for dashboard display."""
        session = self.get_session()
        try:
            runs = (
                session.query(ValidationRun)
                .order_by(desc(ValidationRun.created_at))
                .limit(limit)
                .all()
            )
            output = []
            for r in runs:
                latest_decision = r.reviews[-1].decision if r.reviews else "PENDING_REVIEW"
                output.append({
                    "validation_id": r.id,
                    "file_name": r.upload.file_name,
                    "verdict": r.verdict,
                    "compliance_score": r.compliance_score,
                    "critical_errors": r.critical_count,
                    "major_warnings": r.major_count,
                    "latest_review_status": latest_decision,
                    "created_at": r.created_at.strftime("%Y-%m-%d %H:%M:%S")
                })
            return output
        finally:
            session.close()

    def seed_demo_products(self):
        """Seeds baseline reference products into the database."""
        session = self.get_session()
        try:
            if session.query(ProductReference).count() == 0:
                demo_prods = [
                    ProductReference(
                        product_code="DEV-CARDIO-01",
                        trade_name="CardioPulse Catheter System",
                        manufacturer="Brahmastra MedTech Corp.",
                        gtin_di="00847239012345",
                        is_sterile=True,
                        is_single_use=True,
                        temp_min_c=2.0,
                        temp_max_c=25.0,
                        expected_symbols='["sterile", "do_not_reuse", "manufacturer", "use_by_date", "batch_code", "ce_mark"]'
                    ),
                    ProductReference(
                        product_code="DEV-ORTHO-02",
                        trade_name="Titanium Bone Screw Set 3.5mm",
                        manufacturer="Apex Orthopedics Ltd.",
                        gtin_di="00847239056789",
                        is_sterile=True,
                        is_single_use=True,
                        temp_min_c=None,
                        temp_max_c=30.0,
                        expected_symbols='["sterile", "do_not_reuse", "catalogue_number", "batch_code", "ce_mark"]'
                    )
                ]
                session.add_all(demo_prods)
                session.commit()
                logger.info("Seeded demo product references.")
        except Exception as e:
            session.rollback()
            logger.error(f"Error seeding demo products: {e}")
        finally:
            session.close()

    @staticmethod
    def _hash_password(password: str) -> str:
        """Hashes a password using per-user salted PBKDF2-HMAC-SHA256."""
        iterations = 310_000
        salt = secrets.token_hex(16)
        derived = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt.encode("ascii"),
            iterations,
        ).hex()
        return f"pbkdf2_sha256${iterations}${salt}${derived}"

    @staticmethod
    def _is_legacy_hash(stored_hash: str) -> bool:
        """Returns True for legacy static-salted SHA-256 hashes requiring rehash on login."""
        return bool(stored_hash) and not stored_hash.startswith("pbkdf2_sha256$")

    @staticmethod
    def _verify_password(password: str, stored_hash: str) -> bool:
        """Verifies PBKDF2-HMAC-SHA256 hashes and legacy SHA-256 hashes in constant time."""
        if not stored_hash or not password:
            return False
        if stored_hash.startswith("pbkdf2_sha256$"):
            try:
                _, iter_str, salt, expected_hex = stored_hash.split("$", 3)
                iterations = int(iter_str)
                derived = hashlib.pbkdf2_hmac(
                    "sha256",
                    password.encode("utf-8"),
                    salt.encode("ascii"),
                    iterations,
                ).hex()
                return hmac.compare_digest(derived, expected_hex)
            except Exception:
                return False

        legacy_salt = "verilabel_2026_brahmastra_salt"
        legacy_digest = hashlib.sha256(f"{legacy_salt}{password}".encode("utf-8")).hexdigest()
        return hmac.compare_digest(legacy_digest, stored_hash)

    def seed_default_users(self):
        """Disabled: never create default user accounts with hardcoded passwords."""
        logger.info("Automatic seeding of default users with hardcoded passwords is disabled.")

    @staticmethod
    def _serialize_user(user: User, auth_provider: Optional[str] = None) -> Dict[str, Any]:
        """Builds a clean user payload without exposing internal local-account suffixes."""
        is_local_email = bool(user.email and user.email.endswith("@local.verilabel"))
        payload: Dict[str, Any] = {
            "id": user.id,
            "username": user.name,
            "name": user.name,
            "email": None if is_local_email else user.email,
            "role": user.role,
            "organization": user.organization or "",
        }
        if auth_provider:
            payload["auth_provider"] = auth_provider
        return payload

    def get_user_by_id(self, user_id: int) -> Optional[Dict[str, Any]]:
        """Fetches an active user record by primary key."""
        session = self.get_session()
        try:
            user = session.query(User).filter(User.id == int(user_id)).first()
            return self._serialize_user(user) if user else None
        finally:
            session.close()

    def create_user(
        self,
        email: Optional[str] = None,
        name: Optional[str] = None,
        role: str = "Regulatory Auditor",
        organization: Optional[str] = None,
        password: str = "",
        username: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Creates a new user account with username/email (>=3 chars) and password (>=6 chars)."""
        clean_email = (email or "").strip().lower()
        clean_username = (username or name or "").strip()
        if not clean_username and clean_email:
            clean_username = clean_email

        if len(clean_username) < 3:
            raise ValueError("Username / Email must be at least 3 characters.")
        if len(clean_username) > 128:
            raise ValueError("Username / Email must be 128 characters or fewer.")
        if len(password or "") < 6:
            raise ValueError("Password must be at least 6 characters.")
        if len(password or "") > 256:
            raise ValueError("Password must be 256 characters or fewer.")

        if clean_email:
            local_part, sep, domain_part = clean_email.partition("@")
            if not sep or not local_part or "." not in domain_part or " " in clean_email or len(clean_email) > 255:
                raise ValueError("Please enter a valid email address.")
        elif " " not in clean_username and "@" in clean_username:
            local_part, _, domain_part = clean_username.partition("@")
            if local_part and "." in domain_part:
                clean_email = clean_username.lower()
                if len(clean_email) > 255:
                    raise ValueError("Email address must be 255 characters or fewer.")

        session = self.get_session()
        try:
            existing_name = (
                session.query(User)
                .filter(func.lower(User.name) == clean_username.lower())
                .first()
            )
            if existing_name:
                raise ValueError("An account with this username already exists.")

            existing_ident_email = (
                session.query(User)
                .filter(func.lower(User.email) == clean_username.lower())
                .first()
            )
            if existing_ident_email:
                raise ValueError("An account with this username or email already exists.")

            if clean_email:
                existing_email = (
                    session.query(User)
                    .filter(
                        (func.lower(User.email) == clean_email)
                        | (func.lower(User.name) == clean_email)
                    )
                    .first()
                )
                if existing_email:
                    raise ValueError("An account with this email address already exists.")
                stored_email = clean_email
            else:
                slug = "".join(
                    ch if (ch.isalnum() or ch in "._-") else "_"
                    for ch in clean_username.lower()
                ).strip("_") or "user"
                candidate_email = f"{slug}@local.verilabel"[:255]
                while session.query(User).filter(func.lower(User.email) == candidate_email).first():
                    suffix = secrets.token_hex(3)
                    candidate_email = f"{slug[:220]}_{suffix}@local.verilabel"
                stored_email = candidate_email

            user = User(
                email=stored_email,
                name=clean_username,
                role=(role or "Regulatory Auditor").strip(),
                organization=(organization or "").strip() or None,
                password_hash=self._hash_password(password),
            )
            session.add(user)
            session.commit()
            session.refresh(user)
            return self._serialize_user(user)
        except IntegrityError:
            session.rollback()
            raise ValueError("An account with this username or email already exists.")
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def authenticate_user(self, identifier: str, password: str) -> Optional[Dict[str, Any]]:
        """Verifies credentials by email or username (User.name) and returns user details if valid."""
        ident = (identifier or "").strip()
        if not ident or not password:
            return None
        ident_lower = ident.lower()
        session = self.get_session()
        try:
            candidates = (
                session.query(User)
                .filter(
                    (func.lower(User.email) == ident_lower)
                    | (func.lower(User.name) == ident_lower)
                )
                .all()
            )
            for cand in candidates:
                if self._verify_password(password, cand.password_hash):
                    if self._is_legacy_hash(cand.password_hash):
                        try:
                            cand.password_hash = self._hash_password(password)
                            session.commit()
                            session.refresh(cand)
                        except Exception:
                            session.rollback()
                    return self._serialize_user(cand)
            return None
        finally:
            session.close()

    def reset_user_password(self, identifier: str, new_password: str) -> Optional[Dict[str, Any]]:
        """Resets the password hash in database for an existing user found by username or email."""
        ident = (identifier or "").strip()
        if not ident:
            raise ValueError("Username is required.")
        if len(new_password or "") < 6:
            raise ValueError("New password must be at least 6 characters.")
        if len(new_password or "") > 256:
            raise ValueError("New password must be 256 characters or fewer.")

        ident_lower = ident.lower()
        session = self.get_session()
        try:
            user = session.query(User).filter(func.lower(User.email) == ident_lower).first()
            if not user:
                user = session.query(User).filter(func.lower(User.name) == ident_lower).first()
            if not user:
                return None

            user.password_hash = self._hash_password(new_password)
            session.commit()
            session.refresh(user)
            return self._serialize_user(user)
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def get_or_create_oauth_user(
        self, email: str, name: str, organization: str = "Google Account"
    ) -> Dict[str, Any]:
        """Finds or creates a real SQLite user record for a verified OAuth identity."""
        norm_email = email.strip().lower()
        clean_name = (name or "").strip() or norm_email.split("@")[0]
        session = self.get_session()
        try:
            user = session.query(User).filter(User.email == norm_email).first()
            if not user:
                user = User(
                    email=norm_email,
                    name=clean_name,
                    role="Regulatory Auditor",
                    organization=organization,
                    password_hash=self._hash_password(secrets.token_urlsafe(32)),
                )
                session.add(user)
                session.commit()
                session.refresh(user)
            return self._serialize_user(user, auth_provider="google")
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

