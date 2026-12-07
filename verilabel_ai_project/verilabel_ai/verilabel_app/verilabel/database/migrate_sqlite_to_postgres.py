"""
Safe, idempotent migration utility: SQLite (verilabel_audit.db) -> PostgreSQL (DATABASE_URL).

Preserves existing user accounts, password hashes, product references, label uploads,
validation runs, violation logs, and human review decisions without dropping tables
or overwriting existing rows in the target PostgreSQL database.

Usage:
    set DATABASE_URL=postgresql://user:pass@host:5432/dbname
    python -m verilabel.database.migrate_sqlite_to_postgres
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, Any, Optional

from sqlalchemy import create_engine, func, text
from sqlalchemy.orm import sessionmaker

APP_DIR = Path(__file__).resolve().parents[2]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from verilabel.config import DATABASE_PATH, normalize_database_url, redact_database_url
from verilabel.database.models import (
    Base,
    HumanReview,
    LabelUpload,
    ProductReference,
    User,
    ValidationRun,
    ViolationLog,
)


def migrate_sqlite_to_target(
    sqlite_path: Path = DATABASE_PATH,
    target_url: Optional[str] = None,
    dry_run: bool = False,
) -> Dict[str, Dict[str, int]]:
    """
    Safely copies existing SQLite rows into the target database (PostgreSQL or another DB).
    Skips duplicate users/products/records and synchronizes PostgreSQL primary-key sequences.
    """
    src_path = Path(sqlite_path)
    if not src_path.is_file():
        raise FileNotFoundError(f"Source SQLite database not found: {src_path}")

    resolved_target = normalize_database_url(target_url or os.environ.get("DATABASE_URL", ""))
    if not resolved_target:
        raise ValueError("Target DATABASE_URL is required (pass --target-url or set DATABASE_URL).")

    src_engine = create_engine(f"sqlite:///{src_path}", connect_args={"check_same_thread": False})
    dst_kwargs: Dict[str, Any] = {"pool_pre_ping": True}
    if resolved_target.startswith("sqlite"):
        dst_kwargs = {"connect_args": {"check_same_thread": False}}
    dst_engine = create_engine(resolved_target, **dst_kwargs)

    if not dry_run:
        Base.metadata.create_all(bind=dst_engine)

    SrcSession = sessionmaker(bind=src_engine)
    DstSession = sessionmaker(bind=dst_engine)

    stats: Dict[str, Dict[str, int]] = {
        t: {"migrated": 0, "skipped": 0}
        for t in ("users", "product_references", "label_uploads", "validation_runs", "violation_logs", "human_reviews")
    }

    src = SrcSession()
    dst = DstSession()
    try:
        user_id_map: Dict[int, int] = {}
        prod_id_map: Dict[int, int] = {}
        upload_id_map: Dict[int, int] = {}
        val_id_map: Dict[int, int] = {}

        # 1. Users
        for row in src.query(User).order_by(User.id).all():
            existing = (
                dst.query(User)
                .filter(
                    (func.lower(User.email) == row.email.lower())
                    | (func.lower(User.name) == row.name.lower())
                )
                .first()
                if not dry_run
                else None
            )
            if existing:
                user_id_map[row.id] = existing.id
                stats["users"]["skipped"] += 1
                continue
            if dry_run:
                stats["users"]["migrated"] += 1
                continue
            id_taken = dst.query(User).filter(User.id == row.id).first() is not None
            new_user = User(
                **({} if id_taken else {"id": row.id}),
                email=row.email.lower(),
                name=row.name,
                role=row.role,
                organization=row.organization,
                password_hash=row.password_hash,
                created_at=row.created_at,
            )
            dst.add(new_user)
            dst.flush()
            user_id_map[row.id] = new_user.id
            stats["users"]["migrated"] += 1

        # 2. Product References
        for row in src.query(ProductReference).order_by(ProductReference.id).all():
            existing = (
                dst.query(ProductReference)
                .filter(ProductReference.product_code == row.product_code)
                .first()
                if not dry_run
                else None
            )
            if existing:
                prod_id_map[row.id] = existing.id
                stats["product_references"]["skipped"] += 1
                continue
            if dry_run:
                stats["product_references"]["migrated"] += 1
                continue
            id_taken = dst.query(ProductReference).filter(ProductReference.id == row.id).first() is not None
            new_prod = ProductReference(
                **({} if id_taken else {"id": row.id}),
                product_code=row.product_code,
                trade_name=row.trade_name,
                manufacturer=row.manufacturer,
                gtin_di=row.gtin_di,
                is_sterile=row.is_sterile,
                is_single_use=row.is_single_use,
                temp_min_c=row.temp_min_c,
                temp_max_c=row.temp_max_c,
                expected_symbols=row.expected_symbols,
                created_at=row.created_at,
            )
            dst.add(new_prod)
            dst.flush()
            prod_id_map[row.id] = new_prod.id
            stats["product_references"]["migrated"] += 1

        # 3. Label Uploads
        for row in src.query(LabelUpload).order_by(LabelUpload.id).all():
            if dry_run:
                stats["label_uploads"]["migrated"] += 1
                continue
            existing = dst.query(LabelUpload).filter(LabelUpload.id == row.id).first()
            if existing and existing.file_hash == row.file_hash:
                upload_id_map[row.id] = existing.id
                stats["label_uploads"]["skipped"] += 1
                continue
            id_taken = existing is not None
            new_upload = LabelUpload(
                **({} if id_taken else {"id": row.id}),
                file_name=row.file_name,
                file_hash=row.file_hash,
                file_size_kb=row.file_size_kb,
                extension=row.extension,
                image_width=row.image_width,
                image_height=row.image_height,
                uploaded_at=row.uploaded_at,
            )
            dst.add(new_upload)
            dst.flush()
            upload_id_map[row.id] = new_upload.id
            stats["label_uploads"]["migrated"] += 1

        # 4. Validation Runs
        for row in src.query(ValidationRun).order_by(ValidationRun.id).all():
            if dry_run:
                stats["validation_runs"]["migrated"] += 1
                continue
            existing = dst.query(ValidationRun).filter(ValidationRun.id == row.id).first()
            target_upload_id = upload_id_map.get(row.upload_id, row.upload_id)
            target_product_id = prod_id_map.get(row.product_id, row.product_id) if row.product_id is not None else None
            if existing and existing.upload_id == target_upload_id and existing.verdict == row.verdict:
                val_id_map[row.id] = existing.id
                stats["validation_runs"]["skipped"] += 1
                continue
            id_taken = existing is not None
            new_val = ValidationRun(
                **({} if id_taken else {"id": row.id}),
                upload_id=target_upload_id,
                product_id=target_product_id,
                verdict=row.verdict,
                compliance_score=row.compliance_score,
                total_checks=row.total_checks,
                passed_checks=row.passed_checks,
                failed_checks=row.failed_checks,
                critical_count=row.critical_count,
                major_count=row.major_count,
                minor_count=row.minor_count,
                processing_time_ms=row.processing_time_ms,
                report_json=row.report_json,
                created_at=row.created_at,
            )
            dst.add(new_val)
            dst.flush()
            val_id_map[row.id] = new_val.id
            stats["validation_runs"]["migrated"] += 1

        # 5. Violation Logs
        for row in src.query(ViolationLog).order_by(ViolationLog.id).all():
            if dry_run:
                stats["violation_logs"]["migrated"] += 1
                continue
            existing = dst.query(ViolationLog).filter(ViolationLog.id == row.id).first()
            target_val_id = val_id_map.get(row.validation_id, row.validation_id)
            if existing and existing.validation_id == target_val_id and existing.rule_id == row.rule_id:
                stats["violation_logs"]["skipped"] += 1
                continue
            id_taken = existing is not None
            dst.add(
                ViolationLog(
                    **({} if id_taken else {"id": row.id}),
                    validation_id=target_val_id,
                    rule_id=row.rule_id,
                    rule_name=row.rule_name,
                    category=row.category,
                    severity=row.severity,
                    observed_value=row.observed_value,
                    expected_condition=row.expected_condition,
                    message=row.message,
                    remediation_hint=row.remediation_hint,
                )
            )
            stats["violation_logs"]["migrated"] += 1

        # 6. Human Reviews
        for row in src.query(HumanReview).order_by(HumanReview.id).all():
            if dry_run:
                stats["human_reviews"]["migrated"] += 1
                continue
            existing = dst.query(HumanReview).filter(HumanReview.id == row.id).first()
            target_val_id = val_id_map.get(row.validation_id, row.validation_id)
            if existing and existing.validation_id == target_val_id and existing.reviewer_name == row.reviewer_name:
                stats["human_reviews"]["skipped"] += 1
                continue
            id_taken = existing is not None
            dst.add(
                HumanReview(
                    **({} if id_taken else {"id": row.id}),
                    validation_id=target_val_id,
                    reviewer_name=row.reviewer_name,
                    reviewer_role=row.reviewer_role,
                    decision=row.decision,
                    review_notes=row.review_notes,
                    reviewed_at=row.reviewed_at,
                )
            )
            stats["human_reviews"]["migrated"] += 1

        if not dry_run:
            dst.commit()
            if not resolved_target.startswith("sqlite"):
                for table_name in (
                    "users",
                    "product_references",
                    "label_uploads",
                    "validation_runs",
                    "violation_logs",
                    "human_reviews",
                ):
                    dst.execute(
                        text(
                            f"SELECT setval(pg_get_serial_sequence('{table_name}', 'id'), "
                            f"COALESCE((SELECT MAX(id) FROM {table_name}), 1), true)"
                        )
                    )
                dst.commit()
    except Exception:
        dst.rollback()
        raise
    finally:
        src.close()
        dst.close()
        src_engine.dispose()
        dst_engine.dispose()

    return stats


def main():
    parser = argparse.ArgumentParser(description="Migrate VeriLabel AI SQLite data to PostgreSQL.")
    parser.add_argument("--sqlite-path", type=Path, default=DATABASE_PATH, help="Path to source SQLite DB file.")
    parser.add_argument("--target-url", type=str, default=None, help="Target PostgreSQL DATABASE_URL.")
    parser.add_argument("--dry-run", action="store_true", help="Inspect source counts without writing to target.")
    args = parser.parse_args()

    target_preview = redact_database_url(normalize_database_url(args.target_url or os.environ.get("DATABASE_URL", "")))
    print(f"Source SQLite : {args.sqlite_path}")
    print(f"Target DB     : {target_preview or '(not set)'}")
    print(f"Mode          : {'DRY RUN' if args.dry_run else 'LIVE MIGRATION'}")

    summary = migrate_sqlite_to_target(sqlite_path=args.sqlite_path, target_url=args.target_url, dry_run=args.dry_run)
    for table, counts in summary.items():
        print(f"  {table:20s} -> migrated: {counts['migrated']}, skipped: {counts['skipped']}")


if __name__ == "__main__":
    main()
