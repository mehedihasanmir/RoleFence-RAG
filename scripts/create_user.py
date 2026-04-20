import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from app.core.auth import hash_password
from app.core.database import SessionLocal, init_db
from app.repository.user_repository import create_user, get_user_by_username


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a user in the database")
    parser.add_argument("--username", required=True)
    parser.add_argument("--password", required=True)
    parser.add_argument("--role", default="user", choices=["admin", "manager", "user"])
    args = parser.parse_args()

    init_db()

    db = SessionLocal()
    try:
        existing = get_user_by_username(db, args.username)
        if existing:
            raise SystemExit("User already exists")

        password_hash = hash_password(args.password)
        user = create_user(db, args.username, password_hash, args.role)
        print(f"Created user: {user.username} (role={user.role})")
    finally:
        db.close()


if __name__ == "__main__":
    main()
