"""Verify connectivity with IDrive e2 object storage."""

from fraud_detection_mlops.storage.object_storage import (
    get_s3_client,
)


def main() -> None:
    """Verify bucket access."""
    import os

    client = get_s3_client()

    response = client.list_objects_v2(
        Bucket=os.environ["IDRIVE_BUCKET"],
    )

    print("IDrive connection: OK")
    print("Bucket:", os.environ["IDRIVE_BUCKET"])
    print("Objects:", response.get("KeyCount", 0))


if __name__ == "__main__":
    main()
