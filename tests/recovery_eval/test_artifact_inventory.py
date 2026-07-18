from pathlib import Path

from recovery_eval.artifact_loader import EXPECTED_MEMBER_SHA256, REQUIRED_MEMBERS, archive_inventory, validate_expected_members


ZIP_PATH = Path("research_archive/hgt_sde_full_backup.zip")


def test_required_archive_members_and_checksums():
    inventory = archive_inventory(ZIP_PATH)
    assert len(inventory) == 20
    for member in REQUIRED_MEMBERS:
        assert member in inventory
        assert inventory[member]["sha256"] == EXPECTED_MEMBER_SHA256[member]
    assert validate_expected_members(ZIP_PATH) == {
        member: EXPECTED_MEMBER_SHA256[member] for member in REQUIRED_MEMBERS
    }
