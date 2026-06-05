from __future__ import annotations

from bwproject.buildingworld_platform import parse_my_submissions_response


def test_parse_my_submissions_response_extracts_latest_and_selected_ids():
    payload = {
        "response": {
            "error": "",
            "team_name": "Wujige",
            "submissions": [
                {
                    "submission_id": "new",
                    "status": "SUCCESS",
                    "selected": False,
                    "public_score": '{"final_score": 1.25}',
                },
                {
                    "submission_id": "old",
                    "status": "SUCCESS",
                    "selected": True,
                    "public_score": "{}",
                },
            ],
        }
    }

    parsed = parse_my_submissions_response(payload)

    assert parsed["error"] == ""
    assert parsed["team_name"] == "Wujige"
    assert parsed["latest"]["submission_id"] == "new"
    assert parsed["selected_ids"] == ["old"]


def test_parse_my_submissions_response_handles_no_submission_message():
    payload = {"response": {"error": "**You have not made any submissions yet.**"}}

    parsed = parse_my_submissions_response(payload)

    assert parsed["error"] == "**You have not made any submissions yet.**"
    assert parsed["latest"] is None
    assert parsed["selected_ids"] == []
