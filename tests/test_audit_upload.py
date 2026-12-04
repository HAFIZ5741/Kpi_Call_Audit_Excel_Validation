import json
from datetime import datetime
from unittest.mock import Mock
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from app.api import audits
from app.main import app


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(audits, "root", lambda: tmp_path)
    monkeypatch.setattr(audits.worker, "submit", Mock())
    return TestClient(app)


RAW = {"Content-Type": "application/octet-stream"}


@pytest.mark.parametrize("extension", ["mp3", "mpeg", "WAV", "m4a", "flac", "ogg"])
@pytest.mark.parametrize("multipart", [False, True], ids=["dashboard", "multipart"])
def test_upload_contract(client, tmp_path, extension, multipart):
    name = f"Customer & RM.{extension}"
    data = b"\x00\xffrecording"
    if multipart:
        response = client.post("/api/audits/upload", files={"file": (name, data)})
    else:
        response = client.post("/api/audits", params={"filename": name}, headers=RAW, content=data)
    assert response.status_code == 202
    job = response.json()
    if multipart:
        url = f"/api/audits/{job['id']}"
        assert job.pop("status_url") == url
        assert job.pop("results_url") == url + "/results"
        assert job.pop("stage_status_url") == url + "/status"
        assert job.pop("stage_results") == {
            name: url + "/results/" + slug for name, slug in audits.STAGE_SLUGS.items()
        }
    folder = tmp_path / str(UUID(job["id"]))
    source = folder / ("source." + extension.lower())
    assert source.read_bytes() == data
    assert json.loads((folder / "job.json").read_text(encoding="utf-8")) == job
    assert datetime.fromisoformat(job["created"]).tzinfo
    assert job == dict(id=folder.name, created=job["created"], name=name, stage=0,
                       status="Queued", size=len(data))
    audits.worker.submit.assert_called_once_with(audits.run, folder, source, job)


@pytest.mark.parametrize("params,headers,body,status", [
    ({}, RAW, b"a", 422),
    ({"filename": "a.txt"}, RAW, b"a", 415),
    ({"filename": "a.mp3"}, {"Content-Type": "audio/mpeg"}, b"a", 415),
    ({"filename": "a.mp3"}, RAW, b"", 400),
])
def test_rejected_recordings(client, tmp_path, params, headers, body, status):
    assert client.post("/api/audits", params=params, headers=headers, content=body).status_code == status
    assert not list(tmp_path.iterdir())
    audits.worker.submit.assert_not_called()


def test_inclusive_size_limit_and_cleanup(client, tmp_path, monkeypatch):
    assert audits.MAX_BYTES == 100 * 1024 * 1024
    monkeypatch.setattr(audits, "MAX_BYTES", 4)
    url = "/api/audits?filename=call.wav"
    assert client.post(url, headers=RAW, content=b"12345").status_code == 413
    assert not list(tmp_path.iterdir())
    audits.worker.submit.assert_not_called()
    assert client.post(url, headers=RAW, content=b"1234").status_code == 202


def test_openapi_upload_contract(client):
    operation = client.get("/openapi.json").json()["paths"]["/api/audits"]["post"]
    filename, = operation["parameters"]
    assert (filename["name"], filename["in"], filename["required"]) == ("filename", "query", True)
    body = operation["requestBody"]
    assert body["required"]
    assert body["content"]["application/octet-stream"]["schema"] == {"type": "string", "format": "binary"}
    assert {"202", "400", "413", "415", "422"} <= operation["responses"].keys()


def test_multipart_validation_and_cleanup(client, tmp_path, monkeypatch):
    monkeypatch.setattr(audits, "MAX_BYTES", 4)
    url = "/api/audits/upload"
    for name, data, status in [("a.txt", b"a", 415), ("a.mp3", b"", 400), ("a.wav", b"12345", 413)]:
        assert client.post(url, files={"file": (name, data)}).status_code == status
    assert client.post(url, files={"other": ("a.mp3", b"a")}).status_code == 422
    assert not list(tmp_path.iterdir())
    audits.worker.submit.assert_not_called()
    assert client.post(url, files={"file": ("a.wav", b"1234")}).status_code == 202


def test_multipart_openapi(client):
    spec = client.get("/openapi.json").json()
    op = spec["paths"]["/api/audits/upload"]["post"]
    assert not op.get("parameters")
    body = op["requestBody"]
    assert body["required"]
    ref = body["content"]["multipart/form-data"]["schema"]["$ref"]
    form = spec["components"]["schemas"][ref.split("/")[-1]]
    assert form["required"] == ["file"]
    field = form["properties"]["file"]
    assert field["type"] == "string"
    assert field.get("format") == "binary" or field.get("contentMediaType") == "application/octet-stream"
    assert op["responses"]["202"]["content"]["application/json"]["schema"]["$ref"].endswith("/ExternalQueuedAudit")
    assert "202" in spec["paths"]["/api/audits/{job_id}/results"]["get"]["responses"]


def test_external_result_lifecycle(client, tmp_path):
    upload = client.post("/api/audits/upload", files={"file": ("call.mp3", b"a")}).json()
    job_id = upload["id"]
    folder = tmp_path / job_id
    status_url, results_url = upload["status_url"], upload["results_url"]
    assert client.get(status_url).json()["status"] == "Queued"
    queued = client.get(results_url)
    assert queued.status_code == 202
    assert all(row["status"] == "Pending" for row in queued.json()["results"].values())
    job = json.loads((folder / "job.json").read_text())
    files = [
        ("diarization_transcription", "transcript.json", folder / "transcript" / f"{job_id}.json"),
        ("speaker_role_classification", "roles.json", folder / "roles" / f"{job_id}.json"),
        ("kpi_validation", "kpi.json", folder / f"{job_id}_m5_validation.json"),
    ]
    for i, (name, key, path) in enumerate(files, 1):
        audits.save(folder, job, status="Processing", stage=i)
        progress = client.get(results_url)
        assert progress.status_code == 202
        assert progress.json()["results"][name]["status"] == "Processing"
        assert client.get(status_url).json()["stage_name"] == name
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps({"recording_id": job_id, "segments": [{"segment_id": i, "start": 1.234}],
                                    "extra": {"key": key}}), encoding="utf-8")
    audits.save(folder, job, status="Complete", stage=4)
    complete = client.get(results_url)
    assert complete.status_code == 200 and complete.json()["status"] == "Complete"
    for name, key, path in files:
        row = complete.json()["results"][name]
        assert row["status"] == "Complete" and row["data"] == json.loads(path.read_bytes())
        download = client.get(row["download_url"])
        assert download.content == path.read_bytes()
        assert download.headers["content-type"].startswith("application/json")
    files[-1][2].unlink()
    missing = client.get(results_url).json()
    assert missing["status"] == "Partial"
    assert missing["results"]["kpi_validation"] == {"status": "Missing", "data": None, "download_url": None}
    audits.save(folder, job, status="Failed", stage=3)
    files[-1][2].write_text('{"processing_metadata":{"request_status":"PARTIAL"}}')
    failed = client.get(results_url).json()
    assert failed["status"] == "Failed"
    assert failed["results"]["kpi_validation"]["status"] == "Partial"
    assert failed["results"]["diarization_transcription"] == complete.json()["results"]["diarization_transcription"]
    assert client.get(status_url).json()["error"]
    assert client.get("/api/audits/" + str(UUID(int=0))).status_code == 404
    assert client.get("/api/audits/" + str(UUID(int=0)) + "/results").status_code == 404


def test_stage_results_publish_in_order_and_survive_failure(client, tmp_path):
    uploaded = client.post("/api/audits/upload", files={"file": ("call.wav", b"audio")}).json()
    job_id = uploaded["id"]
    folder = tmp_path / job_id
    job = json.loads((folder / "job.json").read_text())
    status_url = uploaded["stage_status_url"]
    urls = list(uploaded["stage_results"].values())
    paths = [folder / "transcript" / f"{job_id}.json",
             folder / "roles" / f"{job_id}.json", folder / f"{job_id}_m5_validation.json"]
    originals = []
    for url in urls:
        pending = client.get(url)
        assert pending.status_code == 202
        assert pending.json()["status"] == "Pending"
        assert pending.headers["retry-after"] == "3"
    for index, path in enumerate(paths, 1):
        audits.save(folder, job, status="Processing", stage=index)
        assert client.get(urls[index - 1]).json()["status"] == "Processing"
        path.parent.mkdir(exist_ok=True)
        data = {"recording_id": job_id, "segments": [{"segment_id": 73, "start": 1.162,
                "end": 1.212, "speaker_id": "SPEAKER_00", "text": "original text"}],
                "all_metadata": {"unknown_future_field": [True, None]}}
        path.write_text(json.dumps(data), encoding="utf-8")
        originals.append(data)
        # An existing file alone must not report completion while its producer is running.
        assert client.get(urls[index - 1]).status_code == 202
        audits.save(folder, job, stage=index + 1)
        assert client.get(urls[index - 1]).status_code == 200
        assert client.get(urls[index - 1]).json() == data
        states = client.get(status_url).json()["stages"]
        assert states[list(audits.STAGE_SLUGS)[index - 1]]["result_available"]
        if index < 3:
            assert client.get(urls[index]).status_code == 202
    audits.save(folder, job, status="Failed", stage=3)
    paths[2].write_text('{"processing_metadata":{"request_status":"FAILED"}}')
    assert client.get(urls[2]).status_code == 500
    for index in (0, 1):
        assert client.get(urls[index]).json() == originals[index]
    paths[0].unlink()
    assert client.get(urls[0]).status_code == 500
    assert not client.get(status_url).json()["stages"]["diarization_transcription"]["result_available"]
    paths[1].write_text("{invalid")
    assert client.get(urls[1]).status_code == 500
    for suffix in ["status", "results/diarization", "results/classification", "results/kpi-validation"]:
        assert client.get(f"/api/audits/not-a-uuid/{suffix}").status_code == 404
        assert client.get(f"/api/audits/{UUID(int=0)}/{suffix}").status_code == 404
    schema = client.get("/openapi.json").json()
    for slug in audits.STAGE_SLUGS.values():
        assert {"200", "202", "404", "500"} <= schema["paths"][f"/api/audits/{{job_id}}/results/{slug}"]["get"]["responses"].keys()
