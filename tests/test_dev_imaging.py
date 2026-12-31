"""Actual synthetic DICOM parsing, pixel rendering and authorized API regressions."""
import io
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import tempfile
import struct
import zlib
import unittest
from unittest.mock import patch

import numpy as np
import pydicom
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid
from sqlalchemy import create_engine, text

from dev_imaging import _encode_grayscale_png, MAX_DICOM, init_imaging_schema, install_imaging, preview_png, validate_dicom
from dev_portal import create_dev_user, init_portal_schema, install_dev_portal


def synthetic_dicom(*, frames=1, photo="MONOCHROME2", **fields):
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
    ds.is_little_endian = True
    ds.is_implicit_VR = False
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.StudyInstanceUID, ds.SeriesInstanceUID = generate_uid(), generate_uid()
    ds.PatientID = "SYNTHETIC-FIXTURE"
    ds.PatientName = "SYNTHETIC^FIXTURE"
    ds.PatientIdentityRemoved = "YES"
    ds.Modality = "CT"
    ds.Rows, ds.Columns = 2, 3
    ds.SamplesPerPixel, ds.BitsAllocated, ds.BitsStored, ds.HighBit = 1, 16, 16, 15
    ds.PixelRepresentation, ds.PhotometricInterpretation = 0, photo
    if frames > 1:
        ds.NumberOfFrames = frames
    ds.PixelData = np.arange(6 * frames, dtype="<u2").tobytes()
    for key, value in fields.items():
        setattr(ds, key, value)
    output = io.BytesIO()
    ds.save_as(output, write_like_original=False)
    return output.getvalue()


def decode_fixture_png(data):
    """Independent readback of the bounded grayscale PNG fixture; verify CRCs."""
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos = 8
    chunks = []
    while pos < len(data):
        length = struct.unpack_from(">I", data, pos)[0]
        kind = data[pos + 4:pos + 8]
        payload = data[pos + 8:pos + 8 + length]
        crc = struct.unpack_from(">I", data, pos + 8 + length)[0]
        assert zlib.crc32(kind + payload) == crc
        chunks.append((kind, payload))
        pos += 12 + length
    assert pos == len(data)
    assert [kind for kind, _ in chunks] == [b"IHDR", b"IDAT", b"IEND"]
    width, height, depth, color, compression, filtering, interlace = struct.unpack(">IIBBBBB", chunks[0][1])
    assert (depth, color, compression, filtering, interlace) == (8, 0, 0, 0, 0)
    assert chunks[2][1] == b""
    scanlines = zlib.decompress(chunks[1][1])
    assert len(scanlines) == height * (width + 1)
    assert all(scanlines[row * (width + 1)] == 0 for row in range(height))
    pixels = [pixel for row in range(height)
              for pixel in scanlines[row * (width + 1) + 1:(row + 1) * (width + 1)]]
    return (width, height), pixels


class PixelTests(unittest.TestCase):
    def test_actual_pixels_render_as_png_and_frames_are_bounded(self):
        data = synthetic_dicom(frames=2)
        _, meta = validate_dicom(data)
        self.assertEqual((meta["rows"], meta["columns"], meta["frames"]), (2, 3, 2))
        size, pixels = decode_fixture_png(preview_png(data, 1))
        self.assertEqual(size, (3, 2))
        self.assertEqual(pixels, [0, 51, 102, 153, 204, 255])
        _, inverted = decode_fixture_png(preview_png(synthetic_dicom(photo="MONOCHROME1")))
        self.assertEqual(inverted, [255, 204, 153, 102, 51, 0])
        with self.assertRaisesRegex(ValueError, "out of range"):
            preview_png(data, 2)

    def test_png_encoder_rejects_invalid_shapes_and_types(self):
        for pixels in (np.zeros((0, 3), dtype=np.uint8), np.zeros((2049, 1), dtype=np.uint8),
                       np.zeros((2, 3, 3), dtype=np.uint8), np.zeros((2, 3), dtype=np.int16)):
            with self.subTest(shape=pixels.shape, dtype=pixels.dtype):
                with self.assertRaises(ValueError):
                    _encode_grayscale_png(pixels)

    def test_png_encoder_handles_noncontiguous_pixels_and_constant_images(self):
        pixels = np.arange(24, dtype=np.uint8).reshape((4, 6))[:, ::2]
        self.assertEqual(decode_fixture_png(_encode_grayscale_png(pixels)),
                         ((3, 4), pixels.flatten().tolist()))
        source = synthetic_dicom(PixelData=np.ones(6, dtype="<u2").tobytes())
        self.assertEqual(decode_fixture_png(preview_png(source)), ((3, 2), [0] * 6))

    def test_invalid_and_non_synthetic_datasets_are_rejected(self):
        for data in (b"not dicom", synthetic_dicom(PatientIdentityRemoved="NO"),
                     synthetic_dicom(PatientID="UNDECLARED"), synthetic_dicom(PatientName="UNDECLARED"),
                     synthetic_dicom(Modality="OT"), synthetic_dicom(StudyInstanceUID="invalid"),
                     synthetic_dicom(Rows=2049), synthetic_dicom(SamplesPerPixel=3),
                     synthetic_dicom(PixelData=b"\0\0"), synthetic_dicom(BitsStored=17)):
            with self.subTest(length=len(data)), self.assertRaises(ValueError):
                validate_dicom(data)

    def test_identity_markers_do_not_override_hidden_identifying_dicom_tags(self):
        for field, value in (
            ("PatientBirthDate", "19800101"),
            ("PatientAddress", "Real Street"),
            ("AccessionNumber", "CONFIDENTIAL"),
            ("InstitutionName", "Real Hospital"),
            ("ReferringPhysicianName", "Real^Name"),
            ("StudyComments", "Confidential subject information"),
        ):
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, "forbidden identifying field"):
                    validate_dicom(synthetic_dicom(**{field: value}))

    def test_private_tags_and_nested_sequences_are_rejected(self):
        data = pydicom.dcmread(io.BytesIO(synthetic_dicom()))
        data.add_new((0x0011, 0x1010), "LO", "Confidential private metadata")
        stream = io.BytesIO()
        data.save_as(stream, write_like_original=False)
        with self.assertRaisesRegex(ValueError, "Private tags"):
            validate_dicom(stream.getvalue())
        data = pydicom.dcmread(io.BytesIO(synthetic_dicom()))
        data.add_new((0x0008, 0x1111), "SQ", [pydicom.dataset.Dataset()])
        stream = io.BytesIO()
        data.save_as(stream, write_like_original=False)
        with self.assertRaisesRegex(ValueError, "nested DICOM sequences"):
            validate_dicom(stream.getvalue())

    def test_compressed_transfer_syntax_is_rejected_before_decoding(self):
        ds = pydicom.dcmread(io.BytesIO(synthetic_dicom()))
        ds.file_meta.TransferSyntaxUID = "1.2.840.10008.1.2.4.50"
        ds.PixelData = pydicom.encaps.encapsulate([b"not a jpeg"])
        stream = io.BytesIO()
        ds.save_as(stream, write_like_original=False)
        with self.assertRaisesRegex(ValueError, "uncompressed"):
            validate_dicom(stream.getvalue())


class ImagingApiTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="raphael-imaging-test-")
        self.addCleanup(self.directory.cleanup)
        self.engine = create_engine("sqlite:///" + str(Path(self.directory.name) / "synthetic.db"))
        self.addCleanup(self.engine.dispose)
        flag = patch.dict(os.environ, {"RAPHAEL_DEV_SYNTHETIC_ONLY": "1", "FHIR_SANDBOX_BASE_URL": ""})
        flag.start(); self.addCleanup(flag.stop)
        init_portal_schema(self.engine)
        init_imaging_schema(self.engine)
        self.password = "Synthetic-imaging-password"
        for tenant, name, role in (("alpha", "clinician", "clinician"), ("alpha", "patient", "patient"),
                                   ("alpha", "other", "patient"), ("beta", "outsider", "clinician")):
            create_dev_user(self.engine, tenant, name, self.password, role)
        self.app = FastAPI()
        ctx = install_dev_portal(self.app, self.engine)
        install_imaging(self.app, ctx)
        self.client = TestClient(self.app)
        self.addCleanup(self.client.close)
        self.login()
        r = self.client.post("/api/dev/patients", json={"name": "Synthetic Imaging", "patient_username": "patient"})
        self.assertEqual(r.status_code, 200, r.text)
        self.patient_id = r.json()["id"]

    def login(self, name="clinician", tenant="alpha"):
        r = self.client.post("/api/dev/login", json={"tenant": tenant, "username": name, "password": self.password})
        self.assertEqual(r.status_code, 200, r.text)

    def upload(self, data=None, headers=None):
        return self.client.post(f"/api/dev/patients/{self.patient_id}/imaging/studies",
            content=data if data is not None else synthetic_dicom(),
            headers=headers or {"Content-Type": "application/dicom", "X-Raphael-Upload": "synthetic"})

    def test_upload_read_preview_and_repeated_schema_preserve_image(self):
        data = synthetic_dicom()
        r = self.upload(data)
        self.assertEqual(r.status_code, 200, r.text)
        study = r.json()
        self.assertNotIn("dicom", study)
        self.assertNotIn("PatientName", study["metadata"])
        self.assertEqual(self.upload(data).json()["id"], study["id"])
        init_imaging_schema(self.engine)
        self.login("patient")
        rows = self.client.get(f"/api/dev/patients/{self.patient_id}/imaging/studies").json()
        self.assertEqual(len(rows), 1)
        image = self.client.get(f"/api/dev/imaging/studies/{study['id']}/preview.png")
        self.assertEqual(image.status_code, 200)
        self.assertEqual(image.headers["content-type"], "image/png")
        self.assertEqual(decode_fixture_png(image.content)[0], (3, 2))
        self.assertEqual(self.client.get(f"/api/dev/imaging/studies/{study['id']}/preview.png?frame=2").status_code, 422)
        with self.engine.connect() as c:
            events = set(c.execute(text("SELECT event FROM dev_audit")).scalars())
        self.assertTrue({"upload_synthetic_dicom", "view_synthetic_image"} <= events)

    def test_conflicting_sop_id_preserves_original(self):
        data = synthetic_dicom()
        study = self.upload(data).json()
        ds = pydicom.dcmread(io.BytesIO(data)); ds.PixelData = np.ones(6, dtype="<u2").tobytes()
        stream = io.BytesIO(); ds.save_as(stream, write_like_original=False)
        self.assertEqual(self.upload(stream.getvalue()).status_code, 409)
        with self.engine.connect() as c:
            self.assertEqual(c.execute(text("SELECT dicom FROM dev_imaging_studies WHERE id=:id"), {"id": study["id"]}).scalar(), data)

    def test_concurrent_identical_uploads_store_one_image(self):
        data = synthetic_dicom()
        def send(_):
            with TestClient(self.app) as client:
                login = client.post("/api/dev/login", json={"tenant": "alpha", "username": "clinician", "password": self.password})
                self.assertEqual(login.status_code, 200)
                return client.post(f"/api/dev/patients/{self.patient_id}/imaging/studies", content=data,
                                   headers={"Content-Type": "application/dicom", "X-Raphael-Upload": "synthetic"})
        with ThreadPoolExecutor(max_workers=2) as pool:
            responses = list(pool.map(send, range(2)))
        self.assertEqual([r.status_code for r in responses], [200, 200])
        self.assertEqual(responses[0].json()["id"], responses[1].json()["id"])
        with self.engine.connect() as c:
            self.assertEqual(c.execute(text("SELECT count(*) FROM dev_imaging_studies")).scalar(), 1)

    def test_unauthorized_users_cannot_upload_or_view_other_patient_images(self):
        study = self.upload().json()
        for name, tenant in (("other", "alpha"), ("outsider", "beta")):
            self.login(name, tenant)
            self.assertEqual(self.client.get(f"/api/dev/patients/{self.patient_id}/imaging/studies").status_code, 404)
            self.assertEqual(self.client.get(f"/api/dev/imaging/studies/{study['id']}/preview.png").status_code, 404)
            self.assertIn(self.upload().status_code, (403, 404))
        self.login("patient")
        self.assertEqual(self.upload().status_code, 403)

    def test_invalid_size_type_origin_and_bad_content_fail(self):
        self.assertEqual(self.upload(b"invalid").status_code, 422)
        self.assertEqual(self.upload(b"x" * (MAX_DICOM + 1)).status_code, 413)
        self.assertEqual(self.upload(headers={"Content-Type": "text/plain"}).status_code, 415)
        self.assertEqual(self.upload(headers={"Content-Type": "application/dicom", "X-Raphael-Upload": "synthetic", "Origin": "https://untrusted.invalid"}).status_code, 403)
        with self.engine.connect() as c:
            self.assertEqual(c.execute(text("SELECT count(*) FROM dev_imaging_studies")).scalar(), 0)

    def test_reports_are_drafts_until_explicit_approval(self):
        study = self.upload().json()
        path = f"/api/dev/imaging/studies/{study['id']}/reports"
        r = self.client.post(path, json={"findings": "Synthetic manual fixture", "impression": "Not diagnostic", "recommendation": "Synthetic review"})
        self.assertEqual(r.status_code, 200, r.text)
        report = r.json()
        self.login("patient")
        self.assertEqual(self.client.get(path).json(), [])
        self.assertEqual(self.client.post(f"/api/dev/imaging/reports/{report['id']}/approve", json={}).status_code, 403)
        self.login()
        self.assertEqual(self.client.post(f"/api/dev/imaging/reports/{report['id']}/approve", json={}).status_code, 200)
        self.assertEqual(self.client.post(f"/api/dev/imaging/reports/{report['id']}/approve", json={}).status_code, 409)
        self.login("patient")
        self.assertEqual(self.client.get(path).json()[0]["status"], "approved")
        self.login("outsider", "beta")
        self.assertEqual(self.client.get(path).status_code, 404)

    def test_dicomweb_read_only_preview_rechecks_chart_mapping_and_role(self):
        path = f"/api/dev/patients/{self.patient_id}/imaging/dicomweb-studies"
        # Existing chart has no explicitly synthetic remote mapping.
        self.assertEqual(self.client.get(path).status_code, 422)
        with self.engine.begin() as c:
            c.execute(text("UPDATE dev_patients SET mrn=:mrn WHERE id=:id"),
                      {"mrn": "SYNTHETIC-PACS-01", "id": self.patient_id})
        calls = []
        async def stub(mrn):
            calls.append(mrn)
            return {"status": "synthetic_read_only_dicomweb_preview",
                    "studies": [{"study_instance_uid": "1.2.3", "modality": "CT"}],
                    "imported": False, "clinical_use_authorized": False}
        with patch("integrations.dicomweb.sandbox.preview_studies", side_effect=stub):
            response = self.client.get(path)
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(calls, ["SYNTHETIC-PACS-01"])
            self.assertFalse(response.json()["imported"])
            self.assertFalse(response.json()["clinical_use_authorized"])
        with self.engine.connect() as c:
            self.assertIn("preview_synthetic_dicomweb",
                          c.execute(text("SELECT event FROM dev_audit")).scalars().all())
        self.login("patient")
        self.assertEqual(self.client.get(path).status_code, 403)
        self.login("outsider", "beta")
        self.assertEqual(self.client.get(path).status_code, 404)
        self.login()
        async def stale(mrn):
            # A mapping edit while remote I/O is in flight must not be
            # disclosed under the original synthetic chart binding.
            with self.engine.begin() as c:
                c.execute(text("UPDATE dev_patients SET mrn=:mrn WHERE id=:id"),
                          {"mrn": "SYNTHETIC-PACS-CHANGED", "id": self.patient_id})
            return {"studies": [{"study_instance_uid": "1.2.3"}]}
        with patch("integrations.dicomweb.sandbox.preview_studies", side_effect=stale):
            self.assertEqual(self.client.get(path).status_code, 409)

    def test_clinician_communication_attestation_is_scoped_and_never_sends_alerts(self):
        study = self.upload().json()
        reports = f"/api/dev/imaging/studies/{study['id']}/reports"
        draft = self.client.post(reports, json={
            "findings": "Synthetic reviewer-entered findings",
            "impression": "Synthetic reviewer-entered impression",
        })
        self.assertEqual(draft.status_code, 200, draft.text)
        report_id = draft.json()["id"]
        path = f"/api/dev/imaging/reports/{report_id}/communications"
        body = {
            "recipient_role": "Synthetic referring team",
            "method": "phone",
            "documented_message": "Synthetic external verbal discussion was completed.",
            "clinician_confirms_communication_occurred": True,
        }
        self.assertEqual(self.client.post(path, json=body).status_code, 409)
        approved = self.client.post(
            f"/api/dev/imaging/reports/{report_id}/approve", json={})
        self.assertEqual(approved.status_code, 200, approved.text)
        for missing in [
            dict(body, clinician_confirms_communication_occurred=False),
            dict(body, clinician_confirms_communication_occurred="true"),
            dict(body, method="automatic_pager"),
        ]:
            with self.subTest(missing=missing):
                self.assertEqual(self.client.post(path, json=missing).status_code, 422)
        self.assertEqual(self.client.get(path).json(), [])
        recorded = self.client.post(path, json=body)
        self.assertEqual(recorded.status_code, 200, recorded.text)
        self.assertFalse(recorded.json()["notification_sent_by_raphael"])
        self.assertFalse(recorded.json()["clinical_use_authorized"])
        self.assertEqual(recorded.json()["status"], "clinician_attested_external_communication")
        history = self.client.get(path)
        self.assertEqual(history.status_code, 200, history.text)
        self.assertEqual(len(history.json()), 1)
        self.assertEqual(history.json()[0]["recipient_role"], body["recipient_role"])
        self.assertIsNone(history.json()[0]["acknowledgment_recorded_at"])
        ack_path = f"/api/dev/imaging/communications/{recorded.json()['id']}/acknowledgment"
        acknowledgment = {
            "acknowledged_by_role": "Synthetic receiving clinician",
            "attestation": "Synthetic external confirmation of receipt was reported.",
            "clinician_confirms_acknowledgment_occurred": True,
        }
        for invalid in [
            dict(acknowledgment, clinician_confirms_acknowledgment_occurred=False),
            dict(acknowledgment, clinician_confirms_acknowledgment_occurred="yes"),
            dict(acknowledgment, attestation="short"),
        ]:
            with self.subTest(invalid=invalid):
                self.assertEqual(self.client.post(ack_path, json=invalid).status_code, 422)
        accepted = self.client.post(ack_path, json=acknowledgment)
        self.assertEqual(accepted.status_code, 200, accepted.text)
        self.assertEqual(accepted.json()["status"], "clinician_attested_external_acknowledgment")
        self.assertFalse(accepted.json()["acknowledgment_verified_by_raphael"])
        self.assertEqual(self.client.post(ack_path, json=acknowledgment).status_code, 409)
        self.assertEqual(self.client.get(path).json()[0]["acknowledged_by_role"],
                         acknowledgment["acknowledged_by_role"])
        with self.engine.connect() as c:
            self.assertIn("document_imaging_communication",
                          c.execute(text("SELECT event FROM dev_audit")).scalars().all())
        self.login("patient")
        self.assertEqual(self.client.get(path).status_code, 403)
        self.assertEqual(self.client.post(path, json=body).status_code, 403)
        self.assertEqual(self.client.post(ack_path, json=acknowledgment).status_code, 403)
        self.assertNotIn("communications", str(self.client.get(reports).json()))
        self.login("outsider", "beta")
        self.assertEqual(self.client.get(path).status_code, 404)
        self.assertEqual(self.client.post(path, json=body).status_code, 404)
        self.assertEqual(self.client.post(ack_path, json=acknowledgment).status_code, 404)
        self.login()
        pending_ack = self.client.post(path, json=body)
        self.assertEqual(pending_ack.status_code, 200, pending_ack.text)
        pending_ack_path = f"/api/dev/imaging/communications/{pending_ack.json()['id']}/acknowledgment"
        self.assertEqual(self.client.post(
            f"/api/dev/imaging/reports/{report_id}/withdraw",
            json={"reason": "Synthetic review withdrawn"}).status_code, 200)
        self.assertEqual(self.client.post(path, json=body).status_code, 409)
        self.assertEqual(self.client.post(
            pending_ack_path, json=acknowledgment).status_code, 409)
        self.assertEqual(len(self.client.get(path).json()), 2)

    def test_clinician_study_worklist_tracks_drafts_without_exposing_them_to_patient(self):
        study = self.upload().json()
        study_path = f"/api/dev/imaging/studies/{study['id']}/reports"
        first = self.client.post(study_path, json={
            "findings": "Synthetic entered findings",
            "impression": "Synthetic entered impression",
        })
        self.assertEqual(first.status_code, 200, first.text)
        clinician_list = self.client.get(f"/api/dev/patients/{self.patient_id}/imaging/studies")
        self.assertEqual(clinician_list.status_code, 200, clinician_list.text)
        self.assertEqual(clinician_list.json()[0]["report_summary"], {"drafts": 1, "approved": 0, "withdrawn": 0})
        self.login("patient")
        patient_list = self.client.get(f"/api/dev/patients/{self.patient_id}/imaging/studies")
        self.assertEqual(patient_list.status_code, 200, patient_list.text)
        self.assertNotIn("report_summary", patient_list.json()[0])
        self.assertEqual(self.client.get(study_path).json(), [])
        self.login()
        approved = self.client.post(f"/api/dev/imaging/reports/{first.json()['id']}/approve", json={})
        self.assertEqual(approved.status_code, 200, approved.text)
        worklist = self.client.get(f"/api/dev/patients/{self.patient_id}/imaging/studies").json()
        self.assertEqual(worklist[0]["report_summary"], {"drafts": 0, "approved": 1, "withdrawn": 0})
        self.login("outsider", "beta")
        self.assertEqual(self.client.get(f"/api/dev/patients/{self.patient_id}/imaging/studies").status_code, 404)

    def test_approved_report_withdrawal_hides_patient_copy_and_preserves_audit(self):
        study = self.upload().json()
        path = f"/api/dev/imaging/studies/{study['id']}/reports"
        draft = self.client.post(path, json={
            "findings": "Synthetic manual findings",
            "impression": "Synthetic manual impression",
        })
        self.assertEqual(draft.status_code, 200, draft.text)
        report_id = draft.json()["id"]
        self.assertEqual(self.client.post(f"/api/dev/imaging/reports/{report_id}/approve", json={}).status_code, 200)
        self.login("patient")
        self.assertEqual(len(self.client.get(path).json()), 1)
        self.assertEqual(self.client.post(f"/api/dev/imaging/reports/{report_id}/withdraw", json={"reason": "Synthetic correction required"}).status_code, 403)
        self.login()
        withdrawn = self.client.post(f"/api/dev/imaging/reports/{report_id}/withdraw", json={"reason": "Synthetic correction required"})
        self.assertEqual(withdrawn.status_code, 200, withdrawn.text)
        self.assertEqual(withdrawn.json()["status"], "withdrawn")
        self.assertEqual(self.client.post(f"/api/dev/imaging/reports/{report_id}/withdraw", json={"reason": "Synthetic correction required"}).status_code, 409)
        self.assertEqual(self.client.get(path).json()[0]["status"], "withdrawn")
        worklist = self.client.get(f"/api/dev/patients/{self.patient_id}/imaging/studies").json()
        self.assertEqual(worklist[0]["report_summary"], {"drafts": 0, "approved": 0, "withdrawn": 1})
        with self.engine.connect() as c:
            original = c.execute(text("SELECT status,findings FROM dev_imaging_reports WHERE id=:id"), {"id": report_id}).one()
            self.assertEqual(original.status, "approved")
            self.assertEqual(original.findings, "Synthetic manual findings")
            self.assertEqual(c.execute(text("SELECT COUNT(*) FROM dev_imaging_report_withdrawals WHERE report_id=:id"), {"id": report_id}).scalar(), 1)
        self.login("patient")
        self.assertEqual(self.client.get(path).json(), [])
        self.assertNotIn("report_summary", self.client.get(f"/api/dev/patients/{self.patient_id}/imaging/studies").json()[0])

    def test_fhir_absent_configuration_is_explicit_and_does_not_import(self):
        r = self.client.get(f"/api/dev/patients/{self.patient_id}/fhir-preview?resource_id=synthetic")
        self.assertEqual(r.status_code, 503)
        self.assertIn("synthetic FHIR sandbox", r.json()["detail"])
        self.login("patient")
        self.assertEqual(self.client.get(f"/api/dev/patients/{self.patient_id}/fhir-preview?resource_id=synthetic").status_code, 403)
